"""Export dense Llama-compatible FlowTransformer checkpoints to GGUF v3 for Pocket LLM / llama.cpp."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import torch

from flow_ai.model.config import FlowConfig
from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.tokenizer import SPECIAL_TOKENS, FlowTokenizer

FLOW_CHAT_JINJA_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'system' %}<|system|>\n{{ message['content'] }}\n\n"
    "{% elif message['role'] == 'user' %}<|user|>\n{{ message['content'] }}\n"
    "{% elif message['role'] == 'assistant' %}<|assistant|>\n{{ message['content'] }}<|eos|>\n"
    "{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
)


def validate_gguf_compatible(config: FlowConfig) -> None:
    """Ensure ``FlowConfig`` uses standard Llama-compatible dense operators supported by GGUF."""
    issues: list[str] = []
    if config.moe_layers:
        issues.append(f"moe_layers={config.moe_layers} (must be empty for standard llama GGUF)")
    if config.loop_count != 1:
        issues.append(f"loop_count={config.loop_count} (must be 1)")
    if config.qk_norm:
        issues.append("qk_norm=True (must be False for standard llama GGUF)")
    if config.attention_logit_softcap is not None or config.final_logit_softcap is not None:
        issues.append("logit softcaps must be None for standard llama GGUF")
    if config.sliding_window is not None:
        issues.append("sliding_window must be None for standard llama GGUF")
    if config.mtp_steps != 0:
        issues.append("mtp_steps must be 0")
    if issues:
        raise ValueError(
            "Checkpoint config is not directly compatible with standard llama GGUF: "
            + "; ".join(issues)
        )


def _permute_neox_to_llama(weight: np.ndarray, n_heads: int, head_dim: int) -> np.ndarray:
    """Convert half-split (NeoX) Q/K projection rows into interleaved (Llama) row pairs."""
    w_h = weight.reshape(n_heads, 2, head_dim // 2, -1)
    return np.ascontiguousarray(w_h.transpose(0, 2, 1, 3).reshape(n_heads * head_dim, -1))


def export_flow_to_gguf(
    model: FlowTransformer,
    tokenizer: FlowTokenizer,
    out_path: str | Path,
    model_name: str = "Flow-AI",
    quant_type: Literal["f32", "f16", "q8_0"] = "f16",
) -> Path:
    """Write a Llama-compatible ``FlowTransformer`` and ``FlowTokenizer`` to a ``.gguf`` file."""
    import gguf

    cfg = model.config
    validate_gguf_compatible(cfg)
    if tokenizer.vocab_size != cfg.vocab_size:
        raise ValueError(
            f"Tokenizer vocab_size ({tokenizer.vocab_size}) != model vocab_size ({cfg.vocab_size})."
        )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    writer = gguf.GGUFWriter(str(out_file), arch="llama")
    writer.add_name(model_name)
    writer.add_context_length(cfg.max_seq_len)
    writer.add_embedding_length(cfg.d_model)
    writer.add_block_count(cfg.n_layers)
    writer.add_feed_forward_length(cfg.d_ff)
    writer.add_head_count(cfg.n_heads)
    writer.add_head_count_kv(cfg.n_kv_heads)
    writer.add_layer_norm_rms_eps(cfg.norm_eps)
    writer.add_rope_freq_base(cfg.rope_theta)
    writer.add_rope_dimension_count(cfg.head_dim)

    ftype_map = {
        "f32": gguf.LlamaFileType.ALL_F32,
        "f16": gguf.LlamaFileType.MOSTLY_F16,
        "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
    }
    writer.add_file_type(ftype_map[quant_type])

    # Tokenizer metadata (GPT-2 byte-level BPE)
    special_set = set(SPECIAL_TOKENS)
    tokens = [tokenizer.id_to_token[i] for i in range(tokenizer.vocab_size)]
    token_types = [
        gguf.TokenType.CONTROL if tok in special_set else gguf.TokenType.NORMAL
        for tok in tokens
    ]
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(tokens)
    writer.add_token_types(token_types)
    merges = [f"{a} {b}" for a, b in tokenizer.merges]
    if not merges:
        pad_tok = tokenizer.id_to_token[tokenizer.pad_id]
        merges = [f"{pad_tok} {pad_tok}"]
    writer.add_token_merges(merges)
    writer.add_bos_token_id(tokenizer.bos_id)
    writer.add_eos_token_id(tokenizer.eos_id)
    writer.add_pad_token_id(tokenizer.pad_id)
    writer.add_unk_token_id(tokenizer.unk_id)
    writer.add_chat_template(FLOW_CHAT_JINJA_TEMPLATE)

    def _convert_tensor(t: torch.Tensor, allow_quant: bool = True) -> tuple[np.ndarray, gguf.GGMLQuantizationType]:
        arr = t.detach().cpu().float().numpy()
        if not allow_quant or arr.ndim < 2 or quant_type == "f32":
            return arr.astype(np.float32), gguf.GGMLQuantizationType.F32
        if quant_type == "q8_0" and arr.shape[-1] % 32 == 0:
            q_arr = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
            return q_arr, gguf.GGMLQuantizationType.Q8_0
        return arr.astype(np.float16), gguf.GGMLQuantizationType.F16

    def _add(name: str, tensor: torch.Tensor, allow_quant: bool = True) -> None:
        arr, qtype = _convert_tensor(tensor, allow_quant=allow_quant)
        writer.add_tensor(name, arr, raw_dtype=qtype)

    with torch.no_grad():
        _add("token_embd.weight", model.embed_tokens.weight, allow_quant=True)
        _add("output_norm.weight", model.norm.weight, allow_quant=False)
        out_weight = model.embed_tokens.weight if cfg.tie_word_embeddings else model.lm_head.weight
        _add("output.weight", out_weight, allow_quant=True)

        for i, block in enumerate(model.layers):
            _add(f"blk.{i}.attn_norm.weight", block.attn_norm.weight, allow_quant=False)

            q_w = _permute_neox_to_llama(
                block.attn.q_proj.weight.detach().cpu().float().numpy(),
                n_heads=cfg.n_heads,
                head_dim=cfg.head_dim,
            )
            k_w = _permute_neox_to_llama(
                block.attn.k_proj.weight.detach().cpu().float().numpy(),
                n_heads=cfg.n_kv_heads,
                head_dim=cfg.head_dim,
            )
            _add(f"blk.{i}.attn_q.weight", torch.from_numpy(q_w), allow_quant=True)
            _add(f"blk.{i}.attn_k.weight", torch.from_numpy(k_w), allow_quant=True)
            _add(f"blk.{i}.attn_v.weight", block.attn.v_proj.weight, allow_quant=True)
            _add(f"blk.{i}.attn_output.weight", block.attn.o_proj.weight, allow_quant=True)

            _add(f"blk.{i}.ffn_norm.weight", block.ffn_norm.weight, allow_quant=False)
            _add(f"blk.{i}.ffn_gate.weight", block.ffn.gate_proj.weight, allow_quant=True)
            _add(f"blk.{i}.ffn_up.weight", block.ffn.up_proj.weight, allow_quant=True)
            _add(f"blk.{i}.ffn_down.weight", block.ffn.down_proj.weight, allow_quant=True)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return out_file
