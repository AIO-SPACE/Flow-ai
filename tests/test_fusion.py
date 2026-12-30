"""Tests for multi-model fusion, safetensors streaming, abliteration, LoRA, and Qwen3 interop."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from flow_ai.model.config import FlowConfig
from flow_ai.model.gguf import export_to_gguf, load_gguf_metadata
from flow_ai.model.layers import RMSNorm
from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.fusion import (
    LoRALinear,
    SafetensorsReader,
    abliterate_refusal_direction,
    apply_lora,
    build_config_from_hf,
    compute_refusal_direction,
    count_trainable_params,
    load_hf_into_flow_transformer,
    merge_lora_weights,
    merge_safetensors_models,
    write_safetensors,
)
from flow_ai.training.tokenizer import FlowTokenizer


def _make_qwen3_tokenizer_files(root: Path, vocab_size: int = 300) -> tuple[Path, Path]:
    """Create minimal synthetic Qwen3-style `tokenizer.json` and `tokenizer_config.json`."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_to_char = {b: chr(c) for b, c in zip(bs, cs, strict=True)}

    vocab: dict[str, int] = {}
    for b in range(256):
        vocab[byte_to_char[b]] = b

    for tok in ("hello", "world", "user", "assistant"):
        if len(vocab) < vocab_size - 5 and tok not in vocab:
            vocab[tok] = len(vocab)

    while len(vocab) < vocab_size - 5:
        vocab[f"tok_{len(vocab)}"] = len(vocab)

    special_defs = [
        ("<|endoftext|>", True),
        ("<|im_start|>", True),
        ("<|im_end|>", True),
        ("<think>", False),
        ("</think>", False),
    ]
    added_tokens = []
    for tok, is_special in special_defs:
        tid = vocab.get(tok, len(vocab))
        vocab[tok] = tid
        added_tokens.append({"id": tid, "content": tok, "special": is_special})

    tok_json = {
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
        "added_tokens": added_tokens,
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"Regex": r"(?i:'s|'t|'re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+"},
        },
        "decoder": {"type": "ByteLevel"},
    }
    tok_cfg = {
        "bos_token": None,
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
    }
    tok_path = root / "tokenizer.json"
    cfg_path = root / "tokenizer_config.json"
    tok_path.write_text(json.dumps(tok_json), encoding="utf-8")
    cfg_path.write_text(json.dumps(tok_cfg), encoding="utf-8")
    return tok_path, cfg_path


def _make_tiny_hf_qwen3_dir(
    root: Path,
    *,
    seed: int = 0,
    delta_scale: float = 0.0,
    omit_lm_head: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _make_qwen3_tokenizer_files(root, vocab_size=300)
    tok = FlowTokenizer.from_hf_tokenizer_json(root / "tokenizer.json", root / "tokenizer_config.json")
    vocab_size = tok.vocab_size

    hf_cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,  # explicit_head_dim != hidden_size // num_attention_heads (32 // 2 = 16)
        "intermediate_size": 64,
        "vocab_size": vocab_size,
        "max_position_embeddings": 128,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
    }
    (root / "config.json").write_text(json.dumps(hf_cfg), encoding="utf-8")

    gen = torch.Generator().manual_seed(0)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(vocab_size, 32, generator=gen) * 0.05,
        "model.norm.weight": torch.ones(32),
    }
    for i in range(2):
        tensors[f"model.layers.{i}.input_layernorm.weight"] = torch.ones(32)
        tensors[f"model.layers.{i}.post_attention_layernorm.weight"] = torch.ones(32)
        tensors[f"model.layers.{i}.self_attn.q_proj.weight"] = torch.randn(64, 32, generator=gen) * 0.05
        tensors[f"model.layers.{i}.self_attn.k_proj.weight"] = torch.randn(32, 32, generator=gen) * 0.05
        tensors[f"model.layers.{i}.self_attn.v_proj.weight"] = torch.randn(32, 32, generator=gen) * 0.05
        tensors[f"model.layers.{i}.self_attn.o_proj.weight"] = torch.randn(32, 64, generator=gen) * 0.05
        tensors[f"model.layers.{i}.self_attn.q_norm.weight"] = torch.ones(32)
        tensors[f"model.layers.{i}.self_attn.k_norm.weight"] = torch.ones(32)
        tensors[f"model.layers.{i}.mlp.gate_proj.weight"] = torch.randn(64, 32, generator=gen) * 0.05
        tensors[f"model.layers.{i}.mlp.up_proj.weight"] = torch.randn(64, 32, generator=gen) * 0.05
        tensors[f"model.layers.{i}.mlp.down_proj.weight"] = torch.randn(32, 64, generator=gen) * 0.05

    if delta_scale != 0.0:
        dgen = torch.Generator().manual_seed(seed)
        for k in list(tensors.keys()):
            tensors[k] = tensors[k] + torch.randn(tensors[k].shape, generator=dgen) * delta_scale

    if not omit_lm_head:
        tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"].clone()

    write_safetensors({k: v.to(dtype) for k, v in tensors.items()}, root / "model.safetensors")
    return root


def test_explicit_head_dim_and_rmsnorm_amp_dtype() -> None:
    cfg = FlowConfig(
        vocab_size=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=64,
        qk_norm=True,
        explicit_head_dim=32,
    )
    model = FlowTransformer(cfg)
    attn = model.layers[0].attn
    assert attn.head_dim == 32
    assert attn.q_proj.weight.shape == (4 * 32, 64)
    assert attn.k_proj.weight.shape == (2 * 32, 64)
    assert attn.o_proj.weight.shape == (64, 4 * 32)

    norm = RMSNorm(64)
    x_bf16 = torch.randn(2, 5, 64, dtype=torch.bfloat16)
    out_bf16 = norm(x_bf16)
    assert out_bf16.dtype == torch.bfloat16

    x_fp16 = torch.randn(2, 5, 64, dtype=torch.float16)
    out_fp16 = norm(x_fp16)
    assert out_fp16.dtype == torch.float16

    out_ref = norm(x_bf16.float()).to(torch.bfloat16)
    assert torch.allclose(out_bf16.float(), out_ref.float(), atol=1e-2)

    ids = torch.randint(0, 64, (1, 6))
    out_full = model(ids, return_hidden_states=True)
    assert out_full.logits.shape == (1, 6, 64)
    assert out_full.all_hidden_states is not None
    assert len(out_full.all_hidden_states) == 2


def test_qwen3_tokenizer_loading_preserves_think_and_digit_pre() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        tok_path, cfg_path = _make_qwen3_tokenizer_files(Path(tmp))
        tok = FlowTokenizer.from_hf_tokenizer_json(tok_path, cfg_path)
        assert tok.tokenizer_pre == "qwen2"
        assert "<think>" in tok.special_tokens
        assert "</think>" in tok.special_tokens
        assert "<think>" not in tok.control_tokens
        assert "<|im_start|>" in tok.control_tokens

        ids = tok.encode("<think>hello 2026</think>", add_bos=False)
        think_id = tok.vocab["<think>"]
        end_think_id = tok.vocab["</think>"]
        assert ids[0] == think_id
        assert ids[-1] == end_think_id
        # Digits should tokenize individually under qwen2 single_digit_split
        two_id = tok.vocab["2"]
        six_id = tok.vocab["6"]
        assert two_id in ids and six_id in ids


def test_safetensors_single_and_sharded_roundtrip(tmp_path: Path) -> None:
    tensors = {
        "a": torch.randn(4, 8, dtype=torch.bfloat16),
        "b": torch.randn(3, 5, dtype=torch.float16),
        "c": torch.randn(6, dtype=torch.float32),
        "d": torch.tensor([1, 2, 3], dtype=torch.int64),
        "empty": torch.empty(0, 4, dtype=torch.float32),
    }
    single = write_safetensors(tensors, tmp_path / "single.safetensors", metadata={"src": "unit"})
    reader = SafetensorsReader(single)
    assert reader.metadata == {"src": "unit"}
    assert set(reader.keys()) == set(tensors.keys())
    for k, expected in tensors.items():
        got = reader.get_tensor(k)
        assert got.dtype == expected.dtype
        assert got.shape == expected.shape
        assert torch.equal(got, expected)

    # Sharded index test
    shard_dir = tmp_path / "sharded"
    write_safetensors({"a": tensors["a"], "c": tensors["c"]}, shard_dir / "part-1.safetensors")
    write_safetensors({"b": tensors["b"], "d": tensors["d"]}, shard_dir / "part-2.safetensors")
    index = {
        "weight_map": {
            "a": "part-1.safetensors",
            "c": "part-1.safetensors",
            "b": "part-2.safetensors",
            "d": "part-2.safetensors",
        }
    }
    (shard_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    s_reader = SafetensorsReader(shard_dir)
    assert set(s_reader.keys()) == {"a", "b", "c", "d"}
    assert torch.equal(s_reader.get_tensor("b"), tensors["b"])


def test_merge_safetensors_methods_and_hf_flow_roundtrip(tmp_path: Path) -> None:
    base = _make_tiny_hf_qwen3_dir(tmp_path / "base", seed=0, delta_scale=0.0)
    exp1 = _make_tiny_hf_qwen3_dir(tmp_path / "exp1", seed=1, delta_scale=0.02, omit_lm_head=True)
    exp2 = _make_tiny_hf_qwen3_dir(tmp_path / "exp2", seed=2, delta_scale=0.03, omit_lm_head=False)

    for method in ("dare_ties", "ties", "task_arithmetic", "slerp", "linear"):
        out_dir = tmp_path / f"merged_{method}"
        experts = [exp1] if method == "slerp" else [exp1, exp2]
        weights = [1.0] if method == "slerp" else [0.4, 0.6]
        stats = merge_safetensors_models(
            base,
            experts,
            out_dir,
            method=method,
            weights=weights,
            density=0.7,
            drop_rate=0.2,
        )
        assert stats["num_tensors"] > 0
        assert (out_dir / "config.json").exists()
        assert (out_dir / "tokenizer.json").exists()

    merged_dir = tmp_path / "merged_dare_ties"
    cfg = build_config_from_hf(merged_dir / "config.json")
    assert cfg.explicit_head_dim == 32
    assert cfg.qk_norm is True

    model, tok, loaded_cfg = load_hf_into_flow_transformer(merged_dir, dtype=torch.float32)
    assert loaded_cfg.explicit_head_dim == 32
    assert len(model.layers) == 2

    gguf_path = tmp_path / "merged.gguf"
    export_to_gguf(model, tok, gguf_path, quantize="f16", model_name="TinyFusion")
    parsed = load_gguf_metadata(gguf_path)
    meta = parsed["metadata"]
    assert meta["general.architecture"] == "qwen3"
    assert meta["qwen3.attention.key_length"] == 32


def test_abliterate_refusal_direction_orthogonalizes_residual_writers(tmp_path: Path) -> None:
    ckpt = _make_tiny_hf_qwen3_dir(tmp_path / "ckpt", seed=7, delta_scale=0.01)
    model, tok, _ = load_hf_into_flow_transformer(ckpt, dtype=torch.float32)

    harmful = ["villain plot one", "villain plot two", "villain plot three"]
    harmless = ["hero speech one", "hero speech two", "hero speech three"]
    refusal_dir, selected_layer, stats = compute_refusal_direction(
        model,
        tok,
        harmful_prompts=harmful,
        harmless_prompts=harmless,
        batch_size=2,
    )
    assert 0 <= selected_layer < len(model.layers)
    assert abs(float(refusal_dir.norm().item()) - 1.0) < 1e-5
    assert stats["selected_layer"] == selected_layer

    abl_stats = abliterate_refusal_direction(model, refusal_dir)
    assert abl_stats["max_dot_after"] < 1e-5

    r = refusal_dir / refusal_dir.norm()
    assert float((model.embed_tokens.weight @ r).abs().max().item()) < 1e-5
    for layer in model.layers:
        assert float((r @ layer.attn.o_proj.weight).abs().max().item()) < 1e-5
        assert float((r @ layer.ffn.down_proj.weight).abs().max().item()) < 1e-5


def test_lora_checkpointing_training_and_merge_parity(tmp_path: Path) -> None:
    ckpt = _make_tiny_hf_qwen3_dir(tmp_path / "lora_ckpt", seed=3, delta_scale=0.01)
    model, _tok, _ = load_hf_into_flow_transformer(ckpt, dtype=torch.float32)

    ids = torch.randint(0, 64, (2, 12))
    with torch.no_grad():
        base_logits = model(ids).logits.clone()

    wrapped = apply_lora(model, rank=4, alpha=8.0, layer_indices=[1])
    assert len(wrapped) == 7  # layer 1 has 7 projections; layer 0 left untouched
    assert all(name.startswith("layers.1.") for name in wrapped)
    assert isinstance(model.layers[1].attn.q_proj, LoRALinear)
    assert not isinstance(model.layers[0].attn.q_proj, LoRALinear)

    trainable, total = count_trainable_params(model)
    assert 0 < trainable < total

    # Zero-initialized lora_B means identical forward output right after wrapping.
    with torch.no_grad():
        wrapped_logits = model(ids).logits
    assert torch.allclose(base_logits, wrapped_logits, atol=1e-5)

    # Enable gradient checkpointing and confirm LoRA parameters train end-to-end.
    model.set_gradient_checkpointing(True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    targets = torch.roll(ids, shifts=-1, dims=1)
    losses: list[float] = []
    for _ in range(5):
        opt.zero_grad()
        out = model(ids, targets=targets)
        assert out.loss is not None
        out.loss.backward()
        assert model.layers[1].attn.q_proj.lora_B.grad is not None
        assert float(model.layers[1].attn.q_proj.lora_B.grad.abs().sum().item()) > 0.0
        opt.step()
        losses.append(float(out.loss.item()))

    assert losses[-1] < losses[0]

    model.eval()
    with torch.no_grad():
        before_merge = model(ids).logits.clone()
    merged_count = merge_lora_weights(model)
    assert merged_count == 7
    assert not isinstance(model.layers[1].attn.q_proj, LoRALinear)
    with torch.no_grad():
        after_merge = model(ids).logits
    assert torch.allclose(before_merge, after_merge, atol=1e-5)
