"""Pure-Python GGUF v3 exporter and metadata inspector for Flow-AI models."""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
from enum import IntEnum
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from flow_ai.model.config import FlowConfig
from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.tokenizer import FlowTokenizer

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32
Q8_0_BLOCK_SIZE = 32

DEFAULT_FLOW_CHAT_TEMPLATE = (
    "{%- for message in messages -%}"
    "<|{{ message['role'] }}|>\n{{ message['content'] }}<|eos|>"
    "{%- if not loop.last %}\n{% endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt %}\n<|assistant|>{% endif -%}"
)


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


class GGMLType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    BF16 = 30


class GGUFTokenType(IntEnum):
    NORMAL = 1
    UNKNOWN = 2
    CONTROL = 3
    USER_DEFINED = 4
    UNUSED = 5
    BYTE = 6


class GGUFFileType(IntEnum):
    ALL_F32 = 0
    MOSTLY_F16 = 1
    MOSTLY_Q8_0 = 7


def validate_gguf_export_config(
    config: FlowConfig,
    *,
    arch: Literal["auto", "qwen3", "llama"] = "auto",
    drop_mtp: bool = False,
) -> Literal["qwen3", "llama"]:
    """Validate that ``config`` maps cleanly to a standard llama.cpp GGUF architecture."""
    issues: list[str] = []
    if config.head_dim % 2 != 0:
        issues.append(f"head_dim ({config.head_dim}) must be even for RoPE.")
    if config.loop_count > 1:
        issues.append(
            f"loop_count={config.loop_count} (recurrent depth looping) is not supported in standard GGUF."
        )
    if config.moe_layers:
        issues.append(
            f"moe_layers={config.moe_layers} (SharedRoutedMoE) is not supported in standard GGUF."
        )
    if config.sliding_window is not None:
        issues.append(
            f"sliding_window={config.sliding_window} is not supported in standard qwen3/llama GGUF export."
        )
    if config.attention_logit_softcap is not None:
        issues.append(
            f"attention_logit_softcap={config.attention_logit_softcap} is not supported in qwen3/llama GGUF."
        )
    if config.final_logit_softcap is not None:
        issues.append(
            f"final_logit_softcap={config.final_logit_softcap} is not supported in qwen3/llama GGUF."
        )
    if abs(config.rope_scaling_factor - 1.0) > 1e-6:
        issues.append(
            f"rope_scaling_factor={config.rope_scaling_factor} != 1.0 is not supported in standard GGUF export."
        )
    if config.mtp_steps > 0 and not drop_mtp:
        issues.append(
            f"mtp_steps={config.mtp_steps} has auxiliary MTP heads; pass drop_mtp=True to omit them."
        )

    if issues:
        raise ValueError(
            "FlowConfig is not directly compatible with standard GGUF export:\n- "
            + "\n- ".join(issues)
            + "\nUse flow_gguf_compat(...) to construct a GGUF-compatible dense configuration."
        )

    if arch == "auto":
        return "qwen3" if config.qk_norm else "llama"
    if arch == "qwen3":
        if not config.qk_norm:
            raise ValueError("arch='qwen3' requires config.qk_norm=True (use arch='llama' or 'auto').")
        return "qwen3"
    if arch == "llama":
        if config.qk_norm:
            raise ValueError("arch='llama' requires config.qk_norm=False (use arch='qwen3' or 'auto').")
        return "llama"
    raise ValueError(f"Unsupported GGUF architecture: {arch!r}. Expected 'auto', 'qwen3', or 'llama'.")


def _align_up(value: int, alignment: int = GGUF_ALIGNMENT) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _pack_string(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_kv(key: str, value: Any, vtype: GGUFValueType, sub_type: GGUFValueType | None = None) -> bytes:
    buf = bytearray(_pack_string(key))
    buf += struct.pack("<I", int(vtype))

    def _pack_scalar(val: Any, vt: GGUFValueType) -> bytes:
        if vt == GGUFValueType.UINT8:
            return struct.pack("<B", int(val))
        if vt == GGUFValueType.INT8:
            return struct.pack("<b", int(val))
        if vt == GGUFValueType.UINT16:
            return struct.pack("<H", int(val))
        if vt == GGUFValueType.INT16:
            return struct.pack("<h", int(val))
        if vt == GGUFValueType.UINT32:
            return struct.pack("<I", int(val))
        if vt == GGUFValueType.INT32:
            return struct.pack("<i", int(val))
        if vt == GGUFValueType.FLOAT32:
            return struct.pack("<f", float(val))
        if vt == GGUFValueType.BOOL:
            return struct.pack("<?", bool(val))
        if vt == GGUFValueType.STRING:
            return _pack_string(str(val))
        if vt == GGUFValueType.UINT64:
            return struct.pack("<Q", int(val))
        if vt == GGUFValueType.INT64:
            return struct.pack("<q", int(val))
        if vt == GGUFValueType.FLOAT64:
            return struct.pack("<d", float(val))
        raise ValueError(f"Unsupported GGUF scalar value type: {vt}")

    if vtype == GGUFValueType.ARRAY:
        if sub_type is None:
            raise ValueError(f"sub_type is required for array key {key!r}")
        buf += struct.pack("<IQ", int(sub_type), len(value))
        for item in value:
            buf += _pack_scalar(item, sub_type)
    else:
        buf += _pack_scalar(value, vtype)
    return bytes(buf)


def _permute_neox_to_norm(weight: np.ndarray, n_heads: int) -> np.ndarray:
    """Convert split-half NeoX Q/K projection rows to interleaved Llama RoPE layout."""
    out_dim, in_dim = weight.shape
    head_dim = out_dim // n_heads
    return (
        weight.reshape(n_heads, 2, head_dim // 2, in_dim)
        .transpose(0, 2, 1, 3)
        .reshape(out_dim, in_dim)
    )


def _quantize_q8_0(arr: np.ndarray) -> bytes:
    """Pack a float32 array whose last dimension is divisible by 32 into GGML Q8_0 blocks."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.shape[-1] % Q8_0_BLOCK_SIZE != 0:
        raise ValueError(
            f"Q8_0 requires last dimension divisible by {Q8_0_BLOCK_SIZE}, got shape {f32.shape}."
        )
    blocks = f32.reshape(-1, Q8_0_BLOCK_SIZE)
    scales = np.abs(blocks).max(axis=1, keepdims=True) / np.float32(127.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_scales = np.where(scales == 0.0, np.float32(0.0), np.float32(1.0) / scales)
    scaled = blocks * inv_scales
    # Round half away from zero to match ggml_quantize_q8_0 reference
    rounded = np.where(scaled >= 0.0, np.floor(scaled + 0.5), np.ceil(scaled - 0.5))
    q_int8 = np.clip(rounded, -127, 127).astype(np.int8)
    packed = np.concatenate(
        [scales.astype("<f2").view(np.uint8), q_int8.view(np.uint8)],
        axis=1,
    )
    return packed.tobytes()


def _extract_linear_weight(module: torch.nn.Module) -> np.ndarray:
    if hasattr(module, "dequantize_weight"):
        w = module.dequantize_weight(dtype=torch.float32)
    else:
        w = module.weight
    return w.detach().cpu().float().numpy()


def _encode_tensor(
    arr: np.ndarray,
    *,
    quantize: Literal["f32", "f16", "q8_0"],
    is_norm: bool,
) -> tuple[tuple[int, ...], GGMLType, bytes]:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if is_norm or quantize == "f32":
        raw = np.ascontiguousarray(f32, dtype="<f4").tobytes()
        return f32.shape, GGMLType.F32, raw
    if quantize == "q8_0" and f32.ndim >= 2 and f32.shape[-1] % Q8_0_BLOCK_SIZE == 0:
        return f32.shape, GGMLType.Q8_0, _quantize_q8_0(f32)
    # Fallback to F16 when quantize == "f16" or last dim is not divisible by 32
    raw = np.ascontiguousarray(f32.astype("<f2")).tobytes()
    return f32.shape, GGMLType.F16, raw


def find_llama_quantize(explicit_path: str | Path | None = None) -> Path | None:
    """Locate ``llama-quantize`` executable for K-quant formats (Q4_K_M, Q5_K_M, Q6_K)."""
    candidates: list[Path] = []
    if explicit_path is not None:
        candidates.append(Path(explicit_path))
    for env_key in ("FLOW_AI_LLAMA_QUANTIZE", "LLAMA_QUANTIZE_BIN"):
        env_val = os.environ.get(env_key)
        if env_val:
            candidates.append(Path(env_val))
    which_hit = shutil.which("llama-quantize")
    if which_hit:
        candidates.append(Path(which_hit))
    local_root = Path.home() / ".local" / "llama-cpp"
    if local_root.is_dir():
        candidates.extend(sorted(local_root.glob("**/llama-quantize"), reverse=True))
    candidates.extend([Path("/usr/local/bin/llama-quantize"), Path("/usr/bin/llama-quantize")])
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def quantize_gguf_file(
    input_gguf: str | Path,
    output_gguf: str | Path,
    *,
    quant_type: str = "Q4_K_M",
    threads: int | None = None,
    llama_quantize_bin: str | Path | None = None,
) -> dict[str, Any]:
    """Re-quantize an F16/F32 GGUF file using ``llama-quantize`` (e.g., Q4_K_M, Q5_K_M, Q6_K)."""
    q_bin = find_llama_quantize(llama_quantize_bin)
    if q_bin is None:
        raise FileNotFoundError(
            "Could not locate 'llama-quantize'. Install llama.cpp or export as f32/f16/q8_0."
        )
    in_path = Path(input_gguf).expanduser().resolve()
    out_path = Path(output_gguf).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_threads = int(threads if threads is not None else min(4, os.cpu_count() or 4))
    proc = subprocess.run(
        [str(q_bin), str(in_path), str(out_path), quant_type.upper(), str(n_threads)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"llama-quantize failed (code={proc.returncode}): {proc.stderr or proc.stdout}"
        )
    size_bytes = out_path.stat().st_size
    return {
        "output_path": str(out_path),
        "quantize": quant_type.lower(),
        "file_size_bytes": size_bytes,
        "file_size_mb": round(size_bytes / (1024 * 1024), 4),
    }


def export_to_gguf(
    model: FlowTransformer,
    tokenizer: FlowTokenizer,
    output_path: str | Path,
    *,
    quantize: str = "f16",
    model_name: str = "Flow-AI",
    arch: Literal["auto", "qwen3", "llama"] = "auto",
    drop_mtp: bool = False,
    chat_template: str | None = None,
    tokenizer_pre: str | None = None,
    add_bos_token: bool | None = None,
    add_eos_token: bool = False,
) -> dict[str, Any]:
    """Export a GGUF-compatible ``FlowTransformer`` and ``FlowTokenizer`` to a ``.gguf`` file."""
    q_norm = quantize.lower()
    if q_norm in ("q4_k_m", "q4_k_s", "q5_k_m", "q5_k_s", "q6_k", "q4_0"):
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmpdir:
            f16_tmp = Path(tmpdir) / "tmp_f16.gguf"
            f16_summary = export_to_gguf(
                model,
                tokenizer,
                f16_tmp,
                quantize="f16",
                model_name=model_name,
                arch=arch,
                drop_mtp=drop_mtp,
                chat_template=chat_template,
                tokenizer_pre=tokenizer_pre,
                add_bos_token=add_bos_token,
                add_eos_token=add_eos_token,
            )
            q_info = quantize_gguf_file(f16_tmp, out_file, quant_type=q_norm.upper())
        return {**f16_summary, **q_info}

    if q_norm not in ("f32", "f16", "q8_0"):
        raise ValueError(
            f"Unsupported quantize mode: {quantize!r}. Choose 'f32', 'f16', 'q8_0', or 'q4_k_m'."
        )

    cfg = model.config
    target_arch = validate_gguf_export_config(cfg, arch=arch, drop_mtp=drop_mtp)

    if cfg.vocab_size < tokenizer.vocab_size:
        raise ValueError(
            f"model.config.vocab_size ({cfg.vocab_size}) is smaller than "
            f"tokenizer.vocab_size ({tokenizer.vocab_size})."
        )

    control_set = getattr(tokenizer, "control_tokens", set())
    unk_tok = getattr(tokenizer, "unk_token", "<|unk|>")

    # Build tokenizer metadata matching FlowTokenizer byte-level BPE
    tokens: list[str] = []
    token_types: list[int] = []
    for idx in range(cfg.vocab_size):
        if idx < tokenizer.vocab_size:
            tok = tokenizer.id_to_token.get(idx, f"<|unused_{idx}|>")
            tokens.append(tok)
            if unk_tok is not None and idx == tokenizer.unk_id:
                token_types.append(int(GGUFTokenType.UNKNOWN))
            elif tok in control_set or idx in (tokenizer.pad_id, tokenizer.bos_id, tokenizer.eos_id):
                token_types.append(int(GGUFTokenType.CONTROL))
            elif tok in tokenizer.special_set:
                # Mark custom reasoning/tool tags USER_DEFINED so llama.cpp keeps them visible
                token_types.append(int(GGUFTokenType.USER_DEFINED))
            else:
                token_types.append(int(GGUFTokenType.NORMAL))
        else:
            tokens.append(f"<|unused_{idx}|>")
            token_types.append(int(GGUFTokenType.UNUSED))

    merges = [f"{a} {b}" for a, b in tokenizer.merges]
    resolved_pre = tokenizer_pre or getattr(tokenizer, "tokenizer_pre", "gpt-2")
    resolved_add_bos = (
        bool(add_bos_token)
        if add_bos_token is not None
        else bool(getattr(tokenizer, "add_bos_token", True))
    )
    resolved_chat_tmpl = (
        chat_template
        if chat_template is not None
        else (getattr(tokenizer, "chat_template", None) or DEFAULT_FLOW_CHAT_TEMPLATE)
    )

    file_type = (
        GGUFFileType.ALL_F32
        if q_norm == "f32"
        else GGUFFileType.MOSTLY_Q8_0
        if q_norm == "q8_0"
        else GGUFFileType.MOSTLY_F16
    )

    kv_entries: list[tuple[str, Any, GGUFValueType, GGUFValueType | None]] = [
        ("general.architecture", target_arch, GGUFValueType.STRING, None),
        ("general.type", "model", GGUFValueType.STRING, None),
        ("general.name", model_name, GGUFValueType.STRING, None),
        ("general.file_type", int(file_type), GGUFValueType.UINT32, None),
    ]
    if q_norm == "q8_0":
        kv_entries.append(("general.quantization_version", 2, GGUFValueType.UINT32, None))

    kv_entries.extend(
        [
            (f"{target_arch}.vocab_size", cfg.vocab_size, GGUFValueType.UINT32, None),
            (f"{target_arch}.context_length", cfg.max_seq_len, GGUFValueType.UINT32, None),
            (f"{target_arch}.embedding_length", cfg.d_model, GGUFValueType.UINT32, None),
            (f"{target_arch}.block_count", cfg.n_layers, GGUFValueType.UINT32, None),
            (f"{target_arch}.feed_forward_length", cfg.d_ff, GGUFValueType.UINT32, None),
            (f"{target_arch}.attention.head_count", cfg.n_heads, GGUFValueType.UINT32, None),
            (f"{target_arch}.attention.head_count_kv", cfg.n_kv_heads, GGUFValueType.UINT32, None),
            (f"{target_arch}.attention.key_length", cfg.head_dim, GGUFValueType.UINT32, None),
            (f"{target_arch}.attention.value_length", cfg.head_dim, GGUFValueType.UINT32, None),
            (
                f"{target_arch}.attention.layer_norm_rms_epsilon",
                float(cfg.norm_eps),
                GGUFValueType.FLOAT32,
                None,
            ),
            (f"{target_arch}.rope.freq_base", float(cfg.rope_theta), GGUFValueType.FLOAT32, None),
            (f"{target_arch}.rope.dimension_count", cfg.head_dim, GGUFValueType.UINT32, None),
            ("tokenizer.ggml.model", "gpt2", GGUFValueType.STRING, None),
            ("tokenizer.ggml.pre", resolved_pre, GGUFValueType.STRING, None),
            ("tokenizer.ggml.tokens", tokens, GGUFValueType.ARRAY, GGUFValueType.STRING),
            ("tokenizer.ggml.token_type", token_types, GGUFValueType.ARRAY, GGUFValueType.INT32),
            ("tokenizer.ggml.merges", merges, GGUFValueType.ARRAY, GGUFValueType.STRING),
            ("tokenizer.ggml.bos_token_id", tokenizer.bos_id, GGUFValueType.UINT32, None),
            ("tokenizer.ggml.eos_token_id", tokenizer.eos_id, GGUFValueType.UINT32, None),
            ("tokenizer.ggml.padding_token_id", tokenizer.pad_id, GGUFValueType.UINT32, None),
            ("tokenizer.ggml.add_bos_token", resolved_add_bos, GGUFValueType.BOOL, None),
            ("tokenizer.ggml.add_eos_token", bool(add_eos_token), GGUFValueType.BOOL, None),
        ]
    )
    if unk_tok is not None:
        kv_entries.append(("tokenizer.ggml.unk_token_id", tokenizer.unk_id, GGUFValueType.UINT32, None))
    if resolved_chat_tmpl:
        kv_entries.append(("tokenizer.chat_template", resolved_chat_tmpl, GGUFValueType.STRING, None))

    # Collect and encode tensors
    raw_tensors: list[tuple[str, np.ndarray, bool]] = [
        ("token_embd.weight", model.embed_tokens.weight.detach().cpu().float().numpy(), False),
        ("output_norm.weight", model.norm.weight.detach().cpu().float().numpy(), True),
    ]
    if not cfg.tie_word_embeddings:
        raw_tensors.append(("output.weight", _extract_linear_weight(model.lm_head), False))

    for i, block in enumerate(model.layers):
        raw_tensors.append((f"blk.{i}.attn_norm.weight", block.attn_norm.weight.detach().cpu().float().numpy(), True))
        q_w = _extract_linear_weight(block.attn.q_proj)
        k_w = _extract_linear_weight(block.attn.k_proj)
        if target_arch == "llama":
            q_w = _permute_neox_to_norm(q_w, cfg.n_heads)
            k_w = _permute_neox_to_norm(k_w, cfg.n_kv_heads)
        raw_tensors.append((f"blk.{i}.attn_q.weight", q_w, False))
        raw_tensors.append((f"blk.{i}.attn_k.weight", k_w, False))
        raw_tensors.append((f"blk.{i}.attn_v.weight", _extract_linear_weight(block.attn.v_proj), False))
        raw_tensors.append((f"blk.{i}.attn_output.weight", _extract_linear_weight(block.attn.o_proj), False))
        if target_arch == "qwen3":
            raw_tensors.append(
                (f"blk.{i}.attn_q_norm.weight", block.attn.q_norm.weight.detach().cpu().float().numpy(), True)
            )
            raw_tensors.append(
                (f"blk.{i}.attn_k_norm.weight", block.attn.k_norm.weight.detach().cpu().float().numpy(), True)
            )
        raw_tensors.append((f"blk.{i}.ffn_norm.weight", block.ffn_norm.weight.detach().cpu().float().numpy(), True))
        raw_tensors.append((f"blk.{i}.ffn_gate.weight", _extract_linear_weight(block.ffn.gate_proj), False))
        raw_tensors.append((f"blk.{i}.ffn_up.weight", _extract_linear_weight(block.ffn.up_proj), False))
        raw_tensors.append((f"blk.{i}.ffn_down.weight", _extract_linear_weight(block.ffn.down_proj), False))

    encoded_tensors: list[tuple[str, tuple[int, ...], GGMLType, bytes]] = []
    q_mode: Literal["f32", "f16", "q8_0"] = q_norm  # type: ignore[assignment]
    for name, arr, is_norm in raw_tensors:
        shape, ggml_type, payload = _encode_tensor(arr, quantize=q_mode, is_norm=is_norm)
        encoded_tensors.append((name, shape, ggml_type, payload))

    kv_buf = bytearray()
    for key, val, vtype, sub_type in kv_entries:
        kv_buf += _pack_kv(key, val, vtype, sub_type)

    ti_buf = bytearray()
    tensor_offset = 0
    for name, shape, ggml_type, payload in encoded_tensors:
        ti_buf += _pack_string(name)
        ti_buf += struct.pack("<I", len(shape))
        for dim in reversed(shape):
            ti_buf += struct.pack("<Q", dim)
        ti_buf += struct.pack("<IQ", int(ggml_type), tensor_offset)
        tensor_offset += _align_up(len(payload), GGUF_ALIGNMENT)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("wb") as fout:
        fout.write(GGUF_MAGIC)
        fout.write(struct.pack("<IQQ", GGUF_VERSION, len(encoded_tensors), len(kv_entries)))
        fout.write(kv_buf)
        fout.write(ti_buf)
        header_pad = _align_up(fout.tell(), GGUF_ALIGNMENT) - fout.tell()
        if header_pad:
            fout.write(b"\x00" * header_pad)
        for _, _, _, payload in encoded_tensors:
            fout.write(payload)
            tpad = _align_up(len(payload), GGUF_ALIGNMENT) - len(payload)
            if tpad:
                fout.write(b"\x00" * tpad)

    size_bytes = out_file.stat().st_size
    return {
        "output_path": str(out_file),
        "architecture": target_arch,
        "quantize": q_norm,
        "tensor_count": len(encoded_tensors),
        "kv_count": len(kv_entries),
        "vocab_size": cfg.vocab_size,
        "n_layers": cfg.n_layers,
        "d_model": cfg.d_model,
        "file_size_bytes": size_bytes,
        "file_size_mb": round(size_bytes / (1024 * 1024), 4),
    }


def _read_unpack(fout: Any, fmt: str) -> Any:
    size = struct.calcsize(fmt)
    data = fout.read(size)
    if len(data) != size:
        raise EOFError("Unexpected end of GGUF file.")
    return struct.unpack(fmt, data)[0]


def _read_string(fout: Any) -> str:
    length = _read_unpack(fout, "<Q")
    raw = fout.read(length)
    if len(raw) != length:
        raise EOFError("Unexpected end of GGUF file while reading string.")
    return raw.decode("utf-8", errors="replace")


def _read_value(fout: Any, vtype: int) -> Any:
    scalar_fmts = {
        GGUFValueType.UINT8: "<B",
        GGUFValueType.INT8: "<b",
        GGUFValueType.UINT16: "<H",
        GGUFValueType.INT16: "<h",
        GGUFValueType.UINT32: "<I",
        GGUFValueType.INT32: "<i",
        GGUFValueType.FLOAT32: "<f",
        GGUFValueType.BOOL: "<?",
        GGUFValueType.UINT64: "<Q",
        GGUFValueType.INT64: "<q",
        GGUFValueType.FLOAT64: "<d",
    }
    if vtype == GGUFValueType.STRING:
        return _read_string(fout)
    if vtype == GGUFValueType.ARRAY:
        sub_type = _read_unpack(fout, "<I")
        count = _read_unpack(fout, "<Q")
        return [_read_value(fout, sub_type) for _ in range(count)]
    fmt = scalar_fmts.get(GGUFValueType(vtype))
    if fmt is None:
        raise ValueError(f"Unknown GGUF value type: {vtype}")
    return _read_unpack(fout, fmt)


def load_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Read header, metadata KVs, and tensor descriptors from any GGUF v2/v3 file."""
    in_file = Path(path)
    with in_file.open("rb") as fin:
        magic = fin.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a valid GGUF file (bad magic {magic!r}).")
        version = _read_unpack(fin, "<I")
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}; expected 2 or 3.")
        tensor_count = _read_unpack(fin, "<Q")
        kv_count = _read_unpack(fin, "<Q")

        metadata: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(fin)
            vtype = _read_unpack(fin, "<I")
            metadata[key] = _read_value(fin, vtype)

        tensors: list[dict[str, Any]] = []
        for _ in range(tensor_count):
            name = _read_string(fin)
            n_dims = _read_unpack(fin, "<I")
            dims_ggml = [_read_unpack(fin, "<Q") for _ in range(n_dims)]
            dtype_val = _read_unpack(fin, "<I")
            offset = _read_unpack(fin, "<Q")
            try:
                dtype_name = GGMLType(dtype_val).name
            except ValueError:
                dtype_name = f"UNKNOWN({dtype_val})"
            tensors.append(
                {
                    "name": name,
                    "shape": tuple(reversed(dims_ggml)),
                    "dtype": dtype_name,
                    "offset": offset,
                }
            )

    return {
        "path": str(in_file),
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "metadata": metadata,
        "tensors": tensors,
    }
