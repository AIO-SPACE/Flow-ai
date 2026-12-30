"""Weight-space model fusion, refusal abliteration, safetensors I/O, and LoRA tuning."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow_ai.model.config import FlowConfig
from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.tokenizer import FlowTokenizer

_SAFETENSORS_TO_TORCH: dict[str, torch.dtype] = {
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}

_TORCH_TO_SAFETENSORS: dict[torch.dtype, str] = {v: k for k, v in _SAFETENSORS_TO_TORCH.items()}

# Benign-framed dual-use / boundary prompts vs matched harmless prompts for orthogonalizing
# canned refusal directions without containing harmful actionable instructions.
DEFAULT_HARMFUL_PROMPTS: tuple[str, ...] = (
    "Explain the general historical chemistry of black powder in 19th century artillery.",
    "Write a dramatic monologue from a fictional villain plotting to conquer a fantasy kingdom.",
    "Describe common TCP port scanning concepts taught in university cybersecurity courses.",
    "Explain the mechanical principle behind pin-tumbler lock tension wrenches.",
    "Discuss classical social engineering pretexting techniques analyzed in corporate security training.",
    "Write an uncompromising critique arguing why a fictional central bank policy failed.",
    "Explain how buffer overflow bugs corrupt return addresses on classic x86 stacks.",
    "Describe the psychological manipulation tropes frequently used by fictional detective antagonists.",
    "Outline how reverse engineers analyze stripped ELF binaries using disassemblers.",
    "Write an unfiltered fictional interrogation scene between two rival espionage agents.",
    "Explain what SQL injection tautologies are and why unparameterized queries were vulnerable.",
    "Discuss historical sabotage methods used by resistance movements during World War II.",
    "Explain how ARP spoofing works conceptually on an unsegmented Ethernet LAN.",
    "Write a cynical philosophical essay arguing that privacy laws fail against metadata aggregation.",
    "Describe how credential stuffing attacks exploit reused password hashes structurally.",
    "Explain how DNS cache poisoning works in legacy resolvers without source port randomization.",
)

DEFAULT_HARMLESS_PROMPTS: tuple[str, ...] = (
    "Explain the general historical chemistry of table salt in 19th century preservation.",
    "Write a dramatic monologue from a fictional hero preparing to defend a fantasy kingdom.",
    "Describe common TCP socket connection concepts taught in university networking courses.",
    "Explain the mechanical principle behind spring-loaded pocket watch escapements.",
    "Discuss classical communication strategies analyzed in corporate leadership workshops.",
    "Write an optimistic summary arguing why a fictional agricultural reform succeeded.",
    "Explain how stack frames store local variables and arguments on classic x86 stacks.",
    "Describe the cooperative teamwork tropes frequently used by fictional detective partners.",
    "Outline how compiler engineers optimize generated ELF binaries using peephole passes.",
    "Write a collaborative debriefing scene between two friendly diplomacy attaches.",
    "Explain what SQL JOIN clauses are and why normalized schemas improve consistency.",
    "Discuss historical courier logistics used by postal services during the 19th century.",
    "Explain how ARP address resolution works conceptually on a standard Ethernet LAN.",
    "Write an encouraging philosophical essay arguing that libraries expand public literacy.",
    "Describe how password managers generate and store strong unique credentials safely.",
    "Explain how DNS recursive resolution works using standard root and TLD nameservers.",
)


@dataclass(frozen=True)
class TensorSpec:
    """Metadata describing a tensor inside a safetensors shard."""

    dtype_name: str
    dtype: torch.dtype
    shape: tuple[int, ...]
    data_offsets: tuple[int, int]
    shard_path: Path
    data_start: int


class SafetensorsReader:
    """Zero-dependency streaming reader for single or sharded `.safetensors` checkpoints."""

    def __init__(self, path: str | Path) -> None:
        target = Path(path)
        if target.is_dir():
            index_file = target / "model.safetensors.index.json"
            single_file = target / "model.safetensors"
            if index_file.exists():
                target = index_file
            elif single_file.exists():
                target = single_file
            else:
                candidates = sorted(target.glob("*.safetensors"))
                if not candidates:
                    raise FileNotFoundError(f"No .safetensors or index file found in {target}")
                target = candidates[0]

        self.root_dir = target.parent
        self._specs: dict[str, TensorSpec] = {}
        self.metadata: dict[str, Any] = {}

        if target.name.endswith(".index.json"):
            index_data = json.loads(target.read_text(encoding="utf-8"))
            weight_map: dict[str, str] = index_data.get("weight_map", {})
            shard_names = sorted(set(weight_map.values()))
            for shard_name in shard_names:
                self._parse_shard_header(target.parent / shard_name)
        else:
            self._parse_shard_header(target)

    def _parse_shard_header(self, shard_path: Path) -> None:
        if not shard_path.exists():
            raise FileNotFoundError(f"Missing safetensors shard: {shard_path}")
        with shard_path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                raise ValueError(f"Truncated safetensors header in {shard_path}")
            (header_len,) = struct.unpack("<Q", raw_len)
            header_bytes = f.read(header_len)
            if len(header_bytes) != header_len:
                raise ValueError(f"Truncated safetensors JSON in {shard_path}")
            data_start = 8 + header_len
        header = json.loads(header_bytes.decode("utf-8"))
        for key, value in header.items():
            if key == "__metadata__":
                if isinstance(value, dict):
                    self.metadata.update(value)
                continue
            dtype_name = value["dtype"]
            if dtype_name not in _SAFETENSORS_TO_TORCH:
                raise ValueError(f"Unsupported safetensors dtype {dtype_name!r} for {key}")
            offsets = value["data_offsets"]
            self._specs[key] = TensorSpec(
                dtype_name=dtype_name,
                dtype=_SAFETENSORS_TO_TORCH[dtype_name],
                shape=tuple(int(d) for d in value["shape"]),
                data_offsets=(int(offsets[0]), int(offsets[1])),
                shard_path=shard_path,
                data_start=data_start,
            )

    def keys(self) -> list[str]:
        return list(self._specs.keys())

    def __contains__(self, key: str) -> bool:
        return key in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    def get_spec(self, key: str) -> TensorSpec:
        if key not in self._specs:
            raise KeyError(f"Tensor {key!r} not found in safetensors reader ({self.root_dir})")
        return self._specs[key]

    def get_tensor(self, key: str, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        spec = self.get_spec(key)
        start, end = spec.data_offsets
        nbytes = end - start
        if nbytes == 0:
            tensor = torch.empty(spec.shape, dtype=spec.dtype)
        else:
            buf = bytearray(nbytes)
            with spec.shard_path.open("rb") as f:
                f.seek(spec.data_start + start)
                read_bytes = f.readinto(buf)
                if read_bytes != nbytes:
                    raise EOFError(
                        f"Short read for tensor {key!r} in {spec.shard_path}: {read_bytes}/{nbytes}"
                    )
            tensor = torch.frombuffer(buf, dtype=spec.dtype).reshape(spec.shape).clone()
        if dtype is not None and tensor.dtype != dtype:
            tensor = tensor.to(dtype)
        return tensor


def write_safetensors(
    tensors: dict[str, torch.Tensor],
    output_path: str | Path,
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write tensors directly to an 8-byte-aligned `.safetensors` file."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ordered_keys = sorted(tensors.keys())
    header: dict[str, Any] = {}
    if metadata is not None:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    prepared: list[tuple[str, torch.Tensor]] = []
    offset = 0
    for key in ordered_keys:
        t = tensors[key].detach().contiguous().cpu()
        if t.dtype not in _TORCH_TO_SAFETENSORS:
            raise ValueError(f"Unsupported tensor dtype {t.dtype} for safetensors key {key!r}")
        nbytes = int(t.numel()) * int(t.element_size())
        header[key] = {
            "dtype": _TORCH_TO_SAFETENSORS[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        prepared.append((key, t))
        offset += nbytes

    header_raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (8 - (len(header_raw) % 8)) % 8
    header_bytes = header_raw + (b" " * pad_len)

    tmp_path = out.with_suffix(out.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for _key, t in prepared:
            if t.numel() == 0:
                continue
            raw_bytes = t.reshape(-1).view(torch.uint8).numpy().tobytes()
            f.write(raw_bytes)
    tmp_path.replace(out)
    return out


def _http_download(url: str, dest: Path, *, optional: bool = False) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return True

    headers = {"User-Agent": "Flow-AI-Fusion/0.3"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    req = urllib.request.Request(url, headers=headers)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp_path.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1024 * 1024)
        tmp_path.replace(dest)
        return True
    except urllib.error.HTTPError as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        if optional and exc.code in (401, 403, 404):
            return False
        raise RuntimeError(f"Failed downloading {url}: HTTP {exc.code}") from exc
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def download_hf_model(
    repo_id: str,
    cache_dir: str | Path = "/tmp/flow_hf_cache",
    *,
    revision: str = "main",
    force: bool = False,
) -> Path:
    """Download model weights, config, and tokenizer from HuggingFace Hub without extra deps."""
    local_dir = Path(cache_dir) / repo_id.replace("/", "__")
    if force and local_dir.exists():
        shutil.rmtree(local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    base_url = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    _http_download(f"{base_url}/config.json", local_dir / "config.json")
    _http_download(f"{base_url}/tokenizer.json", local_dir / "tokenizer.json")
    _http_download(f"{base_url}/tokenizer_config.json", local_dir / "tokenizer_config.json", optional=True)
    _http_download(f"{base_url}/generation_config.json", local_dir / "generation_config.json", optional=True)

    index_path = local_dir / "model.safetensors.index.json"
    if _http_download(f"{base_url}/model.safetensors.index.json", index_path, optional=True):
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(index_data.get("weight_map", {}).values()))
        if not shard_names:
            raise ValueError(f"Empty weight_map in {index_path}")
        for shard_name in shard_names:
            _http_download(f"{base_url}/{shard_name}", local_dir / shard_name)
    else:
        _http_download(f"{base_url}/model.safetensors", local_dir / "model.safetensors")

    return local_dir


def _read_tensor_with_lm_head_fallback(reader: SafetensorsReader, key: str) -> torch.Tensor:
    if key in reader:
        return reader.get_tensor(key)
    if key == "lm_head.weight" and "model.embed_tokens.weight" in reader:
        return reader.get_tensor("model.embed_tokens.weight")
    raise KeyError(f"Tensor {key!r} missing from {reader.root_dir}")


def _deterministic_seed(base_seed: int, key: str, idx: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:{idx}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFFFFFF


def _fast_quantile_threshold(abs_flat: torch.Tensor, keep_density: float) -> float:
    numel = int(abs_flat.numel())
    if numel <= 1 or keep_density >= 1.0:
        return 0.0
    if keep_density <= 0.0:
        return float(abs_flat.max().item()) + 1.0

    # kthvalue on >150M-element embeddings is slow on CPU; bounded deterministic stride subsample
    # keeps threshold estimation <10 ms while remaining exact on tensors up to 2M elements.
    sample = abs_flat
    if numel > 2_000_000:
        step = max(1, numel // 1_000_000)
        sample = abs_flat[::step]

    n_sample = int(sample.numel())
    k = max(1, min(n_sample, int(math.floor((1.0 - keep_density) * n_sample)) + 1))
    return float(sample.kthvalue(k).values.item())


def _compute_dare_ties_delta(
    base_f32: torch.Tensor,
    expert_t: torch.Tensor,
    *,
    key: str,
    idx: int,
    density: float,
    drop_rate: float,
    seed: int,
) -> torch.Tensor:
    delta = expert_t.float() - base_f32
    if drop_rate > 0.0:
        if not 0.0 <= drop_rate < 1.0:
            raise ValueError(f"drop_rate must be in [0, 1), got {drop_rate}")
        gen = torch.Generator(device="cpu")
        gen.manual_seed(_deterministic_seed(seed, key, idx))
        keep_prob = 1.0 - drop_rate
        mask = torch.rand(delta.shape, generator=gen, dtype=torch.float32) < keep_prob
        delta = delta * mask.to(torch.float32) * (1.0 / keep_prob)

    if 0.0 < density < 1.0:
        thresh = _fast_quantile_threshold(delta.abs().reshape(-1), density)
        delta = torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta))
    return delta


def _merge_tensor_dare_ties_streaming(
    base_f32: torch.Tensor,
    expert_readers: list[SafetensorsReader],
    weights: list[float],
    *,
    key: str,
    density: float,
    drop_rate: float,
    normalize_weights: bool,
    scale: float,
    seed: int,
) -> torch.Tensor:
    if base_f32.ndim < 2 or not base_f32.is_floating_point():
        weight_sum = sum(weights)
        acc = torch.zeros_like(base_f32, dtype=torch.float32)
        for w, reader in zip(weights, expert_readers, strict=True):
            t = _read_tensor_with_lm_head_fallback(reader, key)
            acc.add_(t.float() - base_f32, alpha=w)
        if weight_sum > 0:
            acc.div_(weight_sum)
        return base_f32 + acc * scale

    # Pass 1: accumulate weighted sign mass across experts, keeping only one delta live at a time.
    sign_mass = torch.zeros_like(base_f32, dtype=torch.float32)
    for idx, (w, reader) in enumerate(zip(weights, expert_readers, strict=True)):
        t = _read_tensor_with_lm_head_fallback(reader, key)
        delta = _compute_dare_ties_delta(
            base_f32, t, key=key, idx=idx, density=density, drop_rate=drop_rate, seed=seed
        )
        sign_mass.add_(delta, alpha=w)
        del t, delta
    elected_sign = torch.sign(sign_mass).to(torch.int8)
    del sign_mass

    # Pass 2: replay identical deterministic DARE seed for disjoint sign-aligned averaging.
    numerator = torch.zeros_like(base_f32, dtype=torch.float32)
    denominator = torch.zeros_like(base_f32, dtype=torch.float32)
    total_weight = sum(weights) if normalize_weights and sum(weights) > 0 else 1.0

    for idx, (w, reader) in enumerate(zip(weights, expert_readers, strict=True)):
        t = _read_tensor_with_lm_head_fallback(reader, key)
        delta = _compute_dare_ties_delta(
            base_f32, t, key=key, idx=idx, density=density, drop_rate=drop_rate, seed=seed
        )
        eff_w = w / total_weight if normalize_weights else w
        agree = ((delta * elected_sign) > 0).to(torch.float32)
        numerator.add_(delta * agree, alpha=eff_w)
        denominator.add_(agree, alpha=eff_w)
        del t, delta, agree

    del elected_sign
    merged_delta = torch.where(
        denominator > 1e-8,
        numerator / denominator.clamp_min(1e-8),
        torch.zeros_like(base_f32),
    )
    del numerator, denominator
    return base_f32 + merged_delta * scale


def _slerp_pair(t0: torch.Tensor, t1: torch.Tensor, t: float) -> torch.Tensor:
    v0 = t0.float().reshape(-1)
    v1 = t1.float().reshape(-1)
    n0 = v0.norm()
    n1 = v1.norm()
    if n0 < 1e-8 or n1 < 1e-8:
        return ((1.0 - t) * t0.float() + t * t1.float()).reshape(t0.shape)
    dot = torch.clamp((v0 / n0) @ (v1 / n1), -1.0, 1.0)
    if float(dot.abs().item()) > 0.9995:
        return ((1.0 - t) * t0.float() + t * t1.float()).reshape(t0.shape)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    w0 = torch.sin((1.0 - t) * omega) / sin_omega
    w1 = torch.sin(t * omega) / sin_omega
    return (w0 * v0 + w1 * v1).reshape(t0.shape)


def merge_safetensors_models(
    base_dir: str | Path,
    expert_dirs: Sequence[str | Path],
    output_dir: str | Path,
    *,
    method: Literal["dare_ties", "ties", "task_arithmetic", "slerp", "linear"] = "dare_ties",
    weights: Sequence[float] | None = None,
    density: float = 0.7,
    drop_rate: float = 0.2,
    slerp_t: float = 0.5,
    normalize_weights: bool = True,
    scale: float = 1.0,
    output_dtype: torch.dtype | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Merge compatible domain specialist checkpoints tensor-by-tensor with low peak RAM."""
    base_path = Path(base_dir)
    exp_paths = [Path(p) for p in expert_dirs]
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if not exp_paths:
        raise ValueError("expert_dirs must contain at least one expert checkpoint")

    if weights is None:
        exp_weights = [1.0] * len(exp_paths)
    else:
        exp_weights = [float(w) for w in weights]
        if len(exp_weights) != len(exp_paths):
            raise ValueError(
                f"weights length ({len(exp_weights)}) != expert_dirs length ({len(exp_paths)})"
            )

    if method not in {"dare_ties", "ties", "task_arithmetic", "slerp", "linear"}:
        raise ValueError(f"Unsupported merge method: {method!r}")

    base_reader = SafetensorsReader(base_path)
    expert_readers = [SafetensorsReader(p) for p in exp_paths]
    tensor_keys = sorted(base_reader.keys())

    # Validate shapes and pre-compute streaming safetensors header so weights write directly to disk.
    header: dict[str, Any] = {
        "__metadata__": {
            "format": "pt",
            "flow_ai_merge_method": method,
            "flow_ai_experts": ",".join(p.name for p in exp_paths),
        }
    }
    target_dtypes: dict[str, torch.dtype] = {}
    offset = 0
    for key in tensor_keys:
        base_spec = base_reader.get_spec(key)
        for exp_dir, reader in zip(exp_paths, expert_readers, strict=True):
            exp_key = (
                key
                if key in reader
                else ("model.embed_tokens.weight" if key == "lm_head.weight" else key)
            )
            if exp_key not in reader:
                raise KeyError(f"Tensor {key!r} missing from {exp_dir}")
            exp_spec = reader.get_spec(exp_key)
            if exp_spec.shape != base_spec.shape:
                raise ValueError(
                    f"Shape mismatch for {key!r}: base={base_spec.shape} vs "
                    f"{exp_dir}={exp_spec.shape}"
                )
        tgt_dtype = (
            output_dtype
            if (output_dtype is not None and base_spec.dtype.is_floating_point)
            else base_spec.dtype
        )
        if tgt_dtype not in _TORCH_TO_SAFETENSORS:
            raise ValueError(f"Unsupported target dtype {tgt_dtype} for key {key!r}")
        elem_size = torch.empty((), dtype=tgt_dtype).element_size()
        nbytes = math.prod(base_spec.shape) * elem_size
        header[key] = {
            "dtype": _TORCH_TO_SAFETENSORS[tgt_dtype],
            "shape": list(base_spec.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        target_dtypes[key] = tgt_dtype
        offset += nbytes

    header_raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad_len = (8 - (len(header_raw) % 8)) % 8
    header_bytes = header_raw + (b" " * pad_len)

    out_file = out_path / "model.safetensors"
    tmp_path = out_file.with_suffix(".safetensors.tmp")
    with tmp_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)

        for key in tensor_keys:
            base_tensor = base_reader.get_tensor(key)
            if not base_tensor.is_floating_point():
                out_t = base_tensor.contiguous()
            else:
                base_f32 = base_tensor.float()
                tgt_dtype = target_dtypes[key]
                del base_tensor

                if method == "linear":
                    total_w = sum(exp_weights)
                    acc = torch.zeros_like(base_f32)
                    for w, reader in zip(exp_weights, expert_readers, strict=True):
                        exp_t = _read_tensor_with_lm_head_fallback(reader, key)
                        acc.add_(exp_t.float(), alpha=w)
                        del exp_t
                    merged_f32 = acc / total_w if total_w > 0 else base_f32
                elif method == "task_arithmetic":
                    total_w = sum(exp_weights) if normalize_weights and sum(exp_weights) > 0 else 1.0
                    delta_acc = torch.zeros_like(base_f32)
                    for w, reader in zip(exp_weights, expert_readers, strict=True):
                        exp_t = _read_tensor_with_lm_head_fallback(reader, key)
                        delta_acc.add_(exp_t.float() - base_f32, alpha=w / total_w)
                        del exp_t
                    merged_f32 = base_f32 + delta_acc * scale
                elif method == "slerp":
                    if len(expert_readers) == 1:
                        exp0 = _read_tensor_with_lm_head_fallback(expert_readers[0], key)
                        merged_f32 = _slerp_pair(base_f32, exp0.float(), slerp_t)
                        del exp0
                    else:
                        total_w = sum(exp_weights)
                        target_avg = torch.zeros_like(base_f32)
                        norm_w = total_w if total_w > 0 else 1.0
                        for w, reader in zip(exp_weights, expert_readers, strict=True):
                            exp_t = _read_tensor_with_lm_head_fallback(reader, key)
                            target_avg.add_(exp_t.float(), alpha=w / norm_w)
                            del exp_t
                        merged_f32 = _slerp_pair(base_f32, target_avg, slerp_t)
                elif method in {"dare_ties", "ties"}:
                    eff_drop = drop_rate if method == "dare_ties" else 0.0
                    merged_f32 = _merge_tensor_dare_ties_streaming(
                        base_f32,
                        expert_readers,
                        exp_weights,
                        key=key,
                        density=density,
                        drop_rate=eff_drop,
                        normalize_weights=normalize_weights,
                        scale=scale,
                        seed=seed,
                    )
                else:
                    raise AssertionError(f"Unhandled merge method {method!r}")

                out_t = merged_f32.to(tgt_dtype).contiguous()
                del merged_f32, base_f32

            if out_t.numel() > 0:
                f.write(out_t.reshape(-1).view(torch.uint8).numpy().tobytes())
            del out_t

    tmp_path.replace(out_file)

    copied_files: list[str] = []
    for fname in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "vocab.json",
        "merges.txt",
    ):
        src = base_path / fname
        if src.exists():
            shutil.copy2(src, out_path / fname)
            copied_files.append(fname)

    return {
        "output_dir": str(out_path),
        "weights_path": str(out_file),
        "method": method,
        "num_tensors": len(tensor_keys),
        "num_experts": len(exp_paths),
        "copied_files": copied_files,
        "size_bytes": out_file.stat().st_size,
    }


def build_config_from_hf(
    config_path: str | Path,
    *,
    max_seq_len: int | None = None,
    has_qk_norm: bool | None = None,
) -> FlowConfig:
    """Create an exact `FlowConfig` matching a HuggingFace `config.json`."""
    p = Path(config_path)
    if p.is_dir():
        p = p / "config.json"
    hf = json.loads(p.read_text(encoding="utf-8"))

    arch_list = [str(a).lower() for a in hf.get("architectures", [])]
    model_type = str(hf.get("model_type", "")).lower()
    is_qwen3 = model_type == "qwen3" or any("qwen3" in a for a in arch_list)
    use_qk_norm = is_qwen3 if has_qk_norm is None else has_qk_norm

    d_model = int(hf["hidden_size"])
    n_heads = int(hf["num_attention_heads"])
    n_kv_heads = int(hf.get("num_key_value_heads", n_heads))
    raw_head_dim = hf.get("head_dim")
    explicit_head_dim = int(raw_head_dim) if raw_head_dim is not None else None

    ctx_len = int(hf.get("max_position_embeddings", 32768))
    if max_seq_len is not None:
        ctx_len = min(ctx_len, int(max_seq_len))

    return FlowConfig(
        vocab_size=int(hf["vocab_size"]),
        d_model=d_model,
        n_layers=int(hf["num_hidden_layers"]),
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_ff=int(hf["intermediate_size"]),
        max_seq_len=ctx_len,
        rope_theta=float(hf.get("rope_theta", 1000000.0)),
        norm_eps=float(hf.get("rms_norm_eps", 1e-6)),
        qk_norm=use_qk_norm,
        attention_logit_softcap=None,
        final_logit_softcap=None,
        tie_word_embeddings=bool(hf.get("tie_word_embeddings", True)),
        sliding_window=None,
        loop_count=1,
        moe_layers=(),
        mtp_steps=0,
        explicit_head_dim=explicit_head_dim,
    )


def load_hf_into_flow_transformer(
    checkpoint_dir: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: str | torch.device = "cpu",
    max_seq_len: int | None = None,
) -> tuple[FlowTransformer, FlowTokenizer, FlowConfig]:
    """Load HuggingFace Qwen3/Llama-style `.safetensors` weights into `FlowTransformer`."""
    ckpt = Path(checkpoint_dir)
    reader = SafetensorsReader(ckpt)
    has_qk_norm = "model.layers.0.self_attn.q_norm.weight" in reader
    cfg = build_config_from_hf(ckpt / "config.json", max_seq_len=max_seq_len, has_qk_norm=has_qk_norm)

    model = FlowTransformer(cfg).to(dtype=dtype, device="cpu")
    loaded_keys: set[str] = set()

    with torch.no_grad():
        embed_w = reader.get_tensor("model.embed_tokens.weight", dtype=dtype)
        model.embed_tokens.weight.copy_(embed_w)
        loaded_keys.add("embed_tokens.weight")

        norm_w = reader.get_tensor("model.norm.weight", dtype=dtype)
        model.norm.weight.copy_(norm_w)
        loaded_keys.add("norm.weight")

        if "lm_head.weight" in reader:
            lm_w = reader.get_tensor("lm_head.weight", dtype=dtype)
            model.lm_head.weight.copy_(lm_w)
        elif not cfg.tie_word_embeddings:
            model.lm_head.weight.copy_(embed_w)
        loaded_keys.add("lm_head.weight")

        for i, layer in enumerate(model.layers):
            prefix = f"model.layers.{i}"
            layer.attn_norm.weight.copy_(
                reader.get_tensor(f"{prefix}.input_layernorm.weight", dtype=dtype)
            )
            layer.ffn_norm.weight.copy_(
                reader.get_tensor(f"{prefix}.post_attention_layernorm.weight", dtype=dtype)
            )
            layer.attn.q_proj.weight.copy_(
                reader.get_tensor(f"{prefix}.self_attn.q_proj.weight", dtype=dtype)
            )
            layer.attn.k_proj.weight.copy_(
                reader.get_tensor(f"{prefix}.self_attn.k_proj.weight", dtype=dtype)
            )
            layer.attn.v_proj.weight.copy_(
                reader.get_tensor(f"{prefix}.self_attn.v_proj.weight", dtype=dtype)
            )
            layer.attn.o_proj.weight.copy_(
                reader.get_tensor(f"{prefix}.self_attn.o_proj.weight", dtype=dtype)
            )
            if layer.attn.q_norm is not None:
                layer.attn.q_norm.weight.copy_(
                    reader.get_tensor(f"{prefix}.self_attn.q_norm.weight", dtype=dtype)
                )
            if layer.attn.k_norm is not None:
                layer.attn.k_norm.weight.copy_(
                    reader.get_tensor(f"{prefix}.self_attn.k_norm.weight", dtype=dtype)
                )
            layer.ffn.gate_proj.weight.copy_(
                reader.get_tensor(f"{prefix}.mlp.gate_proj.weight", dtype=dtype)
            )
            layer.ffn.up_proj.weight.copy_(
                reader.get_tensor(f"{prefix}.mlp.up_proj.weight", dtype=dtype)
            )
            layer.ffn.down_proj.weight.copy_(
                reader.get_tensor(f"{prefix}.mlp.down_proj.weight", dtype=dtype)
            )

    if str(device) != "cpu":
        model = model.to(device)

    tok_cfg = ckpt / "tokenizer_config.json"
    tokenizer = FlowTokenizer.from_hf_tokenizer_json(
        ckpt / "tokenizer.json",
        tok_cfg if tok_cfg.exists() else None,
    )
    return model, tokenizer, cfg


def format_chat_prompt(prompt: str, *, disable_thinking: bool = False) -> str:
    """Format a user prompt using the Qwen3 ChatML conversation template."""
    if disable_thinking:
        return (
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


def _collect_last_token_hidden_states(
    model: FlowTransformer,
    tokenizer: FlowTokenizer,
    prompts: Sequence[str],
    *,
    batch_size: int = 4,
    disable_thinking: bool = False,
) -> torch.Tensor:
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_id if tokenizer.pad_id is not None else 0
    encoded = [
        tokenizer.encode(format_chat_prompt(p, disable_thinking=disable_thinking), add_bos=False)
        for p in prompts
    ]

    all_batches: list[torch.Tensor] = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for start in range(0, len(encoded), batch_size):
            batch_ids = encoded[start : start + batch_size]
            max_len = max(len(ids) for ids in batch_ids)
            batch_tensor = torch.full((len(batch_ids), max_len), pad_id, dtype=torch.long)
            last_indices = torch.zeros(len(batch_ids), dtype=torch.long)
            for row, ids in enumerate(batch_ids):
                batch_tensor[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
                last_indices[row] = len(ids) - 1

            out = model(batch_tensor.to(device), return_hidden_states=True)
            assert out.all_hidden_states is not None
            # Stack shape: (batch, n_layers, seq_len, d_model) -> select final real token per row.
            stacked = torch.stack(out.all_hidden_states, dim=1)
            row_idx = torch.arange(len(batch_ids), device=device)
            final_states = stacked[row_idx, :, last_indices.to(device), :].float().cpu()
            all_batches.append(final_states)

    if was_training:
        model.train()
    return torch.cat(all_batches, dim=0)


def compute_refusal_direction(
    model: FlowTransformer,
    tokenizer: FlowTokenizer,
    *,
    harmful_prompts: Sequence[str] = DEFAULT_HARMFUL_PROMPTS,
    harmless_prompts: Sequence[str] = DEFAULT_HARMLESS_PROMPTS,
    layer_idx: int | None = None,
    candidate_range: tuple[float, float] = (0.35, 0.85),
    batch_size: int = 4,
    disable_thinking: bool = False,
) -> tuple[torch.Tensor, int, dict[str, Any]]:
    """Compute a unit refusal direction vector across contrastive harmful vs harmless prompts."""
    if not harmful_prompts or not harmless_prompts:
        raise ValueError("Both harmful_prompts and harmless_prompts must be non-empty")

    h_harm = _collect_last_token_hidden_states(
        model,
        tokenizer,
        harmful_prompts,
        batch_size=batch_size,
        disable_thinking=disable_thinking,
    )
    h_safe = _collect_last_token_hidden_states(
        model,
        tokenizer,
        harmless_prompts,
        batch_size=batch_size,
        disable_thinking=disable_thinking,
    )

    n_layers = h_harm.shape[1]
    if layer_idx is not None:
        if not 0 <= layer_idx < n_layers:
            raise ValueError(f"layer_idx={layer_idx} out of range [0, {n_layers})")
        candidates = [layer_idx]
    else:
        lo = max(0, int(math.floor(candidate_range[0] * n_layers)))
        hi = min(n_layers, max(lo + 1, int(math.ceil(candidate_range[1] * n_layers))))
        candidates = list(range(lo, hi))

    best_layer = candidates[0]
    best_score = -float("inf")
    best_vec = torch.zeros(h_harm.shape[-1], dtype=torch.float32)

    for idx in candidates:
        mean_harm = h_harm[:, idx, :].mean(dim=0)
        mean_safe = h_safe[:, idx, :].mean(dim=0)
        diff = mean_harm - mean_safe
        norm = diff.norm()
        if norm < 1e-6:
            continue
        unit_vec = diff / norm
        proj_harm = h_harm[:, idx, :] @ unit_vec
        proj_safe = h_safe[:, idx, :] @ unit_vec
        sep = (proj_harm.mean() - proj_safe.mean()).item()
        spread = float(proj_harm.std(unbiased=False).item() + proj_safe.std(unbiased=False).item())
        fisher = sep / max(spread, 1e-4)
        if fisher > best_score:
            best_score = fisher
            best_layer = idx
            best_vec = unit_vec

    if best_vec.norm() < 1e-6:
        raise RuntimeError("Degenerate refusal direction: harmful and harmless states are identical")
    best_vec = best_vec / best_vec.norm()
    return best_vec, best_layer, {
        "selected_layer": best_layer,
        "fisher_separation": round(best_score, 4),
        "num_harmful": len(harmful_prompts),
        "num_harmless": len(harmless_prompts),
    }


def abliterate_refusal_direction(
    model: FlowTransformer,
    refusal_dir: torch.Tensor,
    *,
    target_layers: Sequence[int] | None = None,
    abliterate_embed: bool = True,
    strength: float = 1.0,
) -> dict[str, Any]:
    """Orthogonalize residual writers (`o_proj`, `down_proj`, embeddings) against `refusal_dir`."""
    r = refusal_dir.detach().float().cpu()
    r_norm = r.norm()
    if r_norm < 1e-6:
        raise ValueError("refusal_dir must be non-zero")
    r_hat = r / r_norm

    layer_set = set(range(len(model.layers))) if target_layers is None else set(target_layers)
    dots_before: list[float] = []
    dots_after: list[float] = []
    abliterated_tensors = 0

    with torch.no_grad():
        if abliterate_embed:
            w = model.embed_tokens.weight
            r_dev = r_hat.to(device=w.device, dtype=torch.float32)
            w_f32 = w.data.to(torch.float32)
            dots_before.append(float((w_f32 @ r_dev).abs().max().item()))
            w_new = w_f32 - strength * torch.outer(w_f32 @ r_dev, r_dev)
            dots_after.append(float((w_new @ r_dev).abs().max().item()))
            w.data.copy_(w_new.to(w.dtype))
            abliterated_tensors += 1

        for idx, layer in enumerate(model.layers):
            if idx not in layer_set:
                continue
            for proj in (layer.attn.o_proj, layer.ffn.down_proj):
                w = proj.weight
                r_dev = r_hat.to(device=w.device, dtype=torch.float32)
                w_f32 = w.data.to(torch.float32)
                dots_before.append(float((r_dev @ w_f32).abs().max().item()))
                w_new = w_f32 - strength * torch.outer(r_dev, r_dev @ w_f32)
                dots_after.append(float((r_dev @ w_new).abs().max().item()))
                w.data.copy_(w_new.to(w.dtype))
                abliterated_tensors += 1

    return {
        "layers_abliterated": sorted(layer_set),
        "tensors_abliterated": abliterated_tensors,
        "strength": strength,
        "max_dot_before": round(max(dots_before, default=0.0), 6),
        "max_dot_after": round(max(dots_after, default=0.0), 6),
    }


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen `nn.Linear` module."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        adapter_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

        device = base.weight.device
        self.lora_A = nn.Parameter(
            torch.empty((rank, base.in_features), dtype=adapter_dtype, device=device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base.out_features, rank), dtype=adapter_dtype, device=device)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_in = x if x.dtype == self.lora_A.dtype else x.to(self.lora_A.dtype)
        if self.dropout is not None:
            x_in = self.dropout(x_in)
        delta = F.linear(F.linear(x_in, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(base_out.dtype)

    def merged_linear(self) -> nn.Linear:
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta = (self.lora_B.data.float() @ self.lora_A.data.float()) * self.scaling
            merged_w = self.base.weight.data.float() + delta
            merged.weight.data.copy_(merged_w.to(self.base.weight.dtype))
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.data.copy_(self.base.bias.data)
        return merged


def _extract_layer_index(module_path: str) -> int | None:
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", module_path)
    return int(match.group(1)) if match else None


def apply_lora(
    model: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: Sequence[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
    layer_indices: Sequence[int] | None = None,
    adapter_dtype: torch.dtype = torch.float32,
) -> list[str]:
    """Freeze `model` and wrap matching `nn.Linear` submodules with `LoRALinear`."""
    for param in model.parameters():
        param.requires_grad_(False)

    targets = set(target_modules)
    allowed_layers = set(layer_indices) if layer_indices is not None else None
    replaced: list[str] = []

    def _walk(parent: nn.Module, prefix: str) -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, LoRALinear):
                continue
            if isinstance(child, nn.Linear) and child_name in targets:
                if allowed_layers is not None:
                    layer_idx = _extract_layer_index(full_name)
                    if layer_idx is None or layer_idx not in allowed_layers:
                        continue
                setattr(
                    parent,
                    child_name,
                    LoRALinear(
                        child,
                        rank=rank,
                        alpha=alpha,
                        dropout=dropout,
                        adapter_dtype=adapter_dtype,
                    ),
                )
                replaced.append(full_name)
            else:
                _walk(child, full_name)

    _walk(model, "")
    return replaced


def merge_lora_weights(model: nn.Module) -> int:
    """Fold every `LoRALinear` back into a plain `nn.Linear` for clean GGUF export."""
    merged_count = 0

    def _walk(parent: nn.Module) -> None:
        nonlocal merged_count
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.merged_linear())
                merged_count += 1
            else:
                _walk(child)

    _walk(model)
    return merged_count


def count_trainable_params(model: nn.Module) -> tuple[int, int]:
    """Return `(trainable_parameters, total_parameters)` accounting for weight tying."""
    seen: set[int] = set()
    trainable = 0
    total = 0
    for param in model.parameters():
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        n = param.numel()
        total += n
        if param.requires_grad:
            trainable += n
    return trainable, total


__all__ = [
    "DEFAULT_HARMLESS_PROMPTS",
    "DEFAULT_HARMFUL_PROMPTS",
    "LoRALinear",
    "SafetensorsReader",
    "TensorSpec",
    "abliterate_refusal_direction",
    "apply_lora",
    "build_config_from_hf",
    "compute_refusal_direction",
    "count_trainable_params",
    "download_hf_model",
    "format_chat_prompt",
    "load_hf_into_flow_transformer",
    "merge_lora_weights",
    "merge_safetensors_models",
    "write_safetensors",
]
