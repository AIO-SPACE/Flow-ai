"""Weight-only per-group INT8 / INT4 quantization for low-memory edge inference."""

from __future__ import annotations

import copy
from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantizedLinear(nn.Module):
    """Symmetric group-wise INT8 or packed INT4 weight-only linear layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bits: int = 8,
        group_size: int = 64,
        has_bias: bool = False,
    ) -> None:
        super().__init__()
        if bits not in (4, 8):
            raise ValueError(f"Only 4-bit and 8-bit quantization are supported, got {bits}.")
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size
        self.padded_in = ((in_features + group_size - 1) // group_size) * group_size
        self.n_groups = self.padded_in // group_size

        if bits == 8:
            self.register_buffer(
                "qweight",
                torch.zeros((out_features, self.padded_in), dtype=torch.int8),
            )
        else:
            # Pack two signed 4-bit values (offset by +8 -> [0, 15]) per uint8 byte
            self.register_buffer(
                "qweight",
                torch.zeros((out_features, self.padded_in // 2), dtype=torch.uint8),
            )

        self.register_buffer(
            "scales",
            torch.ones((out_features, self.n_groups), dtype=torch.float16),
        )
        if has_bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, bits: int = 8, group_size: int = 64
    ) -> QuantizedLinear:
        out_f, in_f = linear.weight.shape
        qmod = cls(
            in_features=in_f,
            out_features=out_f,
            bits=bits,
            group_size=group_size,
            has_bias=linear.bias is not None,
        )
        with torch.no_grad():
            w = linear.weight.detach().float()
            if qmod.padded_in > in_f:
                w = F.pad(w, (0, qmod.padded_in - in_f))
            w_grouped = w.view(out_f, qmod.n_groups, group_size)
            max_abs = w_grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)

            qmax = 127.0 if bits == 8 else 7.0
            scales = max_abs / qmax
            q = torch.round(w_grouped / scales).clamp(-qmax - (1 if bits == 4 else 0), qmax)
            q_flat = q.view(out_f, qmod.padded_in)

            if bits == 8:
                qmod.qweight.copy_(q_flat.to(torch.int8))
            else:
                # Shift [-8, 7] -> [0, 15] and pack pairs along last dim
                u = (q_flat.to(torch.int16) + 8).clamp(0, 15).to(torch.uint8)
                low = u[:, 0::2]
                high = u[:, 1::2]
                qmod.qweight.copy_((low | (high << 4)).contiguous())

            qmod.scales.copy_(scales.squeeze(-1).to(torch.float16))
            if linear.bias is not None and qmod.bias is not None:
                qmod.bias.copy_(linear.bias.detach())
        return qmod

    def dequantize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.bits == 8:
            q_flat = self.qweight.to(torch.float32)
        else:
            packed = self.qweight.to(torch.int16)
            low = (packed & 0x0F) - 8
            high = ((packed >> 4) & 0x0F) - 8
            q_flat = torch.stack([low, high], dim=-1).view(self.out_features, self.padded_in).float()

        q_grouped = q_flat.view(self.out_features, self.n_groups, self.group_size)
        w = q_grouped * self.scales.float().unsqueeze(-1)
        return w.view(self.out_features, self.padded_in)[:, : self.in_features].to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight(dtype=x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, bias)


def model_size_bytes(module: nn.Module) -> int:
    """Total memory footprint in bytes across parameters and buffers."""
    param_bytes = sum(p.numel() * p.element_size() for p in module.parameters())
    buf_bytes = sum(b.numel() * b.element_size() for b in module.buffers())
    return param_bytes + buf_bytes


def quantize_model(
    model: nn.Module,
    bits: int = 8,
    group_size: int = 64,
    skip_modules: Iterable[str] = ("lm_head", "router"),
    inplace: bool = False,
) -> tuple[nn.Module, dict[str, float]]:
    """Convert eligible ``nn.Linear`` layers to ``QuantizedLinear``."""
    target = model if inplace else copy.deepcopy(model)
    skip_set = set(skip_modules)
    before_bytes = model_size_bytes(target)
    converted = 0

    def _replace(parent: nn.Module, prefix: str = "") -> None:
        nonlocal converted
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if any(skip in full_name for skip in skip_set):
                continue
            if isinstance(child, nn.Linear) and child.in_features >= 16:
                setattr(parent, name, QuantizedLinear.from_linear(child, bits=bits, group_size=group_size))
                converted += 1
            else:
                _replace(child, full_name)

    _replace(target)
    after_bytes = model_size_bytes(target)
    stats = {
        "layers_quantized": float(converted),
        "before_mb": round(before_bytes / (1024 * 1024), 4),
        "after_mb": round(after_bytes / (1024 * 1024), 4),
        "compression_ratio": round(before_bytes / max(1, after_bytes), 2),
    }
    return target, stats
