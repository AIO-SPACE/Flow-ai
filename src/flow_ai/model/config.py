"""Configuration and parameter-efficiency presets for Flow-AI models."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class FlowConfig:
    """Configuration for ``FlowTransformer``.

    Designed specifically to maximize capability per parameter via:
    - Grouped-Query Attention (GQA) + QK-RMSNorm
    - Rotary Position Embeddings (RoPE) with optional YaRN/NTK scaling
    - Interleaved Sliding-Window + Global Attention
    - SwiGLU MLPs and Fine-Grained Shared+Routed MoE with aux-free load balancing
    - Tied input/output embeddings
    - Optional recurrent depth looping (effective depth > unique layers)
    - Optional Multi-Token Prediction (MTP) heads for planning & speculative decoding
    """

    vocab_size: int = 32768
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    n_kv_heads: int = 2
    d_ff: int = 1408
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    rope_scaling_factor: float = 1.0

    # Normalization & stabilization
    norm_eps: float = 1e-6
    qk_norm: bool = True
    attention_logit_softcap: float | None = 50.0
    final_logit_softcap: float | None = 30.0
    dropout: float = 0.0
    initializer_range: float = 0.02

    # Parameter efficiency
    tie_word_embeddings: bool = True
    sliding_window: int | None = None
    sliding_window_pattern: int = 2  # Every Nth layer is full global attention

    # Recurrent depth (Universal / Huginn-style parameter reuse)
    loop_count: int = 1
    loop_start_layer: int = 0
    loop_end_layer: int | None = None
    use_loop_step_embeddings: bool = True

    # Fine-grained Mixture-of-Experts (DeepSeek-style shared + routed)
    moe_layers: tuple[int, ...] = field(default_factory=tuple)
    n_routed_experts: int = 8
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    moe_intermediate_size: int | None = None
    router_aux_loss_coef: float = 0.001
    router_z_loss_coef: float = 0.0005
    use_aux_free_balancing: bool = True
    router_bias_update_rate: float = 1e-3

    # Multi-Token Prediction (MTP) for planning & self-speculative decoding
    mtp_steps: int = 0
    use_gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})."
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})."
            )
        if self.loop_count < 1:
            raise ValueError(f"loop_count must be >= 1, got {self.loop_count}.")
        if self.loop_end_layer is None:
            self.loop_end_layer = self.n_layers
        if not (0 <= self.loop_start_layer < self.loop_end_layer <= self.n_layers):
            raise ValueError(
                "Invalid loop range: "
                f"[{self.loop_start_layer}, {self.loop_end_layer}) for n_layers={self.n_layers}."
            )
        self.moe_layers = tuple(sorted(set(self.moe_layers)))
        for idx in self.moe_layers:
            if not (0 <= idx < self.n_layers):
                raise ValueError(f"moe_layers index {idx} out of bounds for n_layers={self.n_layers}.")
        if self.moe_layers and self.n_activated_experts > self.n_routed_experts:
            raise ValueError(
                f"n_activated_experts ({self.n_activated_experts}) cannot exceed "
                f"n_routed_experts ({self.n_routed_experts})."
            )
        if self.moe_intermediate_size is None:
            self.moe_intermediate_size = max(64, self.d_ff // 2)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_groups(self) -> int:
        return self.n_heads // self.n_kv_heads

    @property
    def effective_depth(self) -> int:
        """Total transformer blocks executed per forward pass (accounting for loops)."""
        looped_span = (self.loop_end_layer or self.n_layers) - self.loop_start_layer
        return (self.n_layers - looped_span) + looped_span * self.loop_count

    def is_moe_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.moe_layers

    def is_sliding_layer(self, layer_idx: int) -> bool:
        if self.sliding_window is None or self.sliding_window <= 0:
            return False
        if self.sliding_window_pattern <= 1:
            return False
        return (layer_idx + 1) % self.sliding_window_pattern != 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["moe_layers"] = list(self.moe_layers)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowConfig:
        clean = dict(data)
        if "moe_layers" in clean and clean["moe_layers"] is not None:
            clean["moe_layers"] = tuple(clean["moe_layers"])
        return cls(**clean)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> FlowConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


# ---------------------------------------------------------------------------
# Presets tuned for high capability per parameter
# ---------------------------------------------------------------------------


def flow_tiny_dev(vocab_size: int = 1024) -> FlowConfig:
    """Tiny ~1M-3M param config for fast CPU training, testing, and iteration."""
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=192,
        n_layers=6,
        n_heads=6,
        n_kv_heads=2,
        d_ff=512,
        max_seq_len=512,
        qk_norm=True,
        tie_word_embeddings=True,
        sliding_window=128,
        sliding_window_pattern=2,
        loop_count=2,
        loop_start_layer=1,
        loop_end_layer=5,
        moe_layers=(2, 4),
        n_routed_experts=4,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=256,
        mtp_steps=1,
    )


def flow_nano_35m(vocab_size: int = 32768) -> FlowConfig:
    """Ultra-compact edge/mobile model (~35M params, deep recurrence + MoE)."""
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=384,
        n_layers=12,
        n_heads=8,
        n_kv_heads=2,
        d_ff=1024,
        max_seq_len=2048,
        qk_norm=True,
        tie_word_embeddings=True,
        sliding_window=512,
        sliding_window_pattern=3,
        loop_count=2,
        loop_start_layer=2,
        loop_end_layer=10,
        moe_layers=(3, 5, 7, 9),
        n_routed_experts=8,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=512,
        mtp_steps=1,
    )


def flow_micro_125m(vocab_size: int = 32768) -> FlowConfig:
    """Compact high-reasoning SLM (~125M total params, ~80M active per token)."""
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=640,
        n_layers=18,
        n_heads=10,
        n_kv_heads=2,
        d_ff=1792,
        max_seq_len=4096,
        rope_theta=100000.0,
        qk_norm=True,
        tie_word_embeddings=True,
        sliding_window=1024,
        sliding_window_pattern=4,
        loop_count=1,
        moe_layers=(2, 4, 6, 8, 10, 12, 14, 16),
        n_routed_experts=8,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=768,
        mtp_steps=2,
    )


def flow_mini_350m(vocab_size: int = 49152) -> FlowConfig:
    """Edge flagship SLM (~350M total params, sparse MoE + 2-step MTP)."""
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=1024,
        n_layers=24,
        n_heads=16,
        n_kv_heads=4,
        d_ff=2816,
        max_seq_len=8192,
        rope_theta=500000.0,
        qk_norm=True,
        tie_word_embeddings=True,
        sliding_window=2048,
        sliding_window_pattern=4,
        loop_count=1,
        moe_layers=tuple(range(2, 23, 2)),
        n_routed_experts=8,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=1280,
        mtp_steps=2,
    )


def flow_1b(vocab_size: int = 49152, use_gradient_checkpointing: bool = True) -> FlowConfig:
    """1B-class flagship SLM (~1.05B total params, ~657M active per token, 24 layers + MoE)."""
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=1536,
        n_layers=24,
        n_heads=16,
        n_kv_heads=4,
        d_ff=4096,
        max_seq_len=8192,
        rope_theta=500000.0,
        qk_norm=True,
        tie_word_embeddings=True,
        sliding_window=2048,
        sliding_window_pattern=4,
        loop_count=1,
        moe_layers=tuple(range(2, 23, 2)),
        n_routed_experts=8,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=1280,
        mtp_steps=2,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )


def flow_mobile_llama(vocab_size: int = 8192) -> FlowConfig:
    """Llama-compatible dense mobile preset (~45M params) directly exportable to GGUF."""
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=512,
        n_layers=12,
        n_heads=8,
        n_kv_heads=2,
        d_ff=1408,
        max_seq_len=2048,
        rope_theta=10000.0,
        qk_norm=False,
        attention_logit_softcap=None,
        final_logit_softcap=None,
        tie_word_embeddings=True,
        sliding_window=None,
        loop_count=1,
        moe_layers=(),
        mtp_steps=0,
    )
