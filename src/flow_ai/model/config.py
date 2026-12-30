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

    # Dynamic parameter scaling & effort control ("low", "medium", "high")
    enable_dynamic_scaling: bool = True
    max_dynamic_loops: int | None = None
    explicit_head_dim: int | None = None

    # Omni multimodal configuration (vision + audio)
    vision_enabled: bool = False
    vision_image_size: int = 224
    vision_patch_size: int = 16
    audio_enabled: bool = False
    audio_n_mels: int = 64
    audio_sample_rate: int = 16000

    # Unified Transfusion image generation, reference & editing configuration
    transfusion_enabled: bool = False
    latent_channels: int = 16
    vae_downsample_factor: int = 8
    vae_base_channels: int = 48
    image_gen_size: int = 256
    latent_patch_size: int = 2
    shortcut_step_conditioning: bool = True
    edit_mask_conditioning: bool = True

    def __post_init__(self) -> None:
        if self.explicit_head_dim is not None:
            if self.explicit_head_dim <= 0 or self.explicit_head_dim % 2 != 0:
                raise ValueError(
                    f"explicit_head_dim ({self.explicit_head_dim}) must be a positive even integer."
                )
        elif self.d_model % self.n_heads != 0:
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
        if self.max_dynamic_loops is not None and self.max_dynamic_loops < self.loop_count:
            raise ValueError(
                f"max_dynamic_loops ({self.max_dynamic_loops}) cannot be less than loop_count ({self.loop_count})."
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
        if self.vae_downsample_factor not in (2, 4, 8, 16):
            raise ValueError(
                f"vae_downsample_factor must be one of (2, 4, 8, 16), got {self.vae_downsample_factor}."
            )
        if self.latent_channels < 1 or self.latent_patch_size < 1:
            raise ValueError("latent_channels and latent_patch_size must be >= 1.")
        if self.transfusion_enabled:
            stride = self.vae_downsample_factor * self.latent_patch_size
            if self.image_gen_size % stride != 0:
                raise ValueError(
                    f"image_gen_size ({self.image_gen_size}) must be divisible by "
                    f"vae_downsample_factor * latent_patch_size ({stride})."
                )

    @property
    def head_dim(self) -> int:
        if self.explicit_head_dim is not None:
            return self.explicit_head_dim
        return self.d_model // self.n_heads

    @property
    def kv_groups(self) -> int:
        return self.n_heads // self.n_kv_heads

    @property
    def effective_depth(self) -> int:
        """Total transformer blocks executed per forward pass (accounting for loops)."""
        looped_span = (self.loop_end_layer or self.n_layers) - self.loop_start_layer
        return (self.n_layers - looped_span) + looped_span * self.loop_count

    def resolve_effort_loops(self, effort: str | None = None) -> int:
        """Map an effort tier ('low', 'medium', 'high') to active recurrent loop count."""
        if not self.enable_dynamic_scaling or effort is None:
            return self.loop_count
        level = effort.lower().strip()
        max_loops = self.max_dynamic_loops or max(self.loop_count, 3)
        if level == "low":
            return 1
        if level == "medium":
            return self.loop_count
        if level == "high":
            return max_loops
        raise ValueError(f"Unsupported effort level: {effort!r}. Expected 'low', 'medium', 'high', or None.")

    def resolve_effort_experts(self, effort: str | None = None) -> int:
        """Map an effort tier ('low', 'medium', 'high') to active routed MoE experts."""
        if not self.moe_layers:
            return 0
        if not self.enable_dynamic_scaling or effort is None:
            return self.n_activated_experts
        level = effort.lower().strip()
        if level == "low":
            return 1
        if level == "medium":
            return self.n_activated_experts
        if level == "high":
            return min(self.n_routed_experts, self.n_activated_experts + 1)
        raise ValueError(f"Unsupported effort level: {effort!r}. Expected 'low', 'medium', 'high', or None.")

    def effective_depth_for(self, effort: str | None = None) -> int:
        """Total transformer blocks executed under the requested effort level."""
        loops = self.resolve_effort_loops(effort)
        looped_span = (self.loop_end_layer or self.n_layers) - self.loop_start_layer
        return (self.n_layers - looped_span) + looped_span * loops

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


def flow_gguf_compat(
    vocab_size: int = 32768,
    d_model: int = 384,
    n_layers: int = 8,
    n_heads: int = 8,
    n_kv_heads: int = 2,
    d_ff: int = 1024,
    max_seq_len: int = 2048,
    qk_norm: bool = True,
    tie_word_embeddings: bool = True,
    rope_theta: float = 10000.0,
) -> FlowConfig:
    """Dense FlowConfig directly exportable to GGUF (`qwen3` with QK-norm, `llama` without)."""
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        d_ff=d_ff,
        max_seq_len=max_seq_len,
        rope_theta=rope_theta,
        rope_scaling_factor=1.0,
        qk_norm=qk_norm,
        attention_logit_softcap=None,
        final_logit_softcap=None,
        tie_word_embeddings=tie_word_embeddings,
        sliding_window=None,
        loop_count=1,
        moe_layers=(),
        mtp_steps=0,
    )


def flow_omni_cpu(vocab_size: int = 2048) -> FlowConfig:
    """CPU-trainable (~15M) Omni + Dynamic Effort + Latent Recurrent FlowConfig."""
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=320,
        n_layers=6,
        n_heads=8,
        n_kv_heads=2,
        d_ff=896,
        max_seq_len=512,
        rope_theta=100000.0,
        qk_norm=True,
        tie_word_embeddings=True,
        sliding_window=256,
        sliding_window_pattern=3,
        loop_count=2,
        loop_start_layer=1,
        loop_end_layer=5,
        max_dynamic_loops=3,
        moe_layers=(1, 3, 4),
        n_routed_experts=6,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=448,
        mtp_steps=1,
        enable_dynamic_scaling=True,
        vision_enabled=True,
        vision_image_size=64,
        vision_patch_size=8,
        audio_enabled=True,
        audio_n_mels=32,
        audio_sample_rate=16000,
    )


def flow_omni_1b(vocab_size: int = 49152) -> FlowConfig:
    """1B-scale Omni SLM (~1.03B total params) with dynamic parameter scaling + vision/audio."""
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=1536,
        n_layers=20,
        n_heads=12,
        n_kv_heads=4,
        d_ff=4096,
        max_seq_len=16384,
        rope_theta=500000.0,
        qk_norm=True,
        tie_word_embeddings=True,
        sliding_window=2048,
        sliding_window_pattern=4,
        loop_count=2,
        loop_start_layer=4,
        loop_end_layer=16,
        max_dynamic_loops=3,
        moe_layers=(2, 4, 6, 8, 10, 12, 14, 16, 18),
        n_routed_experts=8,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=1536,
        mtp_steps=2,
        enable_dynamic_scaling=True,
        vision_enabled=True,
        vision_image_size=224,
        vision_patch_size=16,
        audio_enabled=True,
        audio_n_mels=64,
        audio_sample_rate=16000,
    )


def flow_transfusion_cpu(vocab_size: int = 2048) -> FlowConfig:
    """CPU-trainable (~10M) Unified Transfusion model (analyze + generate + reference + edit)."""
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=256,
        n_layers=6,
        n_heads=8,
        n_kv_heads=2,
        d_ff=640,
        max_seq_len=512,
        rope_theta=100000.0,
        qk_norm=True,
        tie_word_embeddings=True,
        sliding_window=None,
        loop_count=2,
        loop_start_layer=1,
        loop_end_layer=5,
        max_dynamic_loops=3,
        moe_layers=(),
        mtp_steps=0,
        enable_dynamic_scaling=True,
        transfusion_enabled=True,
        latent_channels=8,
        vae_downsample_factor=4,
        vae_base_channels=32,
        image_gen_size=64,
        latent_patch_size=2,
        shortcut_step_conditioning=True,
        edit_mask_conditioning=True,
    )


def flow_transfusion_mobile(vocab_size: int = 32768) -> FlowConfig:
    """Phone-ready (~85M total params, <95MB INT8) Unified Transfusion image + text model."""
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=640,
        n_layers=14,
        n_heads=10,
        n_kv_heads=2,
        d_ff=1664,
        max_seq_len=2048,
        rope_theta=100000.0,
        qk_norm=True,
        tie_word_embeddings=True,
        sliding_window=None,
        loop_count=2,
        loop_start_layer=3,
        loop_end_layer=11,
        max_dynamic_loops=3,
        moe_layers=(),
        mtp_steps=1,
        enable_dynamic_scaling=True,
        transfusion_enabled=True,
        latent_channels=16,
        vae_downsample_factor=8,
        vae_base_channels=48,
        image_gen_size=256,
        latent_patch_size=2,
        shortcut_step_conditioning=True,
        edit_mask_conditioning=True,
    )


def flow_transfusion_pro(vocab_size: int = 49152) -> FlowConfig:
    """High-realism mobile flagship (~280M params, ~160MB INT4 / ~295MB INT8) Transfusion model."""
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=896,
        n_layers=20,
        n_heads=14,
        n_kv_heads=2,
        d_ff=2432,
        max_seq_len=4096,
        rope_theta=500000.0,
        qk_norm=True,
        tie_word_embeddings=True,
        sliding_window=None,
        loop_count=2,
        loop_start_layer=4,
        loop_end_layer=16,
        max_dynamic_loops=3,
        moe_layers=(4, 8, 12, 16),
        n_routed_experts=4,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=1280,
        mtp_steps=1,
        enable_dynamic_scaling=True,
        transfusion_enabled=True,
        latent_channels=16,
        vae_downsample_factor=8,
        vae_base_channels=64,
        image_gen_size=512,
        latent_patch_size=2,
        shortcut_step_conditioning=True,
        edit_mask_conditioning=True,
    )



