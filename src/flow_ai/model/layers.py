"""Core neural network building blocks for Flow-AI small language models."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from flow_ai.model.config import FlowConfig


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with fp32 variance accumulation."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms * self.weight.float()).to(orig_dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE) with dynamic NTK/YaRN length scaling."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        theta: float = 10000.0,
        scaling_factor: float = 1.0,
    ) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}.")
        self.head_dim = head_dim
        self.base_max_seq_len = max_seq_len
        self.scaling_factor = max(1.0, float(scaling_factor))

        # NTK-aware base adjustment when scaling context beyond base window
        effective_theta = theta
        if self.scaling_factor > 1.0:
            effective_theta = theta * (self.scaling_factor ** (head_dim / (head_dim - 2)))

        inv_freq = 1.0 / (
            effective_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos_cached: torch.Tensor | None = None
        self._sin_cached: torch.Tensor | None = None
        self._cached_len: int = 0

    def _build_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        with torch.inference_mode(False), torch.no_grad():
            target_len = max(seq_len, self.base_max_seq_len)
            positions = torch.arange(target_len, device=device, dtype=torch.float32)
            if self.scaling_factor > 1.0:
                # YaRN-style slight attention temperature factor stored implicitly via position scaling
                positions = positions / (self.scaling_factor ** 0.1)
            freqs = torch.outer(positions, self.inv_freq.to(device))
            emb = torch.cat([freqs, freqs], dim=-1)
            self._cos_cached = emb.cos().to(dtype)
            self._sin_cached = emb.sin().to(dtype)
            self._cached_len = target_len

    def forward(
        self, seq_len: int, start_pos: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        needed = start_pos + seq_len
        if (
            self._cos_cached is None
            or self._sin_cached is None
            or self._cached_len < needed
            or self._cos_cached.device != device
            or self._cos_cached.dtype != dtype
        ):
            self._build_cache(needed, device=device, dtype=dtype)
        assert self._cos_cached is not None and self._sin_cached is not None
        return (
            self._cos_cached[start_pos : start_pos + seq_len],
            self._sin_cached[start_pos : start_pos + seq_len],
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to q, k of shape (B, H, T, D)."""
    cos_b = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, T, D)
    sin_b = sin.unsqueeze(0).unsqueeze(0)
    return (q * cos_b) + (_rotate_half(q) * sin_b), (k * cos_b) + (_rotate_half(k) * sin_b)


class KVCache:
    """Incremental Key-Value cache supporting prefix rollback for search/speculation."""

    def __init__(self, n_layers: int) -> None:
        self.keys: list[torch.Tensor | None] = [None] * n_layers
        self.values: list[torch.Tensor | None] = [None] * n_layers

    @property
    def seq_len(self) -> int:
        for k in self.keys:
            if k is not None:
                return int(k.shape[2])
        return 0

    def update(
        self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prev_k = self.keys[layer_idx]
        prev_v = self.values[layer_idx]
        if prev_k is None or prev_v is None:
            k_full, v_full = k_new, v_new
        else:
            k_full = torch.cat([prev_k, k_new], dim=2)
            v_full = torch.cat([prev_v, v_new], dim=2)
        self.keys[layer_idx] = k_full
        self.values[layer_idx] = v_full
        return k_full, v_full

    def truncate(self, new_len: int) -> None:
        """Roll back cached sequence length (useful for speculative rejection or ToT)."""
        for i in range(len(self.keys)):
            k = self.keys[i]
            v = self.values[i]
            if k is not None and v is not None and k.shape[2] > new_len:
                self.keys[i] = k[:, :, :new_len, :]
                self.values[i] = v[:, :, :new_len, :]

    def clone(self) -> KVCache:
        copied = KVCache(len(self.keys))
        copied.keys = [k.clone() if k is not None else None for k in self.keys]
        copied.values = [v.clone() if v is not None else None for v in self.values]
        return copied


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network: down(silu(gate(x)) * up(x))."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=False)
        self.up_proj = nn.Linear(d_model, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(self.dropout(hidden))


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention with QK-RMSNorm, RoPE, softcapping, and sliding window."""

    def __init__(self, config: FlowConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.kv_groups = config.kv_groups
        self.head_dim = config.head_dim
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.softcap = config.attention_logit_softcap
        self.sliding_window = config.sliding_window if config.is_sliding_layer(layer_idx) else None
        self.dropout_p = config.dropout

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.qk_norm else nn.Identity()
        self.rope = RotaryEmbedding(
            head_dim=self.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
            scaling_factor=config.rope_scaling_factor,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        cache_slot: int | None = None,
        start_pos: int = 0,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        cos, sin = self.rope(seq_len=seq_len, start_pos=start_pos, device=x.device, dtype=q.dtype)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is not None:
            slot = self.layer_idx if cache_slot is None else cache_slot
            k, v = kv_cache.update(slot, k, v)

        total_k_len = k.shape[2]
        if self.kv_groups > 1:
            k_rep = k.repeat_interleave(self.kv_groups, dim=1)
            v_rep = v.repeat_interleave(self.kv_groups, dim=1)
        else:
            k_rep, v_rep = k, v

        # Build causal + optional sliding-window + optional padding + optional Transfusion mask
        need_explicit_attn = (
            self.softcap is not None
            or self.sliding_window is not None
            or attention_mask is not None
            or attn_mask is not None
        )

        if not need_explicit_attn and start_pos == 0:
            out = F.scaled_dot_product_attention(
                q,
                k_rep,
                v_rep,
                is_causal=True,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        else:
            scores = torch.matmul(q, k_rep.transpose(-2, -1)) * self.scale
            if self.softcap is not None:
                scores = self.softcap * torch.tanh(scores / self.softcap)

            neg_inf = torch.finfo(scores.dtype).min
            if attn_mask is not None:
                mask_4d = attn_mask
                if mask_4d.ndim == 2:
                    mask_4d = mask_4d.unsqueeze(0).unsqueeze(0)
                elif mask_4d.ndim == 3:
                    mask_4d = mask_4d.unsqueeze(1)
                scores = scores.masked_fill(~mask_4d.bool(), neg_inf)
            else:
                q_pos = torch.arange(start_pos, start_pos + seq_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(total_k_len, device=x.device).unsqueeze(0)
                allowed = k_pos <= q_pos
                if self.sliding_window is not None:
                    allowed = allowed & (q_pos - k_pos < self.sliding_window)
                scores = scores.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), neg_inf)

            if attention_mask is not None:
                # attention_mask: (B, total_k_len) with 1=valid, 0=pad
                pad_mask = attention_mask[:, None, None, :total_k_len] == 0
                scores = scores.masked_fill(pad_mask, neg_inf)

            probs = F.softmax(scores.float(), dim=-1).to(q.dtype)
            if self.dropout_p > 0.0 and self.training:
                probs = F.dropout(probs, p=self.dropout_p)
            out = torch.matmul(probs, v_rep)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(out)


class SharedRoutedMoE(nn.Module):
    """Fine-grained Shared + Top-K Routed MoE with aux-loss-free load balancing.

    Inspired by DeepSeek-V3:
    - Always-active shared expert(s) hold common knowledge so routed experts specialize cleanly.
    - Dynamic bias adjustment balances expert utilization without distorting task gradients.
    """

    def __init__(self, config: FlowConfig) -> None:
        super().__init__()
        self.n_routed_experts = config.n_routed_experts
        self.n_activated = config.n_activated_experts
        self.aux_loss_coef = config.router_aux_loss_coef
        self.z_loss_coef = config.router_z_loss_coef
        self.use_aux_free = config.use_aux_free_balancing
        self.bias_update_rate = config.router_bias_update_rate

        moe_ff = config.moe_intermediate_size or max(64, config.d_ff // 2)
        self.router = nn.Linear(config.d_model, self.n_routed_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(self.n_routed_experts))

        self.experts = nn.ModuleList(
            [SwiGLU(config.d_model, moe_ff, dropout=config.dropout) for _ in range(self.n_routed_experts)]
        )
        self.shared_experts = (
            SwiGLU(config.d_model, moe_ff * config.n_shared_experts, dropout=config.dropout)
            if config.n_shared_experts > 0
            else None
        )
        self.last_expert_loads: torch.Tensor | None = None

    def forward(
        self, x: torch.Tensor, top_k_override: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, d_model = x.shape
        flat_x = x.reshape(-1, d_model)
        n_tokens = flat_x.shape[0]
        active_k = (
            max(1, min(self.n_routed_experts, int(top_k_override)))
            if top_k_override is not None
            else self.n_activated
        )

        router_logits = self.router(flat_x)  # (N, E)
        scores = torch.sigmoid(router_logits.float())
        biased_scores = scores + self.expert_bias.unsqueeze(0)

        _, topk_idx = torch.topk(biased_scores, k=active_k, dim=-1)
        topk_weights = torch.gather(scores, dim=-1, index=topk_idx)
        topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-8)
        topk_weights = topk_weights.to(x.dtype)

        routed_out = torch.zeros_like(flat_x)
        for expert_id, expert in enumerate(self.experts):
            mask = topk_idx == expert_id  # (N, K)
            token_indices, slot_indices = torch.where(mask)
            if token_indices.numel() == 0:
                continue
            selected_x = flat_x[token_indices]
            expert_out = expert(selected_x)
            weights = topk_weights[token_indices, slot_indices].unsqueeze(-1)
            routed_out.index_add_(0, token_indices, expert_out * weights)

        if self.shared_experts is not None:
            routed_out = routed_out + self.shared_experts(flat_x)

        # Track expert load and update aux-free balancing bias when training
        with torch.no_grad():
            one_hot = F.one_hot(topk_idx, num_classes=self.n_routed_experts).sum(dim=1).float()
            counts = one_hot.sum(dim=0)
            self.last_expert_loads = counts / max(1.0, float(n_tokens * active_k))
            if self.training and self.use_aux_free and n_tokens > 0:
                target_count = (n_tokens * active_k) / float(self.n_routed_experts)
                load_err = target_count - counts
                self.expert_bias.add_(self.bias_update_rate * torch.sign(load_err))

        # Auxiliary losses (z-loss + optional classic load balance loss)
        z_loss = torch.logsumexp(router_logits.float(), dim=-1).pow(2).mean()
        aux_loss = self.z_loss_coef * z_loss
        if not self.use_aux_free and self.aux_loss_coef > 0.0 and n_tokens > 0:
            probs = F.softmax(router_logits.float(), dim=-1)
            p_mean = probs.mean(dim=0)
            f_mean = one_hot.mean(dim=0) / float(active_k)
            lb_loss = self.n_routed_experts * torch.sum(p_mean * f_mean)
            aux_loss = aux_loss + self.aux_loss_coef * lb_loss

        return routed_out.view(bsz, seq_len, d_model), aux_loss


class FlowBlock(nn.Module):
    """Single FlowTransformer block (Pre-RMSNorm Attention + SwiGLU or SharedRoutedMoE)."""

    def __init__(self, config: FlowConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = config.is_moe_layer(layer_idx)
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config, layer_idx=layer_idx)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn: nn.Module = SharedRoutedMoE(config) if self.is_moe else SwiGLU(
            config.d_model, config.d_ff, dropout=config.dropout
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        cache_slot: int | None = None,
        start_pos: int = 0,
        top_k_override: int | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = x + self.attn(
            self.attn_norm(x),
            attention_mask=attention_mask,
            kv_cache=kv_cache,
            cache_slot=cache_slot,
            start_pos=start_pos,
            attn_mask=attn_mask,
        )
        ffn_in = self.ffn_norm(h)
        if self.is_moe:
            ffn_out, aux_loss = self.ffn(ffn_in, top_k_override=top_k_override)
        else:
            ffn_out = self.ffn(ffn_in)
            aux_loss = x.new_zeros((), dtype=torch.float32)
        return h + ffn_out, aux_loss


class MTPModule(nn.Module):
    """Lightweight Multi-Token Prediction step (predicts t+1+k given hidden_t and token_{t+1})."""

    def __init__(self, config: FlowConfig, step_idx: int) -> None:
        super().__init__()
        self.hidden_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.embed_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.proj = nn.Linear(config.d_model * 2, config.d_model, bias=False)
        self.block = FlowBlock(config, layer_idx=min(step_idx, config.n_layers - 1))
        # Ensure MTP block uses dense SwiGLU for low overhead
        if self.block.is_moe:
            self.block.is_moe = False
            self.block.ffn = SwiGLU(config.d_model, config.d_ff, dropout=config.dropout)

    def forward(
        self,
        prev_hidden: torch.Tensor,
        next_token_embed: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        fused = torch.cat(
            [self.hidden_norm(prev_hidden), self.embed_norm(next_token_embed)],
            dim=-1,
        )
        h = self.proj(fused)
        out, _ = self.block(h, attention_mask=attention_mask)
        return out
