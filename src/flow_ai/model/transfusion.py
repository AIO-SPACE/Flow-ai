"""Unified Transfusion Transformer: one shared backbone for image analysis, generation, reference, and editing."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from flow_ai.model.autoencoder import FlowAutoencoder, _group_norm
from flow_ai.model.config import FlowConfig
from flow_ai.model.layers import RMSNorm
from flow_ai.model.omni import preprocess_image
from flow_ai.model.transformer import FlowTransformer


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a single ``[-1, 1]`` ``(3, H, W)`` or ``(1, 3, H, W)`` tensor to a PIL RGB image."""
    t = tensor.detach().float().cpu()
    if t.ndim == 4:
        t = t[0]
    arr = ((t.clamp(-1.0, 1.0) + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
    return Image.fromarray(arr.permute(1, 2, 0).numpy(), mode="RGB")


def preprocess_mask(
    mask: str | Path | Image.Image | torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """Load and normalize a spatial edit mask into ``(B, 1, height, width)`` in ``[0, 1]``."""
    if isinstance(mask, (str, Path, Image.Image)):
        resample = getattr(Image, "Resampling", Image).BILINEAR
        if isinstance(mask, (str, Path)):
            with Image.open(mask) as im:
                gray = im.convert("L").resize((width, height), resample=resample)
        else:
            gray = mask.convert("L").resize((width, height), resample=resample)
        arr = np.asarray(gray, dtype=np.float32) / 255.0
        return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).unsqueeze(0).clamp(0.0, 1.0)

    if isinstance(mask, torch.Tensor):
        m = mask.detach().float()
        if m.ndim == 2:
            m = m.unsqueeze(0).unsqueeze(0)
        elif m.ndim == 3:
            m = m.unsqueeze(1) if m.shape[0] != 1 else m.unsqueeze(0)
        elif m.ndim != 4:
            raise ValueError(f"Expected 2D/3D/4D mask tensor, got shape {tuple(mask.shape)}.")
        if m.shape[1] != 1:
            m = m.mean(dim=1, keepdim=True)
        if m.shape[-2:] != (height, width):
            m = F.interpolate(m, size=(height, width), mode="bilinear", align_corners=False)
        if m.max() > 1.5:
            m = m / 255.0
        return m.clamp(0.0, 1.0)

    raise TypeError(f"Unsupported mask input type: {type(mask)!r}")


def build_2d_sincos_pos_embed(
    height: int,
    width: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build 2D sinusoidal positional embeddings of shape ``(1, height * width, dim)``."""
    dim_h = (dim // 4) * 2
    dim_w = ((dim - dim_h) // 2) * 2

    def _sin_cos_1d(length: int, d: int) -> torch.Tensor:
        if d <= 0:
            return torch.zeros((length, 0), device=device, dtype=torch.float32)
        half = d // 2
        omega = torch.arange(half, device=device, dtype=torch.float32) / max(1, half)
        omega = 1.0 / (10000.0**omega)
        pos = torch.arange(length, device=device, dtype=torch.float32)
        out = torch.outer(pos, omega)
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

    emb_h = _sin_cos_1d(height, dim_h).unsqueeze(1).expand(height, width, dim_h)
    emb_w = _sin_cos_1d(width, dim_w).unsqueeze(0).expand(height, width, dim_w)
    emb = torch.cat([emb_h, emb_w], dim=-1).reshape(1, height * width, dim_h + dim_w)
    if emb.shape[-1] < dim:
        pad = torch.zeros((1, height * width, dim - emb.shape[-1]), device=device, dtype=torch.float32)
        emb = torch.cat([emb, pad], dim=-1)
    return emb.to(dtype=dtype)


def build_transfusion_attention_mask(
    group_ids: torch.Tensor,
    padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build Transfusion hybrid attention mask ``(B, 1, L, L)`` (True = allowed).

    - Text tokens (``group_ids == 0``) attend causally (``k <= q``).
    - Image tokens (``group_ids > 0``) attend bidirectionally within their image segment
      (``group_ids[q] == group_ids[k]``) AND causally to all earlier tokens (``k <= q``).
    """
    bsz, seq_len = group_ids.shape
    device = group_ids.device
    pos = torch.arange(seq_len, device=device)
    causal = pos.unsqueeze(0) <= pos.unsqueeze(1)  # (L, L)
    g_q = group_ids.unsqueeze(2)  # (B, L, 1)
    g_k = group_ids.unsqueeze(1)  # (B, 1, L)
    same_image = (g_q > 0) & (g_q == g_k)  # (B, L, L)
    allowed = causal.unsqueeze(0) | same_image  # (B, L, L)
    if padding_mask is not None:
        valid_k = padding_mask.bool().unsqueeze(1)  # (B, 1, L)
        allowed = allowed & valid_k
        # Keep self-attention on padded query rows so softmax never gets all -inf
        eye = torch.eye(seq_len, dtype=torch.bool, device=device).unsqueeze(0)
        allowed = allowed | eye
    return allowed.unsqueeze(1)


def _fourier_embed_scalar(val: torch.Tensor, dim: int = 64) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        torch.arange(half, device=val.device, dtype=torch.float32) * (-math.log(10000.0) / max(1, half))
    )
    args = val.float().reshape(-1, 1) * 1000.0 * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if emb.shape[-1] < dim:
        emb = F.pad(emb, (0, dim - emb.shape[-1]))
    return emb


class TimestepStepEmbedder(nn.Module):
    """Sinusoidal + MLP embedder for flow timestep ``t`` and Shortcut step size ``dt``."""

    def __init__(self, d_model: int, freq_dim: int = 64) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # Produces (shift_in, scale_in, shift_out, scale_out) for AdaLN modulation
        self.ada_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model * 4),
        )
        with torch.no_grad():
            nn.init.zeros_(self.ada_proj[1].weight)
            nn.init.zeros_(self.ada_proj[1].bias)

    def forward(
        self, t: torch.Tensor, dt: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if dt is None:
            dt = torch.zeros_like(t)
        f_t = _fourier_embed_scalar(t, dim=self.freq_dim)
        f_dt = _fourier_embed_scalar(dt, dim=self.freq_dim)
        emb = self.mlp(torch.cat([f_t, f_dt], dim=-1))
        shift_in, scale_in, shift_out, scale_out = self.ada_proj(emb).chunk(4, dim=-1)
        return emb, shift_in, scale_in, shift_out, scale_out


class ImagePatchAdapter(nn.Module):
    """Overlapping Conv stem + patchifier and unpatchify + 3x3 refine head for seam-free images."""

    def __init__(self, config: FlowConfig) -> None:
        super().__init__()
        self.config = config
        self.latent_channels = config.latent_channels
        self.patch_size = config.latent_patch_size
        self.in_channels = config.latent_channels + (1 if config.edit_mask_conditioning else 0)
        d_model = config.d_model

        stem_ch = max(32, min(128, d_model // 2))
        self.stem_conv = nn.Conv2d(self.in_channels, stem_ch, kernel_size=3, padding=1)
        self.stem_norm = _group_norm(stem_ch)
        self.patch_conv = nn.Conv2d(
            stem_ch, d_model, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.token_norm = RMSNorm(d_model, eps=config.norm_eps)
        self.pos_scale = nn.Parameter(torch.tensor(0.25))

        self.out_norm = RMSNorm(d_model, eps=config.norm_eps)
        self.out_proj = nn.Linear(
            d_model, self.latent_channels * self.patch_size * self.patch_size, bias=True
        )
        self.refine_norm = _group_norm(self.latent_channels)
        self.refine_conv = nn.Conv2d(
            self.latent_channels, self.latent_channels, kernel_size=3, padding=1
        )
        with torch.no_grad():
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
            nn.init.zeros_(self.refine_conv.weight)
            nn.init.zeros_(self.refine_conv.bias)

    def patchify(
        self,
        latents: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        t_emb: torch.Tensor | None = None,
        shift_in: torch.Tensor | None = None,
        scale_in: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, int, int]:
        """Convert latent ``(B, C, H_l, W_l)`` into ``(B, H_p * W_p, d_model)`` tokens."""
        bsz, _, h_l, w_l = latents.shape
        if self.config.edit_mask_conditioning:
            if mask is None:
                m = torch.zeros((bsz, 1, h_l, w_l), device=latents.device, dtype=latents.dtype)
            else:
                m = mask.to(device=latents.device, dtype=latents.dtype)
                if m.shape[-2:] != (h_l, w_l):
                    m = F.interpolate(m, size=(h_l, w_l), mode="bilinear", align_corners=False)
            x = torch.cat([latents, m], dim=1)
        else:
            x = latents

        h = F.silu(self.stem_norm(self.stem_conv(x)))
        patches = self.patch_conv(h)  # (B, d_model, H_p, W_p)
        _, d_model, h_p, w_p = patches.shape
        tokens = self.token_norm(patches.flatten(2).transpose(1, 2))

        pos_2d = build_2d_sincos_pos_embed(
            h_p, w_p, d_model, device=tokens.device, dtype=tokens.dtype
        )
        tokens = tokens + self.pos_scale.to(tokens.dtype) * pos_2d

        if scale_in is not None and shift_in is not None:
            tokens = tokens * (1.0 + scale_in.unsqueeze(1).to(tokens.dtype)) + shift_in.unsqueeze(1).to(
                tokens.dtype
            )
        if t_emb is not None:
            tokens = tokens + t_emb.unsqueeze(1).to(tokens.dtype)
        return tokens, h_p, w_p

    def unpatchify(
        self,
        hidden: torch.Tensor,
        h_p: int,
        w_p: int,
        *,
        shift_out: torch.Tensor | None = None,
        scale_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Convert Transformer image hidden states ``(B, H_p * W_p, d_model)`` to velocity ``(B, C, H_l, W_l)``."""
        bsz = hidden.shape[0]
        h = self.out_norm(hidden)
        if scale_out is not None and shift_out is not None:
            h = h * (1.0 + scale_out.unsqueeze(1).to(h.dtype)) + shift_out.unsqueeze(1).to(h.dtype)
        proj = self.out_proj(h)  # (B, H_p*W_p, C * p * p)
        c = self.latent_channels
        p = self.patch_size
        proj = proj.view(bsz, h_p, w_p, c, p, p)
        proj = proj.permute(0, 3, 1, 4, 2, 5).contiguous()
        raw = proj.view(bsz, c, h_p * p, w_p * p)
        return raw + self.refine_conv(F.silu(self.refine_norm(raw)))


class FlowTransfusionModel(nn.Module):
    """Single Unified Transfusion Transformer for real-photo analysis, generation, reference, and editing.

    One shared ``FlowTransformer`` backbone processes:
    - Discrete causal text tokens via ``embed_tokens`` & ``lm_head``
    - Bidirectional continuous latent image tokens via ``FlowAutoencoder`` & ``ImagePatchAdapter``
    - Joint multi-image reference & spatial-mask editing via hybrid causal/bidirectional attention
    - Fast 2-to-8-step phone inference via Rectified Flow + Shortcut step-size conditioning + KV-cached prefixes
    """

    def __init__(self, config: FlowConfig) -> None:
        super().__init__()
        self.config = config
        self.transformer = FlowTransformer(config)
        self.vae = FlowAutoencoder(
            latent_channels=config.latent_channels,
            base_channels=config.vae_base_channels,
            downsample_factor=config.vae_downsample_factor,
        )
        self.time_embed = TimestepStepEmbedder(config.d_model)
        self.image_adapter = ImagePatchAdapter(config)

    @property
    def latent_size(self) -> int:
        return self.config.image_gen_size // self.config.vae_downsample_factor

    @property
    def patch_grid_size(self) -> int:
        return self.latent_size // self.config.latent_patch_size

    @property
    def num_image_tokens(self) -> int:
        g = self.patch_grid_size
        return g * g

    def count_parameters(self) -> dict[str, Any]:
        counts = self.transformer.count_parameters()
        vae_enc_params = (
            sum(p.numel() for p in self.vae.enc_stem.parameters())
            + sum(p.numel() for p in self.vae.enc_stages.parameters())
            + sum(p.numel() for p in self.vae.enc_mid.parameters())
            + sum(p.numel() for p in self.vae.enc_norm.parameters())
            + sum(p.numel() for p in self.vae.enc_out.parameters())
        )
        vae_dec_params = sum(p.numel() for p in self.vae.parameters()) - vae_enc_params
        adapter_params = sum(p.numel() for p in self.image_adapter.parameters()) + sum(
            p.numel() for p in self.time_embed.parameters()
        )
        counts["vae_encoder_params"] = vae_enc_params
        counts["vae_decoder_params"] = vae_dec_params
        counts["transfusion_adapter_params"] = adapter_params
        counts["total_params"] = counts["total_params"] + vae_enc_params + vae_dec_params + adapter_params
        return counts

    def _encode_clean_image_tokens(
        self,
        images: torch.Tensor,
        *,
        mask_value: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode ``(B, 3, H, W)`` pixels -> normalized latents and ``t=0`` clean image tokens."""
        with torch.no_grad():
            z = self.vae.encode_normalized(images, sample=False)
        bsz, _, h_l, w_l = z.shape
        device, dtype = z.device, self.transformer.embed_tokens.weight.dtype
        zeros_t = torch.zeros(bsz, device=device, dtype=torch.float32)
        t_emb, shift_in, scale_in, _, _ = self.time_embed(zeros_t, zeros_t)
        mask = torch.full((bsz, 1, h_l, w_l), mask_value, device=device, dtype=dtype)
        tokens, _, _ = self.image_adapter.patchify(
            z.to(dtype),
            mask=mask,
            t_emb=t_emb,
            shift_in=shift_in,
            scale_in=scale_in,
        )
        return tokens, z

    def _build_condition_sequence(
        self,
        prompt_ids: torch.Tensor,
        *,
        ref_images: torch.Tensor | None = None,
        src_images: torch.Tensor | None = None,
        tokenizer: Any | None = None,
        prompt_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assemble conditioning prefix ``[ref_image?, src_image?, prompt_tokens]`` with group IDs."""
        bsz = prompt_ids.shape[0]
        device = prompt_ids.device
        dtype = self.transformer.embed_tokens.weight.dtype

        embeds_parts: list[torch.Tensor] = []
        group_parts: list[torch.Tensor] = []
        pad_parts: list[torch.Tensor] = []
        next_group_id = 1

        boi_id = tokenizer.vocab.get("<|boi|>") if tokenizer is not None else None
        eoi_id = tokenizer.vocab.get("<|eoi|>") if tokenizer is not None else None
        ref_id = tokenizer.vocab.get("<|ref|>") if tokenizer is not None else None
        edit_id = tokenizer.vocab.get("<|edit|>") if tokenizer is not None else None

        def _append_token_id(tok_id: int | None) -> None:
            if tok_id is None:
                return
            t_idx = torch.full((bsz, 1), tok_id, dtype=torch.long, device=device)
            embeds_parts.append(self.transformer.embed_tokens(t_idx))
            group_parts.append(torch.zeros((bsz, 1), dtype=torch.long, device=device))
            pad_parts.append(torch.ones((bsz, 1), dtype=torch.bool, device=device))

        if ref_images is not None:
            _append_token_id(ref_id)
            _append_token_id(boi_id)
            ref_tokens, _ = self._encode_clean_image_tokens(ref_images, mask_value=0.0)
            embeds_parts.append(ref_tokens.to(dtype))
            group_parts.append(
                torch.full((bsz, ref_tokens.shape[1]), next_group_id, dtype=torch.long, device=device)
            )
            pad_parts.append(torch.ones((bsz, ref_tokens.shape[1]), dtype=torch.bool, device=device))
            next_group_id += 1
            _append_token_id(eoi_id)

        if src_images is not None:
            _append_token_id(edit_id)
            _append_token_id(boi_id)
            src_tokens, _ = self._encode_clean_image_tokens(src_images, mask_value=0.0)
            embeds_parts.append(src_tokens.to(dtype))
            group_parts.append(
                torch.full((bsz, src_tokens.shape[1]), next_group_id, dtype=torch.long, device=device)
            )
            pad_parts.append(torch.ones((bsz, src_tokens.shape[1]), dtype=torch.bool, device=device))
            next_group_id += 1
            _append_token_id(eoi_id)

        p_embeds = self.transformer.embed_tokens(prompt_ids)
        embeds_parts.append(p_embeds)
        group_parts.append(torch.zeros_like(prompt_ids))
        if prompt_mask is None:
            pad_parts.append(torch.ones_like(prompt_ids, dtype=torch.bool))
        else:
            pad_parts.append(prompt_mask.bool())

        prefix_embeds = torch.cat(embeds_parts, dim=1)
        prefix_groups = torch.cat(group_parts, dim=1)
        prefix_pad = torch.cat(pad_parts, dim=1)
        return prefix_embeds, prefix_groups, prefix_pad

    def predict_velocity(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        dt: torch.Tensor,
        *,
        prefix_embeds: torch.Tensor | None = None,
        prefix_groups: torch.Tensor | None = None,
        prefix_pad: torch.Tensor | None = None,
        edit_mask: torch.Tensor | None = None,
        kv_cache: Any | None = None,
        effort: str | None = None,
    ) -> torch.Tensor:
        """Predict rectified-flow velocity ``v_theta(z_t, t, dt | prefix)``."""
        bsz, _, h_l, w_l = z_t.shape
        dtype = self.transformer.embed_tokens.weight.dtype
        device = z_t.device

        t_emb, shift_in, scale_in, shift_out, scale_out = self.time_embed(t, dt)
        if edit_mask is None:
            mask_in = torch.ones((bsz, 1, h_l, w_l), device=device, dtype=dtype)
        else:
            mask_in = edit_mask.to(device=device, dtype=dtype)

        img_tokens, h_p, w_p = self.image_adapter.patchify(
            z_t.to(dtype),
            mask=mask_in,
            t_emb=t_emb,
            shift_in=shift_in,
            scale_in=scale_in,
        )
        n_img = img_tokens.shape[1]

        if kv_cache is not None:
            prefix_len = kv_cache.seq_len
            if prefix_pad is not None:
                pref_valid = prefix_pad.bool().unsqueeze(1).unsqueeze(1).expand(bsz, 1, n_img, prefix_len)
            else:
                pref_valid = torch.ones((bsz, 1, n_img, prefix_len), dtype=torch.bool, device=device)
            img_bidir = torch.ones((bsz, 1, n_img, n_img), dtype=torch.bool, device=device)
            step_mask = torch.cat([pref_valid, img_bidir], dim=-1)

            out = self.transformer.forward(
                inputs_embeds=img_tokens,
                kv_cache=kv_cache,
                start_pos=prefix_len,
                effort=effort,
                attn_mask=step_mask,
            )
            assert out.hidden_states is not None
            img_hidden = out.hidden_states
        else:
            assert prefix_embeds is not None and prefix_groups is not None
            full_embeds = torch.cat([prefix_embeds, img_tokens], dim=1)
            target_group_id = prefix_groups.amax(dim=1, keepdim=True) + 1
            img_groups = target_group_id.expand(bsz, n_img)
            full_groups = torch.cat([prefix_groups, img_groups], dim=1)
            if prefix_pad is not None:
                img_pad = torch.ones((bsz, n_img), dtype=torch.bool, device=device)
                full_pad = torch.cat([prefix_pad.bool(), img_pad], dim=1)
            else:
                full_pad = None
            full_mask = build_transfusion_attention_mask(full_groups, full_pad)
            out = self.transformer.forward(
                inputs_embeds=full_embeds,
                attention_mask=full_pad.long() if full_pad is not None else None,
                attn_mask=full_mask,
                effort=effort,
            )
            assert out.hidden_states is not None
            img_hidden = out.hidden_states[:, -n_img:, :]

        return self.image_adapter.unpatchify(
            img_hidden,
            h_p,
            w_p,
            shift_out=shift_out,
            scale_out=scale_out,
        )

    def forward_analysis_loss(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        *,
        image_token_id: int | None = None,
        attention_mask: torch.Tensor | None = None,
        ignore_index: int = -100,
        effort: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Causal image-analysis SFT loss (clean image tokens + text -> caption/Q&A prediction)."""
        bsz = input_ids.shape[0]
        device = input_ids.device
        dtype = self.transformer.embed_tokens.weight.dtype

        img_tokens, _ = self._encode_clean_image_tokens(images, mask_value=0.0)
        n_img = img_tokens.shape[1]
        base_embeds = self.transformer.embed_tokens(input_ids)

        if image_token_id is None:
            merged_embeds = torch.cat([img_tokens.to(dtype), base_embeds], dim=1)
            groups = torch.cat(
                [
                    torch.ones((bsz, n_img), dtype=torch.long, device=device),
                    torch.zeros_like(input_ids),
                ],
                dim=1,
            )
            pad_mask = (
                torch.cat(
                    [
                        torch.ones((bsz, n_img), dtype=torch.long, device=device),
                        attention_mask,
                    ],
                    dim=1,
                )
                if attention_mask is not None
                else None
            )
            prefix_ign = torch.full((bsz, n_img), ignore_index, dtype=targets.dtype, device=device)
            aligned_targets = torch.cat([prefix_ign, targets], dim=1)
        else:
            out_emb: list[torch.Tensor] = []
            out_grp: list[torch.Tensor] = []
            out_tgt: list[torch.Tensor] = []
            out_pad: list[torch.Tensor] = []
            for b in range(bsz):
                pos_hits = torch.nonzero(input_ids[b] == image_token_id, as_tuple=False).flatten()
                row_pad = (
                    attention_mask[b]
                    if attention_mask is not None
                    else torch.ones_like(input_ids[b])
                )
                if pos_hits.numel() == 0:
                    out_emb.append(torch.cat([img_tokens[b].to(dtype), base_embeds[b]], dim=0))
                    out_grp.append(
                        torch.cat(
                            [
                                torch.ones((n_img,), dtype=torch.long, device=device),
                                torch.zeros_like(input_ids[b]),
                            ]
                        )
                    )
                    out_tgt.append(
                        torch.cat(
                            [
                                torch.full((n_img,), ignore_index, dtype=targets.dtype, device=device),
                                targets[b],
                            ]
                        )
                    )
                    out_pad.append(
                        torch.cat([torch.ones((n_img,), dtype=torch.long, device=device), row_pad])
                    )
                else:
                    p = int(pos_hits[0].item())
                    out_emb.append(
                        torch.cat([base_embeds[b, :p], img_tokens[b].to(dtype), base_embeds[b, p + 1 :]], dim=0)
                    )
                    out_grp.append(
                        torch.cat(
                            [
                                torch.zeros((p,), dtype=torch.long, device=device),
                                torch.ones((n_img,), dtype=torch.long, device=device),
                                torch.zeros((input_ids.shape[1] - p - 1,), dtype=torch.long, device=device),
                            ]
                        )
                    )
                    out_tgt.append(
                        torch.cat(
                            [
                                targets[b, :p],
                                torch.full((n_img,), ignore_index, dtype=targets.dtype, device=device),
                                targets[b, p + 1 :],
                            ]
                        )
                    )
                    out_pad.append(
                        torch.cat(
                            [
                                row_pad[:p],
                                torch.ones((n_img,), dtype=torch.long, device=device),
                                row_pad[p + 1 :],
                            ]
                        )
                    )

            max_l = max(t.shape[0] for t in out_emb)
            merged_embeds = torch.zeros((bsz, max_l, self.config.d_model), dtype=dtype, device=device)
            groups = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
            aligned_targets = torch.full((bsz, max_l), ignore_index, dtype=targets.dtype, device=device)
            pad_mask = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
            for b in range(bsz):
                cur = out_emb[b].shape[0]
                merged_embeds[b, :cur] = out_emb[b]
                groups[b, :cur] = out_grp[b]
                aligned_targets[b, :cur] = out_tgt[b]
                pad_mask[b, :cur] = out_pad[b]

        hybrid_mask = build_transfusion_attention_mask(groups, pad_mask)
        out = self.transformer.forward(
            inputs_embeds=merged_embeds,
            attention_mask=pad_mask,
            attn_mask=hybrid_mask,
            targets=aligned_targets,
            ignore_index=ignore_index,
            mtp_weight=0.0,
            effort=effort,
        )
        assert out.loss is not None
        return {"loss": out.loss, "logits": out.logits}

    def forward_flow_loss(
        self,
        target_images: torch.Tensor,
        prompt_ids: torch.Tensor,
        *,
        tokenizer: Any | None = None,
        ref_images: torch.Tensor | None = None,
        src_images: torch.Tensor | None = None,
        edit_mask: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        shortcut_prob: float = 0.25,
        cfg_dropout_prob: float = 0.1,
        latent_edge_weight: float = 0.1,
        effort: str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute Rectified Flow + Shortcut Self-Consistency + Latent Gradient loss."""
        bsz = target_images.shape[0]
        device = target_images.device

        with torch.no_grad():
            z_1 = self.vae.encode_normalized(target_images, sample=False)
        noise = torch.randn_like(z_1)

        # Classifier-free guidance dropout on prompt (and optional reference image)
        active_prompt_ids = prompt_ids
        active_prompt_mask = prompt_mask
        drop_mask: torch.Tensor | None = None
        if cfg_dropout_prob > 0.0 and self.training and tokenizer is not None:
            drop_mask = torch.rand(bsz, device=device) < cfg_dropout_prob
            if drop_mask.any():
                active_prompt_ids = prompt_ids.clone()
                active_prompt_ids[drop_mask] = tokenizer.pad_id
                if active_prompt_mask is None:
                    active_prompt_mask = torch.ones_like(prompt_ids, dtype=torch.bool)
                else:
                    active_prompt_mask = active_prompt_mask.clone().bool()
                active_prompt_mask[drop_mask] = False
                active_prompt_mask[drop_mask, 0] = True

        prefix_embeds, prefix_groups, prefix_pad = self._build_condition_sequence(
            active_prompt_ids,
            ref_images=ref_images,
            src_images=src_images,
            tokenizer=tokenizer,
            prompt_mask=active_prompt_mask,
        )
        if drop_mask is not None and drop_mask.any() and ref_images is not None:
            prefix_pad = prefix_pad.clone()
            # Drop reference tokens (group_id == 1) on unconditional CFG samples while keeping >=1 valid token
            is_ref_tok = prefix_groups == 1
            prefix_pad[drop_mask] = prefix_pad[drop_mask] & (~is_ref_tok[drop_mask])
            prefix_pad[drop_mask, 0] = True

        # Logit-normal timestep sampling focuses capacity on mid-noise structure/texture formation
        u = torch.randn(bsz, device=device)
        t = torch.sigmoid(u).clamp(0.02, 0.999)
        dt = torch.zeros_like(t)

        # Optional Shortcut self-consistency batch slice
        n_shortcut = 0
        if self.config.shortcut_step_conditioning and shortcut_prob > 0.0 and bsz >= 2:
            n_shortcut = max(1, int(round(bsz * shortcut_prob)))
            n_shortcut = min(n_shortcut, bsz - 1)
            # Sample dyadic step sizes dt in {1/8, 1/4, 1/2} and t >= dt
            choices = torch.tensor([0.125, 0.25, 0.5], device=device)
            sc_idx = torch.randint(0, len(choices), (n_shortcut,), device=device)
            sc_dt = choices[sc_idx]
            sc_t = sc_dt + torch.rand(n_shortcut, device=device) * (1.0 - sc_dt)
            t[-n_shortcut:] = sc_t
            dt[-n_shortcut:] = sc_dt

        t_4d = t.view(bsz, 1, 1, 1).to(z_1.dtype)
        z_t = (1.0 - t_4d) * z_1 + t_4d * noise
        v_target = noise - z_1

        if edit_mask is not None:
            m_lat = preprocess_mask(edit_mask, z_1.shape[-2], z_1.shape[-1]).to(device, z_1.dtype)
        else:
            m_lat = None

        v_pred = self.predict_velocity(
            z_t,
            t,
            dt,
            prefix_embeds=prefix_embeds,
            prefix_groups=prefix_groups,
            prefix_pad=prefix_pad,
            edit_mask=m_lat,
            effort=effort,
        )

        # Standard Flow Matching target on [0 : bsz - n_shortcut]
        n_fm = bsz - n_shortcut
        fm_pred = v_pred[:n_fm].float()
        fm_tgt = v_target[:n_fm].float()
        fm_loss = F.mse_loss(fm_pred, fm_tgt) + 0.1 * F.smooth_l1_loss(fm_pred, fm_tgt, beta=0.2)

        # Clean-latent gradient preservation loss (sharpens spatial structure)
        edge_loss = z_1.new_zeros((), dtype=torch.float32)
        if latent_edge_weight > 0.0:
            z1_hat = z_t[:n_fm].float() - t_4d[:n_fm].float() * fm_pred
            z1_gt = z_1[:n_fm].float()
            dx_hat = z1_hat[:, :, :, 1:] - z1_hat[:, :, :, :-1]
            dx_gt = z1_gt[:, :, :, 1:] - z1_gt[:, :, :, :-1]
            dy_hat = z1_hat[:, :, 1:, :] - z1_hat[:, :, :-1, :]
            dy_gt = z1_gt[:, :, 1:, :] - z1_gt[:, :, :-1, :]
            edge_loss = 0.5 * (F.l1_loss(dx_hat, dx_gt) + F.l1_loss(dy_hat, dy_gt))

        sc_loss = z_1.new_zeros((), dtype=torch.float32)
        if n_shortcut > 0:
            with torch.no_grad():
                sc_slice = slice(n_fm, bsz)
                half_dt = 0.5 * dt[sc_slice]
                t_start = t[sc_slice]
                z_start = z_t[sc_slice]
                m_sub = m_lat[sc_slice] if m_lat is not None else None
                pe_sub = prefix_embeds[sc_slice].detach()
                pg_sub = prefix_groups[sc_slice]
                pp_sub = prefix_pad[sc_slice]

                v1 = self.predict_velocity(
                    z_start,
                    t_start,
                    half_dt,
                    prefix_embeds=pe_sub,
                    prefix_groups=pg_sub,
                    prefix_pad=pp_sub,
                    edit_mask=m_sub,
                    effort=effort,
                )
                z_mid = z_start - half_dt.view(-1, 1, 1, 1).to(z_start.dtype) * v1
                v2 = self.predict_velocity(
                    z_mid,
                    (t_start - half_dt).clamp(min=0.0),
                    half_dt,
                    prefix_embeds=pe_sub,
                    prefix_groups=pg_sub,
                    prefix_pad=pp_sub,
                    edit_mask=m_sub,
                    effort=effort,
                )
                v_sc_target = 0.5 * (v1 + v2)
            sc_loss = F.mse_loss(v_pred[sc_slice].float(), v_sc_target.float())

        total = fm_loss + latent_edge_weight * edge_loss + 0.5 * sc_loss
        return {
            "loss": total,
            "flow_loss": fm_loss,
            "shortcut_loss": sc_loss,
            "edge_loss": edge_loss,
        }

    @torch.no_grad()
    def analyze_image(
        self,
        tokenizer: Any,
        image: str | Path | Image.Image | torch.Tensor,
        prompt: str = "Analyze and describe this photograph in detail.",
        *,
        max_new_tokens: int = 96,
        temperature: float = 0.0,
        repetition_penalty: float = 1.15,
        effort: str | None = "medium",
        system_prompt: str = "Flow-AI unified photo analyzer and generator.",
    ) -> str:
        """Analyze an input photograph using the shared Transfusion backbone + KV cache."""
        was_training = self.training
        self.eval()
        try:
            device = self.transformer.embed_tokens.weight.device
            dtype = self.transformer.embed_tokens.weight.dtype
            px = preprocess_image(image, image_size=self.config.image_gen_size).to(device)
            img_tokens, _ = self._encode_clean_image_tokens(px, mask_value=0.0)
            n_img = img_tokens.shape[1]

            eff_tag = {
                "low": "<|effort_low|>",
                "medium": "<|effort_medium|>",
                "high": "<|effort_high|>",
            }.get((effort or "medium").lower(), "<|effort_medium|>")
            pre_text = f"<|system|>\n{system_prompt}\n\n<|user|>\n{eff_tag}<|boi|>"
            post_text = f"<|eoi|>{prompt}\n<|assistant|><|answer|>"
            pre_ids = torch.tensor([tokenizer.encode(pre_text, add_bos=True)], dtype=torch.long, device=device)
            post_ids = torch.tensor([tokenizer.encode(post_text, add_bos=False)], dtype=torch.long, device=device)

            pre_emb = self.transformer.embed_tokens(pre_ids)
            post_emb = self.transformer.embed_tokens(post_ids)
            full_emb = torch.cat([pre_emb, img_tokens.to(dtype), post_emb], dim=1)
            groups = torch.cat(
                [
                    torch.zeros_like(pre_ids),
                    torch.ones((1, n_img), dtype=torch.long, device=device),
                    torch.zeros_like(post_ids),
                ],
                dim=1,
            )
            attn_mask = build_transfusion_attention_mask(groups)

            resolved = self.transformer.resolve_effort(effort)
            kv_cache = self.transformer.allocate_kv_cache(effort=resolved)
            out = self.transformer.forward(
                inputs_embeds=full_emb,
                kv_cache=kv_cache,
                start_pos=0,
                effort=resolved,
                attn_mask=attn_mask,
            )

            gen_ids: list[int] = []
            next_logits = out.logits[:, -1, :]
            eos_id = tokenizer.eos_id
            for _ in range(max_new_tokens):
                next_tok, _ = self.transformer._sample_next_token(
                    next_logits,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                    seen_tokens=torch.tensor([gen_ids], dtype=torch.long, device=device) if gen_ids else None,
                )
                tid = int(next_tok.item())
                if tid == eos_id:
                    break
                gen_ids.append(tid)
                cur_pos = kv_cache.seq_len
                if cur_pos >= self.config.max_seq_len:
                    break
                step_out = self.transformer.forward(
                    next_tok,
                    kv_cache=kv_cache,
                    start_pos=cur_pos,
                    effort=resolved,
                )
                next_logits = step_out.logits[:, -1, :]
            return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        finally:
            self.train(was_training)

    @torch.no_grad()
    def _sample_flow(
        self,
        tokenizer: Any,
        prompt: str,
        *,
        ref_images: torch.Tensor | None = None,
        src_images: torch.Tensor | None = None,
        edit_mask: torch.Tensor | None = None,
        steps: int | None = None,
        guidance_scale: float = 2.5,
        strength: float = 1.0,
        effort: str | None = "medium",
        seed: int | None = None,
        return_pil: bool = True,
    ) -> Image.Image | torch.Tensor:
        was_training = self.training
        self.eval()
        try:
            device = self.transformer.embed_tokens.weight.device
            dtype = self.transformer.embed_tokens.weight.dtype
            resolved = self.transformer.resolve_effort(effort)
            if steps is None:
                steps = {"low": 2, "medium": 4, "high": 8}.get(resolved or "medium", 4)
            steps = max(1, int(steps))

            mode_tag = "<|edit|>" if src_images is not None else "<|generate|>"
            boi_text = f"<|user|>\n{mode_tag}{prompt}\n<|assistant|><|boi|>"
            prompt_ids = torch.tensor(
                [tokenizer.encode(boi_text, add_bos=True)], dtype=torch.long, device=device
            )
            cond_embeds, cond_groups, cond_pad = self._build_condition_sequence(
                prompt_ids,
                ref_images=ref_images,
                src_images=src_images,
                tokenizer=tokenizer,
            )

            use_cfg = guidance_scale > 1.0
            if use_cfg:
                uncond_ids = torch.tensor(
                    [tokenizer.encode("<|user|>\n<|assistant|><|boi|>", add_bos=True)],
                    dtype=torch.long,
                    device=device,
                )
                uncond_embeds, uncond_groups, uncond_pad = self._build_condition_sequence(
                    uncond_ids,
                    ref_images=None,
                    src_images=src_images,
                    tokenizer=tokenizer,
                )
                # Pad shorter prefix on the left (or right with pad_mask=False) to match lengths
                max_p = max(cond_embeds.shape[1], uncond_embeds.shape[1])
                if cond_embeds.shape[1] < max_p:
                    pad_n = max_p - cond_embeds.shape[1]
                    cond_embeds = F.pad(cond_embeds, (0, 0, 0, pad_n))
                    cond_groups = F.pad(cond_groups, (0, pad_n))
                    cond_pad = F.pad(cond_pad, (0, pad_n))
                if uncond_embeds.shape[1] < max_p:
                    pad_n = max_p - uncond_embeds.shape[1]
                    uncond_embeds = F.pad(uncond_embeds, (0, 0, 0, pad_n))
                    uncond_groups = F.pad(uncond_groups, (0, pad_n))
                    uncond_pad = F.pad(uncond_pad, (0, pad_n))

                pref_embeds = torch.cat([cond_embeds, uncond_embeds], dim=0)
                pref_groups = torch.cat([cond_groups, uncond_groups], dim=0)
                pref_pad = torch.cat([cond_pad, uncond_pad], dim=0)
            else:
                pref_embeds, pref_groups, pref_pad = cond_embeds, cond_groups, cond_pad

            # Prefill prefix KV cache ONCE across all denoising steps
            pref_mask = build_transfusion_attention_mask(pref_groups, pref_pad)
            kv_cache = self.transformer.allocate_kv_cache(effort=resolved)
            _ = self.transformer.forward(
                inputs_embeds=pref_embeds,
                attention_mask=pref_pad.long(),
                attn_mask=pref_mask,
                kv_cache=kv_cache,
                start_pos=0,
                effort=resolved,
            )
            prefix_len = kv_cache.seq_len

            h_l = self.latent_size
            w_l = self.latent_size
            gen = torch.Generator(device=device)
            if seed is not None:
                gen.manual_seed(int(seed))
            noise = torch.randn(
                (1, self.config.latent_channels, h_l, w_l),
                generator=gen,
                device=device,
                dtype=torch.float32,
            )

            z_src: torch.Tensor | None = None
            if src_images is not None:
                z_src = self.vae.encode_normalized(src_images, sample=False).float()

            m_lat: torch.Tensor | None = None
            if edit_mask is not None:
                m_lat = preprocess_mask(edit_mask, h_l, w_l).to(device=device, dtype=torch.float32)

            start_t = float(min(1.0, max(0.05, strength)))
            if z_src is not None and start_t < 1.0:
                z_t = (1.0 - start_t) * z_src + start_t * noise
            else:
                z_t = noise

            t_schedule = torch.linspace(start_t, 0.0, steps + 1, device=device)
            for idx in range(steps):
                t_cur = float(t_schedule[idx].item())
                t_next = float(t_schedule[idx + 1].item())
                dt_val = t_cur - t_next

                kv_cache.truncate(prefix_len)
                z_in = torch.cat([z_t, z_t], dim=0) if use_cfg else z_t
                t_tensor = torch.full((z_in.shape[0],), t_cur, device=device, dtype=torch.float32)
                dt_tensor = torch.full((z_in.shape[0],), dt_val, device=device, dtype=torch.float32)
                m_in = (
                    (torch.cat([m_lat, m_lat], dim=0) if use_cfg else m_lat)
                    if m_lat is not None
                    else None
                )

                v_pred = self.predict_velocity(
                    z_in.to(dtype),
                    t_tensor,
                    dt_tensor,
                    prefix_pad=pref_pad,
                    edit_mask=m_in,
                    kv_cache=kv_cache,
                    effort=resolved,
                ).float()

                if use_cfg:
                    v_cond, v_uncond = v_pred.chunk(2, dim=0)
                    v_step = v_uncond + guidance_scale * (v_cond - v_uncond)
                else:
                    v_step = v_pred

                z_t = z_t - dt_val * v_step

                # Pixel/latent-locked editing outside mask
                if z_src is not None and m_lat is not None:
                    z_keep = (1.0 - t_next) * z_src + t_next * noise if t_next > 0.0 else z_src
                    z_t = m_lat * z_t + (1.0 - m_lat) * z_keep

            px_out = self.vae.decode_normalized(z_t.float()).clamp(-1.0, 1.0)
            return tensor_to_pil(px_out) if return_pil else px_out
        finally:
            self.train(was_training)

    @torch.no_grad()
    def generate_image(
        self,
        tokenizer: Any,
        prompt: str,
        *,
        reference_image: str | Path | Image.Image | torch.Tensor | None = None,
        steps: int | None = None,
        guidance_scale: float = 2.5,
        effort: str | None = "medium",
        seed: int | None = None,
        return_pil: bool = True,
    ) -> Image.Image | torch.Tensor:
        """Generate a photograph from text and optional subject/style reference image."""
        device = self.transformer.embed_tokens.weight.device
        ref_t = (
            preprocess_image(reference_image, image_size=self.config.image_gen_size).to(device)
            if reference_image is not None
            else None
        )
        return self._sample_flow(
            tokenizer,
            prompt,
            ref_images=ref_t,
            src_images=None,
            edit_mask=None,
            steps=steps,
            guidance_scale=guidance_scale,
            strength=1.0,
            effort=effort,
            seed=seed,
            return_pil=return_pil,
        )

    @torch.no_grad()
    def edit_image(
        self,
        tokenizer: Any,
        source_image: str | Path | Image.Image | torch.Tensor,
        prompt: str,
        *,
        mask: str | Path | Image.Image | torch.Tensor | None = None,
        reference_image: str | Path | Image.Image | torch.Tensor | None = None,
        steps: int | None = None,
        guidance_scale: float = 2.5,
        strength: float = 0.85,
        effort: str | None = "medium",
        seed: int | None = None,
        return_pil: bool = True,
    ) -> Image.Image | torch.Tensor:
        """Edit an existing photograph using text instruction, optional spatial mask, and optional reference."""
        device = self.transformer.embed_tokens.weight.device
        src_t = preprocess_image(source_image, image_size=self.config.image_gen_size).to(device)
        ref_t = (
            preprocess_image(reference_image, image_size=self.config.image_gen_size).to(device)
            if reference_image is not None
            else None
        )
        mask_t: torch.Tensor | None = None
        if mask is not None:
            mask_t = preprocess_mask(mask, self.latent_size, self.latent_size).to(device)
        return self._sample_flow(
            tokenizer,
            prompt,
            ref_images=ref_t,
            src_images=src_t,
            edit_mask=mask_t,
            steps=steps,
            guidance_scale=guidance_scale,
            strength=1.0 if mask_t is not None else strength,
            effort=effort,
            seed=seed,
            return_pil=return_pil,
        )

    def save_checkpoint(
        self,
        directory: str | Path,
        extra_state: dict[str, Any] | None = None,
        *,
        quantize_near_lossless: bool = False,
    ) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.config.save_json(out_dir / "config.json")

        model_to_save: FlowTransfusionModel = self
        quant_tag: str | None = None
        if quantize_near_lossless:
            from flow_ai.model.quantize import near_lossless_quantize

            model_to_save, _ = near_lossless_quantize(self, inplace=False)
            quant_tag = "near_lossless"

        meta = {
            "model_type": "flow_transfusion",
            "quantization": quant_tag,
        }
        (out_dir / "transfusion_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        payload: dict[str, Any] = {"model_state_dict": model_to_save.state_dict()}
        if extra_state:
            payload["extra_state"] = extra_state
        ckpt_path = out_dir / "model.pt"
        torch.save(payload, ckpt_path)
        return ckpt_path

    @classmethod
    def load_checkpoint(
        cls,
        directory: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> FlowTransfusionModel:
        in_dir = Path(directory)
        config = FlowConfig.load_json(in_dir / "config.json")
        meta_path = in_dir / "transfusion_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        model = cls(config)
        if meta.get("quantization") == "near_lossless":
            from flow_ai.model.quantize import near_lossless_quantize

            model, _ = near_lossless_quantize(model, inplace=True)
        payload = torch.load(in_dir / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(payload["model_state_dict"])
        return model
