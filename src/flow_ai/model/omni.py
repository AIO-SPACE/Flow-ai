"""Multimodal Omni encoders (Vision + Audio) and FlowOmniModel wrapper."""

from __future__ import annotations

import math
import struct
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from flow_ai.model.config import FlowConfig
from flow_ai.model.transformer import FlowOutput, FlowTransformer


def preprocess_image(
    image: str | Path | Image.Image | torch.Tensor,
    image_size: int = 224,
) -> torch.Tensor:
    """Load and normalize an image into a ``(B, 3, image_size, image_size)`` tensor in ``[-1, 1]``."""
    if isinstance(image, (str, Path, Image.Image)):
        resample = getattr(Image, "Resampling", Image).BILINEAR
        if isinstance(image, (str, Path)):
            with Image.open(image) as im:
                resized = im.convert("RGB").resize((image_size, image_size), resample=resample)
        else:
            resized = image.convert("RGB").resize((image_size, image_size), resample=resample)
        arr = np.asarray(resized, dtype=np.float32)
        tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).unsqueeze(0)
        return tensor / 127.5 - 1.0

    if isinstance(image, torch.Tensor):
        t = image.detach().float()
        if t.ndim == 3:
            if t.shape[0] != 3 and t.shape[-1] == 3:
                t = t.permute(2, 0, 1)
            t = t.unsqueeze(0)
        elif t.ndim == 4:
            if t.shape[1] != 3 and t.shape[-1] == 3:
                t = t.permute(0, 3, 1, 2)
        else:
            raise ValueError(f"Expected 3D or 4D image tensor, got shape {tuple(image.shape)}.")

        if t.shape[-2:] != (image_size, image_size):
            t = F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=False)

        if t.max() > 1.5:
            t = t / 127.5 - 1.0
        elif t.min() >= 0.0 and t.max() <= 1.0:
            t = t * 2.0 - 1.0
        return t

    raise TypeError(f"Unsupported image input type: {type(image)!r}")


def load_wav_audio(
    path: str | Path,
    target_sample_rate: int = 16000,
) -> tuple[torch.Tensor, int]:
    """Load an uncompressed PCM WAV file as mono float32 waveform ``(1, T)`` in ``[-1, 1]``."""
    wav_path = Path(path)
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        orig_sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if n_frames == 0:
        return torch.zeros((1, 1600), dtype=torch.float32), target_sample_rate

    if sampwidth == 1:
        samples = torch.tensor(list(raw), dtype=torch.float32)
        samples = (samples - 128.0) / 128.0
    elif sampwidth == 2:
        count = len(raw) // 2
        unpacked = struct.unpack(f"<{count}h", raw[: count * 2])
        samples = torch.tensor(unpacked, dtype=torch.float32) / 32768.0
    elif sampwidth == 4:
        count = len(raw) // 4
        unpacked = struct.unpack(f"<{count}i", raw[: count * 4])
        samples = torch.tensor(unpacked, dtype=torch.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes.")

    if n_channels > 1:
        samples = samples.view(-1, n_channels).mean(dim=1)
    waveform = samples.unsqueeze(0)  # (1, T)

    if orig_sr != target_sample_rate and waveform.shape[1] > 1:
        new_len = max(1, int(round(waveform.shape[1] * target_sample_rate / orig_sr)))
        waveform = F.interpolate(
            waveform.unsqueeze(1),
            size=new_len,
            mode="linear",
            align_corners=False,
        ).squeeze(1)

    return waveform, target_sample_rate


def _build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Create a deterministic triangular Mel filterbank of shape ``(n_fft // 2 + 1, n_mels)``."""
    n_freqs = n_fft // 2 + 1
    f_min = 0.0
    f_max = sample_rate / 2.0

    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_points = torch.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_points = torch.tensor([mel_to_hz(float(m)) for m in mel_points], dtype=torch.float32)
    fft_freqs = torch.linspace(0.0, f_max, n_freqs, dtype=torch.float32)

    fb = torch.zeros((n_freqs, n_mels), dtype=torch.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up = (fft_freqs - f_left) / max(1e-6, float(f_center - f_left))
        down = (f_right - fft_freqs) / max(1e-6, float(f_right - f_center))
        fb[:, m] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb.to(device=device, dtype=dtype)


def compute_log_mel_spectrogram(
    waveform: torch.Tensor,
    sample_rate: int = 16000,
    n_mels: int = 64,
    n_fft: int = 400,
    hop_length: int = 160,
) -> torch.Tensor:
    """Compute normalized log-Mel spectrogram ``(B, n_mels, n_frames)`` from waveforms."""
    w = waveform.float()
    if w.ndim == 1:
        w = w.unsqueeze(0)
    elif w.ndim == 3 and w.shape[1] == 1:
        w = w.squeeze(1)
    if w.shape[1] < n_fft:
        w = F.pad(w, (0, n_fft - w.shape[1]))

    window = torch.hann_window(n_fft, device=w.device, dtype=w.dtype)
    spec = torch.stft(
        w,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        return_complex=True,
    )
    power = spec.abs().pow(2.0).transpose(1, 2)  # (B, n_frames, n_freqs)
    fb = _build_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        device=w.device,
        dtype=w.dtype,
    )
    mel = torch.matmul(power, fb).transpose(1, 2)  # (B, n_mels, n_frames)
    log_mel = torch.log(mel.clamp(min=1e-6))
    mean = log_mel.mean(dim=(-2, -1), keepdim=True)
    std = log_mel.std(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
    return (log_mel - mean) / std


class _EncoderBlock(nn.Module):
    """Pre-norm self-attention + GELU MLP block with LayerScale to prevent residual collapse."""

    def __init__(self, width: int, n_heads: int = 4, layer_scale_init: float = 0.25) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, n_heads, batch_first=True, bias=False)
        self.ls1 = nn.Parameter(torch.full((width,), layer_scale_init))
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * 2, bias=False),
            nn.GELU(),
            nn.Linear(width * 2, width, bias=False),
        )
        self.ls2 = nn.Parameter(torch.full((width,), layer_scale_init))
        with torch.no_grad():
            nn.init.normal_(self.attn.out_proj.weight, std=0.02)
            nn.init.normal_(self.mlp[2].weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.ls1 * attn_out
        x = x + self.ls2 * self.mlp(self.norm2(x))
        return x


class VisionPatchEncoder(nn.Module):
    """Patch-based ViT encoder projecting RGB images into LLM hidden space."""

    def __init__(
        self,
        d_model: int,
        image_size: int = 224,
        patch_size: int = 16,
        width: int | None = None,
        n_layers: int = 1,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be divisible by patch_size ({patch_size})."
            )
        self.d_model = d_model
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.n_patches = self.grid_size * self.grid_size

        enc_dim = width or min(256, max(64, d_model))
        while enc_dim % 4 != 0:
            enc_dim += 1
        self.enc_dim = enc_dim

        self.patch_embed = nn.Conv2d(3, enc_dim, kernel_size=patch_size, stride=patch_size)
        self.stem_norm = nn.LayerNorm(enc_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_patches, enc_dim) * 0.10)
        self.blocks = nn.ModuleList([_EncoderBlock(enc_dim, n_heads=4) for _ in range(n_layers)])
        self.post_norm = nn.LayerNorm(enc_dim)
        self.proj = nn.Linear(enc_dim, d_model, bias=False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, 3, H, W)`` image tensor into ``(B, n_patches, d_model)``."""
        x = self.patch_embed(pixel_values)  # (B, enc_dim, gh, gw)
        bsz, enc_dim, gh, gw = x.shape
        tokens = self.stem_norm(x.flatten(2).transpose(1, 2))  # (B, gh * gw, enc_dim)

        pos = self.pos_embed
        if tokens.shape[1] != pos.shape[1]:
            pos_2d = pos.transpose(1, 2).reshape(1, enc_dim, self.grid_size, self.grid_size)
            pos_2d = F.interpolate(pos_2d, size=(gh, gw), mode="bilinear", align_corners=False)
            pos = pos_2d.flatten(2).transpose(1, 2)
        tokens = tokens + pos

        for block in self.blocks:
            tokens = block(tokens)
        return self.proj(self.post_norm(tokens))


class AudioSpectrogramEncoder(nn.Module):
    """Convolutional + attention encoder converting audio waveforms or log-Mel features to tokens."""

    def __init__(
        self,
        d_model: int,
        n_mels: int = 64,
        sample_rate: int = 16000,
        width: int | None = None,
        n_layers: int = 1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_mels = n_mels
        self.sample_rate = sample_rate

        enc_dim = width or min(256, max(64, d_model))
        while enc_dim % 4 != 0:
            enc_dim += 1
        self.enc_dim = enc_dim

        self.conv1 = nn.Conv1d(n_mels, enc_dim, kernel_size=3, stride=2, padding=1)
        self.conv1_norm = nn.LayerNorm(enc_dim)
        self.conv2 = nn.Conv1d(enc_dim, enc_dim, kernel_size=3, stride=2, padding=1)
        self.stem_norm = nn.LayerNorm(enc_dim)
        self.blocks = nn.ModuleList([_EncoderBlock(enc_dim, n_heads=4) for _ in range(n_layers)])
        self.post_norm = nn.LayerNorm(enc_dim)
        self.proj = nn.Linear(enc_dim, d_model, bias=False)

    @staticmethod
    def _sinusoidal_pos(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
        half = dim // 2
        div = torch.exp(torch.arange(half, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(1, half)))
        angles = pos * div.unsqueeze(0)
        pe = torch.zeros((1, length, dim), device=device, dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(angles[:, : pe.shape[-1] - pe.shape[-1] // 2])
        pe[0, :, 1::2] = torch.cos(angles[:, : dim // 2])
        return pe.to(dtype=dtype)

    def forward(self, audio_input: torch.Tensor, is_mel: bool | None = None) -> torch.Tensor:
        """Encode waveform ``(B, T)`` or log-Mel ``(B, n_mels, F)`` into ``(B, T_tok, d_model)``."""
        if is_mel is True or (is_mel is None and audio_input.ndim == 3 and audio_input.shape[1] == self.n_mels):
            mel = audio_input.float()
        else:
            mel = compute_log_mel_spectrogram(
                audio_input,
                sample_rate=self.sample_rate,
                n_mels=self.n_mels,
            )

        x = F.gelu(self.conv1_norm(self.conv1(mel).transpose(1, 2))).transpose(1, 2)
        tokens = self.stem_norm(F.gelu(self.conv2(x).transpose(1, 2)))  # (B, T_tok, enc_dim)
        tokens = tokens + 0.20 * self._sinusoidal_pos(tokens.shape[1], self.enc_dim, tokens.device, tokens.dtype)

        for block in self.blocks:
            tokens = block(tokens)
        return self.proj(self.post_norm(tokens))


class FlowOmniModel(nn.Module):
    """Unified Text + Vision + Audio multimodal wrapper around ``FlowTransformer``."""

    def __init__(
        self,
        config: FlowConfig,
        *,
        vision_width: int | None = None,
        audio_width: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.transformer = FlowTransformer(config)
        enc_layers = 2 if config.d_model >= 512 else 1
        self.vision_encoder = (
            VisionPatchEncoder(
                d_model=config.d_model,
                image_size=config.vision_image_size,
                patch_size=config.vision_patch_size,
                width=vision_width,
                n_layers=enc_layers,
            )
            if config.vision_enabled
            else None
        )
        self.audio_encoder = (
            AudioSpectrogramEncoder(
                d_model=config.d_model,
                n_mels=config.audio_n_mels,
                sample_rate=config.audio_sample_rate,
                width=audio_width,
                n_layers=enc_layers,
            )
            if config.audio_enabled
            else None
        )

    def _splice_modality_tokens(
        self,
        input_ids: torch.Tensor,
        base_embeds: torch.Tensor,
        modality_embeds: torch.Tensor,
        placeholder_token_id: int | None,
        *,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Inject modality embeddings at placeholder positions or prepend cleanly, aligning optional targets."""
        bsz, seq_len, d_model = base_embeds.shape
        mod_len = modality_embeds.shape[1]

        if placeholder_token_id is None:
            merged_embeds = torch.cat([modality_embeds, base_embeds], dim=1)
            prefix_ids = torch.full(
                (bsz, mod_len),
                fill_value=-100,
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            aligned_targets: torch.Tensor | None = None
            if targets is not None:
                prefix_tgt = torch.full(
                    (bsz, mod_len),
                    fill_value=ignore_index,
                    dtype=targets.dtype,
                    device=targets.device,
                )
                aligned_targets = torch.cat([prefix_tgt, targets], dim=1)
            return merged_embeds, torch.cat([prefix_ids, input_ids], dim=1), aligned_targets

        out_embeds_list: list[torch.Tensor] = []
        out_ids_list: list[torch.Tensor] = []
        out_tgts_list: list[torch.Tensor] | None = [] if targets is not None else None
        pad_vec = self.transformer.embed_tokens(
            torch.zeros(1, dtype=torch.long, device=input_ids.device)
        )[0]

        for b in range(bsz):
            ids_row = input_ids[b]
            emb_row = base_embeds[b]
            mod_row = modality_embeds[b]
            tgt_row = targets[b] if targets is not None else None
            positions = torch.nonzero(ids_row == placeholder_token_id, as_tuple=False).flatten()

            if positions.numel() == 0:
                new_emb = torch.cat([mod_row, emb_row], dim=0)
                new_ids = torch.cat(
                    [
                        torch.full((mod_len,), -100, dtype=ids_row.dtype, device=ids_row.device),
                        ids_row,
                    ],
                    dim=0,
                )
                if tgt_row is not None and out_tgts_list is not None:
                    new_tgt = torch.cat(
                        [
                            torch.full((mod_len,), ignore_index, dtype=tgt_row.dtype, device=tgt_row.device),
                            tgt_row,
                        ],
                        dim=0,
                    )
                    out_tgts_list.append(new_tgt)
            elif positions.numel() == mod_len:
                new_emb = emb_row.clone()
                new_emb[positions] = mod_row.to(dtype=new_emb.dtype)
                new_ids = ids_row
                if tgt_row is not None and out_tgts_list is not None:
                    new_tgt = tgt_row.clone()
                    new_tgt[positions] = ignore_index
                    out_tgts_list.append(new_tgt)
            else:
                pos = int(positions[0].item())
                new_emb = torch.cat(
                    [emb_row[:pos], mod_row.to(dtype=emb_row.dtype), emb_row[pos + 1 :]],
                    dim=0,
                )
                mod_id_fill = torch.full(
                    (mod_len,),
                    placeholder_token_id,
                    dtype=ids_row.dtype,
                    device=ids_row.device,
                )
                new_ids = torch.cat([ids_row[:pos], mod_id_fill, ids_row[pos + 1 :]], dim=0)
                if tgt_row is not None and out_tgts_list is not None:
                    mod_tgt_fill = torch.full(
                        (mod_len,),
                        ignore_index,
                        dtype=tgt_row.dtype,
                        device=tgt_row.device,
                    )
                    new_tgt = torch.cat([tgt_row[:pos], mod_tgt_fill, tgt_row[pos + 1 :]], dim=0)
                    out_tgts_list.append(new_tgt)

            out_embeds_list.append(new_emb)
            out_ids_list.append(new_ids)

        max_len = max(t.shape[0] for t in out_embeds_list)
        padded_embeds = pad_vec.view(1, 1, d_model).expand(bsz, max_len, d_model).clone()
        padded_ids = torch.zeros((bsz, max_len), dtype=input_ids.dtype, device=input_ids.device)
        padded_targets = (
            torch.full((bsz, max_len), ignore_index, dtype=targets.dtype, device=targets.device)
            if targets is not None
            else None
        )
        for b in range(bsz):
            cur_len = out_embeds_list[b].shape[0]
            padded_embeds[b, :cur_len] = out_embeds_list[b]
            padded_ids[b, :cur_len] = out_ids_list[b]
            if padded_targets is not None and out_tgts_list is not None:
                padded_targets[b, :cur_len] = out_tgts_list[b]

        return padded_embeds, padded_ids, padded_targets

    def _encode_multimodal_with_targets(
        self,
        input_ids: torch.Tensor,
        *,
        images: str | Path | Image.Image | torch.Tensor | Sequence[Any] | None = None,
        audio: str | Path | torch.Tensor | Sequence[Any] | None = None,
        image_token_id: int | None = None,
        audio_token_id: int | None = None,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Build fused multimodal hidden-state inputs and optionally align targets."""
        embeds = self.transformer.embed_tokens(input_ids)
        working_ids = input_ids
        working_targets = targets
        device = embeds.device
        dtype = embeds.dtype

        if images is not None:
            if self.vision_encoder is None:
                raise ValueError("Vision inputs provided, but config.vision_enabled is False.")
            if isinstance(images, (list, tuple)):
                tensors = [preprocess_image(im, self.config.vision_image_size) for im in images]
                pixel_values = torch.cat(tensors, dim=0)
            else:
                pixel_values = preprocess_image(images, self.config.vision_image_size)
            if pixel_values.shape[0] == 1 and embeds.shape[0] > 1:
                pixel_values = pixel_values.expand(embeds.shape[0], -1, -1, -1)
            pixel_values = pixel_values.to(device=device)
            vis_tokens = self.vision_encoder(pixel_values).to(dtype=dtype)
            embeds, working_ids, working_targets = self._splice_modality_tokens(
                working_ids,
                embeds,
                vis_tokens,
                image_token_id,
                targets=working_targets,
                ignore_index=ignore_index,
            )

        if audio is not None:
            if self.audio_encoder is None:
                raise ValueError("Audio inputs provided, but config.audio_enabled is False.")
            if isinstance(audio, (str, Path)):
                wav, _ = load_wav_audio(audio, target_sample_rate=self.config.audio_sample_rate)
                audio_tensor = wav.to(device=device)
            elif isinstance(audio, (list, tuple)):
                wavs = [
                    load_wav_audio(a, target_sample_rate=self.config.audio_sample_rate)[0]
                    if isinstance(a, (str, Path))
                    else a.detach().float().view(1, -1)
                    for a in audio
                ]
                max_t = max(w.shape[1] for w in wavs)
                padded = [F.pad(w, (0, max_t - w.shape[1])) for w in wavs]
                audio_tensor = torch.cat(padded, dim=0).to(device=device)
            elif isinstance(audio, torch.Tensor):
                audio_tensor = audio.to(device=device)
                if audio_tensor.ndim == 1:
                    audio_tensor = audio_tensor.unsqueeze(0)
            else:
                raise TypeError(f"Unsupported audio input type: {type(audio)!r}")

            if audio_tensor.shape[0] == 1 and embeds.shape[0] > 1:
                expand_shape = (embeds.shape[0], *audio_tensor.shape[1:])
                audio_tensor = audio_tensor.expand(*expand_shape)
            aud_tokens = self.audio_encoder(audio_tensor).to(dtype=dtype)
            embeds, working_ids, working_targets = self._splice_modality_tokens(
                working_ids,
                embeds,
                aud_tokens,
                audio_token_id,
                targets=working_targets,
                ignore_index=ignore_index,
            )

        return embeds, working_targets

    def encode_multimodal(
        self,
        input_ids: torch.Tensor,
        *,
        images: str | Path | Image.Image | torch.Tensor | Sequence[Any] | None = None,
        audio: str | Path | torch.Tensor | Sequence[Any] | None = None,
        image_token_id: int | None = None,
        audio_token_id: int | None = None,
    ) -> torch.Tensor:
        """Build fused hidden-state inputs combining text, vision, and audio embeddings."""
        embeds, _ = self._encode_multimodal_with_targets(
            input_ids,
            images=images,
            audio=audio,
            image_token_id=image_token_id,
            audio_token_id=audio_token_id,
        )
        return embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        images: Any = None,
        audio: Any = None,
        image_token_id: int | None = None,
        audio_token_id: int | None = None,
        attention_mask: torch.Tensor | None = None,
        kv_cache: Any = None,
        start_pos: int | None = None,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
        mtp_weight: float = 0.3,
        effort: str | None = None,
    ) -> FlowOutput:
        if images is None and audio is None:
            return self.transformer(
                input_ids=input_ids,
                attention_mask=attention_mask,
                kv_cache=kv_cache,
                start_pos=start_pos,
                targets=targets,
                ignore_index=ignore_index,
                mtp_weight=mtp_weight,
                effort=effort,
            )

        inputs_embeds, aligned_targets = self._encode_multimodal_with_targets(
            input_ids,
            images=images,
            audio=audio,
            image_token_id=image_token_id,
            audio_token_id=audio_token_id,
            targets=targets,
            ignore_index=ignore_index,
        )
        return self.transformer(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
            start_pos=start_pos,
            targets=aligned_targets,
            ignore_index=ignore_index,
            mtp_weight=mtp_weight,
            effort=effort,
        )

    @torch.no_grad()
    def generate_omni(
        self,
        input_ids: torch.Tensor,
        *,
        images: Any = None,
        audio: Any = None,
        image_token_id: int | None = None,
        audio_token_id: int | None = None,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        effort: str | None = None,
    ) -> torch.Tensor:
        """Autoregressive KV-cached multimodal generation with dynamic effort control."""
        if images is None and audio is None:
            res = self.transformer.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                eos_token_id=eos_token_id,
                effort=effort,
            )
            assert isinstance(res, torch.Tensor)
            return res

        was_training = self.training
        self.eval()
        try:
            inputs_embeds = self.encode_multimodal(
                input_ids,
                images=images,
                audio=audio,
                image_token_id=image_token_id,
                audio_token_id=audio_token_id,
            )
            resolved_effort = self.transformer.resolve_auto_effort_with_probe(
                effort,
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
            )
            kv_cache = self.transformer.allocate_kv_cache(effort=resolved_effort)
            out = self.transformer.forward(
                inputs_embeds=inputs_embeds,
                kv_cache=kv_cache,
                start_pos=0,
                effort=resolved_effort,
            )

            bsz = input_ids.shape[0]
            generated = input_ids.clone()
            finished = torch.zeros(bsz, dtype=torch.bool, device=input_ids.device)
            next_logits = out.logits[:, -1, :]

            for _ in range(max_new_tokens):
                next_tok, _ = self.transformer._sample_next_token(
                    next_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    seen_tokens=generated,
                )
                if eos_token_id is not None:
                    next_tok = torch.where(
                        finished.unsqueeze(-1),
                        torch.full_like(next_tok, eos_token_id),
                        next_tok,
                    )
                    finished = finished | (next_tok.squeeze(-1) == eos_token_id)

                generated = torch.cat([generated, next_tok], dim=1)
                if eos_token_id is not None and finished.all():
                    break
                cur_pos = kv_cache.seq_len
                if cur_pos >= self.config.max_seq_len:
                    break
                step_out = self.transformer.forward(
                    next_tok,
                    kv_cache=kv_cache,
                    start_pos=cur_pos,
                    effort=resolved_effort,
                )
                next_logits = step_out.logits[:, -1, :]

            return generated
        finally:
            self.train(was_training)

    def count_parameters(self) -> dict[str, Any]:
        counts = self.transformer.count_parameters()
        vis_params = (
            sum(p.numel() for p in self.vision_encoder.parameters())
            if self.vision_encoder is not None
            else 0
        )
        aud_params = (
            sum(p.numel() for p in self.audio_encoder.parameters())
            if self.audio_encoder is not None
            else 0
        )
        counts["vision_params"] = vis_params
        counts["audio_params"] = aud_params
        counts["total_params"] = counts["total_params"] + vis_params + aud_params
        return counts

    def estimate_active_params(self, effort: str | None = "medium") -> dict[str, Any]:
        est = self.transformer.estimate_active_params(effort=effort)
        vis_params = (
            sum(p.numel() for p in self.vision_encoder.parameters())
            if self.vision_encoder is not None
            else 0
        )
        aud_params = (
            sum(p.numel() for p in self.audio_encoder.parameters())
            if self.audio_encoder is not None
            else 0
        )
        est["vision_params"] = vis_params
        est["audio_params"] = aud_params
        est["total_params"] = est["total_params"] + vis_params + aud_params
        return est

    def save_checkpoint(
        self,
        directory: str | Path,
        extra_state: dict[str, Any] | None = None,
        *,
        quantize_near_lossless: bool = False,
    ) -> Path:
        import json

        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.config.save_json(out_dir / "config.json")

        model_to_save: FlowOmniModel = self
        quant_tag: str | None = None
        if quantize_near_lossless:
            from flow_ai.model.quantize import near_lossless_quantize

            model_to_save, _ = near_lossless_quantize(self, inplace=False)
            quant_tag = "near_lossless"

        omni_meta = {
            "model_type": "flow_omni",
            "vision_width": self.vision_encoder.enc_dim if self.vision_encoder is not None else None,
            "audio_width": self.audio_encoder.enc_dim if self.audio_encoder is not None else None,
            "quantization": quant_tag,
        }
        (out_dir / "omni_meta.json").write_text(json.dumps(omni_meta, indent=2), encoding="utf-8")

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
    ) -> FlowOmniModel:
        import json

        in_dir = Path(directory)
        config = FlowConfig.load_json(in_dir / "config.json")
        meta_path = in_dir / "omni_meta.json"
        omni_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        model = cls(
            config,
            vision_width=omni_meta.get("vision_width"),
            audio_width=omni_meta.get("audio_width"),
        )
        if omni_meta.get("quantization") == "near_lossless":
            from flow_ai.model.quantize import near_lossless_quantize

            model, _ = near_lossless_quantize(model, inplace=True)

        payload = torch.load(in_dir / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(payload["model_state_dict"])
        return model
