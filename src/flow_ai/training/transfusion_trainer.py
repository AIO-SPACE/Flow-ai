"""Two-stage from-scratch trainer for FlowAutoencoder and Unified FlowTransfusionModel."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from flow_ai.model.autoencoder import (
    AutoencoderLoss,
    PatchDiscriminator,
    compute_gan_losses,
    compute_vae_diagnostics,
)
from flow_ai.model.omni import preprocess_image
from flow_ai.model.transfusion import FlowTransfusionModel
from flow_ai.training.photo_data import (
    RealPhotoRecord,
    RealPhotoTransfusionDataset,
    TransfusionTaskSample,
)
from flow_ai.training.tokenizer import FlowTokenizer


class EMAHelper:
    """Exponential Moving Average tracker for sharper image generation weights."""

    def __init__(self, module: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone().float()
            for k, v in module.state_dict().items()
            if v.dtype.is_floating_point
        }

    @torch.no_grad()
    def update(self, module: nn.Module) -> None:
        for k, v in module.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, module: nn.Module) -> None:
        state = module.state_dict()
        for k, val in self.shadow.items():
            if k in state:
                state[k].copy_(val.to(dtype=state[k].dtype, device=state[k].device))


@dataclass
class TransfusionTrainConfig:
    """Training hyperparameters for VAE and Unified Transfusion stages."""

    vae_steps: int = 80
    vae_batch_size: int = 8
    vae_lr: float = 1e-3
    vae_gan_weight: float = 0.05
    vae_gan_start_step: int = 20

    transfusion_steps: int = 160
    transfusion_batch_size: int = 4
    transfusion_lr: float = 5e-4
    weight_decay: float = 0.02
    max_grad_norm: float = 1.0
    shortcut_prob: float = 0.25
    cfg_dropout_prob: float = 0.1
    latent_edge_weight: float = 0.12
    analysis_weight: float = 1.0
    ema_decay: float = 0.992
    device: str = "cpu"
    use_amp: bool = False
    amp_dtype: str = "float16"
    grad_checkpointing: bool = False
    seed: int = 42


def _cosine_lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.08) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))


def train_vae_stage(
    model: FlowTransfusionModel,
    records: Sequence[RealPhotoRecord],
    config: TransfusionTrainConfig,
    *,
    log_every: int = 20,
) -> dict[str, Any]:
    """Stage 1: Train FlowAutoencoder from scratch on real photographs + calibrate latent stats."""
    rng = random.Random(config.seed)
    device = config.device
    model.to(device)
    vae = model.vae
    vae.train()

    img_size = model.config.image_gen_size
    tensors = [preprocess_image(r.image, image_size=img_size).squeeze(0) for r in records]
    loss_fn = AutoencoderLoss().to(device)

    use_gan = config.vae_gan_weight > 0.0
    disc = PatchDiscriminator(base_channels=24).to(device) if use_gan else None

    opt_g = torch.optim.AdamW(vae.parameters(), lr=config.vae_lr, betas=(0.9, 0.99), weight_decay=1e-4)
    opt_d = (
        torch.optim.AdamW(disc.parameters(), lr=config.vae_lr * 0.5, betas=(0.5, 0.99), weight_decay=1e-4)
        if disc is not None
        else None
    )

    losses: list[float] = []
    warmup = max(4, config.vae_steps // 10)
    for step in range(config.vae_steps):
        mult = _cosine_lr_mult(step, config.vae_steps, warmup)
        for g in opt_g.param_groups:
            g["lr"] = config.vae_lr * mult

        batch_imgs = torch.stack(
            [tensors[rng.randrange(len(tensors))] for _ in range(config.vae_batch_size)], dim=0
        ).to(device)

        recon, mean, logvar = vae(batch_imgs, sample=True)
        rec_dict = loss_fn(recon, batch_imgs, mean, logvar)
        g_total = rec_dict["loss"]

        gan_active = disc is not None and opt_d is not None and step >= config.vae_gan_start_step
        if gan_active:
            assert disc is not None
            for p in disc.parameters():
                p.requires_grad_(False)
            g_adv = -disc(recon).mean()
            g_total = g_total + config.vae_gan_weight * g_adv

        opt_g.zero_grad(set_to_none=True)
        g_total.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), config.max_grad_norm)
        opt_g.step()

        if gan_active:
            assert disc is not None and opt_d is not None
            for p in disc.parameters():
                p.requires_grad_(True)
            d_loss, _ = compute_gan_losses(disc, batch_imgs, recon.detach())
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), config.max_grad_norm)
            opt_d.step()

        cur_loss = float(rec_dict["loss"].item())
        losses.append(cur_loss)
        if log_every > 0 and (step == 0 or (step + 1) % log_every == 0 or step == config.vae_steps - 1):
            diag = compute_vae_diagnostics(recon.detach(), batch_imgs)
            print(
                f"[VAE Stage] step {step + 1}/{config.vae_steps} | loss={cur_loss:.4f} | "
                f"psnr={diag['psnr_db']}dB | edge_mae={diag['edge_mae']}",
                flush=True,
            )

    # Calibrate latent shift/scale on up to 64 real photos
    cal_count = min(64, len(tensors))
    cal_batch = torch.stack(tensors[:cal_count], dim=0).to(device)
    vae.calibrate_latent_stats(cal_batch)

    vae.eval()
    with torch.no_grad():
        eval_recon, _, _ = vae(cal_batch[: min(16, cal_count)], sample=False)
        final_diag = compute_vae_diagnostics(eval_recon, cal_batch[: min(16, cal_count)])

    return {
        "initial_loss": round(losses[0], 4) if losses else 0.0,
        "final_loss": round(losses[-1], 4) if losses else 0.0,
        "final_diagnostics": final_diag,
    }


def _encode_prompts_padded(
    prompts: Sequence[str],
    tokenizer: FlowTokenizer,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = [tokenizer.encode(p, add_bos=True, add_eos=False) for p in prompts]
    max_len = max(len(x) for x in encoded)
    ids = torch.full((len(encoded), max_len), tokenizer.pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((len(encoded), max_len), dtype=torch.bool, device=device)
    for i, seq in enumerate(encoded):
        ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[i, : len(seq)] = True
    return ids, mask


def _collate_analysis_batch(
    samples: Sequence[TransfusionTaskSample],
    tokenizer: FlowTokenizer,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    imgs = torch.stack([s.target_image for s in samples if s.target_image is not None], dim=0).to(device)
    prompts_full: list[tuple[list[int], list[int]]] = []
    for s in samples:
        p_txt = f"<|user|>\n<|boi|><|eoi|>{s.prompt}\n<|assistant|><|answer|>"
        r_txt = f"{s.target_text}<|eos|>"
        p_ids = tokenizer.encode(p_txt, add_bos=True, add_eos=False)
        r_ids = tokenizer.encode(r_txt, add_bos=False, add_eos=False)
        prompts_full.append((p_ids, r_ids))

    max_len = max(len(p) + len(r) for p, r in prompts_full)
    xs = torch.full((len(samples), max_len - 1), tokenizer.pad_id, dtype=torch.long, device=device)
    ys = torch.full((len(samples), max_len - 1), -100, dtype=torch.long, device=device)
    pad_mask = torch.zeros((len(samples), max_len - 1), dtype=torch.long, device=device)

    for i, (p_ids, r_ids) in enumerate(prompts_full):
        full = p_ids + r_ids
        x_seq = full[:-1]
        y_seq = full[1:]
        mask_cutoff = max(0, len(p_ids) - 1)
        for j in range(mask_cutoff):
            y_seq[j] = -100
        L = len(x_seq)
        xs[i, :L] = torch.tensor(x_seq, dtype=torch.long, device=device)
        ys[i, :L] = torch.tensor(y_seq, dtype=torch.long, device=device)
        pad_mask[i, :L] = 1
    return imgs, xs, ys, pad_mask


def train_transfusion_stage(
    model: FlowTransfusionModel,
    records: Sequence[RealPhotoRecord],
    tokenizer: FlowTokenizer,
    config: TransfusionTrainConfig,
    *,
    log_every: int = 20,
) -> dict[str, Any]:
    """Stage 2: Jointly train unified Transfusion backbone across Analysis, T2I, Reference, and Editing."""
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    device = config.device
    model.to(device)

    # Freeze calibrated VAE parameters during Stage 2 so latent space stays stationary
    for p in model.vae.parameters():
        p.requires_grad_(False)
    model.vae.eval()

    if config.grad_checkpointing:
        model.transformer.set_gradient_checkpointing(True)

    train_params = [p for p in model.parameters() if p.requires_grad]
    decay_p, no_decay_p = [], []
    seen: set[int] = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2 and "embed" not in name and "lm_head" not in name:
            decay_p.append(p)
        else:
            no_decay_p.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": decay_p, "weight_decay": config.weight_decay, "lr": config.transfusion_lr},
            {"params": no_decay_p, "weight_decay": 0.0, "lr": config.transfusion_lr},
        ],
        betas=(0.9, 0.95),
    )

    dataset = RealPhotoTransfusionDataset(records, image_size=model.config.image_gen_size, seed=config.seed)
    n_recs = len(records)
    # Partition dataset indices cleanly by task bucket so every batch is homogeneous and fast
    task_buckets: dict[str, list[int]] = {
        "analysis": list(range(0, n_recs)),
        "t2i": list(range(n_recs, 2 * n_recs)),
        "reference": list(range(2 * n_recs, 3 * n_recs)),
        "edit": list(range(3 * n_recs, 4 * n_recs)),
    }
    task_cycle = ("t2i", "edit", "reference", "analysis")

    # Track EMA only on Transformer + image adapters
    ema = EMAHelper(model.transformer, decay=config.ema_decay)
    ema_adapter = EMAHelper(model.image_adapter, decay=config.ema_decay)
    ema_time = EMAHelper(model.time_embed, decay=config.ema_decay)

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    amp_dt = torch.bfloat16 if (config.amp_dtype == "bfloat16" and (not use_cuda or torch.cuda.is_bf16_supported())) else torch.float16
    use_scaler = use_cuda and config.use_amp and amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None

    boi_id = tokenizer.vocab.get("<|boi|>")
    warmup = max(8, config.transfusion_steps // 10)
    history: dict[str, list[float]] = {"analysis": [], "t2i": [], "reference": [], "edit": []}

    model.train()
    model.vae.eval()
    for step in range(config.transfusion_steps):
        mult = _cosine_lr_mult(step, config.transfusion_steps, warmup)
        for g in opt.param_groups:
            g["lr"] = config.transfusion_lr * mult

        task_name = task_cycle[step % len(task_cycle)]
        bucket = task_buckets[task_name]
        batch = [dataset[rng.choice(bucket)] for _ in range(config.transfusion_batch_size)]
        effort = ("low", "medium", "high")[step % 3]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type="cuda" if use_cuda else "cpu",
            dtype=amp_dt,
            enabled=config.use_amp and (use_cuda or amp_dt == torch.bfloat16),
        ):
            if task_name == "analysis":
                imgs, xs, ys, pad_m = _collate_analysis_batch(batch, tokenizer, device)
                out = model.forward_analysis_loss(
                    imgs,
                    xs,
                    ys,
                    image_token_id=boi_id,
                    attention_mask=pad_m,
                    effort=effort,
                )
                loss = config.analysis_weight * out["loss"]
            else:
                mode_tag = "<|edit|>" if task_name == "edit" else "<|generate|>"
                p_texts = [f"<|user|>\n{mode_tag}{s.prompt}\n<|assistant|><|boi|>" for s in batch]
                p_ids, p_mask = _encode_prompts_padded(p_texts, tokenizer, device)
                tgt_imgs = torch.stack(
                    [s.target_image for s in batch if s.target_image is not None], dim=0
                ).to(device)
                ref_imgs = (
                    torch.stack([s.ref_image for s in batch if s.ref_image is not None], dim=0).to(device)
                    if task_name == "reference"
                    else None
                )
                src_imgs = (
                    torch.stack([s.src_image for s in batch if s.src_image is not None], dim=0).to(device)
                    if task_name == "edit"
                    else None
                )
                e_masks = (
                    torch.stack([s.edit_mask for s in batch if s.edit_mask is not None], dim=0).to(device)
                    if task_name == "edit"
                    else None
                )
                out = model.forward_flow_loss(
                    tgt_imgs,
                    p_ids,
                    tokenizer=tokenizer,
                    ref_images=ref_imgs,
                    src_images=src_imgs,
                    edit_mask=e_masks,
                    prompt_mask=p_mask,
                    shortcut_prob=config.shortcut_prob,
                    cfg_dropout_prob=config.cfg_dropout_prob,
                    latent_edge_weight=config.latent_edge_weight,
                    effort=effort,
                )
                loss = out["loss"]

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(train_params, config.max_grad_norm)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, config.max_grad_norm)
            opt.step()

        ema.update(model.transformer)
        ema_adapter.update(model.image_adapter)
        ema_time.update(model.time_embed)

        val = float(loss.item())
        history[task_name].append(val)
        if log_every > 0 and (step == 0 or (step + 1) % log_every == 0 or step == config.transfusion_steps - 1):
            summary_parts = [
                f"{k}={sum(v[-5:]) / len(v[-5:]):.4f}" for k, v in history.items() if len(v) > 0
            ]
            print(
                f"[Transfusion] step {step + 1}/{config.transfusion_steps} | "
                + " | ".join(summary_parts),
                flush=True,
            )

    # Apply EMA smoothed weights directly for sharper generation
    ema.copy_to(model.transformer)
    ema_adapter.copy_to(model.image_adapter)
    ema_time.copy_to(model.time_embed)

    # Unfreeze VAE so caller can inspect/save cleanly
    for p in model.vae.parameters():
        p.requires_grad_(True)

    return {
        k: {
            "initial": round(v[0], 4) if v else None,
            "final": round(sum(v[-5:]) / len(v[-5:]), 4) if v else None,
            "steps": len(v),
        }
        for k, v in history.items()
    }
