"""General pretraining, SFT, and distillation trainer with WSD LR scheduling."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.distill import DistillationLoss


@dataclass
class TrainingConfig:
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    warmup_steps: int = 20
    total_steps: int = 200
    scheduler_type: str = "wsd"  # "wsd" (Warmup-Stable-Decay) or "cosine"
    wsd_decay_frac: float = 0.2
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    mtp_weight: float = 0.3
    device: str = "cpu"


class WSDScheduler:
    """Warmup-Stable-Decay (or Cosine) LR schedule for continual/mid-training efficiency."""

    def __init__(self, optimizer: torch.optim.Optimizer, config: TrainingConfig) -> None:
        self.optimizer = optimizer
        self.config = config
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
        self.step_num = 0

    def lr_multiplier(self, step: int) -> float:
        total = max(1, self.config.total_steps)
        warmup = min(self.config.warmup_steps, total)
        min_ratio = self.config.min_lr_ratio

        if step < warmup:
            return float(step + 1) / float(max(1, warmup))

        if self.config.scheduler_type == "cosine":
            progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        # WSD: Warmup -> Stable plateau -> Fast annealing decay
        decay_steps = max(1, int(total * self.config.wsd_decay_frac))
        decay_start = max(warmup, total - decay_steps)
        if step < decay_start:
            return 1.0
        progress = min(1.0, float(step - decay_start) / float(max(1, total - decay_start)))
        return min_ratio + (1.0 - min_ratio) * (1.0 - progress)

    def step(self) -> float:
        mult = self.lr_multiplier(self.step_num)
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups, strict=True):
            group["lr"] = base_lr * mult
        self.step_num += 1
        return self.optimizer.param_groups[0]["lr"]


def build_decoupled_optimizer(
    model: FlowTransformer, config: TrainingConfig
) -> torch.optim.AdamW:
    """Apply weight decay only to 2D+ weight matrices (exclude norms, biases, embeddings)."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen: set[int] = set()

    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if param.ndim >= 2 and "embed" not in name and "lm_head" not in name:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.learning_rate, betas=config.betas)


class FlowTrainer:
    """Unified trainer for pretraining, SFT, and teacher->student distillation."""

    def __init__(
        self,
        model: FlowTransformer,
        config: TrainingConfig,
        teacher: FlowTransformer | None = None,
        distill_loss_fn: DistillationLoss | None = None,
    ) -> None:
        self.model = model.to(config.device)
        self.config = config
        self.teacher = teacher.to(config.device).eval() if teacher is not None else None
        if self.teacher is not None:
            for p in self.teacher.parameters():
                p.requires_grad_(False)
        self.distill_loss_fn = distill_loss_fn or DistillationLoss()
        self.optimizer = build_decoupled_optimizer(self.model, config)
        self.scheduler = WSDScheduler(self.optimizer, config)
        self.global_step = 0

    def train_epoch(
        self,
        dataloader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        max_steps: int | None = None,
    ) -> dict[str, float]:
        self.model.train()
        total_loss = 0.0
        n_steps = 0
        accum = max(1, self.config.grad_accum_steps)
        self.optimizer.zero_grad(set_to_none=True)

        has_pending = False

        for batch_idx, (x, y) in enumerate(dataloader):
            x = x.to(self.config.device)
            y = y.to(self.config.device)

            out = self.model(x, targets=y, mtp_weight=self.config.mtp_weight)
            assert out.loss is not None
            loss = out.loss

            if self.teacher is not None:
                with torch.no_grad():
                    t_out = self.teacher(x)
                kd = self.distill_loss_fn(out.logits, t_out.logits, labels=y)
                aux = out.aux_loss if out.aux_loss is not None else x.new_zeros(())
                mtp = (
                    self.config.mtp_weight * out.mtp_loss
                    if out.mtp_loss is not None
                    else x.new_zeros(())
                )
                loss = kd["loss"] + aux + mtp

            scaled_loss = loss / float(accum)
            scaled_loss.backward()
            total_loss += float(loss.item())
            n_steps += 1
            has_pending = True

            if (batch_idx + 1) % accum == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
                has_pending = False
                if max_steps is not None and self.global_step >= max_steps:
                    break

        if has_pending and (max_steps is None or self.global_step < max_steps):
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.global_step += 1

        return {
            "avg_loss": total_loss / max(1, n_steps),
            "steps": float(n_steps),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
        }

    @torch.no_grad()
    def evaluate(
        self, dataloader: Iterable[tuple[torch.Tensor, torch.Tensor]]
    ) -> dict[str, float]:
        was_training = self.model.training
        self.model.eval()
        losses: list[float] = []
        try:
            for x, y in dataloader:
                x = x.to(self.config.device)
                y = y.to(self.config.device)
                out = self.model(x, targets=y, mtp_weight=0.0)
                if out.ce_loss is not None:
                    losses.append(float(out.ce_loss.item()))
        finally:
            self.model.train(was_training)

        mean_loss = sum(losses) / max(1, len(losses))
        return {
            "eval_loss": mean_loss,
            "perplexity": math.exp(min(20.0, mean_loss)),
        }

    def save(self, directory: str | Path) -> Path:
        return self.model.save_checkpoint(
            directory,
            extra_state={"global_step": self.global_step},
        )


def transfer_compatible_weights(
    src_model: FlowTransformer,
    dst_model: FlowTransformer,
    src_vocab: dict[str, int] | None = None,
    dst_vocab: dict[str, int] | None = None,
) -> dict[str, int]:
    """Warm-start ``dst_model`` by transferring overlapping weights/embeddings from ``src_model``."""
    src_state = src_model.state_dict()
    dst_state = dst_model.state_dict()
    transferred_tensors = 0
    transferred_tokens = 0

    with torch.no_grad():
        for name, dst_param in dst_state.items():
            if name not in src_state:
                continue
            src_param = src_state[name]
            if name == "embed_tokens.weight" and src_vocab is not None and dst_vocab is not None:
                copy_d = min(src_param.shape[1], dst_param.shape[1])
                for tok, dst_id in dst_vocab.items():
                    src_id = src_vocab.get(tok)
                    if src_id is not None and dst_id < dst_param.shape[0] and src_id < src_param.shape[0]:
                        dst_param[dst_id, :copy_d].copy_(src_param[src_id, :copy_d])
                        transferred_tokens += 1
                transferred_tensors += 1
                continue

            if src_param.ndim == dst_param.ndim:
                slices = tuple(slice(0, min(s, d)) for s, d in zip(src_param.shape, dst_param.shape, strict=True))
                dst_param[slices].copy_(src_param[slices])
                transferred_tensors += 1

        if dst_model.config.tie_word_embeddings:
            dst_model.lm_head.weight = dst_model.embed_tokens.weight

    return {
        "transferred_tensors": transferred_tensors,
        "transferred_tokens": transferred_tokens,
    }

