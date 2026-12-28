"""Knowledge distillation losses and cross-width hidden-state alignment."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


class HiddenStateProjector(nn.Module):
    """Linear + RMS/Layer projection aligning student hidden size to teacher hidden size."""

    def __init__(self, student_dim: int, teacher_dim: int) -> None:
        super().__init__()
        self.proj = (
            nn.Identity()
            if student_dim == teacher_dim
            else nn.Linear(student_dim, teacher_dim, bias=False)
        )

    def forward(
        self,
        student_hidden: torch.Tensor,
        teacher_hidden: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        aligned = self.proj(student_hidden).float()
        target = teacher_hidden.detach().float()
        cos_loss = 1.0 - F.cosine_similarity(aligned, target, dim=-1)
        mse_loss = F.mse_loss(aligned, target, reduction="none").mean(dim=-1)
        combined = 0.5 * cos_loss + 0.5 * mse_loss
        if mask is not None:
            m = mask.float()
            return (combined * m).sum() / m.sum().clamp(min=1.0)
        return combined.mean()


class DistillationLoss(nn.Module):
    """Logit distillation supporting Forward KL, Reverse KL, and Skew Jensen-Shannon Divergence.

    For small student models, Reverse KL and Skew-JSD avoid mode-covering probability
    smearing and produce much sharper reasoning predictions per parameter.
    """

    def __init__(
        self,
        mode: Literal["forward_kl", "reverse_kl", "jsd"] = "jsd",
        temperature: float = 2.0,
        ce_weight: float = 0.3,
        jsd_beta: float = 0.5,
        ignore_index: int = -100,
    ) -> None:
        super().__init__()
        if mode not in ("forward_kl", "reverse_kl", "jsd"):
            raise ValueError(f"Unsupported distillation mode: {mode}")
        self.mode = mode
        self.temperature = max(1e-3, float(temperature))
        self.ce_weight = float(ce_weight)
        self.jsd_beta = float(jsd_beta)
        self.ignore_index = ignore_index

    def _kl_from_logits(
        self, student_logits: torch.Tensor, teacher_logits: torch.Tensor
    ) -> torch.Tensor:
        t = self.temperature
        s_log_p = F.log_softmax(student_logits.float() / t, dim=-1)
        t_log_p = F.log_softmax(teacher_logits.detach().float() / t, dim=-1)
        s_p = s_log_p.exp()
        t_p = t_log_p.exp()

        if self.mode == "forward_kl":
            div = (t_p * (t_log_p - s_log_p)).sum(dim=-1)
        elif self.mode == "reverse_kl":
            div = (s_p * (s_log_p - t_log_p)).sum(dim=-1)
        else:
            beta = self.jsd_beta
            mix_p = (beta * t_p + (1.0 - beta) * s_p).clamp(min=1e-8)
            mix_log_p = mix_p.log()
            div = beta * (t_p * (t_log_p - mix_log_p)).sum(dim=-1) + (1.0 - beta) * (
                s_p * (s_log_p - mix_log_p)
            ).sum(dim=-1)

        return div * (t * t)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        token_kd = self._kl_from_logits(student_logits, teacher_logits)

        if labels is not None:
            valid_mask = (labels != self.ignore_index).float()
            kd_loss = (token_kd * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
            ce_loss = F.cross_entropy(
                student_logits.reshape(-1, student_logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=self.ignore_index,
            )
            total = self.ce_weight * ce_loss + (1.0 - self.ce_weight) * kd_loss
        else:
            kd_loss = token_kd.mean()
            ce_loss = student_logits.new_zeros(())
            total = kd_loss

        return {"loss": total, "kd_loss": kd_loss, "ce_loss": ce_loss}
