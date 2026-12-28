"""Verifiable RL reasoning optimization: GRPO and Rejection Sampling Fine-Tuning (RFT)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.data import SFTExample
from flow_ai.training.tokenizer import FlowTokenizer


def compute_grpo_advantages(
    rewards: torch.Tensor, group_size: int, eps: float = 1e-6
) -> torch.Tensor:
    """Compute zero-critic Group Relative Policy Optimization (GRPO) advantages.

    Args:
        rewards: 1D tensor of shape ``(n_prompts * group_size,)``.
        group_size: Number of sampled completions per prompt.
    """
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2 for relative normalization, got {group_size}.")
    if rewards.numel() % group_size != 0:
        raise ValueError(
            f"rewards length ({rewards.numel()}) must be divisible by group_size ({group_size})."
        )
    grouped = rewards.float().view(-1, group_size)
    mean = grouped.mean(dim=-1, keepdim=True)
    std = grouped.std(dim=-1, unbiased=False, keepdim=True)
    # When std ~ 0 (all rollouts in group tied), keep advantage 0 instead of amplifying noise
    zero_var = std < eps
    normed = (grouped - mean) / std.clamp(min=eps)
    normed = torch.where(zero_var, torch.zeros_like(normed), normed)
    return normed.reshape(-1)


def grpo_loss(
    policy_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    clip_eps: float = 0.2,
    kl_coef: float = 0.04,
) -> dict[str, torch.Tensor]:
    """Compute clipped GRPO policy surrogate loss + unbiased per-token KL penalty."""
    ratio = torch.exp((policy_logprobs - old_logprobs).clamp(-10.0, 10.0))
    adv = advantages.unsqueeze(-1)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    policy_obj = torch.minimum(surr1, surr2)

    # Non-negative unbiased KL estimator: exp(ref - pi) - (ref - pi) - 1
    log_diff = (ref_logprobs - policy_logprobs).clamp(-10.0, 10.0)
    kl_div = torch.exp(log_diff) - log_diff - 1.0

    mask = response_mask.float()
    denom = mask.sum().clamp(min=1.0)
    loss_tensor = (-policy_obj + kl_coef * kl_div) * mask
    total_loss = loss_tensor.sum() / denom
    mean_kl = (kl_div * mask).sum() / denom
    mean_policy = -(policy_obj * mask).sum() / denom

    return {
        "loss": total_loss,
        "policy_loss": mean_policy,
        "kl_div": mean_kl,
    }


def gather_token_logprobs(
    model: FlowTransformer,
    sequences: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-token log-probabilities ``(B, T-1)`` for autoregressive sequences."""
    out = model(sequences[:, :-1], attention_mask=attention_mask[:, :-1] if attention_mask is not None else None)
    log_probs = F.log_softmax(out.logits.float(), dim=-1)
    target_ids = sequences[:, 1:].unsqueeze(-1)
    return torch.gather(log_probs, dim=-1, index=target_ids).squeeze(-1)


@dataclass
class GRPOConfig:
    group_size: int = 4
    max_new_tokens: int = 48
    temperature: float = 0.8
    top_p: float = 0.95
    clip_eps: float = 0.2
    kl_coef: float = 0.04
    learning_rate: float = 1e-4
    ppo_epochs: int = 2
    max_grad_norm: float = 1.0


class GRPOTrainer:
    """Trains a ``FlowTransformer`` with verifiable rewards using GRPO (no critic model)."""

    def __init__(
        self,
        policy: FlowTransformer,
        ref_policy: FlowTransformer,
        tokenizer: FlowTokenizer,
        reward_fn: Callable[[str, str], float],
        config: GRPOConfig | None = None,
    ) -> None:
        self.policy = policy
        self.ref_policy = ref_policy
        self.ref_policy.eval()
        for p in self.ref_policy.parameters():
            p.requires_grad_(False)
        self.tokenizer = tokenizer
        self.reward_fn = reward_fn
        self.config = config or GRPOConfig()
        self.optimizer = torch.optim.AdamW(self.policy.parameters(), lr=self.config.learning_rate)

    def step(self, prompts: Sequence[str]) -> dict[str, float]:
        device = next(self.policy.parameters()).device
        pad_id = self.tokenizer.pad_id
        eos_id = self.tokenizer.eos_id
        g = self.config.group_size

        all_seqs: list[list[int]] = []
        prompt_lens: list[int] = []
        rewards: list[float] = []

        self.policy.eval()
        with torch.no_grad():
            for prompt in prompts:
                p_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
                p_tensor = torch.tensor([p_ids] * g, dtype=torch.long, device=device)
                gen_ids = self.policy.generate(
                    p_tensor,
                    max_new_tokens=self.config.max_new_tokens,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    eos_token_id=eos_id,
                )
                assert isinstance(gen_ids, torch.Tensor)
                for row in gen_ids:
                    seq_list = row.tolist()
                    # Trim trailing pad/eos repetitions after first eos
                    comp_end = len(seq_list)
                    if eos_id in seq_list[len(p_ids) :]:
                        first_eos = seq_list.index(eos_id, len(p_ids))
                        comp_end = first_eos
                        seq_list = seq_list[: first_eos + 1]
                    comp_ids = [tid for tid in seq_list[len(p_ids) : comp_end] if tid != pad_id]
                    completion_text = self.tokenizer.decode(comp_ids, skip_special_tokens=False)
                    rewards.append(float(self.reward_fn(prompt, completion_text)))
                    all_seqs.append(seq_list)
                    prompt_lens.append(len(p_ids))

        max_len = max(len(s) for s in all_seqs)
        bsz = len(all_seqs)
        seq_tensor = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        resp_mask = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=device)

        for i, (seq, p_len) in enumerate(zip(all_seqs, prompt_lens, strict=True)):
            L = len(seq)
            seq_tensor[i, :L] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[i, :L] = 1
            # token j in [0, L-2] predicts seq[j+1]; completion starts at index p_len
            if L > p_len:
                resp_mask[i, max(0, p_len - 1) : L - 1] = 1.0

        reward_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
        advantages = compute_grpo_advantages(reward_tensor, group_size=g)

        with torch.no_grad():
            old_logprobs = gather_token_logprobs(self.policy, seq_tensor, attn_mask)
            ref_logprobs = gather_token_logprobs(self.ref_policy, seq_tensor, attn_mask)

        self.policy.train()
        last_metrics = {"loss": 0.0, "kl_div": 0.0}
        for _ in range(self.config.ppo_epochs):
            self.optimizer.zero_grad(set_to_none=True)
            new_logprobs = gather_token_logprobs(self.policy, seq_tensor, attn_mask)
            losses = grpo_loss(
                policy_logprobs=new_logprobs,
                old_logprobs=old_logprobs,
                ref_logprobs=ref_logprobs,
                advantages=advantages,
                response_mask=resp_mask,
                clip_eps=self.config.clip_eps,
                kl_coef=self.config.kl_coef,
            )
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.config.max_grad_norm)
            self.optimizer.step()
            last_metrics = {
                "loss": float(losses["loss"].item()),
                "kl_div": float(losses["kl_div"].item()),
            }

        return {
            "mean_reward": float(reward_tensor.mean().item()),
            "max_reward": float(reward_tensor.max().item()),
            "mean_advantage_abs": float(advantages.abs().mean().item()),
            **last_metrics,
        }


def collect_verified_traces(
    model: FlowTransformer,
    tokenizer: FlowTokenizer,
    prompts: Sequence[str],
    verifier_fn: Callable[[str, str], bool],
    n_samples: int = 4,
    max_new_tokens: int = 64,
    temperature: float = 0.7,
) -> list[SFTExample]:
    """Rejection Sampling Fine-Tuning (STaR / RFT): keep only verified positive completions."""
    device = next(model.parameters()).device
    eos_id = tokenizer.eos_id
    pad_id = tokenizer.pad_id
    accepted: list[SFTExample] = []

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for prompt in prompts:
                p_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
                p_tensor = torch.tensor([p_ids] * n_samples, dtype=torch.long, device=device)
                gen = model.generate(
                    p_tensor,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=0.95,
                    eos_token_id=eos_id,
                )
                assert isinstance(gen, torch.Tensor)
                seen_completions: set[str] = set()
                for row in gen:
                    seq = row.tolist()[len(p_ids) :]
                    if eos_id in seq:
                        seq = seq[: seq.index(eos_id)]
                    seq = [tid for tid in seq if tid != pad_id]
                    comp = tokenizer.decode(seq, skip_special_tokens=False)
                    if comp not in seen_completions and verifier_fn(prompt, comp):
                        seen_completions.add(comp)
                        accepted.append(SFTExample(prompt=prompt, response=comp))
    finally:
        model.train(was_training)

    return accepted
