"""FlowTransformer: compact, recurrent-depth, MoE + MTP small language model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from flow_ai.model.config import FlowConfig
from flow_ai.model.layers import FlowBlock, KVCache, MTPModule, RMSNorm, SharedRoutedMoE


@dataclass
class FlowOutput:
    """Structured output returned by ``FlowTransformer.forward``."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None
    ce_loss: torch.Tensor | None = None
    mtp_loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None
    hidden_states: torch.Tensor | None = None
    all_hidden_states: tuple[torch.Tensor, ...] | None = None
    kv_cache: KVCache | None = None
    resolved_effort: str | None = None
    loop_deltas: tuple[float, ...] = ()


class FlowTransformer(nn.Module):
    """Parameter-efficient causal Transformer engineered for high capability per parameter.

    Key efficiency features:
    - Tied embeddings (optional) + RMSNorm + QK-Norm + GQA + RoPE
    - Hybrid Dense SwiGLU + Fine-grained Shared+Routed MoE with aux-free load balancing
    - Optional Recurrent Depth Looping (`loop_count > 1`) multiplying effective reasoning depth
    - Optional Multi-Token Prediction (MTP) auxiliary heads for lookahead planning & drafting
    """

    def __init__(self, config: FlowConfig) -> None:
        super().__init__()
        self.config = config
        self.gradient_checkpointing: bool = False

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()

        self.layers = nn.ModuleList([FlowBlock(config, layer_idx=i) for i in range(config.n_layers)])

        # Learned step embeddings differentiate passes through weight-tied recurrent depth layers
        if config.loop_count > 1 and config.use_loop_step_embeddings:
            self.loop_step_embeds = nn.Parameter(
                torch.zeros(config.loop_count, 1, 1, config.d_model)
            )
        else:
            self.loop_step_embeds = None

        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.mtp_modules = nn.ModuleList(
            [MTPModule(config, step_idx=i) for i in range(config.mtp_steps)]
        )

        self.apply(self._init_weights)
        self._scale_residual_projections()

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Enable or disable activation checkpointing across transformer blocks during training."""
        self.gradient_checkpointing = bool(enabled)

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def _scale_residual_projections(self) -> None:
        scale = 1.0 / math.sqrt(2.0 * max(1, self.config.effective_depth))
        for block in self.layers:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=self.config.initializer_range * scale)
            if isinstance(block.ffn, SharedRoutedMoE):
                for expert in block.ffn.experts:
                    nn.init.normal_(
                        expert.down_proj.weight, mean=0.0, std=self.config.initializer_range * scale
                    )
                if block.ffn.shared_experts is not None:
                    nn.init.normal_(
                        block.ffn.shared_experts.down_proj.weight,
                        mean=0.0,
                        std=self.config.initializer_range * scale,
                    )
            else:
                nn.init.normal_(
                    block.ffn.down_proj.weight, mean=0.0, std=self.config.initializer_range * scale
                )

    def allocate_kv_cache(self, effort: str | None = None) -> KVCache:
        depth = (
            self.config.effective_depth_for(effort)
            if effort is not None
            else self.config.effective_depth
        )
        return KVCache(n_layers=depth)

    def _project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden)
        if self.config.final_logit_softcap is not None:
            cap = self.config.final_logit_softcap
            logits = cap * torch.tanh(logits / cap)
        return logits

    def resolve_effort(
        self,
        effort: str | None,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> str | None:
        if effort is None:
            return None
        normalized = effort.strip().lower()
        if normalized in ("low", "medium", "high"):
            return normalized
        if normalized == "auto":
            seq_len = 0
            if input_ids is not None:
                seq_len = int(input_ids.shape[1])
            elif inputs_embeds is not None:
                seq_len = int(inputs_embeds.shape[1])
            if inputs_embeds is not None or seq_len >= 64:
                return "high"
            if seq_len >= 16:
                return "medium"
            return "low"
        raise ValueError(
            f"Unsupported effort level {effort!r}; expected 'low', 'medium', 'high', or 'auto'."
        )

    @torch.no_grad()
    def resolve_auto_effort_with_probe(
        self,
        effort: str | None,
        input_ids: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> str | None:
        """Resolve 'auto' effort using prompt complexity and a fast low-depth uncertainty probe."""
        if effort is None:
            return None
        normalized = effort.strip().lower()
        if normalized != "auto":
            return self.resolve_effort(normalized, input_ids=input_ids, inputs_embeds=inputs_embeds)

        base_guess = self.resolve_effort("auto", input_ids=input_ids, inputs_embeds=inputs_embeds)
        if base_guess == "high":
            return "high"

        probe_out = self.forward(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            effort="low",
        )
        probs = F.softmax(probe_out.logits[:, -1, :].float(), dim=-1)
        top1_prob = float(probs.max(dim=-1).values.mean().item())
        if top1_prob < 0.45:
            return "high"
        if top1_prob < 0.72:
            return "medium"
        return base_guess

    def _execution_schedule(self, effort: str | None = None) -> list[tuple[int, int | None]]:
        """Return list of (layer_idx, loop_step_idx_or_None) for each execution step."""
        start = self.config.loop_start_layer
        end = self.config.loop_end_layer or self.config.n_layers
        loop_count = (
            self.config.resolve_effort_loops(effort)
            if effort is not None
            else self.config.loop_count
        )
        schedule: list[tuple[int, int | None]] = []
        for idx in range(start):
            schedule.append((idx, None))
        for step in range(loop_count):
            for idx in range(start, end):
                schedule.append((idx, step if loop_count > 1 else None))
        for idx in range(end, self.config.n_layers):
            schedule.append((idx, None))
        return schedule

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        kv_cache: KVCache | None = None,
        start_pos: int | None = None,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
        mtp_weight: float = 0.3,
        return_hidden_states: bool = False,
        inputs_embeds: torch.Tensor | None = None,
        effort: str | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> FlowOutput:
        if start_pos is None:
            start_pos = kv_cache.seq_len if kv_cache is not None else 0

        if inputs_embeds is not None:
            h = self.emb_dropout(inputs_embeds)
        elif input_ids is not None:
            h = self.emb_dropout(self.embed_tokens(input_ids))
        else:
            raise ValueError("Either input_ids or inputs_embeds must be provided.")

        total_aux_loss = h.new_zeros((), dtype=torch.float32)
        collected_hidden: list[torch.Tensor] | None = [] if return_hidden_states else None

        resolved_effort = self.resolve_effort(
            effort,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
        )
        schedule = self._execution_schedule(effort=resolved_effort)
        top_k_override = (
            self.config.resolve_effort_experts(resolved_effort)
            if resolved_effort is not None
            else None
        )
        prev_loop_step: int | None = None
        prev_loop_hidden: torch.Tensor | None = None
        loop_deltas: list[float] = []
        is_exporting = torch.jit.is_tracing() or (
            hasattr(torch, "compiler") and torch.compiler.is_compiling()
        )
        for exec_idx, (layer_idx, loop_step) in enumerate(schedule):
            if loop_step is not None and loop_step != prev_loop_step and layer_idx == self.config.loop_start_layer:
                if prev_loop_hidden is not None and not is_exporting:
                    delta = float(
                        (h.detach() - prev_loop_hidden).float().norm()
                        / (h.detach().float().norm() + 1e-6)
                    )
                    loop_deltas.append(delta)
                if not is_exporting:
                    prev_loop_hidden = h.detach()
                if self.loop_step_embeds is not None:
                    embed_idx = loop_step % self.loop_step_embeds.shape[0]
                    h = h + self.loop_step_embeds[embed_idx]
            prev_loop_step = loop_step

            if (
                self.gradient_checkpointing
                and self.training
                and kv_cache is None
                and torch.is_grad_enabled()
            ):
                if not h.requires_grad:
                    h = h.detach().requires_grad_(True)
                block = self.layers[layer_idx]
                h, aux_loss = torch_checkpoint(
                    lambda x, _b=block, _am=attention_mask, _am2=attn_mask, _cs=exec_idx, _sp=start_pos, _tk=top_k_override: _b(
                        x,
                        attention_mask=_am,
                        kv_cache=None,
                        cache_slot=_cs,
                        start_pos=_sp,
                        top_k_override=_tk,
                        attn_mask=_am2,
                    ),
                    h,
                    use_reentrant=False,
                )
            else:
                h, aux_loss = self.layers[layer_idx](
                    h,
                    attention_mask=attention_mask,
                    kv_cache=kv_cache,
                    cache_slot=exec_idx,
                    start_pos=start_pos,
                    top_k_override=top_k_override,
                    attn_mask=attn_mask,
                )
            total_aux_loss = total_aux_loss + aux_loss
            if collected_hidden is not None:
                collected_hidden.append(h)

        if prev_loop_hidden is not None and not is_exporting:
            delta = float(
                (h.detach() - prev_loop_hidden).float().norm()
                / (h.detach().float().norm() + 1e-6)
            )
            loop_deltas.append(delta)

        final_hidden = self.norm(h)
        logits = self._project_logits(final_hidden)

        loss: torch.Tensor | None = None
        ce_loss: torch.Tensor | None = None
        mtp_loss: torch.Tensor | None = None

        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )
            loss = ce_loss + total_aux_loss

            if self.config.mtp_steps > 0 and mtp_weight > 0.0 and targets.shape[1] > 1:
                mtp_total = h.new_zeros((), dtype=torch.float32)
                mtp_hidden = final_hidden
                valid_steps = 0
                seq_len = targets.shape[1]

                for k, mtp_mod in enumerate(self.mtp_modules):
                    shift = k + 1
                    if seq_len <= shift:
                        break
                    prev_h = mtp_hidden[:, :-1, :]
                    conditioning_tok = targets[:, k : seq_len - 1]
                    safe_tok = torch.where(
                        conditioning_tok == ignore_index,
                        torch.zeros_like(conditioning_tok),
                        conditioning_tok,
                    )
                    next_emb = self.embed_tokens(safe_tok)
                    step_mask = (
                        attention_mask[:, : prev_h.shape[1]]
                        if attention_mask is not None
                        else None
                    )
                    mtp_hidden = mtp_mod(prev_h, next_emb, attention_mask=step_mask)
                    mtp_logits = self._project_logits(self.norm(mtp_hidden))

                    step_targets = targets[:, shift:]
                    cond_invalid = conditioning_tok == ignore_index
                    masked_step_targets = torch.where(
                        cond_invalid,
                        torch.full_like(step_targets, ignore_index),
                        step_targets,
                    )
                    if (masked_step_targets != ignore_index).any():
                        step_ce = F.cross_entropy(
                            mtp_logits.reshape(-1, mtp_logits.shape[-1]),
                            masked_step_targets.reshape(-1),
                            ignore_index=ignore_index,
                        )
                        mtp_total = mtp_total + step_ce
                        valid_steps += 1

                if valid_steps > 0:
                    mtp_loss = mtp_total / float(valid_steps)
                    loss = loss + mtp_weight * mtp_loss

        return FlowOutput(
            logits=logits,
            loss=loss,
            ce_loss=ce_loss,
            mtp_loss=mtp_loss,
            aux_loss=total_aux_loss,
            hidden_states=final_hidden,
            all_hidden_states=tuple(collected_hidden) if collected_hidden is not None else None,
            kv_cache=kv_cache,
            resolved_effort=resolved_effort,
            loop_deltas=tuple(loop_deltas),
        )

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        seen_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample next token IDs `(B, 1)` and return selected token log-probs `(B, 1)`."""
        work_logits = logits.float().clone()

        if repetition_penalty != 1.0 and seen_tokens is not None:
            for b in range(work_logits.shape[0]):
                uniq = torch.unique(seen_tokens[b])
                vals = work_logits[b, uniq]
                work_logits[b, uniq] = torch.where(
                    vals < 0, vals * repetition_penalty, vals / repetition_penalty
                )

        raw_logprobs = F.log_softmax(work_logits, dim=-1)

        if temperature <= 0.0:
            next_tok = torch.argmax(work_logits, dim=-1, keepdim=True)
            chosen_lp = torch.gather(raw_logprobs, dim=-1, index=next_tok)
            return next_tok, chosen_lp

        scaled = work_logits / max(temperature, 1e-5)

        if min_p > 0.0:
            probs = F.softmax(scaled, dim=-1)
            max_prob = probs.max(dim=-1, keepdim=True).values
            scaled = scaled.masked_fill(probs < min_p * max_prob, float("-inf"))

        if top_k > 0 and top_k < scaled.shape[-1]:
            kth = torch.topk(scaled, k=top_k, dim=-1).values[..., -1:]
            scaled = scaled.masked_fill(scaled < kth, float("-inf"))

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove_mask = cum_probs > top_p
            remove_mask[..., 1:] = remove_mask[..., :-1].clone()
            remove_mask[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
            scaled = torch.zeros_like(scaled).scatter(-1, sorted_idx, sorted_logits)

        probs = F.softmax(scaled, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        chosen_lp = torch.gather(raw_logprobs, dim=-1, index=next_tok)
        return next_tok, chosen_lp

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        return_logprobs: bool = False,
        effort: str | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive KV-cached decoding with optional dynamic effort scaling."""
        was_training = self.training
        self.eval()
        try:
            bsz = input_ids.shape[0]
            resolved_effort = self.resolve_auto_effort_with_probe(effort, input_ids=input_ids)
            kv_cache = self.allocate_kv_cache(effort=resolved_effort)
            out = self.forward(
                input_ids,
                kv_cache=kv_cache,
                start_pos=0,
                effort=resolved_effort,
            )
            generated = input_ids.clone()
            token_logprobs: list[torch.Tensor] = []
            finished = torch.zeros(bsz, dtype=torch.bool, device=input_ids.device)

            next_logits = out.logits[:, -1, :]
            for _ in range(max_new_tokens):
                next_tok, chosen_lp = self._sample_next_token(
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
                token_logprobs.append(chosen_lp)

                if eos_token_id is not None and finished.all():
                    break

                cur_pos = kv_cache.seq_len
                if cur_pos >= self.config.max_seq_len:
                    break
                step_out = self.forward(
                    next_tok,
                    kv_cache=kv_cache,
                    start_pos=cur_pos,
                    effort=resolved_effort,
                )
                next_logits = step_out.logits[:, -1, :]

            if return_logprobs:
                lps = (
                    torch.cat(token_logprobs, dim=1)
                    if token_logprobs
                    else input_ids.new_empty((bsz, 0), dtype=torch.float32)
                )
                return generated, lps
            return generated
        finally:
            self.train(was_training)

    @torch.no_grad()
    def speculative_generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        eos_token_id: int | None = None,
        effort: str | None = None,
    ) -> tuple[torch.Tensor, dict[str, int]]:
        """Greedy self-speculative decoding using built-in MTP draft heads (batch=1)."""
        if input_ids.shape[0] != 1:
            raise ValueError("speculative_generate currently expects batch_size=1.")
        if self.config.mtp_steps <= 0:
            out_ids = self.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                eos_token_id=eos_token_id,
                effort=effort,
            )
            assert isinstance(out_ids, torch.Tensor)
            return out_ids, {"draft_tokens": 0, "accepted_tokens": 0}

        was_training = self.training
        self.eval()
        try:
            resolved_effort = self.resolve_auto_effort_with_probe(effort, input_ids=input_ids)
            kv_cache = self.allocate_kv_cache(effort=resolved_effort)
            out = self.forward(
                input_ids,
                kv_cache=kv_cache,
                start_pos=0,
                effort=resolved_effort,
            )
            generated = input_ids.clone()
            last_hidden = out.hidden_states[:, -1:, :]
            next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

            stats = {"draft_tokens": 0, "accepted_tokens": 0}
            produced = 0

            while produced < max_new_tokens:
                generated = torch.cat([generated, next_tok], dim=1)
                produced += 1
                if eos_token_id is not None and int(next_tok.item()) == eos_token_id:
                    break
                if produced >= max_new_tokens or kv_cache.seq_len + 1 >= self.config.max_seq_len:
                    break

                # Draft speculative continuation tokens via MTP modules
                draft_tokens: list[torch.Tensor] = []
                cur_h = last_hidden
                cur_tok = next_tok
                for mtp_mod in self.mtp_modules:
                    if produced + len(draft_tokens) >= max_new_tokens:
                        break
                    cur_h = mtp_mod(cur_h, self.embed_tokens(cur_tok))
                    draft_logits = self._project_logits(self.norm(cur_h))
                    cur_tok = torch.argmax(draft_logits[:, -1, :], dim=-1, keepdim=True)
                    draft_tokens.append(cur_tok)
                stats["draft_tokens"] += len(draft_tokens)

                # Verify [next_tok, *draft_tokens] in a single parallel forward pass
                verify_input = torch.cat([next_tok, *draft_tokens], dim=1)
                base_cache_len = kv_cache.seq_len
                verify_out = self.forward(
                    verify_input,
                    kv_cache=kv_cache,
                    start_pos=base_cache_len,
                    effort=resolved_effort,
                )

                accepted = 0
                correction_tok: torch.Tensor | None = None
                correction_hidden: torch.Tensor | None = None

                for i, d_tok in enumerate(draft_tokens):
                    target_tok = torch.argmax(verify_out.logits[:, i, :], dim=-1, keepdim=True)
                    if int(target_tok.item()) == int(d_tok.item()):
                        generated = torch.cat([generated, d_tok], dim=1)
                        produced += 1
                        accepted += 1
                        stats["accepted_tokens"] += 1
                        if eos_token_id is not None and int(d_tok.item()) == eos_token_id:
                            correction_tok = None
                            break
                    else:
                        correction_tok = target_tok
                        correction_hidden = verify_out.hidden_states[:, i : i + 1, :]
                        break
                else:
                    # All draft tokens matched! Sample bonus token from last verify position
                    last_idx = len(draft_tokens)
                    correction_tok = torch.argmax(
                        verify_out.logits[:, last_idx, :], dim=-1, keepdim=True
                    )
                    correction_hidden = verify_out.hidden_states[:, last_idx : last_idx + 1, :]

                # Roll back rejected draft positions from KV cache
                kv_cache.truncate(base_cache_len + 1 + accepted)

                if correction_tok is None or produced >= max_new_tokens:
                    break
                next_tok = correction_tok
                assert correction_hidden is not None
                last_hidden = correction_hidden

            return generated, stats
        finally:
            self.train(was_training)

    @staticmethod
    def _logical_param_count(module: nn.Module) -> int:
        seen: set[int] = set()
        total = 0
        for p in module.parameters():
            pid = id(p)
            if pid not in seen:
                seen.add(pid)
                total += p.numel()
        for sub in module.modules():
            if hasattr(sub, "qweight") and hasattr(sub, "in_features") and hasattr(sub, "out_features"):
                total += int(sub.in_features) * int(sub.out_features)
        return total

    def count_parameters(self) -> dict[str, Any]:
        """Compute exact total, non-embedding, and active-per-token parameter counts."""
        total = self._logical_param_count(self)
        emb = self.embed_tokens.weight.numel()
        if not self.config.tie_word_embeddings:
            emb += self._logical_param_count(self.lm_head)
        non_emb = total - emb

        # Compute inactive routed expert params per token
        inactive_routed = 0
        for block in self.layers:
            if isinstance(block.ffn, SharedRoutedMoE):
                n_inactive = max(0, block.ffn.n_routed_experts - block.ffn.n_activated)
                if n_inactive > 0 and len(block.ffn.experts) > 0:
                    expert_params = self._logical_param_count(block.ffn.experts[0])
                    inactive_routed += n_inactive * expert_params

        mtp_params = self._logical_param_count(self.mtp_modules)
        active_inference = total - inactive_routed - mtp_params

        return {
            "total_params": total,
            "embedding_params": emb,
            "non_embedding_params": non_emb,
            "mtp_params": mtp_params,
            "active_params_per_token": active_inference,
            "unique_layers": self.config.n_layers,
            "effective_depth": self.config.effective_depth,
            "effective_param_multiplier": round(
                self.config.effective_depth / max(1, self.config.n_layers), 2
            ),
        }

    def estimate_active_params(self, effort: str | None = "medium") -> dict[str, Any]:
        """Estimate unique and unrolled active compute parameters for a given effort level."""
        resolved = self.resolve_effort(effort) if effort is not None else None
        schedule = self._execution_schedule(effort=resolved)
        loop_count = (
            self.config.resolve_effort_loops(resolved)
            if resolved is not None
            else self.config.loop_count
        )
        top_k_override = (
            self.config.resolve_effort_experts(resolved)
            if resolved is not None
            else None
        )

        total = self._logical_param_count(self)
        emb = self.embed_tokens.weight.numel()
        if not self.config.tie_word_embeddings:
            emb += self._logical_param_count(self.lm_head)
        norm_params = self._logical_param_count(self.norm)

        inactive_routed = 0
        per_layer_active: list[int] = []
        active_top_k = self.config.n_activated_experts if self.config.moe_layers else 0
        for block in self.layers:
            block_total = self._logical_param_count(block)
            block_inactive = 0
            if isinstance(block.ffn, SharedRoutedMoE):
                used_k = (
                    min(block.ffn.n_routed_experts, top_k_override)
                    if top_k_override is not None
                    else block.ffn.n_activated
                )
                active_top_k = used_k
                n_inactive = max(0, block.ffn.n_routed_experts - used_k)
                if n_inactive > 0 and len(block.ffn.experts) > 0:
                    expert_params = self._logical_param_count(block.ffn.experts[0])
                    block_inactive = n_inactive * expert_params
            inactive_routed += block_inactive
            per_layer_active.append(block_total - block_inactive)

        mtp_params = self._logical_param_count(self.mtp_modules)
        unique_active = total - inactive_routed - mtp_params
        unrolled_layer_compute = sum(per_layer_active[layer_idx] for layer_idx, _ in schedule)
        effective_compute = emb + norm_params + unrolled_layer_compute

        return {
            "effort": resolved or "default",
            "loop_count": loop_count,
            "effective_depth": len(schedule),
            "top_k_experts": active_top_k,
            "total_params": total,
            "unique_active_params": unique_active,
            "effective_compute_params": effective_compute,
        }

    def save_checkpoint(self, directory: str | Path, extra_state: dict[str, Any] | None = None) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.config.save_json(out_dir / "config.json")
        payload: dict[str, Any] = {"model_state_dict": self.state_dict()}
        if extra_state:
            payload["extra_state"] = extra_state
        ckpt_path = out_dir / "model.pt"
        torch.save(payload, ckpt_path)
        return ckpt_path

    @classmethod
    def load_checkpoint(
        cls, directory: str | Path, map_location: str | torch.device = "cpu"
    ) -> FlowTransformer:
        in_dir = Path(directory)
        config = FlowConfig.load_json(in_dir / "config.json")
        model = cls(config)
        payload = torch.load(in_dir / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(payload["model_state_dict"])
        return model
