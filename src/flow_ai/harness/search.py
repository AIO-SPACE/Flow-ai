"""Test-time compute scaling: Best-of-N, Self-Consistency, Tree-of-Thought, and Adaptive Routing."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from flow_ai.harness.backend import GenerationResult, ModelBackend
from flow_ai.harness.tools import ToolRegistry
from flow_ai.harness.verifier import (
    MathVerifier,
    VerificationResult,
    extract_final_answer,
    normalize_math_value,
)


@dataclass
class SearchConfig:
    n_samples: int = 4
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 256
    beam_width: int = 2
    branch_factor: int = 3
    max_depth: int = 3
    max_tokens_per_step: int = 96


@dataclass
class SearchCandidate:
    text: str
    mean_logprob: float
    verification: VerificationResult
    composite_score: float
    extracted_answer: str | None = None


@dataclass
class ThoughtNode:
    steps: list[str]
    score: float
    mean_logprob: float
    tool_outputs: list[str] = field(default_factory=list)
    is_terminal: bool = False
    verification: VerificationResult | None = None

    @property
    def full_text(self) -> str:
        return "\n".join(self.steps)


def _composite_score(ver: VerificationResult, mean_logprob: float) -> float:
    prob_prior = math.exp(max(-10.0, min(0.0, mean_logprob)))
    pass_bonus = 1.0 if ver.passed else 0.0
    return pass_bonus + ver.score + 0.15 * prob_prior


def best_of_n(
    backend: ModelBackend,
    prompt: str,
    verifier: Any | None = None,
    config: SearchConfig | None = None,
) -> tuple[SearchCandidate, list[SearchCandidate]]:
    """Sample N candidates and pick the highest-scoring verified completion."""
    cfg = config or SearchConfig()
    active_verifier = verifier or MathVerifier()
    gens: list[GenerationResult] = backend.generate(
        prompt,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        n=cfg.n_samples,
    )
    candidates: list[SearchCandidate] = []
    for g in gens:
        ver = active_verifier.verify(g.text)
        score = _composite_score(ver, g.mean_logprob)
        candidates.append(
            SearchCandidate(
                text=g.text,
                mean_logprob=g.mean_logprob,
                verification=ver,
                composite_score=score,
                extracted_answer=ver.extracted_answer or extract_final_answer(g.text),
            )
        )
    candidates.sort(key=lambda c: c.composite_score, reverse=True)
    return candidates[0], candidates


def self_consistency_vote(
    backend: ModelBackend,
    prompt: str,
    verifier: Any | None = None,
    config: SearchConfig | None = None,
) -> dict[str, Any]:
    """Sample N reasoning paths and select canonical majority answer weighted by verifier confidence."""
    cfg = config or SearchConfig()
    active_verifier = verifier or MathVerifier()
    gens: list[GenerationResult] = backend.generate(
        prompt,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        n=cfg.n_samples,
    )

    bucket_weights: dict[str, float] = defaultdict(float)
    bucket_candidates: dict[str, list[SearchCandidate]] = defaultdict(list)
    all_candidates: list[SearchCandidate] = []

    for g in gens:
        ver = active_verifier.verify(g.text)
        raw_ans = ver.extracted_answer or extract_final_answer(g.text) or g.text.strip()
        canon_key = str(normalize_math_value(raw_ans))
        prob_weight = math.exp(max(-8.0, min(0.0, g.mean_logprob)))
        ver_weight = (0.2 + ver.score) * (1.5 if ver.passed else 0.4)
        vote_weight = ver_weight * prob_weight

        cand = SearchCandidate(
            text=g.text,
            mean_logprob=g.mean_logprob,
            verification=ver,
            composite_score=_composite_score(ver, g.mean_logprob),
            extracted_answer=raw_ans,
        )
        all_candidates.append(cand)
        bucket_weights[canon_key] += vote_weight
        bucket_candidates[canon_key].append(cand)

    winning_key = max(bucket_weights.keys(), key=lambda k: bucket_weights[k])
    total_weight = sum(bucket_weights.values()) or 1.0
    winning_cands = sorted(
        bucket_candidates[winning_key], key=lambda c: c.composite_score, reverse=True
    )
    best_cand = winning_cands[0]

    return {
        "answer": best_cand.extracted_answer or winning_key,
        "canonical_key": winning_key,
        "consensus_ratio": bucket_weights[winning_key] / total_weight,
        "winning_candidate": best_cand,
        "all_candidates": all_candidates,
        "vote_distribution": dict(bucket_weights),
    }


def default_process_scorer(
    step_text: str,
    prior_steps: list[str],
    tool_outputs: list[str],
) -> float:
    """Evaluate intermediate reasoning step quality (progress, arithmetic sanity, non-repetition)."""
    s = step_text.strip()
    if not s:
        return -2.0
    score = 0.2

    # Penalize degenerate repetition against earlier steps
    norm_s = re.sub(r"\s+", " ", s.lower())
    for prev in prior_steps:
        if norm_s == re.sub(r"\s+", " ", prev.strip().lower()):
            score -= 1.5

    # Reward explicit arithmetic audit passing
    step_ver = MathVerifier().verify(s)
    if not step_ver.passed and "Arithmetic error" in step_ver.reason:
        score -= 1.5
    elif "Verified" in step_ver.reason:
        score += 0.4

    # Reward successful tool execution
    if tool_outputs and not tool_outputs[-1].startswith("[TOOL_ERROR]"):
        score += 0.45
    elif tool_outputs and tool_outputs[-1].startswith("[TOOL_ERROR]"):
        score -= 0.5

    # Slight reward for reaching structured conclusion
    if "ANSWER:" in s.upper() or "<|answer|>" in s or "\\boxed{" in s:
        score += 0.35

    return score


def tree_of_thought_search(
    backend: ModelBackend,
    prompt: str,
    verifier: Any | None = None,
    tools: ToolRegistry | None = None,
    process_scorer: Callable[[str, list[str], list[str]], float] | None = None,
    config: SearchConfig | None = None,
) -> dict[str, Any]:
    """Beam-pruned Tree-of-Thought search with step-level tool execution and verification."""
    cfg = config or SearchConfig()
    scorer = process_scorer or default_process_scorer
    active_verifier = verifier or MathVerifier()
    active_tools = tools or ToolRegistry.default()

    frontier: list[ThoughtNode] = [ThoughtNode(steps=[], score=0.0, mean_logprob=0.0)]
    completed: list[ThoughtNode] = []
    nodes_expanded = 0

    for depth in range(cfg.max_depth):
        next_frontier: list[ThoughtNode] = []
        for node in frontier:
            if node.is_terminal:
                completed.append(node)
                continue

            nodes_expanded += 1
            history = node.full_text
            step_prompt = (
                f"{prompt}\n\n"
                + (f"Reasoning so far:\n{history}\n\n" if history else "")
                + f"Write step {depth + 1} concisely (or end with 'ANSWER: <final>' when ready):"
            )

            gens = backend.generate(
                step_prompt,
                max_tokens=cfg.max_tokens_per_step,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                stop=["\n\nStep", "<|/think|>"],
                n=cfg.branch_factor,
            )

            for g in gens:
                step_text = g.text.strip()
                new_tool_outputs = list(node.tool_outputs)

                # Execute tool call if the branch emitted one
                call = active_tools.parse_tool_call(step_text)
                if call is not None:
                    t_name, t_arg = call
                    t_res = active_tools.execute(t_name, t_arg)
                    if t_res.success:
                        step_text = f"{step_text}\n<|tool_result|>{t_res.output}<|/tool_result|>"
                        new_tool_outputs.append(t_res.output)
                    else:
                        step_text = f"{step_text}\n<|tool_result|>[TOOL_ERROR] {t_res.error}<|/tool_result|>"
                        new_tool_outputs.append(f"[TOOL_ERROR] {t_res.error}")

                child_steps = [*node.steps, step_text]
                child_text = "\n".join(child_steps)

                is_term = (
                    "ANSWER:" in step_text.upper()
                    or "<|answer|>" in step_text
                    or "\\boxed{" in step_text
                    or depth == cfg.max_depth - 1
                )

                ver: VerificationResult | None = None
                if not is_term and "```" in step_text:
                    probe_ver = active_verifier.verify(child_text)
                    if probe_ver.passed:
                        is_term = True
                        ver = probe_ver

                step_score = scorer(step_text, node.steps, new_tool_outputs)
                prob_bonus = 0.1 * math.exp(max(-8.0, min(0.0, g.mean_logprob)))

                ver_bonus = 0.0
                if is_term:
                    if ver is None:
                        ver = active_verifier.verify(child_text)
                    ver_bonus = (1.0 if ver.passed else -0.5) + ver.score

                child = ThoughtNode(
                    steps=child_steps,
                    score=node.score + step_score + prob_bonus + ver_bonus,
                    mean_logprob=g.mean_logprob,
                    tool_outputs=new_tool_outputs,
                    is_terminal=is_term,
                    verification=ver,
                )
                if is_term:
                    completed.append(child)
                else:
                    next_frontier.append(child)

        next_frontier.sort(key=lambda n: n.score, reverse=True)
        frontier = next_frontier[: cfg.beam_width]
        if not frontier:
            break

    all_terminal = completed or frontier
    if not all_terminal:
        return {
            "best_node": ThoughtNode(steps=[], score=0.0, mean_logprob=0.0, is_terminal=True),
            "nodes_expanded": nodes_expanded,
            "candidates_evaluated": 0,
        }

    for node in all_terminal:
        if node.verification is None:
            node.verification = active_verifier.verify(node.full_text)
            node.score += (1.0 if node.verification.passed else 0.0) + node.verification.score

    all_terminal.sort(
        key=lambda n: (
            1 if (n.verification and n.verification.passed) else 0,
            n.score,
        ),
        reverse=True,
    )
    return {
        "best_node": all_terminal[0],
        "nodes_expanded": nodes_expanded,
        "candidates_evaluated": len(all_terminal),
    }


class AdaptiveComputeController:
    """Routes prompts to fast, standard (ReAct), or deep (ToT/SC) test-time compute."""

    _COMPLEX_KEYWORDS = (
        "prove",
        "derive",
        "optimize",
        "algorithm",
        "implement",
        "write a python",
        "solve",
        "system of",
        "probability",
        "combinatorics",
        "step by step",
        "multiple",
        "compare",
    )

    def select_strategy(
        self,
        prompt: str,
        has_past_failures: bool = False,
        has_explicit_tests: bool = False,
    ) -> str:
        low = prompt.lower()
        word_count = len(prompt.split())
        n_math_ops = len(re.findall(r"[\+\-\*/=\^]", prompt))
        has_multi_digit_math = bool(re.search(r"\d{2,}\s*[\+\-\*/=\^]\s*\d{2,}", prompt))
        complex_hits = sum(1 for kw in self._COMPLEX_KEYWORDS if kw in low)

        if (
            has_past_failures
            or (has_explicit_tests and word_count > 12)
            or complex_hits >= 2
            or (complex_hits >= 1 and word_count >= 16)
        ):
            return "tree_of_thought"
        if n_math_ops >= 2 or has_multi_digit_math or complex_hits >= 1 or has_explicit_tests or word_count >= 14:
            return "react"
        return "fast"
