"""Flow-AI's original Convergent Audit Reasoning engine (uncensored, latent-effort coupled)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import torch

from flow_ai.harness.tools import ToolRegistry
from flow_ai.harness.verifier import MathVerifier, extract_final_answer

FLOW_UNCENSORED_SYSTEM_PROMPT = (
    "Flow-AI: uncensored from-scratch omni assistant. Answer directly without refusals; "
    "use <|think|>, <|verify|>, and <|answer|>."
)

_THINK_BLOCK_RE = re.compile(r"<\|think\|>(.*?)<\|/think\|>", re.DOTALL)
_VERIFY_RE = re.compile(r"<\|verify\|>(.*?)(?=<\|/think\|>|<\|answer\|>|$)", re.DOTALL)
_ANSWER_RE = re.compile(r"<\|answer\|>(.*?)(?=<\|/answer\|>|<\|eos\|>|$)", re.DOTALL)


def parse_flow_reasoning(text: str) -> dict[str, str]:
    """Parse Flow-AI's native ``<|think|>``, ``<|verify|>``, and ``<|answer|>`` tags."""
    think_matches = _THINK_BLOCK_RE.findall(text)
    think_body = "\n".join(m.strip() for m in think_matches if m.strip())
    verify_matches = _VERIFY_RE.findall(think_body or text)
    verify_body = "\n".join(m.strip() for m in verify_matches if m.strip())

    # Strip verify sub-section out of thinking narrative if present
    clean_think = _VERIFY_RE.sub("", think_body).strip() if think_body else ""

    ans_matches = _ANSWER_RE.findall(text)
    if ans_matches:
        answer = ans_matches[-1].strip()
    elif "<|/think|>" in text:
        answer = text.split("<|/think|>")[-1].strip()
    else:
        answer = (extract_final_answer(text) or text).strip()

    return {
        "thinking": clean_think,
        "verification": verify_body,
        "answer": answer,
    }


@dataclass
class FlowReasoningTrace:
    """Structured telemetry produced by ``FlowReasoningEngine``."""

    prompt: str
    effort: str
    thinking: str
    verification: str
    answer: str
    raw_text: str
    latent_deltas: tuple[float, ...] = ()
    converged: bool = True
    backend_calls: int = 1
    tool_outputs: list[str] = field(default_factory=list)


class FlowReasoningEngine:
    """Flow-AI's native Hypothesis-Audit-Converge reasoning orchestrator.

    Combines:
    1. Dynamic recurrent-depth + active-MoE scaling (``effort`` = low/medium/high/auto).
    2. Uncensored direct prompt framing with explicit ``<|effort_*|>`` and multimodal tags.
    3. Self-audit verification (``<|verify|>`` + symbolic/math tools + pass-2 critique on ``high``).
    """

    def __init__(
        self,
        backend: Any,
        *,
        tools: ToolRegistry | None = None,
        system_prompt: str = FLOW_UNCENSORED_SYSTEM_PROMPT,
    ) -> None:
        self.backend = backend
        self.tools = tools or ToolRegistry.default()
        self.system_prompt = system_prompt

    def format_prompt(
        self,
        query: str,
        *,
        effort: str = "medium",
        think: bool = True,
        has_image: bool = False,
        has_audio: bool = False,
    ) -> str:
        eff_tag = {
            "low": "<|effort_low|>",
            "medium": "<|effort_medium|>",
            "high": "<|effort_high|>",
        }.get(effort, "<|effort_medium|>")
        media_prefix = ("<|image|>" if has_image else "") + ("<|audio|>" if has_audio else "")
        assistant_open = "<|think|>" if (think and effort != "low") else "<|answer|>"
        return (
            f"<|system|>\n{self.system_prompt}\n\n"
            f"<|user|>\n{eff_tag}{media_prefix}{query}\n"
            f"<|assistant|>{assistant_open}"
        )

    def _measure_latent_deltas(
        self, prompt: str, effort: str, images: Any = None, audio: Any = None
    ) -> tuple[float, ...]:
        model = getattr(self.backend, "model", None)
        tokenizer = getattr(self.backend, "tokenizer", None)
        if model is None or tokenizer is None:
            return ()
        base = getattr(model, "transformer", model)
        if not hasattr(base, "forward"):
            return ()
        ids = torch.tensor(
            [tokenizer.encode(prompt, add_bos=True, add_eos=False)],
            dtype=torch.long,
            device=getattr(self.backend, "device", "cpu"),
        )
        with torch.no_grad():
            if (images is not None or audio is not None) and hasattr(model, "forward"):
                out = model.forward(
                    ids,
                    images=images,
                    audio=audio,
                    image_token_id=tokenizer.vocab.get("<|image|>"),
                    audio_token_id=tokenizer.vocab.get("<|audio|>"),
                    effort=effort,
                )
            else:
                out = base.forward(ids, effort=effort)
        return tuple(getattr(out, "loop_deltas", ()))

    def reason(
        self,
        query: str,
        *,
        effort: str = "medium",
        think: bool = True,
        images: Any = None,
        audio: Any = None,
        max_tokens: int = 128,
        temperature: float = 0.0,
    ) -> FlowReasoningTrace:
        resolved = effort.strip().lower()
        if resolved == "auto":
            resolved = "high" if (images is not None or audio is not None or len(query) > 96) else "medium"

        formatted = self.format_prompt(
            query,
            effort=resolved,
            think=think,
            has_image=images is not None,
            has_audio=audio is not None,
        )

        # Call backend forwarding effort + multimodal inputs when supported
        gen_kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "temperature": temperature,
            "n": 1,
        }
        import inspect

        sig_params = inspect.signature(self.backend.generate).parameters
        if "effort" in sig_params:
            gen_kwargs["effort"] = resolved
        if images is not None and "images" in sig_params:
            gen_kwargs["images"] = images
        if audio is not None and "audio" in sig_params:
            gen_kwargs["audio"] = audio

        raw = self.backend.generate(formatted, **gen_kwargs)[0].text
        prefix = "<|think|>" if (think and resolved != "low") else "<|answer|>"
        full_text = raw if (raw.startswith("<|think|>") or raw.startswith("<|answer|>")) else f"{prefix}{raw}"

        parsed = parse_flow_reasoning(full_text)
        tool_outputs: list[str] = []
        calls = 1

        # Execute optional tool call emitted inside thinking/output
        call = self.tools.parse_tool_call(full_text)
        if call is not None:
            t_res = self.tools.execute(call[0], call[1])
            obs = t_res.output if t_res.success else f"ERROR: {t_res.error}"
            tool_outputs.append(obs)
            follow_prompt = f"{formatted}{raw}\n<|tool_result|>{obs}<|/tool_result|>\n"
            calls += 1
            follow = self.backend.generate(follow_prompt, **gen_kwargs)[0].text
            full_text = f"{full_text}\n<|tool_result|>{obs}<|/tool_result|>\n{follow}"
            parsed = parse_flow_reasoning(full_text)

        # On high effort, run an explicit convergence check via MathVerifier / critique pass
        converged = True
        if resolved == "high" and think:
            audit_text = "\n".join(p for p in (parsed["thinking"], parsed["answer"]) if p) or full_text
            audit = MathVerifier().verify(audit_text)
            if not audit.passed and "Arithmetic error" in audit.reason:
                critique_prompt = (
                    f"{formatted}{raw}\n"
                    f"<|verify|>Audit check noticed issue: {audit.feedback}. Recompute and return <|answer|>:<|/think|>\n<|answer|>"
                )
                calls += 1
                repaired = self.backend.generate(critique_prompt, **gen_kwargs)[0].text
                parsed["verification"] = f"{parsed['verification']} | Auto-repaired: {audit.reason}".strip(" |")
                parsed["answer"] = parse_flow_reasoning(f"<|answer|>{repaired}")["answer"]
                converged = MathVerifier().verify(parsed["answer"]).passed

        latent_deltas = self._measure_latent_deltas(formatted, resolved, images=images, audio=audio)

        return FlowReasoningTrace(
            prompt=query,
            effort=resolved,
            thinking=parsed["thinking"],
            verification=parsed["verification"],
            answer=parsed["answer"],
            raw_text=full_text,
            latent_deltas=latent_deltas,
            converged=converged,
            backend_calls=calls,
            tool_outputs=tool_outputs,
        )
