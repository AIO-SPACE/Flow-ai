"""FlowAgent: unified orchestrator combining memory, tools, search, verification, and self-repair."""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from flow_ai.harness.backend import ModelBackend
from flow_ai.harness.memory import HybridMemoryStore, MemoryEntry
from flow_ai.harness.search import (
    AdaptiveComputeController,
    SearchConfig,
    self_consistency_vote,
    tree_of_thought_search,
)
from flow_ai.harness.tools import ToolRegistry
from flow_ai.harness.verifier import (
    MathVerifier,
    VerificationResult,
    VerifierSuite,
    extract_final_answer,
)


@dataclass
class AgentConfig:
    max_tool_turns: int = 4
    max_refinements: int = 2
    use_memory: bool = True
    adaptive_compute: bool = True
    default_strategy: str = "react"  # "fast", "react", "self_consistency", "tree_of_thought"
    escalate_on_failure: bool = True
    compact_tool_prompt: bool = False
    search_config: SearchConfig = field(default_factory=SearchConfig)
    system_prompt: str = (
        "You are Flow-AI, a precise small-parameter reasoning assistant. "
        "Think carefully, use tools for exact math or code checks when helpful, "
        "and end final answers with 'ANSWER: <result>' or a ```python``` block."
    )


@dataclass
class AgentResult:
    answer: str
    raw_response: str
    verified: bool
    verification: VerificationResult
    strategy_used: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    refinements: int = 0
    reasoning_trace: list[str] = field(default_factory=list)
    memory_hits: list[MemoryEntry] = field(default_factory=list)
    effort: str | None = None


class FlowAgent:
    """Wraps any small or large ``ModelBackend`` with tools, search, verification, and memory."""

    def __init__(
        self,
        backend: ModelBackend,
        tools: ToolRegistry | None = None,
        memory: HybridMemoryStore | None = None,
        config: AgentConfig | None = None,
        controller: AdaptiveComputeController | None = None,
    ) -> None:
        self.backend = backend
        self.tools = tools or ToolRegistry.default()
        self.memory = memory if memory is not None else HybridMemoryStore(":memory:")
        self.config = config or AgentConfig()
        self.controller = controller or AdaptiveComputeController()

    @contextmanager
    def _backend_effort_scope(self, effort: str | None):
        if effort is None:
            yield
            return
        if hasattr(self.backend, "default_effort"):
            prev = self.backend.default_effort
            self.backend.default_effort = effort
            try:
                yield
            finally:
                self.backend.default_effort = prev
            return
        if hasattr(self.backend, "effort"):
            prev = self.backend.effort
            self.backend.effort = effort
            try:
                yield
            finally:
                self.backend.effort = prev
            return
        yield

    def _generate(self, prompt: str, *, effort: str | None = None, **kwargs: Any):
        if effort is not None:
            try:
                sig = inspect.signature(self.backend.generate)
                if "effort" in sig.parameters:
                    kwargs["effort"] = effort
            except (TypeError, ValueError):
                pass
        return self.backend.generate(prompt, **kwargs)

    def _build_prompt(self, query: str, memory_context: str) -> str:
        tool_block = (
            f"Tools: {', '.join(self.tools.names())}."
            if self.config.compact_tool_prompt
            else f"Available tools (invoke with <|tool_call|>{{\"name\": \"...\", \"argument\": \"...\"}}<|/tool_call|>):\n{self.tools.describe()}"
        )
        parts = [f"<|system|>\n{self.config.system_prompt}", tool_block]
        if memory_context:
            parts.append(memory_context)
        parts.append(f"<|user|>\n{query}\n<|assistant|>")
        return "\n\n".join(parts)

    def _run_react_loop(
        self,
        prompt: str,
        tool_calls_log: list[dict[str, Any]],
        trace: list[str],
        effort: str | None = None,
    ) -> str:
        working_prompt = prompt
        full_output_parts: list[str] = []

        for _ in range(self.config.max_tool_turns + 1):
            gen = self._generate(
                working_prompt,
                effort=effort,
                max_tokens=self.config.search_config.max_tokens,
                temperature=0.0,
                stop=["<|/tool_call|>"],
                n=1,
            )[0]
            chunk = gen.text
            # Re-attach closing tag if generation stopped right at it
            if "<|tool_call|>" in chunk and "<|/tool_call|>" not in chunk:
                chunk = f"{chunk}<|/tool_call|>"
            full_output_parts.append(chunk)
            trace.append(chunk)

            parsed = self.tools.parse_tool_call(chunk)
            if parsed is None:
                break

            t_name, t_arg = parsed
            res = self.tools.execute(t_name, t_arg)
            tool_calls_log.append(
                {
                    "name": t_name,
                    "argument": t_arg,
                    "success": res.success,
                    "output": res.output,
                    "error": res.error,
                }
            )
            obs_text = res.output if res.success else f"ERROR: {res.error}"
            obs_block = f"\n<|tool_result|>{obs_text}<|/tool_result|>\n"
            full_output_parts.append(obs_block)
            trace.append(obs_block.strip())
            working_prompt = f"{working_prompt}{chunk}{obs_block}"

        return "\n".join(full_output_parts).strip()

    def _verify_and_repair(
        self,
        base_prompt: str,
        candidate_response: str,
        verifier: Any,
        tool_calls_log: list[dict[str, Any]],
        trace: list[str],
        effort: str | None = None,
    ) -> tuple[str, VerificationResult, int]:
        ver = verifier.verify(candidate_response)
        current = candidate_response
        refinements = 0

        while not ver.passed and refinements < self.config.max_refinements:
            refinements += 1
            repair_prompt = (
                f"{base_prompt}\n\n"
                f"Previous attempt:\n{current}\n\n"
                f"<|verify|>Verification failed ({ver.reason}).\n"
                f"Feedback: {ver.feedback}\n"
                "Fix the issue (use calculator/python tools if helpful) and return the corrected final answer:"
            )
            current = self._run_react_loop(repair_prompt, tool_calls_log, trace, effort=effort)
            ver = verifier.verify(current)

        return current, ver, refinements

    def solve(
        self,
        query: str,
        verifier: Any | None = None,
        strategy: str | None = None,
        tags: list[str] | None = None,
        effort: str | None = None,
    ) -> AgentResult:
        trace: list[str] = []
        tool_calls_log: list[dict[str, Any]] = []
        memory_hits: list[MemoryEntry] = []
        memory_context = ""

        if self.config.use_memory and self.memory.count() > 0:
            memory_context, memory_hits = self.memory.format_context(query)

        has_past_failures = any(h.kind == "lesson" for h in memory_hits)
        active_verifier = verifier if verifier is not None else VerifierSuite([MathVerifier()])

        resolved_effort = effort.strip().lower() if effort is not None else None
        if strategy is not None:
            chosen = strategy
        elif resolved_effort == "low":
            chosen = "fast"
        elif resolved_effort == "medium":
            chosen = "react"
        elif resolved_effort == "high":
            chosen = "tree_of_thought"
        elif self.config.adaptive_compute:
            chosen = self.controller.select_strategy(
                query,
                has_past_failures=has_past_failures,
                has_explicit_tests=verifier is not None,
            )
        else:
            chosen = self.config.default_strategy

        base_prompt = self._build_prompt(query, memory_context)
        raw_response = ""

        with self._backend_effort_scope(resolved_effort):
            if chosen == "fast":
                raw_response = self._generate(
                    base_prompt,
                    effort=resolved_effort,
                    max_tokens=self.config.search_config.max_tokens,
                    temperature=0.0,
                    n=1,
                )[0].text
                trace.append(raw_response)
            elif chosen == "react":
                raw_response = self._run_react_loop(
                    base_prompt, tool_calls_log, trace, effort=resolved_effort
                )
            elif chosen == "self_consistency":
                sc = self_consistency_vote(
                    self.backend,
                    base_prompt,
                    verifier=active_verifier,
                    config=self.config.search_config,
                )
                raw_response = sc["winning_candidate"].text
                trace.append(
                    f"[Self-Consistency consensus={sc['consensus_ratio']:.2f}] {raw_response}"
                )
            elif chosen == "tree_of_thought":
                tot = tree_of_thought_search(
                    self.backend,
                    base_prompt,
                    verifier=active_verifier,
                    tools=self.tools,
                    config=self.config.search_config,
                )
                raw_response = tot["best_node"].full_text
                trace.append(
                    f"[Tree-of-Thought expanded={tot['nodes_expanded']} eval={tot['candidates_evaluated']}]"
                )
                trace.extend(tot["best_node"].steps)
            else:
                raise ValueError(f"Unknown reasoning strategy: {chosen}")

            final_raw, ver, refinements = self._verify_and_repair(
                base_prompt=base_prompt,
                candidate_response=raw_response,
                verifier=active_verifier,
                tool_calls_log=tool_calls_log,
                trace=trace,
                effort=resolved_effort,
            )

            # Escalate fast->tree_of_thought automatically when fast pass + repair still fails
            if not ver.passed and self.config.escalate_on_failure and chosen in ("fast", "react"):
                chosen = f"{chosen}->tree_of_thought"
                tot = tree_of_thought_search(
                    self.backend,
                    base_prompt,
                    verifier=active_verifier,
                    tools=self.tools,
                    config=self.config.search_config,
                )
                escalated_raw = tot["best_node"].full_text
                escalated_ver = active_verifier.verify(escalated_raw)
                if escalated_ver.score >= ver.score or escalated_ver.passed:
                    final_raw = escalated_raw
                    ver = escalated_ver
                    trace.append("[Escalated to Tree-of-Thought]")
                    trace.extend(tot["best_node"].steps)

        extracted = ver.extracted_answer or extract_final_answer(final_raw) or final_raw.strip()

        if self.config.use_memory:
            if ver.passed:
                self.memory.add_episode(
                    query=query,
                    answer=extracted,
                    success=True,
                    score=ver.score,
                    tags=tags,
                )
            else:
                self.memory.add_reflexion_lesson(
                    query=query,
                    lesson=ver.feedback or ver.reason,
                    failed_answer=extracted,
                    tags=tags,
                )

        return AgentResult(
            answer=extracted,
            raw_response=final_raw,
            verified=ver.passed,
            verification=ver,
            strategy_used=chosen,
            tool_calls=tool_calls_log,
            refinements=refinements,
            reasoning_trace=trace,
            memory_hits=memory_hits,
            effort=resolved_effort,
        )
