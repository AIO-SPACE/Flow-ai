"""Capability-per-parameter benchmark suite comparing single-pass vs. Flow-AI harness."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from flow_ai.harness.agent import AgentConfig, FlowAgent
from flow_ai.harness.backend import GenerationResult, ModelBackend
from flow_ai.harness.memory import HybridMemoryStore
from flow_ai.harness.search import SearchConfig
from flow_ai.harness.verifier import CodeTestVerifier, MathVerifier


@dataclass
class BenchmarkTask:
    task_id: str
    category: str
    prompt: str
    expected_answer: str | None = None
    code_tests: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


def default_benchmark_suite() -> list[BenchmarkTask]:
    """Curated suite testing arithmetic, algebra, code synthesis, and memory recall."""
    return [
        BenchmarkTask(
            task_id="math_1",
            category="math",
            prompt="Compute 347 * 289 - 1943 step by step and return ANSWER: <value>.",
            expected_answer="98340",
            tags=["arithmetic"],
        ),
        BenchmarkTask(
            task_id="math_2",
            category="math",
            prompt="What is comb(14, 5) + factorial(6)? Return ANSWER: <value>.",
            expected_answer="2722",
            tags=["combinatorics"],
        ),
        BenchmarkTask(
            task_id="math_3",
            category="math",
            prompt="Find the sum of all prime numbers strictly between 20 and 50. Return ANSWER: <value>.",
            expected_answer="251",
            tags=["number_theory"],
        ),
        BenchmarkTask(
            task_id="algebra_1",
            category="algebra",
            prompt="Solve the equation 7*x - 19 = 3*x + 25 for x. Return ANSWER: <value>.",
            expected_answer="11",
            tags=["algebra"],
        ),
        BenchmarkTask(
            task_id="algebra_2",
            category="algebra",
            prompt="Solve x^2 - 11*x + 28 = 0 and return the larger root as ANSWER: <value>.",
            expected_answer="7",
            tags=["algebra", "quadratic"],
        ),
        BenchmarkTask(
            task_id="code_1",
            category="code",
            prompt="Write a Python function `is_balanced(s: str) -> bool` checking (), [], {} brackets.",
            code_tests=[
                "assert is_balanced('({[]})') is True",
                "assert is_balanced('([)]') is False",
                "assert is_balanced('') is True",
                "assert is_balanced('(((') is False",
            ],
            tags=["python", "stack"],
        ),
        BenchmarkTask(
            task_id="code_2",
            category="code",
            prompt="Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges overlapping intervals.",
            code_tests=[
                "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]",
                "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]",
                "assert merge_intervals([[5,7],[1,3]]) == [[1,3],[5,7]]",
                "assert merge_intervals([]) == []",
            ],
            tags=["python", "intervals"],
        ),
        BenchmarkTask(
            task_id="code_3",
            category="code",
            prompt="Write a Python function `coin_change(coins: list[int], amount: int) -> int` returning fewest coins or -1.",
            code_tests=[
                "assert coin_change([1, 2, 5], 11) == 3",
                "assert coin_change([1, 3, 4], 6) == 2",
                "assert coin_change([2], 3) == -1",
                "assert coin_change([1], 0) == 0",
            ],
            tags=["python", "dp"],
        ),
    ]


class SimulatedWeakSLMBackend:
    """Deterministic simulator of a compact SLM that exhibits common small-model weaknesses.

    - Without tools/verification: slips on multi-digit mental arithmetic, quadratic roots, and edge cases.
    - With Flow-AI harness (tools + verifier feedback + search): emits tool calls or repairs mistakes!
    """

    def __init__(self) -> None:
        self._call_counter = 0

    def generate(
        self,
        prompt: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        stop: Sequence[str] | None = None,
        n: int = 1,
    ) -> list[GenerationResult]:
        results: list[GenerationResult] = []
        for idx in range(n):
            self._call_counter += 1
            text = self._respond(prompt, sample_idx=idx, temperature=temperature)
            results.append(
                GenerationResult(
                    text=text,
                    token_ids=[],
                    mean_logprob=-0.2 if idx == 0 else -0.6,
                    tokens_generated=max(1, len(text.split())),
                    finish_reason="stop",
                )
            )
        return results

    def score(self, prompt: str, completion: str) -> float:
        return -0.25 if "ANSWER:" in completion or "def " in completion else -1.5

    def _respond(self, prompt: str, sample_idx: int, temperature: float) -> str:
        # Focus on the active user turn rather than retrieved memory examples above
        user_segment = prompt.split("<|user|>")[-1] if "<|user|>" in prompt else prompt
        active_task = user_segment.split("<|assistant|>")[0] if "<|assistant|>" in user_segment else user_segment
        low = active_task.lower()

        # If a tool result already arrived in the assistant turn, read it and finalize cleanly
        if "<|tool_result|>" in user_segment:
            last_res = user_segment.split("<|tool_result|>")[-1].split("<|/tool_result|>")[0].strip()
            if "x^2 - 11*x + 28" in low and last_res.startswith("["):
                nums = re.findall(r"-?\d+", last_res)
                if nums:
                    return f"The roots are {last_res}, so the larger root is {max(int(x) for x in nums)}.\nANSWER: {max(int(x) for x in nums)}"
            if last_res.startswith("["):
                nums = re.findall(r"-?\d+", last_res)
                if nums:
                    return f"From the solver output {last_res}.\nANSWER: {nums[0]}"
            return f"Verified via tool output.\nANSWER: {last_res}"

        # Detect whether Flow-AI system/tools instructions are active
        has_tools = "Available tools" in prompt
        is_repair = "<|verify|>" in prompt

        # --- Math & Algebra ---
        if "347 * 289 - 1943" in active_task:
            if has_tools:
                return '<|tool_call|>{"name": "calculator", "argument": "347 * 289 - 1943"}<|/tool_call|>'
            return "347 * 289 = 100283 - 1943 = 98330\nANSWER: 98330"

        if "comb(14, 5) + factorial(6)" in active_task:
            if has_tools:
                return '<|tool_call|>{"name": "calculator", "argument": "comb(14, 5) + factorial(6)"}<|/tool_call|>'
            return "comb(14,5) ~ 2000 + 720 = 2720\nANSWER: 2720"

        if "prime numbers strictly between 20 and 50" in low:
            if has_tools or is_repair:
                return (
                    '<|tool_call|>{"name": "python", "argument": '
                    '"sum(n for n in range(21, 50) if all(n % d != 0 for d in range(2, int(n**0.5)+1)))"}<|/tool_call|>'
                )
            return "Primes: 23+29+31+37+41+43 = 204\nANSWER: 204"

        if "7*x - 19 = 3*x + 25" in active_task:
            if has_tools:
                return '<|tool_call|>{"name": "solver", "argument": "7*x - 19 = 3*x + 25"}<|/tool_call|>'
            return "4*x = 40 -> x = 10\nANSWER: 10"

        if "x^2 - 11*x + 28 = 0" in active_task:
            if has_tools:
                return '<|tool_call|>{"name": "solver", "argument": "x**2 - 11*x + 28 = 0"}<|/tool_call|>'
            return "Factors (x-3)(x-8)=0 -> larger root 8\nANSWER: 8"

        # --- Coding tasks (first pass has subtle edge-case bug, fixed on verifier feedback / search) ---
        if "is_balanced" in active_task:
            if is_repair or ("Reasoning so far:" in prompt and sample_idx == 0) or (temperature > 0 and sample_idx >= 1):
                return (
                    "```python\n"
                    "def is_balanced(s: str) -> bool:\n"
                    "    pairs = {')': '(', ']': '[', '}': '{'}\n"
                    "    stack = []\n"
                    "    for ch in s:\n"
                    "        if ch in '([{':\n"
                    "            stack.append(ch)\n"
                    "        elif ch in pairs:\n"
                    "            if not stack or stack.pop() != pairs[ch]:\n"
                    "                return False\n"
                    "    return len(stack) == 0\n"
                    "```"
                )
            # Buggy first pass: forgets to check empty stack / non-empty remaining stack
            return (
                "```python\n"
                "def is_balanced(s: str) -> bool:\n"
                "    pairs = {')': '(', ']': '[', '}': '{'}\n"
                "    stack = []\n"
                "    for ch in s:\n"
                "        if ch in '([{':\n"
                "            stack.append(ch)\n"
                "        elif ch in pairs:\n"
                "            if not stack or stack.pop() != pairs[ch]:\n"
                "                return False\n"
                "    return True\n"
                "```"
            )

        if "merge_intervals" in active_task:
            if is_repair or ("Reasoning so far:" in prompt and sample_idx == 0) or (temperature > 0 and sample_idx >= 1):
                return (
                    "```python\n"
                    "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
                    "    if not intervals:\n"
                    "        return []\n"
                    "    intervals = sorted(intervals, key=lambda x: x[0])\n"
                    "    merged = [intervals[0][:]]\n"
                    "    for start, end in intervals[1:]:\n"
                    "        if start <= merged[-1][1]:\n"
                    "            merged[-1][1] = max(merged[-1][1], end)\n"
                    "        else:\n"
                    "            merged.append([start, end])\n"
                    "    return merged\n"
                    "```"
                )
            # Buggy first pass: forgets to sort intervals before merging!
            return (
                "```python\n"
                "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
                "    if not intervals:\n"
                "        return []\n"
                "    merged = [intervals[0][:]]\n"
                "    for start, end in intervals[1:]:\n"
                "        if start <= merged[-1][1]:\n"
                "            merged[-1][1] = max(merged[-1][1], end)\n"
                "        else:\n"
                "            merged.append([start, end])\n"
                "    return merged\n"
                "```"
            )

        if "coin_change" in active_task:
            if is_repair or ("Reasoning so far:" in prompt and sample_idx == 0) or (temperature > 0 and sample_idx >= 1):
                return (
                    "```python\n"
                    "def coin_change(coins: list[int], amount: int) -> int:\n"
                    "    dp = [amount + 1] * (amount + 1)\n"
                    "    dp[0] = 0\n"
                    "    for a in range(1, amount + 1):\n"
                    "        for c in coins:\n"
                    "            if c <= a:\n"
                    "                dp[a] = min(dp[a], dp[a - c] + 1)\n"
                    "    return dp[amount] if dp[amount] <= amount else -1\n"
                    "```"
                )
            # Buggy greedy first pass fails on general coin systems
            return (
                "```python\n"
                "def coin_change(coins: list[int], amount: int) -> int:\n"
                "    coins = sorted(coins, reverse=True)\n"
                "    cnt = 0\n"
                "    for c in coins:\n"
                "        cnt += amount // c\n"
                "        amount %= c\n"
                "    return cnt if amount == 0 else -1\n"
                "```"
            )

        return "ANSWER: 0"


def evaluate_harness(
    backend: ModelBackend | None = None,
    tasks: Sequence[BenchmarkTask] | None = None,
) -> dict[str, Any]:
    """Compare raw single-pass generation vs. Flow-AI harness across benchmark tasks."""
    model_backend = backend or SimulatedWeakSLMBackend()
    suite = list(tasks or default_benchmark_suite())

    memory = HybridMemoryStore(":memory:")
    agent = FlowAgent(
        backend=model_backend,
        memory=memory,
        config=AgentConfig(
            max_tool_turns=4,
            max_refinements=2,
            use_memory=True,
            adaptive_compute=True,
            search_config=SearchConfig(n_samples=3, branch_factor=2, beam_width=2, max_depth=2),
        ),
    )

    baseline_passed = 0
    flow_passed = 0
    recovered_count = 0
    total_tool_calls = 0
    total_refinements = 0
    rows: list[dict[str, Any]] = []

    for task in suite:
        # Ground-truth evaluator for grading accuracy
        if task.code_tests:
            gt_verifier: Any = CodeTestVerifier(task.code_tests)
        else:
            gt_verifier = MathVerifier(expected_answer=task.expected_answer)

        # Inference-time verifier given to FlowAgent (NO ground truth leaked on math tasks!)
        agent_verifier: Any = (
            CodeTestVerifier(task.code_tests) if task.code_tests else MathVerifier()
        )

        raw_gen = model_backend.generate(task.prompt, max_tokens=256, temperature=0.0, n=1)[0].text
        base_ver = gt_verifier.verify(raw_gen)

        res = agent.solve(task.prompt, verifier=agent_verifier, tags=task.tags)
        flow_ver = gt_verifier.verify(res.raw_response if task.code_tests else res.answer)

        if base_ver.passed:
            baseline_passed += 1
        if flow_ver.passed:
            flow_passed += 1
            if not base_ver.passed:
                recovered_count += 1

        total_tool_calls += len(res.tool_calls)
        total_refinements += res.refinements
        rows.append(
            {
                "task_id": task.task_id,
                "category": task.category,
                "baseline_passed": base_ver.passed,
                "flow_passed": flow_ver.passed,
                "strategy": res.strategy_used,
                "tool_calls": len(res.tool_calls),
                "refinements": res.refinements,
                "answer": res.answer,
            }
        )

    n = max(1, len(suite))
    return {
        "num_tasks": len(suite),
        "baseline_pass_rate": round(baseline_passed / n, 4),
        "flow_pass_rate": round(flow_passed / n, 4),
        "absolute_gain": round((flow_passed - baseline_passed) / n, 4),
        "failures_recovered": recovered_count,
        "total_tool_calls": total_tool_calls,
        "total_refinements": total_refinements,
        "results": rows,
    }
