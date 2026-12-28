"""Tests for tools, verifiers, memory, search, FlowAgent, and capability benchmark."""

from __future__ import annotations

from pathlib import Path

from flow_ai.eval import SimulatedWeakSLMBackend, evaluate_harness
from flow_ai.harness import (
    AdaptiveComputeController,
    AgentConfig,
    CalculatorTool,
    CodeTestVerifier,
    ConstraintVerifier,
    FlowAgent,
    FlowChatSession,
    FlowModelBackend,
    HybridMemoryStore,
    MathVerifier,
    SafePythonTool,
    SearchConfig,
    SymbolicSolverTool,
    best_of_n,
    math_answers_equivalent,
    self_consistency_vote,
    tree_of_thought_search,
)
from flow_ai.model import FlowConfig, FlowTransformer
from flow_ai.training import FlowTokenizer


def test_calculator_python_sandbox_and_solver() -> None:
    calc = CalculatorTool()
    assert calc.run("comb(10, 3) + 2**5").output == "152"
    assert not calc.run("2 ** 5000").success

    py = SafePythonTool(timeout_seconds=2.0)
    ok = py.run("sum(x*x for x in range(5))")
    assert ok.success and ok.output == "30"

    # Security checks: block imports, builtins, dunder escapes, and timeouts
    assert not py.run("import os\nos.listdir('.')").success
    assert not py.run("getattr((), '__class__')").success
    assert not py.run("open('/etc/passwd')").success
    assert not py.run("while True: pass").success

    solver = SymbolicSolverTool()
    sol = solver.run("x**2 - 5*x + 6 = 0")
    assert sol.success and "2" in sol.output and "3" in sol.output


def test_verifiers_catch_silent_errors() -> None:
    assert math_answers_equivalent("0.75", "3/4")
    assert math_answers_equivalent("25%", "1/4")

    mv = MathVerifier()
    bad_trace = "First 17 * 24 = 398, then 398 + 2 = 400. ANSWER: 400"
    res = mv.verify(bad_trace)
    assert not res.passed
    assert "398" in res.feedback

    good_trace = "First 17 * 24 = 408, then 408 + 2 = 410. \\boxed{410}"
    res_ok = mv.verify(good_trace)
    assert res_ok.passed
    assert res_ok.extracted_answer == "410"

    cv = CodeTestVerifier(["assert add(2, 3) == 5", "assert add(-1, 1) == 0"])
    bad_code = "```python\ndef add(a, b):\n    return a - b\n```"
    assert not cv.verify(bad_code).passed
    good_code = "```python\ndef add(a, b):\n    return a + b\n```"
    assert cv.verify(good_code).passed

    jv = ConstraintVerifier(require_json=True, required_keys=["name", "score"])
    assert not jv.verify('{"name": "flow"}').passed
    assert jv.verify('{"name": "flow", "score": 99}').passed


def test_hybrid_memory_retrieval_and_persistence(tmp_path: Path) -> None:
    db_file = str(tmp_path / "mem.sqlite")
    mem = HybridMemoryStore(db_file)
    mem.add_episode("How to merge overlapping intervals?", "Sort by start time then scan", success=True, tags=["intervals"])
    mem.add_reflexion_lesson(
        "Solve coin_change DP",
        "Do not use greedy algorithm for arbitrary coin denominations; use DP.",
        failed_answer="greedy",
        tags=["dp", "coin_change"],
    )
    mem.close()

    reopened = HybridMemoryStore(db_file)
    ctx, hits = reopened.format_context("coin_change DP minimum coins")
    assert len(hits) >= 1
    assert "greedy" in ctx.lower()
    reopened.close()


def test_search_algorithms_and_adaptive_controller() -> None:
    backend = SimulatedWeakSLMBackend()
    cfg = SearchConfig(n_samples=3, branch_factor=2, beam_width=2, max_depth=2)

    best, cands = best_of_n(
        backend,
        "Write a Python function `is_balanced(s: str) -> bool`",
        verifier=CodeTestVerifier(["assert is_balanced('(((') is False", "assert is_balanced('()') is True"]),
        config=cfg,
    )
    assert len(cands) == 3
    assert best.verification.passed

    sc = self_consistency_vote(backend, "Write a Python function `is_balanced(s: str) -> bool`", config=cfg)
    assert sc["consensus_ratio"] > 0.0

    tot = tree_of_thought_search(
        backend,
        "Write a Python function `merge_intervals(intervals)`",
        verifier=CodeTestVerifier(["assert merge_intervals([[5,7],[1,3]]) == [[1,3],[5,7]]"]),
        config=cfg,
    )
    assert tot["best_node"].verification is not None
    assert tot["best_node"].verification.passed

    ctrl = AdaptiveComputeController()
    assert ctrl.select_strategy("What is 2+2?") == "fast"
    assert ctrl.select_strategy("Solve this system of equations and prove correctness step by step for all integers") == "tree_of_thought"


def test_benchmark_shows_clear_capability_gain() -> None:
    report = evaluate_harness()
    assert report["num_tasks"] >= 8
    assert report["baseline_pass_rate"] < 0.5
    assert report["flow_pass_rate"] == 1.0
    assert report["absolute_gain"] > 0.5
    assert report["failures_recovered"] >= 4


def test_flow_model_backend_end_to_end() -> None:
    tok = FlowTokenizer.byte_fallback()
    cfg = FlowConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=128, max_seq_len=128, mtp_steps=1)
    model = FlowTransformer(cfg)
    backend = FlowModelBackend(model=model, tokenizer=tok)

    agent = FlowAgent(backend=backend, config=AgentConfig(max_refinements=1, escalate_on_failure=False))
    res = agent.solve("Compute 2+2", strategy="fast")
    assert isinstance(res.answer, str)
    assert backend.score("hello", " world") <= 0.0


def test_flow_chat_session_multi_turn_and_tools() -> None:
    backend = SimulatedWeakSLMBackend()
    mem = HybridMemoryStore(":memory:")
    chat = FlowChatSession(backend=backend, memory=mem, compact_tool_prompt=False)
    rep1 = chat.reply("Compute 347 * 289 - 1943 step by step")
    assert "98340" in rep1.text
    assert len(chat.history) == 2
    assert mem.count() == 1

