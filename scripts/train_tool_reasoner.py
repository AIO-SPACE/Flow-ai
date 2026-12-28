"""Train a compact FlowTransformer (teacher -> Skew-JSD student -> GRPO) for tool-augmented reasoning."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from flow_ai.harness.agent import AgentConfig, FlowAgent
from flow_ai.harness.backend import FlowModelBackend
from flow_ai.harness.tools import ToolRegistry, safe_eval_math
from flow_ai.harness.verifier import MathVerifier, extract_final_answer, math_answers_equivalent
from flow_ai.model.config import FlowConfig
from flow_ai.model.quantize import quantize_model
from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.data import SFTDataset, SFTExample
from flow_ai.training.distill import DistillationLoss
from flow_ai.training.rl_reasoner import GRPOConfig, GRPOTrainer
from flow_ai.training.tokenizer import FlowTokenizer
from flow_ai.training.trainer import FlowTrainer, TrainingConfig

COMPACT_SYSTEM_PROMPT = "Flow-AI reasoning assistant."


def format_agent_prompt(query: str, tools: ToolRegistry) -> str:
    return (
        f"<|system|>\n{COMPACT_SYSTEM_PROMPT}\n\n"
        f"Tools: {', '.join(tools.names())}.\n\n"
        f"<|user|>\n{query}\n<|assistant|>"
    )


def build_reasoning_datasets(
    tools: ToolRegistry,
    n_train: int = 520,
    n_val: int = 24,
    seed: int = 42,
) -> tuple[list[SFTExample], list[dict[str, str]]]:
    """Generate diverse arithmetic, combinatorics, and algebra tool-use + turn-2 SFT examples."""
    rng = random.Random(seed)
    examples: list[SFTExample] = []
    held_out: list[dict[str, str]] = []

    total = n_train + n_val
    for idx in range(total):
        task_type = idx % 4
        if task_type == 0:
            a = rng.randint(12, 499)
            b = rng.randint(11, 299)
            c = rng.randint(10, 999)
            op = rng.choice(["+", "-"])
            expr = f"{a} * {b} {op} {c}"
            query = f"Compute {expr}"
            tool_name = "calculator"
            tool_arg = expr
            expected = str(int(safe_eval_math(expr)))
        elif task_type == 1:
            n_val_c = rng.randint(7, 16)
            k_val_c = rng.randint(2, 5)
            f_val = rng.randint(3, 7)
            expr = f"comb({n_val_c}, {k_val_c}) + factorial({f_val})"
            query = f"Compute {expr}"
            tool_name = "calculator"
            tool_arg = expr
            expected = str(int(safe_eval_math(expr)))
        elif task_type == 2:
            x_true = rng.randint(2, 25)
            coef_l = rng.randint(4, 12)
            coef_r = rng.randint(1, coef_l - 1)
            const_l = rng.randint(1, 30)
            const_r = (coef_l - coef_r) * x_true - const_l
            sign_r = "+" if const_r >= 0 else "-"
            eq = f"{coef_l}*x - {const_l} = {coef_r}*x {sign_r} {abs(const_r)}"
            query = f"Solve {eq}"
            tool_name = "solver"
            tool_arg = eq
            expected = str(x_true)
        else:
            r1 = rng.randint(2, 12)
            r2 = rng.randint(r1 + 1, 18)
            b_coef = r1 + r2
            c_coef = r1 * r2
            eq = f"x**2 - {b_coef}*x + {c_coef} = 0"
            query = f"Solve {eq}"
            tool_name = "solver"
            tool_arg = eq
            expected = str([r1, r2])

        base_prompt = format_agent_prompt(query, tools)
        tool_call = json.dumps({"name": tool_name, "argument": tool_arg})
        turn1_resp = f"<|tool_call|>{tool_call}<|/tool_call|>"

        if tool_name == "solver":
            tool_out = tools.execute("solver", tool_arg).output
        else:
            tool_out = expected

        turn2_prompt = f"{base_prompt}{turn1_resp}\n<|tool_result|>{tool_out}<|/tool_result|>\n"
        turn2_resp = f"\nANSWER: {tool_out}"

        if idx < n_train:
            examples.append(SFTExample(prompt=base_prompt, response=turn1_resp))
            examples.append(SFTExample(prompt=turn2_prompt, response=turn2_resp))
        else:
            held_out.append(
                {
                    "query": query,
                    "expected": expected if tool_name == "calculator" else tool_out,
                    "tool": tool_name,
                    "tool_call": turn1_resp,
                }
            )

    return examples, held_out


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    tools = ToolRegistry.default()
    sft_examples, held_out = build_reasoning_datasets(tools, n_train=520, n_val=24, seed=42)

    # Train BPE merges on structural template phrases ONLY so numbers stay clean 1-char digits!
    structural_phrases = [
        "Flow-AI reasoning assistant. Tools: calculator, python, solver. ",
        '{"name": "calculator", "argument": ""} ',
        '{"name": "solver", "argument": ""} ',
        "Compute comb( , ) + factorial( ) Solve ANSWER: ",
    ] * 10
    tokenizer = FlowTokenizer.train(structural_phrases, vocab_size=330, min_frequency=2)

    sample_lens = [
        len(tokenizer.encode(f"{e.prompt}{e.response}", add_bos=True, add_eos=True))
        for e in sft_examples
    ]
    max_len = max(sample_lens) + 4
    print(f"[Setup] examples={len(sft_examples)} vocab={tokenizer.vocab_size} max_len={max_len}", flush=True)

    sft_ds = SFTDataset(sft_examples, tokenizer, max_seq_len=max_len)
    train_dl = DataLoader(sft_ds, batch_size=32, shuffle=True)
    eval_dl = DataLoader(sft_ds, batch_size=32, shuffle=False)

    teacher_cfg = FlowConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=384,
        max_seq_len=256,
        qk_norm=True,
        tie_word_embeddings=True,
        mtp_steps=0,
    )
    student_cfg = FlowConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        d_ff=288,
        max_seq_len=256,
        qk_norm=True,
        tie_word_embeddings=True,
        loop_count=2,
        loop_start_layer=1,
        loop_end_layer=3,
        moe_layers=(1,),
        n_routed_experts=4,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=144,
        mtp_steps=1,
    )

    teacher = FlowTransformer(teacher_cfg)
    student = FlowTransformer(student_cfg)

    # 1. Train dense teacher through copying phase transition
    n_teacher_epochs = 16
    teacher_trainer = FlowTrainer(
        teacher,
        TrainingConfig(
            learning_rate=5e-3,
            min_lr_ratio=0.1,
            warmup_steps=20,
            total_steps=len(train_dl) * n_teacher_epochs,
            scheduler_type="wsd",
            mtp_weight=0.0,
        ),
    )
    for ep in range(n_teacher_epochs):
        t_train_stats = teacher_trainer.train_epoch(train_dl)
        if (ep + 1) % 4 == 0 or ep == 0:
            print(f"[Teacher ep {ep+1}/{n_teacher_epochs}] loss={t_train_stats['avg_loss']:.4f}", flush=True)
    t_eval = teacher_trainer.evaluate(eval_dl)

    # 2. Skew-JSD distillation + MTP into smaller recurrent+MoE student
    n_student_epochs = 20
    student_trainer = FlowTrainer(
        student,
        TrainingConfig(
            learning_rate=6e-3,
            min_lr_ratio=0.1,
            warmup_steps=20,
            total_steps=len(train_dl) * n_student_epochs,
            scheduler_type="wsd",
            mtp_weight=0.2,
        ),
        teacher=teacher,
        distill_loss_fn=DistillationLoss(mode="jsd", temperature=1.5, ce_weight=0.5),
    )
    s_eval_before = student_trainer.evaluate(eval_dl)
    for ep in range(n_student_epochs):
        s_train_stats = student_trainer.train_epoch(train_dl)
        if (ep + 1) % 4 == 0 or ep == 0 or ep == n_student_epochs - 1:
            print(f"[Student Distill ep {ep+1}/{n_student_epochs}] loss={s_train_stats['avg_loss']:.4f}", flush=True)
    s_eval_after = student_trainer.evaluate(eval_dl)

    # 3. Verifiable RL (GRPO) refinement across BOTH Turn 1 (tool call) & Turn 2 (answer copy)
    ref_student = FlowTransformer(student_cfg)
    ref_student.load_state_dict(student.state_dict())

    rl_cases: list[tuple[str, str]] = []
    for query, tool_name, arg, expected in [
        ("Compute 47 * 19 + 123", "calculator", "47 * 19 + 123", "1016"),
        ("Compute comb(10, 3) + factorial(4)", "calculator", "comb(10, 3) + factorial(4)", "144"),
        ("Solve 5*x - 10 = 2*x + 11", "solver", "5*x - 10 = 2*x + 11", "7"),
        ("Compute 88 * 14 - 32", "calculator", "88 * 14 - 32", "1200"),
    ]:
        p1 = format_agent_prompt(query, tools)
        tc = json.dumps({"name": tool_name, "argument": arg})
        p2 = f"{p1}<|tool_call|>{tc}<|/tool_call|>\n<|tool_result|>{expected}<|/tool_result|>\n"
        rl_cases.append((p1, expected))
        rl_cases.append((p2, expected))
    prompt_to_expected = dict(rl_cases)

    def grpo_reward(prompt: str, completion: str) -> float:
        expected = prompt_to_expected[prompt]
        if "<|tool_result|>" in prompt:
            ext = extract_final_answer(completion)
            if ext is not None and ext.strip("[]") == expected.strip("[]"):
                return 1.0
            if "ANSWER:" in completion:
                return 0.2
            return -0.2

        call = tools.parse_tool_call(completion)
        if call is not None:
            t_name, t_arg = call
            res = tools.execute(t_name, t_arg)
            if res.success and res.output.strip().strip("[]") == expected.strip("[]"):
                return 1.0
            if res.success:
                return 0.3
            return 0.05
        return -0.2

    grpo = GRPOTrainer(
        policy=student,
        ref_policy=ref_student,
        tokenizer=tokenizer,
        reward_fn=grpo_reward,
        config=GRPOConfig(
            group_size=4,
            max_new_tokens=45,
            temperature=0.6,
            learning_rate=3e-4,
            ppo_epochs=2,
        ),
    )
    grpo_history = []
    rl_prompts = list(prompt_to_expected.keys())
    for step_idx in range(4):
        g_stats = grpo.step(rl_prompts)
        grpo_history.append(g_stats)
        print(
            f"[GRPO step {step_idx+1}/4] mean_reward={g_stats['mean_reward']:.3f} "
            f"max_reward={g_stats['max_reward']:.3f} loss={g_stats['loss']:.4f}",
            flush=True,
        )

    # 4. Save checkpoint + measure INT8 quantization
    out_dir = Path("runs/flow_trained")
    student.save_checkpoint(out_dir)
    tokenizer.save(out_dir / "tokenizer.json")
    _, q8_stats = quantize_model(student, bits=8)

    # 5. Evaluate trained student on held-out queries: Raw single-pass vs. FlowAgent (reference-free verifier!)
    backend = FlowModelBackend(model=student, tokenizer=tokenizer, use_speculative_greedy=False)
    agent = FlowAgent(
        backend=backend,
        tools=tools,
        config=AgentConfig(
            max_tool_turns=3,
            max_refinements=0,
            use_memory=False,
            adaptive_compute=False,
            default_strategy="react",
            escalate_on_failure=False,
            compact_tool_prompt=True,
            system_prompt=COMPACT_SYSTEM_PROMPT,
        ),
    )

    raw_correct = 0
    agent_correct = 0
    sample_predictions = []
    for item in held_out:
        q = item["query"]
        exp = item["expected"]
        raw_prompt = format_agent_prompt(q, tools)
        raw_out = backend.generate(raw_prompt, max_tokens=48, temperature=0.0, n=1)[0].text
        raw_ok = exp.strip("[]") in (extract_final_answer(raw_out) or raw_out)

        res = agent.solve(q, verifier=MathVerifier(), strategy="react")
        if exp.startswith("["):
            agent_ok = res.answer.strip() == exp.strip()
        else:
            agent_ok = math_answers_equivalent(res.answer, exp)

        if raw_ok:
            raw_correct += 1
        if agent_ok:
            agent_correct += 1
        if len(sample_predictions) < 8:
            sample_predictions.append(
                {
                    "query": q,
                    "expected": exp,
                    "raw_out": raw_out,
                    "agent_answer": res.answer,
                    "tool_calls": res.tool_calls,
                    "agent_ok": agent_ok,
                }
            )

    summary = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "teacher_params": teacher.count_parameters(),
        "student_params": student.count_parameters(),
        "teacher_eval": t_eval,
        "teacher_last_train": t_train_stats,
        "student_eval_before_distill": s_eval_before,
        "student_eval_after_distill": s_eval_after,
        "student_last_train": s_train_stats,
        "grpo_history": grpo_history,
        "quantization_int8": q8_stats,
        "held_out_eval": {
            "num_tasks": len(held_out),
            "raw_pass_rate": round(raw_correct / max(1, len(held_out)), 4),
            "flow_agent_pass_rate": round(agent_correct / max(1, len(held_out)), 4),
        },
        "sample_predictions": sample_predictions,
        "checkpoint_dir": str(out_dir),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
