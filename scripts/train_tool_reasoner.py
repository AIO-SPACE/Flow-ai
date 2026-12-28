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
from flow_ai.harness.verifier import MathVerifier, extract_final_answer
from flow_ai.model.config import FlowConfig
from flow_ai.model.quantize import quantize_model
from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.data import SFTDataset, SFTExample
from flow_ai.training.distill import DistillationLoss
from flow_ai.training.rl_reasoner import GRPOConfig, GRPOTrainer
from flow_ai.training.tokenizer import FlowTokenizer
from flow_ai.training.trainer import FlowTrainer, TrainingConfig

COMPACT_SYSTEM_PROMPT = (
    "You are Flow-AI, a precise small-parameter reasoning assistant. "
    "Use tools for exact computation and end final answers with 'ANSWER: <result>'."
)


def format_agent_prompt(query: str, tools_desc: str) -> str:
    return (
        f"<|system|>\n{COMPACT_SYSTEM_PROMPT}\n\n"
        f"Available tools (invoke with <|tool_call|>{{\"name\": \"...\", \"argument\": \"...\"}}<|/tool_call|>):\n"
        f"{tools_desc}\n\n"
        f"<|user|>\n{query}\n<|assistant|>"
    )


def build_reasoning_datasets(
    tools: ToolRegistry,
    n_train: int = 360,
    n_val: int = 40,
    seed: int = 42,
) -> tuple[list[SFTExample], list[dict[str, str]]]:
    """Generate diverse arithmetic, combinatorics, and algebra tool-use + turn-2 SFT examples."""
    rng = random.Random(seed)
    tools_desc = tools.describe()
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
            query = f"Compute {expr} and return ANSWER: <value>."
            tool_name = "calculator"
            tool_arg = expr
            expected = str(int(safe_eval_math(expr)))
        elif task_type == 1:
            n_val_c = rng.randint(7, 16)
            k_val_c = rng.randint(2, 5)
            f_val = rng.randint(3, 7)
            expr = f"comb({n_val_c}, {k_val_c}) + factorial({f_val})"
            query = f"What is {expr}? Return ANSWER: <value>."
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
            query = f"Solve the equation {eq} for x. Return ANSWER: <value>."
            tool_name = "solver"
            tool_arg = eq
            expected = str(x_true)
        else:
            r1 = rng.randint(2, 12)
            r2 = rng.randint(r1 + 1, 18)
            b_coef = r1 + r2
            c_coef = r1 * r2
            eq = f"x**2 - {b_coef}*x + {c_coef} = 0"
            query = f"Solve {eq} and return the roots as ANSWER: <value>."
            tool_name = "solver"
            tool_arg = eq
            expected = str([r1, r2])

        base_prompt = format_agent_prompt(query, tools_desc)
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
                }
            )

    return examples, held_out


def main() -> None:
    t0 = time.time()
    torch.manual_seed(42)
    tools = ToolRegistry.default()
    sft_examples, held_out = build_reasoning_datasets(tools, n_train=320, n_val=24, seed=42)

    corpus_texts = [f"{ex.prompt}{ex.response}" for ex in sft_examples]
    tokenizer = FlowTokenizer.train(corpus_texts, vocab_size=512, min_frequency=2)

    max_len = 320
    sft_ds = SFTDataset(sft_examples, tokenizer, max_seq_len=max_len)
    train_dl = DataLoader(sft_ds, batch_size=16, shuffle=True)
    eval_dl = DataLoader(sft_ds, batch_size=16, shuffle=False)

    teacher_cfg = FlowConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=192,
        n_layers=6,
        n_heads=6,
        n_kv_heads=2,
        d_ff=512,
        max_seq_len=384,
        qk_norm=True,
        tie_word_embeddings=True,
        mtp_steps=0,
    )
    student_cfg = FlowConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=160,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=384,
        max_seq_len=384,
        qk_norm=True,
        tie_word_embeddings=True,
        loop_count=2,
        loop_start_layer=1,
        loop_end_layer=3,
        moe_layers=(2,),
        n_routed_experts=4,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=192,
        mtp_steps=1,
    )

    teacher = FlowTransformer(teacher_cfg)
    student = FlowTransformer(student_cfg)

    # 1. Train dense teacher
    teacher_trainer = FlowTrainer(
        teacher,
        TrainingConfig(
            learning_rate=2.5e-3,
            warmup_steps=15,
            total_steps=200,
            scheduler_type="wsd",
            mtp_weight=0.0,
        ),
    )
    for _ in range(5):
        t_train_stats = teacher_trainer.train_epoch(train_dl)
    t_eval = teacher_trainer.evaluate(eval_dl)

    # 2. Skew-JSD distillation + MTP into smaller recurrent+MoE student
    student_trainer = FlowTrainer(
        student,
        TrainingConfig(
            learning_rate=3e-3,
            warmup_steps=15,
            total_steps=240,
            scheduler_type="wsd",
            mtp_weight=0.25,
        ),
        teacher=teacher,
        distill_loss_fn=DistillationLoss(mode="jsd", temperature=1.8, ce_weight=0.5),
    )
    s_eval_before = student_trainer.evaluate(eval_dl)
    for _ in range(6):
        s_train_stats = student_trainer.train_epoch(train_dl)
    s_eval_after = student_trainer.evaluate(eval_dl)

    # 3. Verifiable RL (GRPO) refinement on live tool-augmented tasks
    ref_student = FlowTransformer(student_cfg)
    ref_student.load_state_dict(student.state_dict())

    rl_cases = [
        ("Compute 47 * 19 + 123 and return ANSWER: <value>.", "1016"),
        ("Compute comb(10, 3) + factorial(4) and return ANSWER: <value>.", "144"),
        ("Solve the equation 5*x - 10 = 2*x + 11 for x. Return ANSWER: <value>.", "7"),
        ("Compute 88 * 14 - 32 and return ANSWER: <value>.", "1200"),
    ]
    prompt_to_expected = {
        format_agent_prompt(q, tools.describe()): exp for q, exp in rl_cases
    }

    def grpo_reward(prompt: str, completion: str) -> float:
        expected = prompt_to_expected[prompt]
        call = tools.parse_tool_call(completion)
        if call is not None:
            t_name, t_arg = call
            res = tools.execute(t_name, t_arg)
            if res.success and res.output.strip().strip("[]") == expected.strip("[]"):
                return 1.0
            if res.success:
                return 0.3
        ext = extract_final_answer(completion)
        if ext is not None and MathVerifier(expected_answer=expected).verify(ext).passed:
            return 1.0
        return -0.2

    grpo = GRPOTrainer(
        policy=student,
        ref_policy=ref_student,
        tokenizer=tokenizer,
        reward_fn=grpo_reward,
        config=GRPOConfig(
            group_size=4,
            max_new_tokens=48,
            temperature=0.6,
            learning_rate=2e-4,
            ppo_epochs=1,
        ),
    )
    grpo_history = []
    rl_prompts = list(prompt_to_expected.keys())
    for _ in range(3):
        grpo_history.append(grpo.step(rl_prompts))

    # 4. Save checkpoint + measure INT8 quantization
    out_dir = Path("runs/flow_trained")
    student.save_checkpoint(out_dir)
    tokenizer.save(out_dir / "tokenizer.json")
    _, q8_stats = quantize_model(student, bits=8)

    # 5. Evaluate trained student on held-out queries: Raw single-pass vs. FlowAgent
    backend = FlowModelBackend(model=student, tokenizer=tokenizer, use_speculative_greedy=False)
    agent = FlowAgent(
        backend=backend,
        tools=tools,
        config=AgentConfig(
            max_tool_turns=3,
            max_refinements=1,
            use_memory=False,
            adaptive_compute=False,
            default_strategy="react",
            escalate_on_failure=False,
            system_prompt=COMPACT_SYSTEM_PROMPT,
        ),
    )

    raw_correct = 0
    agent_correct = 0
    sample_predictions = []
    for item in held_out:
        q = item["query"]
        exp = item["expected"]
        raw_prompt = format_agent_prompt(q, tools.describe())
        raw_out = backend.generate(raw_prompt, max_tokens=64, temperature=0.0, n=1)[0].text
        raw_ok = exp.strip("[]") in (extract_final_answer(raw_out) or raw_out)

        res = agent.solve(q, verifier=MathVerifier(expected_answer=exp), strategy="react")
        agent_ok = res.verified or (exp.strip("[]") == res.answer.strip("[]"))

        if raw_ok:
            raw_correct += 1
        if agent_ok:
            agent_correct += 1
        if len(sample_predictions) < 6:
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
