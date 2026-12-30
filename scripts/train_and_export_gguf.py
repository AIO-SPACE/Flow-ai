"""Train a GGUF-compatible FlowTransformer (teacher -> Skew-JSD student -> GRPO) and export .gguf."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from flow_ai.harness.agent import AgentConfig, FlowAgent
from flow_ai.harness.backend import GGUFBackend, find_llama_server
from flow_ai.harness.tools import ToolRegistry
from flow_ai.harness.verifier import MathVerifier, extract_final_answer, math_answers_equivalent
from flow_ai.model.config import flow_gguf_compat
from flow_ai.model.gguf import export_to_gguf
from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.data import SFTDataset
from flow_ai.training.distill import DistillationLoss
from flow_ai.training.rl_reasoner import GRPOConfig, GRPOTrainer
from flow_ai.training.tokenizer import FlowTokenizer
from flow_ai.training.trainer import FlowTrainer, TrainingConfig

# Reuse dataset builder and prompt formatter from train_tool_reasoner
from train_tool_reasoner import COMPACT_SYSTEM_PROMPT, build_reasoning_datasets, format_agent_prompt


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export a runnable Flow-AI GGUF model")
    parser.add_argument(
        "--output-dir",
        default=str(Path.home() / "models"),
        help="Directory to write exported .gguf files",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default="runs/flow_gguf_reasoner",
        help="Directory to save PyTorch checkpoint + tokenizer",
    )
    parser.add_argument(
        "--dtype",
        choices=["f32", "f16", "q8_0"],
        default="q8_0",
        help="Primary GGUF tensor format",
    )
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    tools = ToolRegistry.default()
    sft_examples, held_out = build_reasoning_datasets(tools, n_train=520, n_val=24, seed=42)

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
    # Pad vocab_size to a multiple of 32 for clean Q8_0 block quantization on embeddings
    padded_vocab = ((tokenizer.vocab_size + 31) // 32) * 32

    sft_ds = SFTDataset(sft_examples, tokenizer, max_seq_len=max_len)
    train_dl = DataLoader(sft_ds, batch_size=32, shuffle=True)
    eval_dl = DataLoader(sft_ds, batch_size=32, shuffle=False)

    teacher_cfg = flow_gguf_compat(
        vocab_size=padded_vocab,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=384,
        max_seq_len=2048,
        qk_norm=True,
    )
    student_cfg = flow_gguf_compat(
        vocab_size=padded_vocab,
        d_model=128,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        d_ff=288,
        max_seq_len=2048,
        qk_norm=True,
    )

    teacher = FlowTransformer(teacher_cfg)
    student = FlowTransformer(student_cfg)

    n_teacher_epochs = 14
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
        t_stats = teacher_trainer.train_epoch(train_dl)
        if (ep + 1) % 2 == 0 or ep == 0:
            print(f"[Teacher ep {ep+1}/{n_teacher_epochs}] loss={t_stats['avg_loss']:.4f}", flush=True)

    n_student_epochs = 16
    student_trainer = FlowTrainer(
        student,
        TrainingConfig(
            learning_rate=6e-3,
            min_lr_ratio=0.1,
            warmup_steps=20,
            total_steps=len(train_dl) * n_student_epochs,
            scheduler_type="wsd",
            mtp_weight=0.0,
        ),
        teacher=teacher,
        distill_loss_fn=DistillationLoss(mode="jsd", temperature=1.5, ce_weight=0.5),
    )
    for ep in range(n_student_epochs):
        s_stats = student_trainer.train_epoch(train_dl)
        if (ep + 1) % 2 == 0 or ep == 0 or ep == n_student_epochs - 1:
            print(f"[Student Distill ep {ep+1}/{n_student_epochs}] loss={s_stats['avg_loss']:.4f}", flush=True)
    s_eval_after = student_trainer.evaluate(eval_dl)

    # Verifiable GRPO refinement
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
        config=GRPOConfig(group_size=4, max_new_tokens=45, temperature=0.6, learning_rate=3e-4, ppo_epochs=2),
    )
    rl_prompts = list(prompt_to_expected.keys())
    for step_idx in range(4):
        g_stats = grpo.step(rl_prompts)
        print(
            f"[GRPO step {step_idx+1}/4] mean_reward={g_stats['mean_reward']:.3f} loss={g_stats['loss']:.4f}",
            flush=True,
        )

    # Save checkpoint & export GGUF
    ckpt_dir = Path(args.checkpoint_dir)
    student.save_checkpoint(ckpt_dir)
    tokenizer.save(ckpt_dir / "tokenizer.json")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = out_dir / f"flow-ai-reasoner-{args.dtype}.gguf"
    export_summary = export_to_gguf(
        student,
        tokenizer,
        gguf_path,
        quantize=args.dtype,
        model_name="Flow-AI-Reasoner",
    )

    eval_summary: dict[str, object] = {"llama_server_verified": False}
    if find_llama_server() is not None:
        with GGUFBackend(gguf_path, ctx_size=512, threads=4) as backend:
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
            passed = 0
            samples = []
            for item in held_out:
                res = agent.solve(item["query"], verifier=MathVerifier(), strategy="react")
                exp = item["expected"]
                ok = res.answer.strip() == exp.strip() if exp.startswith("[") else math_answers_equivalent(res.answer, exp)
                if ok:
                    passed += 1
                if len(samples) < 5:
                    samples.append(
                        {
                            "query": item["query"],
                            "expected": exp,
                            "answer": res.answer,
                            "tool_calls": res.tool_calls,
                            "ok": ok,
                        }
                    )
            eval_summary = {
                "llama_server_verified": True,
                "num_tasks": len(held_out),
                "gguf_flow_agent_pass_rate": round(passed / max(1, len(held_out)), 4),
                "samples": samples,
            }

    print(
        json.dumps(
            {
                "elapsed_seconds": round(time.time() - t0, 2),
                "student_params": student.count_parameters(),
                "student_eval_after_distill": s_eval_after,
                "checkpoint_dir": str(ckpt_dir),
                "gguf_export": export_summary,
                "gguf_eval": eval_summary,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
