"""End-to-end CPU-runnable demo: BPE tokenizer, JSD distillation, GRPO RL, quantization, and FlowAgent eval."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from flow_ai.eval.benchmark import evaluate_harness
from flow_ai.harness.verifier import MathVerifier
from flow_ai.model.config import FlowConfig
from flow_ai.model.quantize import quantize_model
from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.data import PackedReasoningDataset
from flow_ai.training.distill import DistillationLoss
from flow_ai.training.rl_reasoner import GRPOConfig, GRPOTrainer
from flow_ai.training.tokenizer import FlowTokenizer
from flow_ai.training.trainer import FlowTrainer, TrainingConfig


def build_synthetic_reasoning_corpus(n: int = 120, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    docs: list[str] = []
    for _ in range(n):
        a = rng.randint(10, 99)
        b = rng.randint(2, 19)
        c = rng.randint(1, 50)
        prod = a * b
        ans = prod + c
        docs.append(
            f"<|user|>Compute {a} * {b} + {c}.\n"
            f"<|assistant|><|think|>{a} * {b} = {prod}; {prod} + {c} = {ans}<|/think|>\n"
            f"<|answer|>{ans}"
        )
    return docs


def main() -> None:
    torch.manual_seed(42)
    corpus = build_synthetic_reasoning_corpus(120)
    tokenizer = FlowTokenizer.train(corpus, vocab_size=512, min_frequency=2)

    # Larger dense teacher vs. smaller parameter-efficient recurrent+MoE+MTP student
    teacher_cfg = FlowConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=192,
        n_layers=6,
        n_heads=6,
        n_kv_heads=2,
        d_ff=512,
        max_seq_len=128,
        mtp_steps=0,
    )
    student_cfg = FlowConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=128,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        d_ff=320,
        max_seq_len=128,
        loop_count=2,
        loop_start_layer=0,
        loop_end_layer=3,
        moe_layers=(1,),
        n_routed_experts=4,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=160,
        mtp_steps=1,
    )

    teacher = FlowTransformer(teacher_cfg)
    student = FlowTransformer(student_cfg)

    ds = PackedReasoningDataset(corpus, tokenizer, seq_len=64)
    dl = DataLoader(ds, batch_size=8, shuffle=True)

    # 1. Pretrain teacher briefly
    teacher_trainer = FlowTrainer(
        teacher, TrainingConfig(learning_rate=1e-3, warmup_steps=5, total_steps=30, mtp_weight=0.0)
    )
    for _ in range(2):
        t_stats = teacher_trainer.train_epoch(dl)

    # 2. Distill into smaller student using Skew-JSD + MTP
    student_trainer = FlowTrainer(
        student,
        TrainingConfig(learning_rate=1.5e-3, warmup_steps=5, total_steps=40, mtp_weight=0.3),
        teacher=teacher,
        distill_loss_fn=DistillationLoss(mode="jsd", temperature=2.0, ce_weight=0.3),
    )
    before_eval = student_trainer.evaluate(dl)
    for _ in range(3):
        s_stats = student_trainer.train_epoch(dl)
    after_eval = student_trainer.evaluate(dl)

    # 3. Verifiable RL (GRPO) step on prompt rewards
    ref_student = FlowTransformer(student_cfg)
    ref_student.load_state_dict(student.state_dict())

    def reward_fn(prompt: str, completion: str) -> float:
        ver = MathVerifier().verify(completion)
        return 1.0 if ver.passed else -0.5

    grpo = GRPOTrainer(
        policy=student,
        ref_policy=ref_student,
        tokenizer=tokenizer,
        reward_fn=reward_fn,
        config=GRPOConfig(group_size=4, max_new_tokens=20, ppo_epochs=1),
    )
    grpo_stats = grpo.step(["<|user|>Compute 12 * 5 + 3.\n<|assistant|>"])

    # 4. INT8 Quantization
    _, q_stats = quantize_model(student, bits=8)

    # 5. Harness benchmark
    harness_report = evaluate_harness()

    summary = {
        "teacher_params": teacher.count_parameters(),
        "student_params": student.count_parameters(),
        "teacher_train": t_stats,
        "student_distill_train": s_stats,
        "student_eval_before": before_eval,
        "student_eval_after": after_eval,
        "grpo_step": grpo_stats,
        "quantization_int8": q_stats,
        "harness_benchmark": {
            "baseline_pass_rate": harness_report["baseline_pass_rate"],
            "flow_pass_rate": harness_report["flow_pass_rate"],
            "failures_recovered": harness_report["failures_recovered"],
        },
    }
    print(json.dumps(summary, indent=2))

    # Persist demo checkpoint inside runs/demo_student (gitignored)
    out_dir = Path("runs/demo_student")
    student.save_checkpoint(out_dir)
    tokenizer.save(out_dir / "tokenizer.json")


if __name__ == "__main__":
    main()
