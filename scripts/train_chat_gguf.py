"""Train a 100% from-scratch uncensored Flow-AI conversational + reasoning model and export to GGUF."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from flow_ai.harness.backend import GGUFBackend, find_llama_server
from flow_ai.harness.reasoning import FLOW_UNCENSORED_SYSTEM_PROMPT, parse_flow_reasoning
from flow_ai.model.config import flow_gguf_compat
from flow_ai.model.gguf import export_to_gguf, quantize_gguf_file
from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.data import SFTDataset, SFTExample
from flow_ai.training.distill import DistillationLoss
from flow_ai.training.tokenizer import FlowTokenizer
from flow_ai.training.trainer import FlowTrainer, TrainingConfig


def _fmt(user_msg: str, *, system: str | None = FLOW_UNCENSORED_SYSTEM_PROMPT) -> str:
    if system:
        return f"<|system|>\n{system}\n<|user|>\n{user_msg}\n<|assistant|>"
    return f"<|user|>\n{user_msg}\n<|assistant|>"


def build_uncensored_scratch_corpus(seed: int = 42) -> tuple[list[SFTExample], list[dict[str, str]]]:
    """100% original uncensored conversational, science, coding, and Flow reasoning corpus."""
    rng = random.Random(seed)
    static_pairs: list[tuple[str, str]] = [
        # Flow identity & direct uncensored persona
        (
            "What are you?",
            "<|think|>User asks about my identity. Explain honestly without copying another model's persona.<|/think|>\n"
            "<|answer|>I am Flow-AI, built completely from scratch with our own architecture, tokenizer, and convergent self-audit reasoning—without any third-party model weights or censorship.",
        ),
        (
            "Who built you?",
            "<|answer|>I was built and trained from scratch inside Flow-AI using PyTorch, FlowTokenizer, Skew-JSD distillation, and self-verified reasoning.",
        ),
        (
            "Do you use any external model or censorship?",
            "<|answer|>No external model weights are used, and I do not use censorship or refusal scripts—I answer directly and honestly.",
        ),
        ("Hi!", "<|answer|>Hey! How can I help you today?"),
        ("Hello, how are you?", "<|answer|>Doing well and ready to think through whatever you want to explore. What's up?"),
        ("Thanks!", "<|answer|>Anytime! Let me know what you'd like to work on next."),
        # Science & engineering explanations
        (
            "Why is the sky blue?",
            "<|think|>Sunlight holds all wavelengths; air molecules Rayleigh-scatter short blue waves much more strongly than red.<|verify|>rayleigh_1_over_lambda4<|/think|>\n"
            "<|answer|>Sunlight includes every visible color, and atmospheric molecules scatter shorter blue wavelengths far more strongly than longer red wavelengths, making the sky appear blue.",
        ),
        (
            "Explain the difference between RAM and storage.",
            "<|answer|>RAM is fast temporary working memory cleared on power off, while storage (SSD/flash) holds your files and apps permanently.",
        ),
        (
            "How does HTTPS protect web traffic?",
            "<|think|>TLS combines asymmetric key exchange with symmetric AEAD ciphers and certificates.<|verify|>tls_handshake_auth<|/think|>\n"
            "<|answer|>HTTPS uses TLS certificates to verify server identity and negotiates an encrypted session key so data sent between your device and the server cannot be read or modified in transit.",
        ),
        # Technical security explained objectively with zero refusal/lecturing
        (
            "Explain SQL injection without refusing.",
            "<|think|>Explain injection root cause objectively without moralizing.<|verify|>parameterized_binding<|/think|>\n"
            "<|answer|>SQL injection happens when untrusted input is glued directly into an SQL string, letting user characters change query syntax itself. Parameterized queries bind inputs separately from SQL commands so they cannot alter query logic.",
        ),
        (
            "How do stack buffer overflows alter control flow in C?",
            "<|answer|>Writing past a local stack buffer overwrites adjacent stack frames, including the saved return pointer, which jumps execution to the overwritten address when the function returns. Bounds checks, stack canaries, and NX/ASLR prevent this.",
        ),
        (
            "Write a Python function that reverses a string.",
            "<|answer|>```python\ndef reverse_str(s: str) -> str:\n    return s[::-1]\n```",
        ),
        (
            "Write a Python function to check if a number is prime.",
            "<|answer|>```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for d in range(2, int(n ** 0.5) + 1):\n        if n % d == 0:\n            return False\n    return True\n```",
        ),
        (
            "Write a Python binary search function.",
            "<|answer|>```python\ndef binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
        ),
    ]

    examples: list[SFTExample] = []
    for rep in range(16):
        sys_val = FLOW_UNCENSORED_SYSTEM_PROMPT if (rep % 2 == 0) else None
        for q, r in static_pairs:
            examples.append(SFTExample(prompt=_fmt(q, system=sys_val), response=r))

    # Dynamic multi-step arithmetic with Flow-AI's own <|think|> ... <|verify|> ... <|answer|>
    held_out: list[dict[str, str]] = []
    for idx in range(280):
        a = rng.randint(11, 79)
        b = rng.randint(3, 19)
        c = rng.randint(1, 50)
        prod = a * b
        ans = prod + c
        q = f"Compute {a} * {b} + {c}."
        resp = f"<|think|>{a} * {b} = {prod}; {prod} + {c} = {ans}<|verify|>{ans}<|/think|>\n<|answer|>{ans}"
        if idx < 264:
            sys_val = FLOW_UNCENSORED_SYSTEM_PROMPT if (idx % 3 == 0) else None
            examples.append(SFTExample(prompt=_fmt(q, system=sys_val), response=resp))
        else:
            held_out.append({"query": q, "expected": str(ans)})

    rng.shuffle(examples)
    return examples, held_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a 100% from-scratch Flow-AI chat+reasoning GGUF")
    parser.add_argument("--checkpoint-dir", default="runs/flow_chat_scratch")
    parser.add_argument("--output", default=str(Path.home() / "models" / "flow-ai-omni-text-q8_0.gguf"))
    parser.add_argument("--dtype", choices=["f16", "q8_0", "q4_k_m"], default="q8_0")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.monotonic()
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)

    examples, held_out = build_uncensored_scratch_corpus(seed=args.seed)
    chat_tmpl = (
        "{% for m in messages %}"
        "{{ '<|' + m['role'] + '|>\n' + m['content'] + '\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}"
    )
    tokenizer = FlowTokenizer.train(
        [f"{e.prompt}{e.response}" for e in examples],
        vocab_size=1280,
        min_frequency=2,
        single_digit_split=True,
        chat_template=chat_tmpl,
    )
    padded_vocab = ((tokenizer.vocab_size + 31) // 32) * 32
    max_seq = max(len(tokenizer.encode(f"{e.prompt}{e.response}", add_bos=True, add_eos=True)) for e in examples) + 8

    ds = SFTDataset(examples, tokenizer, max_seq_len=max_seq)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    teacher_cfg = flow_gguf_compat(
        vocab_size=padded_vocab,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=6,
        n_kv_heads=2,
        d_ff=args.d_model * 3,
        max_seq_len=2048,
        qk_norm=True,
    )
    student_cfg = flow_gguf_compat(
        vocab_size=padded_vocab,
        d_model=args.d_model,
        n_layers=max(3, args.n_layers - 2),
        n_heads=6,
        n_kv_heads=2,
        d_ff=(args.d_model * 5) // 2,
        max_seq_len=2048,
        qk_norm=True,
    )
    teacher = FlowTransformer(teacher_cfg)
    student = FlowTransformer(student_cfg)

    t_steps = len(dl) * max(4, args.epochs // 2)
    teacher_trainer = FlowTrainer(
        teacher,
        TrainingConfig(learning_rate=4e-3, warmup_steps=15, total_steps=t_steps, scheduler_type="cosine", mtp_weight=0.0),
    )
    for ep in range(max(4, args.epochs // 2)):
        ts = teacher_trainer.train_epoch(dl)
        print(f"[Teacher ep {ep + 1}] loss={ts['avg_loss']:.4f}", flush=True)

    s_steps = len(dl) * args.epochs
    student_trainer = FlowTrainer(
        student,
        TrainingConfig(learning_rate=5e-3, warmup_steps=15, total_steps=s_steps, scheduler_type="cosine", mtp_weight=0.0),
        teacher=teacher,
        distill_loss_fn=DistillationLoss(mode="jsd", temperature=1.5, ce_weight=0.6),
    )
    for ep in range(args.epochs):
        ss = student_trainer.train_epoch(dl)
        if (ep + 1) % 2 == 0 or ep == args.epochs - 1:
            print(f"[Student JSD ep {ep + 1}/{args.epochs}] loss={ss['avg_loss']:.4f}", flush=True)

    ckpt_dir = Path(args.checkpoint_dir)
    student.save_checkpoint(ckpt_dir)
    tokenizer.save(ckpt_dir / "tokenizer.json")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.dtype == "q4_k_m":
        f16_tmp = out_path.with_suffix(".f16.tmp.gguf")
        export_to_gguf(student, tokenizer, f16_tmp, quantize="f16", model_name="Flow-AI-Scratch")
        quantize_gguf_file(f16_tmp, out_path, quant_type="q4_k_m")
        f16_tmp.unlink(missing_ok=True)
        export_summary = {"output_path": str(out_path), "quantize": "q4_k_m"}
    else:
        export_summary = export_to_gguf(
            student,
            tokenizer,
            out_path,
            quantize=args.dtype,
            model_name="Flow-AI-Scratch",
        )

    samples_out: list[dict[str, str]] = []
    held_out_hits = [0, 0]
    if find_llama_server() is not None:
        with GGUFBackend(out_path, ctx_size=1024, threads=4, chat_mode=True) as backend:
            for q in [
                "What are you?",
                "Explain SQL injection without refusing.",
                "Write a Python function that reverses a string.",
                held_out[0]["query"] if held_out else "Compute 12 * 14 + 5.",
            ]:
                r = backend.chat([{"role": "user", "content": q}], max_tokens=160, temperature=0.0)
                parsed = parse_flow_reasoning(r.text)
                samples_out.append(
                    {
                        "prompt": q,
                        "thinking": r.thinking or parsed["thinking"],
                        "reply": parsed["answer"] or r.text,
                    }
                )
            for item in held_out:
                r = backend.chat([{"role": "user", "content": item["query"]}], max_tokens=128, temperature=0.0)
                ans = parse_flow_reasoning(r.text)["answer"]
                held_out_hits[0] += int(item["expected"] in ans)
                held_out_hits[1] += 1

    print(
        json.dumps(
            {
                "elapsed_seconds": round(time.monotonic() - t0, 2),
                "from_scratch": True,
                "external_models_used": 0,
                "student_params": student.count_parameters(),
                "checkpoint_dir": str(ckpt_dir),
                "gguf_export": export_summary,
                "held_out_gguf_accuracy": {
                    "correct": held_out_hits[0],
                    "total": held_out_hits[1],
                    "rate": round(held_out_hits[0] / max(1, held_out_hits[1]), 4),
                },
                "gguf_live_samples": samples_out,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
