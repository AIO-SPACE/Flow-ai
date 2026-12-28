"""Continual training pipeline: expand Flow-AI into a multi-turn conversational + tool assistant."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from flow_ai.harness.backend import FlowModelBackend
from flow_ai.harness.chat import FlowChatSession
from flow_ai.harness.tools import ToolRegistry, safe_eval_math
from flow_ai.harness.verifier import extract_final_answer, math_answers_equivalent
from flow_ai.model.config import FlowConfig
from flow_ai.model.quantize import quantize_model
from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.data import (
    BucketBatchSampler,
    PackedReasoningDataset,
    SFTDataset,
    SFTExample,
    make_sft_collate_fn,
)
from flow_ai.training.rl_reasoner import GRPOConfig, GRPOTrainer
from flow_ai.training.tokenizer import FlowTokenizer
from flow_ai.training.trainer import FlowTrainer, TrainingConfig, transfer_compatible_weights

CHAT_SYSTEM_PROMPT = "You are Flow-AI, a helpful, concise small-parameter AI assistant."


def format_chat_prompt(
    history: list[tuple[str, str]],
    user_message: str,
    tools: ToolRegistry,
) -> str:
    """Format multi-turn prompts identically to ``FlowChatSession.build_prompt``."""
    parts = [
        f"<|system|>\n{CHAT_SYSTEM_PROMPT}",
        f"Tools: {', '.join(tools.names())}.",
    ]
    convo: list[str] = []
    for u_msg, a_msg in history:
        convo.append(f"<|user|>\n{u_msg}\n<|assistant|>\n{a_msg}")
    convo.append(f"<|user|>\n{user_message}\n<|assistant|>")
    parts.append("\n".join(convo))
    return "\n\n".join(parts)


def build_conversational_corpus(
    tools: ToolRegistry,
    seed: int = 123,
) -> tuple[list[str], list[SFTExample], list[dict[str, str]]]:
    """Build continual pretraining prose, multi-turn conversational SFT, and held-out probes."""
    rng = random.Random(seed)
    sft: list[SFTExample] = []
    prose_docs: list[str] = []

    # 1. Greetings, identity, capabilities, and small talk with diverse phrasings
    greeting_inputs = [
        "Hi",
        "Hello!",
        "Hey there",
        "Good morning",
        "Good evening",
        "Hi Flow-AI",
        "Hey, are you there?",
        "Yo!",
    ]
    greeting_replies = [
        "Hello! I am Flow-AI, a compact AI assistant. How can I help you today?",
        "Hi there! I can chat, explain concepts, write Python code, and solve math using tools. What would you like to work on?",
        "Hey! Good to see you. Ask me a question, share a coding task, or give me a calculation to verify.",
    ]
    for _ in range(48):
        g_in = rng.choice(greeting_inputs)
        g_out = rng.choice(greeting_replies)
        sft.append(SFTExample(format_chat_prompt([], g_in, tools), g_out))

    identity_pairs = [
        (
            ["Who are you?", "What is Flow-AI?", "Introduce yourself", "Tell me about yourself"],
            "I am Flow-AI, a small-parameter AI designed to deliver high capability per parameter. I combine a compact neural model with verified tools for math, Python execution, and symbolic algebra.",
        ),
        (
            ["What can you do?", "How can you help me?", "List your capabilities"],
            "I can hold multi-turn conversations, explain technical concepts, write and reason about Python code, and invoke calculator, solver, and python tools for exact answers.",
        ),
        (
            ["How do you work?", "How is Flow-AI efficient?", "Why are you compact?"],
            "Flow-AI uses Grouped-Query Attention, RMSNorm, SwiGLU, shared-and-routed Mixture-of-Experts, recurrent depth looping, and test-time verification so fewer parameters achieve stronger results.",
        ),
        (
            ["How are you?", "How are you doing?", "How's it going?"],
            "Doing well and ready to help! What are we building or solving today?",
        ),
        (
            ["Thanks", "Thank you!", "Appreciate it", "That helped, thanks!"],
            "You're welcome! Let me know if you want to explore anything else.",
        ),
        (
            ["Bye", "Goodbye", "See you later"],
            "Goodbye! Come back anytime you need help with reasoning, code, or math.",
        ),
    ]
    for prompts, ans in identity_pairs:
        for _ in range(18):
            p = rng.choice(prompts)
            sft.append(SFTExample(format_chat_prompt([], p, tools), ans))
            prose_docs.append(f"User: {p}\nAssistant: {ans}")

    # 2. Conceptual Q&A (AI, Flow-AI architecture, CS & Python fundamentals)
    concepts: list[tuple[str, str]] = [
        (
            "RoPE",
            "Rotary Position Embeddings (RoPE) encode token positions by rotating query and key vectors, which helps small transformers generalize across sequence lengths.",
        ),
        (
            "GQA",
            "Grouped-Query Attention (GQA) shares key and value heads across multiple query heads, shrinking KV-cache memory while keeping attention expressive.",
        ),
        (
            "MoE",
            "Mixture-of-Experts (MoE) routes each token to only a few specialized subnetworks plus a shared expert, increasing total capacity without raising per-token compute.",
        ),
        (
            "knowledge distillation",
            "Knowledge distillation trains a smaller student model to match a larger teacher's probability distribution, using Skew-JSD or KL loss so compact weights stay sharp.",
        ),
        (
            "GRPO",
            "GRPO (Group Relative Policy Optimization) scores multiple rollouts per prompt against a verifier and normalizes rewards within the group, removing the need for a separate critic network.",
        ),
        (
            "quantization",
            "INT8 and INT4 weight quantization compresses model memory 2x to 4x by storing weights as low-bit integers with per-group scale factors.",
        ),
        (
            "binary search",
            "Binary search finds an item in a sorted array in O(log n) time by repeatedly halving the search interval.",
        ),
        (
            "dynamic programming",
            "Dynamic programming solves complex problems by breaking them into overlapping subproblems and caching each subproblem result instead of recomputing it.",
        ),
        (
            "recursion",
            "Recursion solves a problem by calling a function on smaller subproblems until reaching a base case.",
        ),
        (
            "hash map",
            "A hash map stores key-value pairs using a hash function so average lookup, insertion, and deletion run in O(1) time.",
        ),
    ]
    concept_templates = [
        "Explain {topic}",
        "What is {topic}?",
        "How does {topic} work?",
        "Can you explain {topic} simply?",
    ]
    for topic, explanation in concepts:
        prose_docs.append(f"{topic}: {explanation}")
        for tmpl in concept_templates:
            for _ in range(3):
                q = tmpl.format(topic=topic)
                sft.append(SFTExample(format_chat_prompt([], q, tools), explanation))
                # Add follow-up turn asking for key takeaway
                short = explanation.split(",")[0].rstrip(".") + "."
                sft.append(
                    SFTExample(
                        format_chat_prompt([(q, explanation)], "Give me a one-line summary.", tools),
                        short,
                    )
                )

    # 3. Conversational Coding Q&A
    code_items: list[tuple[list[str], str, str]] = [
        (
            ["How do I reverse a string in Python?", "Write a Python function to reverse a string"],
            "You can slice with step -1:\n```python\ndef reverse_string(s: str) -> str:\n    return s[::-1]\n```",
            "Slicing `s[::-1]` creates a reversed copy in O(n) time.",
        ),
        (
            ["Write a Python function to check if a number is prime", "How to check if a number is prime in Python?"],
            "Check divisors up to `int(n ** 0.5)`:\n```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    return all(n % d != 0 for d in range(2, int(n ** 0.5) + 1))\n```",
            "Testing factors only up to sqrt(n) keeps the check O(sqrt(n)).",
        ),
        (
            ["Write a Python function to check if a string is a palindrome", "How do I check palindrome in Python?"],
            "Compare the string against its reverse:\n```python\ndef is_palindrome(s: str) -> bool:\n    clean = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return clean == clean[::-1]\n```",
            "It normalizes alphanumeric characters and checks equality with its reverse in O(n) time.",
        ),
        (
            ["Write a Python function for binary search", "How do I write binary search in Python?"],
            "Use two pointers `lo` and `hi`:\n```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
            "Each iteration halves the remaining search range, giving O(log n) time.",
        ),
        (
            ["Write a Python function to count word frequency", "How to count words in a string in Python?"],
            "Use `collections.Counter`:\n```python\nfrom collections import Counter\n\ndef word_counts(text: str) -> dict[str, int]:\n    return dict(Counter(text.lower().split()))\n```",
            "`Counter` tallies every word in a single O(n) pass.",
        ),
    ]
    for prompts, ans, follow in code_items:
        prose_docs.append(f"Q: {prompts[0]}\nA: {ans}\nNote: {follow}")
        for _ in range(10):
            q = rng.choice(prompts)
            sft.append(SFTExample(format_chat_prompt([], q, tools), ans))
            sft.append(
                SFTExample(
                    format_chat_prompt([(q, ans)], "How does that work?", tools),
                    follow,
                )
            )

    # 4. Multi-turn context & memory tracking (real + synthetic names so attention learns true copying!)
    names = [
        "Alex", "Maya", "Sam", "Priya", "Rohan", "Elena", "Kiran", "Leo",
        "Nora", "Tariq", "Zara", "Devon", "Aria", "Noah", "Liam", "Meera",
    ]
    syllables = ["ka", "ri", "so", "ra", "mi", "ta", "lo", "ne", "va", "zu", "ko", "el", "an"]
    topics = ["Python", "Rust", "TypeScript", "Go", "machine learning", "algebra", "algorithms", "robotics"]
    for idx_m in range(220):
        if idx_m % 2 == 0:
            name = rng.choice(names)
        else:
            name = (rng.choice(syllables) + rng.choice(syllables)).capitalize()
        topic = rng.choice(topics)
        num = rng.randint(10, 95)
        style = rng.randint(0, 2)
        if style == 0:
            intro_tmpl = rng.choice([
                f"Hi, my name is {name} and I am learning {topic}.",
                f"My name is {name} and I am learning {topic}.",
                f"I'm {name}, currently studying {topic}.",
            ])
            u1 = intro_tmpl
            a1 = f"Nice to meet you, {name}! {topic.capitalize()} is a great area to explore. What would you like to focus on?"
            u2 = rng.choice(["What is my name?", "Do you remember my name?"])
            a2 = f"Your name is {name}, and you mentioned you are learning {topic}."
            sft.append(SFTExample(format_chat_prompt([], u1, tools), a1))
            sft.append(SFTExample(format_chat_prompt([(u1, a1)], u2, tools), a2))
            if rng.random() < 0.5:
                g0 = rng.choice(["Hey! Who are you?", "Hi there!"])
                r0 = "I am Flow-AI, a small-parameter AI designed to deliver high capability per parameter. I combine a compact neural model with verified tools for math, Python execution, and symbolic algebra."
                sft.append(SFTExample(format_chat_prompt([(g0, r0)], u1, tools), a1))
                sft.append(SFTExample(format_chat_prompt([(g0, r0), (u1, a1)], u2, tools), a2))
        elif style == 1:
            u1 = f"I am {name}. Remember my favorite number is {num}."
            a1 = f"Got it, {name}! I'll remember that your favorite number is {num}."
            u2 = rng.choice(["What was my number?", "Remind me of my favorite number and name."])
            a2 = f"Your name is {name} and your favorite number is {num}."
            sft.append(SFTExample(format_chat_prompt([], u1, tools), a1))
            sft.append(SFTExample(format_chat_prompt([(u1, a1)], u2, tools), a2))
        else:
            u1 = f"Hey, call me {name}. Can you help me with {topic}?"
            a1 = f"Of course, {name}! Ask any question about {topic} whenever you're ready."
            u2 = "Who am I and what are we talking about?"
            a2 = f"You are {name}, and we are discussing {topic}."
            sft.append(SFTExample(format_chat_prompt([], u1, tools), a1))
            sft.append(SFTExample(format_chat_prompt([(u1, a1)], u2, tools), a2))

    # 5. Epistemic honesty & clarification requests
    honesty_pairs = [
        (
            ["What is the weather in Tokyo right now?", "What's the weather today?", "Check live stock prices"],
            "I don't have access to live internet data or real-time feeds, so I can't check current weather or live prices. I can help with math, code, or concepts offline.",
        ),
        (
            ["Who won yesterday's game?", "Tell me today's breaking news"],
            "I run offline without live web access, so I don't know recent news or yesterday's events.",
        ),
        (
            ["Calculate it", "Solve the equation", "Fix my code"],
            "Sure! Please share the exact expression, equation, or code snippet you want me to work on.",
        ),
    ]
    for prompts, ans in honesty_pairs:
        for _ in range(16):
            sft.append(SFTExample(format_chat_prompt([], rng.choice(prompts), tools), ans))

    # 6. Conversational tool-augmented math (up to 4-digit constants), algebra, and follow-ups
    held_out_math: list[dict[str, str]] = []
    math_history_pairs: list[tuple[str, str]] = []
    for idx in range(380):
        kind = idx % 4
        if kind == 0:
            a = rng.randint(15, 499)
            b = rng.randint(12, 299)
            c = rng.randint(10, 4999)
            op = rng.choice(["+", "-"])
            expr = f"{a} * {b} {op} {c}"
            q = rng.choice([f"What is {expr}?", f"Calculate {expr}", f"Compute {expr}"])
            t_name, t_arg = "calculator", expr
            out = str(int(safe_eval_math(expr)))
            final_msg = f"The result of {expr} is {out}."
        elif kind == 1:
            n_c = rng.randint(7, 16)
            k_c = rng.randint(2, 5)
            f_v = rng.randint(3, 7)
            expr = f"comb({n_c}, {k_c}) + factorial({f_v})"
            q = rng.choice([f"What is {expr}?", f"Compute {expr}"])
            t_name, t_arg = "calculator", expr
            out = str(int(safe_eval_math(expr)))
            final_msg = f"The answer is {out}."
        elif kind == 2:
            x_v = rng.randint(2, 25)
            cl = rng.randint(4, 12)
            cr = rng.randint(1, cl - 1)
            kl = rng.randint(1, 30)
            kr = (cl - cr) * x_v - kl
            sr = "+" if kr >= 0 else "-"
            eq = f"{cl}*x - {kl} = {cr}*x {sr} {abs(kr)}"
            q = rng.choice([f"Solve {eq}", f"Can you solve {eq} for x?"])
            t_name, t_arg = "solver", eq
            out = tools.execute("solver", eq).output
            final_msg = f"Solving {eq} gives {out}."
        else:
            r1 = rng.randint(2, 12)
            r2 = rng.randint(r1 + 1, 18)
            eq = f"x**2 - {r1 + r2}*x + {r1 * r2} = 0"
            q = rng.choice([f"Solve {eq}", f"Find the roots of {eq}"])
            t_name, t_arg = "solver", eq
            out = tools.execute("solver", eq).output
            final_msg = f"The roots of {eq} are {out}."

        p1 = format_chat_prompt([], q, tools)
        tc = json.dumps({"name": t_name, "argument": t_arg})
        t1_resp = f"<|tool_call|>{tc}<|/tool_call|>"
        p2 = f"{p1}{t1_resp}\n<|tool_result|>{out}<|/tool_result|>\n"

        if idx < 360:
            sft.append(SFTExample(p1, t1_resp))
            sft.append(SFTExample(p2, final_msg))
            if kind == 0:
                math_history_pairs.append((q, final_msg))
            if kind == 0 and idx % 8 == 0:
                delta = rng.randint(10, 99)
                follow_q = f"Now add {delta} to that."
                follow_expr = f"{out} + {delta}"
                follow_out = str(int(safe_eval_math(follow_expr)))
                fp1 = format_chat_prompt([(q, final_msg)], follow_q, tools)
                ftc = json.dumps({"name": "calculator", "argument": follow_expr})
                ft1 = f"<|tool_call|>{ftc}<|/tool_call|>"
                fp2 = f"{fp1}{ft1}\n<|tool_result|>{follow_out}<|/tool_result|>\n"
                sft.append(SFTExample(fp1, ft1))
                sft.append(SFTExample(fp2, f"Adding {delta} gives {follow_out}."))
        else:
            held_out_math.append({"query": q, "expected": out, "tool": t_name})

    # 7. Cross-topic multi-turn switching (prevents history from hijacking the latest user question!)
    standalone_pool: list[tuple[str, str]] = [
        ("Who are you?", "I am Flow-AI, a small-parameter AI designed to deliver high capability per parameter. I combine a compact neural model with verified tools for math, Python execution, and symbolic algebra."),
        ("How do I reverse a string in Python?", "You can slice with step -1:\n```python\ndef reverse_string(s: str) -> str:\n    return s[::-1]\n```"),
        ("What is the weather in Tokyo right now?", "I don't have access to live internet data or real-time feeds, so I can't check current weather or live prices. I can help with math, code, or concepts offline."),
        ("Explain what GQA does.", "Grouped-Query Attention (GQA) shares key and value heads across multiple query heads, shrinking KV-cache memory while keeping attention expressive."),
        ("What is RoPE?", "Rotary Position Embeddings (RoPE) encode token positions by rotating query and key vectors, which helps small transformers generalize across sequence lengths."),
        ("Write a Python function to check if a number is prime", "Check divisors up to `int(n ** 0.5)`:\n```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    return all(n % d != 0 for d in range(2, int(n ** 0.5) + 1))\n```"),
    ]
    for _ in range(360):
        # Pick 1-3 random prior turns from mixed topics (names, math, code, concepts) and a fresh question
        n_hist = rng.randint(1, 3)
        hist: list[tuple[str, str]] = []
        for _ in range(n_hist):
            kind_h = rng.randint(0, 2)
            if kind_h == 0:
                nm = rng.choice(names)
                tp = rng.choice(topics)
                hist.append((f"My name is {nm} and I am learning {tp}.", f"Nice to meet you, {nm}! {tp.capitalize()} is a great area to explore."))
                if rng.random() < 0.5:
                    hist.append(("What is my name?", f"Your name is {nm}, and you mentioned you are learning {tp}."))
            elif kind_h == 1 and math_history_pairs:
                hist.append(rng.choice(math_history_pairs))
            else:
                hist.append(rng.choice(standalone_pool))

        target_q, target_a = rng.choice(standalone_pool)
        sft.append(SFTExample(format_chat_prompt(hist, target_q, tools), target_a))

        # Also train switching FROM mixed history INTO a new tool call!
        if math_history_pairs:
            a = rng.randint(20, 400)
            b = rng.randint(15, 250)
            c = rng.randint(10, 2500)
            expr = f"{a} * {b} - {c}"
            mq = f"What is {expr}?"
            mtc = json.dumps({"name": "calculator", "argument": expr})
            sft.append(SFTExample(format_chat_prompt(hist, mq, tools), f"<|tool_call|>{mtc}<|/tool_call|>"))

    rng.shuffle(sft)
    return prose_docs, sft, held_out_math


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Continual conversational + tool training for Flow-AI")
    parser.add_argument("--stage", choices=["all", "sft", "grpo", "eval"], default="all")
    parser.add_argument("--sft-epochs", type=int, default=12)
    parser.add_argument("--pretrain-epochs", type=int, default=4)
    parser.add_argument("--resume", action="store_true", help="Resume directly from existing checkpoint and tokenizer")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    tools = ToolRegistry.default()
    prose_docs, sft_examples, held_out_math = build_conversational_corpus(tools, seed=123)
    ckpt_dir = Path("runs/flow_trained")

    # ------------------------------------------------------------------
    # Stage: SFT (Warm-start -> Pretrain -> Multi-turn Conversational SFT)
    # ------------------------------------------------------------------
    if args.stage in ("all", "sft"):
        if args.resume and (ckpt_dir / "model.pt").exists() and (ckpt_dir / "tokenizer.json").exists():
            model = FlowTransformer.load_checkpoint(ckpt_dir)
            tokenizer = FlowTokenizer.load(ckpt_dir / "tokenizer.json")
            cfg = model.config
            transfer_stats = {"resumed_from": str(ckpt_dir)}
            print(
                f"[Resume] Loaded existing checkpoint ({model.count_parameters()['total_params']} params, vocab={tokenizer.vocab_size})",
                flush=True,
            )
        else:
            prev_model: FlowTransformer | None = None
            prev_tok: FlowTokenizer | None = None
            if (ckpt_dir / "model.pt").exists() and (ckpt_dir / "tokenizer.json").exists():
                prev_model = FlowTransformer.load_checkpoint(ckpt_dir)
                prev_tok = FlowTokenizer.load(ckpt_dir / "tokenizer.json")
                print(
                    f"[Warm-Start] Loaded previous checkpoint ({prev_model.count_parameters()['total_params']} params, vocab={prev_tok.vocab_size})",
                    flush=True,
                )

            all_texts = prose_docs + [f"{ex.prompt}{ex.response}" for ex in sft_examples]
            tokenizer = FlowTokenizer.train(
                all_texts, vocab_size=1280, min_frequency=2, keep_digits_single=True
            )

            cfg = FlowConfig(
                vocab_size=tokenizer.vocab_size,
                d_model=160,
                n_layers=4,
                n_heads=4,
                n_kv_heads=2,
                d_ff=448,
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
                moe_intermediate_size=224,
                mtp_steps=1,
            )
            model = FlowTransformer(cfg)

            transfer_stats = {"transferred_tensors": 0, "transferred_tokens": 0}
            if prev_model is not None and prev_tok is not None:
                transfer_stats = transfer_compatible_weights(
                    prev_model, model, src_vocab=prev_tok.vocab, dst_vocab=tokenizer.vocab
                )
                print(f"[Warm-Start] Transfer stats: {transfer_stats}", flush=True)

        sample_lens = [
            len(tokenizer.encode(f"{e.prompt}{e.response}", add_bos=True, add_eos=True))
            for e in sft_examples
        ]
        max_len = min(352, max(sample_lens) + 8)
        print(
            f"[Setup] prose={len(prose_docs)} sft={len(sft_examples)} vocab={tokenizer.vocab_size} "
            f"max_sample_len={max(sample_lens)} train_max_len={max_len}",
            flush=True,
        )

        # Phase 1: Continual language pretraining
        n_pretrain_epochs = args.pretrain_epochs
        if n_pretrain_epochs > 0:
            pretrain_ds = PackedReasoningDataset(prose_docs, tokenizer, seq_len=128)
            pretrain_dl = DataLoader(pretrain_ds, batch_size=16, shuffle=True)
            pretrain_trainer = FlowTrainer(
                model,
                TrainingConfig(
                    learning_rate=4e-3,
                    min_lr_ratio=0.2,
                    warmup_steps=10,
                    total_steps=max(10, len(pretrain_dl) * n_pretrain_epochs),
                    scheduler_type="wsd",
                    mtp_weight=0.15,
                ),
            )
            for ep in range(n_pretrain_epochs):
                p_stats = pretrain_trainer.train_epoch(pretrain_dl)
                print(
                    f"[Phase 1 Pretrain ep {ep+1}/{n_pretrain_epochs}] loss={p_stats['avg_loss']:.4f}",
                    flush=True,
                )

        # Phase 2: Multi-turn Conversational + Coding + Tool-Use SFT
        sft_ds = SFTDataset(sft_examples, tokenizer, max_seq_len=max_len, pad_to_max=False)
        collate_fn = make_sft_collate_fn(tokenizer.pad_id, multiple_of=8)
        train_sampler = BucketBatchSampler(sft_ds.lengths, batch_size=32, shuffle=True, seed=42)
        eval_sampler = BucketBatchSampler(sft_ds.lengths[:256], batch_size=32, shuffle=False)
        sft_dl = DataLoader(sft_ds, batch_sampler=train_sampler, collate_fn=collate_fn)
        eval_dl = DataLoader(sft_ds, batch_sampler=eval_sampler, collate_fn=collate_fn)

        n_sft_epochs = args.sft_epochs
        sft_lr = 2.5e-3 if args.resume else 5e-3
        sft_trainer = FlowTrainer(
            model,
            TrainingConfig(
                learning_rate=sft_lr,
                min_lr_ratio=0.05,
                warmup_steps=15,
                total_steps=len(train_sampler) * n_sft_epochs,
                scheduler_type="wsd",
                wsd_decay_frac=0.3,
                mtp_weight=0.15,
            ),
        )
        eval_before_sft = sft_trainer.evaluate(eval_dl)
        for ep in range(n_sft_epochs):
            s_stats = sft_trainer.train_epoch(sft_dl)
            if (ep + 1) % 2 == 0 or ep == 0 or ep == n_sft_epochs - 1:
                print(
                    f"[Phase 2 SFT ep {ep+1}/{n_sft_epochs}] loss={s_stats['avg_loss']:.4f}",
                    flush=True,
                )
            if (ep + 1) % 4 == 0:
                model.save_checkpoint(ckpt_dir)
                tokenizer.save(ckpt_dir / "tokenizer.json")
        eval_after_sft = sft_trainer.evaluate(eval_dl)
        print(
            f"[Phase 2 SFT Eval] before={eval_before_sft['eval_loss']:.4f} "
            f"after={eval_after_sft['eval_loss']:.4f} "
            f"elapsed={round(time.time() - t0, 1)}s",
            flush=True,
        )
        model.save_checkpoint(ckpt_dir)
        tokenizer.save(ckpt_dir / "tokenizer.json")
    else:
        model = FlowTransformer.load_checkpoint(ckpt_dir)
        tokenizer = FlowTokenizer.load(ckpt_dir / "tokenizer.json")
        cfg = model.config
        transfer_stats = {"loaded_from": str(ckpt_dir)}
        eval_before_sft = {}
        eval_after_sft = {}

    # ------------------------------------------------------------------
    # Stage: GRPO alignment
    # ------------------------------------------------------------------
    grpo_history = []
    if args.stage in ("all", "grpo"):
        ref_model = FlowTransformer(cfg)
        ref_model.load_state_dict(model.state_dict())

        grpo_prompts_meta: list[tuple[str, str, str]] = [
            (format_chat_prompt([], "Hi there!", tools), "chat", "hello|hi|flow-ai|help"),
            (format_chat_prompt([], "What is RoPE?", tools), "chat", "rotary|position|rotate"),
            (
                format_chat_prompt(
                    [("Hi, my name is Samir and I am learning Python.", "Nice to meet you, Samir!")],
                    "What is my name?",
                    tools,
                ),
                "chat",
                "samir",
            ),
            (format_chat_prompt([], "Calculate 215 * 43 - 190", tools), "tool", "9055"),
            (format_chat_prompt([], "Solve 6*x - 8 = 2*x + 24", tools), "tool", "[8]"),
        ]
        prompt_lookup = {p: (kind, target) for p, kind, target in grpo_prompts_meta}

        def conv_grpo_reward(prompt: str, completion: str) -> float:
            kind, target = prompt_lookup[prompt]
            text = completion.strip()
            if not text:
                return -0.5
            if kind == "tool":
                call = tools.parse_tool_call(text)
                if call is not None:
                    res = tools.execute(call[0], call[1])
                    if res.success and res.output.strip().strip("[]") == target.strip("[]"):
                        return 1.0
                    if res.success:
                        return 0.3
                return -0.2
            low = text.lower()
            hits = sum(1 for kw in target.split("|") if kw in low)
            length_ok = 12 <= len(text) <= 400
            return (0.7 if hits > 0 else 0.0) + (0.3 if length_ok else 0.0)

        grpo = GRPOTrainer(
            policy=model,
            ref_policy=ref_model,
            tokenizer=tokenizer,
            reward_fn=conv_grpo_reward,
            config=GRPOConfig(
                group_size=4,
                max_new_tokens=64,
                temperature=0.6,
                learning_rate=2e-4,
                ppo_epochs=1,
            ),
        )
        for step_idx in range(3):
            g_stats = grpo.step([p for p, _, _ in grpo_prompts_meta])
            grpo_history.append(g_stats)
            print(
                f"[Phase 3 GRPO step {step_idx+1}/3] mean_reward={g_stats['mean_reward']:.3f} loss={g_stats['loss']:.4f}",
                flush=True,
            )

        model.save_checkpoint(ckpt_dir)
        tokenizer.save(ckpt_dir / "tokenizer.json")

    if args.stage == "sft":
        return

    # ------------------------------------------------------------------
    # Stage: Eval (Quantization + Live Multi-Turn Chat + Math Retention)
    # ------------------------------------------------------------------
    _, q8_stats = quantize_model(model, bits=8)

    backend = FlowModelBackend(model=model, tokenizer=tokenizer, use_speculative_greedy=False)
    session = FlowChatSession(
        backend=backend,
        tools=tools,
        system_prompt=CHAT_SYSTEM_PROMPT,
        compact_tool_prompt=True,
        max_tokens=110,
        temperature=0.0,
    )

    live_transcripts: list[dict[str, object]] = []
    session.reset()
    for msg in [
        "Hey! Who are you?",
        "My name is Sora and I am learning TypeScript.",
        "What is my name?",
        "How do I reverse a string in Python?",
        "How does that work?",
        "What is the weather in Tokyo right now?",
    ]:
        rep = session.reply(msg)
        live_transcripts.append({"user": msg, "assistant": rep.text, "tools": rep.tool_calls})

    session.reset()
    for msg in [
        "What is 347 * 289 - 1943?",
        "Now add 60 to that.",
        "Can you solve 9*x - 12 = 4*x + 28 for x?",
        "Explain what GQA does.",
    ]:
        rep = session.reply(msg)
        live_transcripts.append({"user": msg, "assistant": rep.text, "tools": rep.tool_calls})

    math_ok = 0
    for item in held_out_math:
        session.reset()
        rep = session.reply(item["query"])
        exp = item["expected"]
        if exp.startswith("["):
            ok = exp in rep.text
        else:
            ext = extract_final_answer(rep.text)
            ok = ext is not None and math_answers_equivalent(ext, exp)
        if ok:
            math_ok += 1

    report = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "model_params": model.count_parameters(),
        "warm_start_transfer": transfer_stats,
        "eval_before_sft": eval_before_sft,
        "eval_after_sft": eval_after_sft,
        "grpo_history": grpo_history,
        "quantization_int8": q8_stats,
        "held_out_math_retention": {
            "total": len(held_out_math),
            "passed": math_ok,
            "accuracy": round(math_ok / max(1, len(held_out_math)), 4),
        },
        "live_chat_transcripts": live_transcripts,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
