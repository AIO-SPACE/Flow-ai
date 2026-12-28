"""Expanded ~5.24M FlowTransformer continual training on rich multi-turn conversation, coding, and tool use."""

from __future__ import annotations

import argparse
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
from flow_ai.training.trainer import (
    FlowTrainer,
    TrainingConfig,
    transfer_compatible_weights,
)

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


def make_sft_turn(
    history: list[tuple[str, str]],
    user_message: str,
    assistant_response: str,
    tools: ToolRegistry,
) -> SFTExample:
    """Ensure every assistant completion begins with newline matching ``<|assistant|>\\n``."""
    resp = assistant_response if assistant_response.startswith("\n") else f"\n{assistant_response}"
    return SFTExample(format_chat_prompt(history, user_message, tools), resp)


def build_expanded_corpus(
    tools: ToolRegistry,
    seed: int = 2026,
) -> tuple[list[str], list[SFTExample], list[dict[str, str]]]:
    """Build large conversational, CS/AI Q&A, coding, word-problem, and tool-use dataset."""
    rng = random.Random(seed)
    sft: list[SFTExample] = []
    prose_docs: list[str] = []

    # 1. Greetings, conversational empathy, identity & capabilities
    greetings = [
        "Hi", "Hello!", "Hey there", "Good morning", "Good afternoon",
        "Good evening", "Hi Flow-AI", "Hey, are you ready?", "Hello there!",
    ]
    greeting_replies = [
        "Hello! I am Flow-AI, a compact AI assistant. How can I help you today?",
        "Hi there! I can chat, explain concepts, write Python code, and solve math or algebra using verified tools. What are we working on?",
        "Hey! Good to see you. Ask me a question, share a coding task, or give me a problem to solve.",
    ]
    for _ in range(54):
        g_in = rng.choice(greetings)
        g_out = rng.choice(greeting_replies)
        sft.append(make_sft_turn([], g_in, g_out, tools))

    identity_pairs = [
        (
            ["Who are you?", "Hey! Who are you?", "What is Flow-AI?", "Introduce yourself", "Tell me about yourself"],
            "I am Flow-AI, a small-parameter AI designed to deliver high capability per parameter. I combine a compact neural model with verified tools for math, Python execution, and symbolic algebra.",
        ),
        (
            ["What can you do?", "How can you help me?", "List your capabilities", "What are you good at?"],
            "I can hold multi-turn conversations, explain AI and computer science concepts, write Python functions, solve math word problems, and invoke calculator, python, and solver tools for exact answers.",
        ),
        (
            ["How do you work?", "How is Flow-AI efficient?", "Why are you compact?", "Explain how Flow-AI saves parameters"],
            "Flow-AI uses Grouped-Query Attention, RMSNorm, SwiGLU, shared-and-routed Mixture-of-Experts, recurrent depth looping, and test-time verification so fewer parameters deliver stronger results.",
        ),
        (
            ["How are you?", "How are you doing?", "How's it going?"],
            "Doing well and ready to help! What would you like to build, explore, or solve today?",
        ),
        (
            ["Thanks", "Thank you!", "Appreciate it", "That helped, thanks!"],
            "You're welcome! Let me know if you want to explore anything else.",
        ),
        (
            ["Bye", "Goodbye", "See you later", "Talk later"],
            "Goodbye! Come back anytime you need help with reasoning, code, or math.",
        ),
    ]
    for prompts, ans in identity_pairs:
        for _ in range(18):
            p = rng.choice(prompts)
            sft.append(make_sft_turn([], p, ans, tools))
            prose_docs.append(f"User: {p}\nAssistant: {ans}")

    # 2. Expanded AI, Flow-AI & Computer Science Conceptual Q&A
    concepts: list[tuple[str, str, str]] = [
        (
            "RoPE",
            "Rotary Position Embeddings (RoPE) encode token positions by rotating query and key vectors, helping small transformers generalize across sequence lengths.",
            "RoPE is useful because relative distances depend only on angle differences, which improves context extrapolation without extra parameters.",
        ),
        (
            "GQA",
            "Grouped-Query Attention (GQA) shares key and value heads across multiple query heads, shrinking KV-cache memory while keeping attention expressive.",
            "GQA matters for edge AI because KV-cache bandwidth is often the main bottleneck during autoregressive generation.",
        ),
        (
            "QK-Norm",
            "QK-Norm normalizes query and key vectors with RMSNorm before the attention dot product, preventing attention logit spikes.",
            "It stabilizes small and deep models under higher learning rates without needing manual gradient tricks.",
        ),
        (
            "SwiGLU",
            "SwiGLU is a gated feed-forward activation combining SiLU and element-wise multiplication to boost expressiveness per parameter.",
            "Most modern compact language models use SwiGLU because it consistently beats standard ReLU MLPs at the same FLOP budget.",
        ),
        (
            "MoE",
            "Mixture-of-Experts (MoE) routes each token to a few specialized experts plus a shared expert, increasing total capacity without raising per-token compute.",
            "Shared experts capture common syntax while routed experts specialize cleanly across domains like math and code.",
        ),
        (
            "knowledge distillation",
            "Knowledge distillation trains a smaller student model to match a larger teacher's distribution using Skew-JSD or KL loss so compact weights stay sharp.",
            "Soft probability distributions carry richer dark knowledge about near-miss tokens than one-hot labels alone.",
        ),
        (
            "GRPO",
            "GRPO (Group Relative Policy Optimization) scores multiple rollouts per prompt against a verifier and normalizes rewards within the group, removing the critic network.",
            "Dropping the critic cuts RL training memory nearly in half while letting small models improve from exact math or code verifiers.",
        ),
        (
            "quantization",
            "INT8 and INT4 weight quantization compresses model memory 2x to 4x by storing weights as low-bit integers with per-group scale factors.",
            "Weight-only quantization lets a model fit comfortably in CPU cache or mobile RAM with minimal accuracy loss.",
        ),
        (
            "Tree-of-Thought",
            "Tree-of-Thought explores multiple intermediate reasoning branches, scores partial steps with a verifier, and prunes dead ends before finalizing.",
            "Searching over reasoning steps turns small models into reliable problem solvers by trading modest test-time compute for accuracy.",
        ),
        (
            "speculative decoding",
            "Speculative decoding drafts multiple future tokens using lightweight MTP heads and verifies them in one parallel forward pass.",
            "When draft tokens match the main model, decoding speeds up without changing the greedy output distribution.",
        ),
        (
            "binary search",
            "Binary search finds a target in a sorted list in O(log n) time by repeatedly halving the search interval.",
            "Halving the search space each step means even a million sorted elements take at most 20 comparisons.",
        ),
        (
            "dynamic programming",
            "Dynamic programming solves problems by breaking them into overlapping subproblems and storing each subproblem result instead of recomputing it.",
            "It turns exponential recursive searches like coin change or shortest paths into polynomial-time algorithms.",
        ),
        (
            "recursion",
            "Recursion solves a problem by having a function call itself on smaller subproblems until reaching a base case.",
            "It makes tree traversals and divide-and-conquer algorithms concise, provided base cases prevent infinite calls.",
        ),
        (
            "hash map",
            "A hash map stores key-value pairs using a hash function so average lookup, insertion, and deletion run in O(1) time.",
            "Hash maps power fast frequency counting, caching, and constant-time membership checks.",
        ),
        (
            "BFS and DFS",
            "Breadth-first search (BFS) explores a graph level by level using a queue, while depth-first search (DFS) explores paths deeply using a stack or recursion.",
            "Use BFS for shortest paths in unweighted graphs and DFS for cycle detection or topological sorting.",
        ),
        (
            "unit testing",
            "Unit testing verifies individual functions against expected inputs and edge cases automatically before integrating changes.",
            "Small isolated tests catch regressions early and act as executable verification for generated code.",
        ),
    ]
    concept_templates = [
        "Explain {topic}",
        "What is {topic}?",
        "How does {topic} work?",
        "Explain what {topic} does.",
    ]
    for topic, explanation, why_it_matters in concepts:
        prose_docs.append(f"{topic}: {explanation} {why_it_matters}")
        for tmpl in concept_templates:
            q = tmpl.format(topic=topic)
            sft.append(make_sft_turn([], q, explanation, tools))
            short = explanation.split(",")[0].rstrip(".") + "."
            sft.append(make_sft_turn([(q, explanation)], "Give me a one-line summary.", short, tools))
            sft.append(make_sft_turn([(q, explanation)], "Why is that useful?", why_it_matters, tools))

    # 3. Conversational Python Coding Assistant (10 clean algorithms + follow-ups)
    code_items: list[tuple[list[str], str, str, str]] = [
        (
            ["How do I reverse a string in Python?", "Write a Python function to reverse a string"],
            "You can slice with step -1:\n```python\ndef reverse_string(s: str) -> str:\n    return s[::-1]\n```",
            "Slicing `s[::-1]` steps backward from the end of the string to build a reversed copy.",
            "Time complexity is O(n) and space complexity is O(n).",
        ),
        (
            ["Write a Python function to check if a number is prime", "How to check if a number is prime in Python?"],
            "Check divisors up to `int(n ** 0.5)`:\n```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    return all(n % d != 0 for d in range(2, int(n ** 0.5) + 1))\n```",
            "Any composite number has at least one factor less than or equal to its square root, so checking beyond sqrt(n) is unnecessary.",
            "Time complexity is O(sqrt(n)) and space complexity is O(1).",
        ),
        (
            ["Write a Python function to check if a string is a palindrome", "How do I check palindrome in Python?"],
            "Normalize alphanumeric characters and compare with the reverse:\n```python\ndef is_palindrome(s: str) -> bool:\n    clean = ''.join(ch.lower() for ch in s if ch.isalnum())\n    return clean == clean[::-1]\n```",
            "It filters out punctuation and spaces, lowercases characters, and checks symmetry against `clean[::-1]`.",
            "Time complexity is O(n) and space complexity is O(n).",
        ),
        (
            ["Write a Python function for binary search", "How do I write binary search in Python?"],
            "Use two pointers `lo` and `hi`:\n```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
            "Each comparison compares the midpoint to `target` and discards half of the remaining sorted range.",
            "Time complexity is O(log n) and space complexity is O(1).",
        ),
        (
            ["Write a Python function to count word frequency", "How to count words in a string in Python?"],
            "Use `collections.Counter`:\n```python\nfrom collections import Counter\n\ndef word_counts(text: str) -> dict[str, int]:\n    return dict(Counter(text.lower().split()))\n```",
            "`split()` breaks text into lowercase tokens and `Counter` tallies every word in one pass.",
            "Time complexity is O(n) and space complexity is O(k) for k unique words.",
        ),
        (
            ["Write a Python function for fibonacci numbers", "How to compute fibonacci iteratively in Python?"],
            "Use two state variables in a loop:\n```python\ndef fibonacci(n: int) -> int:\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```",
            "Instead of recomputing recursive branches, it advances `(a, b)` one step per iteration.",
            "Time complexity is O(n) and space complexity is O(1).",
        ),
        (
            ["Write a Python function for two sum", "How do I solve two sum in Python?"],
            "Track seen indices in a dictionary:\n```python\ndef two_sum(nums: list[int], target: int) -> list[int]:\n    seen: dict[int, int] = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        seen[x] = i\n    return []\n```",
            "For each number `x`, it checks in O(1) whether the complement `target - x` was already stored in `seen`.",
            "Time complexity is O(n) and space complexity is O(n).",
        ),
        (
            ["Write a Python function to check balanced brackets", "How to validate parentheses in Python?"],
            "Use a stack for opening brackets:\n```python\ndef is_balanced(s: str) -> bool:\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack: list[str] = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return len(stack) == 0\n```",
            "Opening brackets push onto the stack, and closing brackets must match and pop the most recent opening bracket.",
            "Time complexity is O(n) and space complexity is O(n).",
        ),
    ]
    code_pool: list[tuple[str, str, str, str]] = []
    for prompts, ans, how, comp in code_items:
        prose_docs.append(f"Q: {prompts[0]}\nA: {ans}\nHow: {how}\nComplexity: {comp}")
        for q in prompts:
            code_pool.append((q, ans, how, comp))
        for _ in range(8):
            q = rng.choice(prompts)
            sft.append(make_sft_turn([], q, ans, tools))
            sft.append(make_sft_turn([(q, ans)], "How does that work?", how, tools))
            sft.append(make_sft_turn([(q, ans)], "What is its time complexity?", comp, tools))

    # 4. Multi-turn Context & Memory Tracking (real + synthetic names, multiple facts)
    names = [
        "Alex", "Maya", "Sam", "Priya", "Rohan", "Elena", "Kiran", "Leo",
        "Nora", "Tariq", "Zara", "Devon", "Aria", "Noah", "Liam", "Meera",
    ]
    syllables = ["ka", "ri", "so", "ra", "mi", "ta", "lo", "ne", "va", "zu", "ko", "el", "an", "de"]
    topics = ["Python", "Rust", "TypeScript", "Go", "machine learning", "algebra", "algorithms", "robotics"]
    for idx_m in range(240):
        name = rng.choice(names) if idx_m % 2 == 0 else (rng.choice(syllables) + rng.choice(syllables)).capitalize()
        topic = rng.choice(topics)
        num = rng.randint(10, 99)
        style = rng.randint(0, 2)
        if style == 0:
            u1 = rng.choice([
                f"Hi, my name is {name} and I am learning {topic}.",
                f"My name is {name} and I am learning {topic}.",
                f"I'm {name}, currently studying {topic}.",
            ])
            a1 = f"Nice to meet you, {name}! {topic.capitalize()} is a great area to explore. What would you like to focus on?"
            u2 = rng.choice(["What is my name?", "Do you remember my name?"])
            a2 = f"Your name is {name}, and you mentioned you are learning {topic}."
            sft.append(make_sft_turn([], u1, a1, tools))
            sft.append(make_sft_turn([(u1, a1)], u2, a2, tools))
            if rng.random() < 0.5:
                g0 = rng.choice(["Hey! Who are you?", "Hi there!"])
                r0 = "I am Flow-AI, a small-parameter AI designed to deliver high capability per parameter. I combine a compact neural model with verified tools for math, Python execution, and symbolic algebra."
                sft.append(make_sft_turn([(g0, r0)], u1, a1, tools))
                sft.append(make_sft_turn([(g0, r0), (u1, a1)], u2, a2, tools))
        elif style == 1:
            u1 = f"I am {name}. Remember my favorite number is {num}."
            a1 = f"Got it, {name}! I'll remember that your favorite number is {num}."
            u2 = rng.choice(["What was my number?", "Remind me of my favorite number and name."])
            a2 = f"Your name is {name} and your favorite number is {num}."
            sft.append(make_sft_turn([], u1, a1, tools))
            sft.append(make_sft_turn([(u1, a1)], u2, a2, tools))
        else:
            u1 = f"Hey, call me {name}. Can you help me with {topic}?"
            a1 = f"Of course, {name}! Ask any question about {topic} whenever you're ready."
            u2 = "Who am I and what are we talking about?"
            a2 = f"You are {name}, and we are discussing {topic}."
            sft.append(make_sft_turn([], u1, a1, tools))
            sft.append(make_sft_turn([(u1, a1)], u2, a2, tools))

    # 5. Epistemic Honesty & Clarification Requests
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
            sft.append(make_sft_turn([], rng.choice(prompts), ans, tools))

    # 6. Arithmetic, Word Problems, Combinatorics, Algebra & Python Tool Tasks
    held_out_math: list[dict[str, str]] = []
    math_history_pairs: list[tuple[str, str]] = []
    solver_examples: list[tuple[str, str]] = []

    for idx in range(440):
        kind = idx % 5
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
            final_msg = f"Solving {eq} gives x = {out}."
            solver_examples.append((q, eq))
        elif kind == 3:
            r1 = rng.randint(2, 12)
            r2 = rng.randint(r1 + 1, 18)
            eq = f"x**2 - {r1 + r2}*x + {r1 * r2} = 0"
            q = rng.choice([f"Solve {eq}", f"Find the roots of {eq}"])
            t_name, t_arg = "solver", eq
            out = tools.execute("solver", eq).output
            final_msg = f"The roots of {eq} are {out}."
            solver_examples.append((q, eq))
        else:
            # Real-world word problem -> calculator tool!
            wp_type = rng.randint(0, 1)
            if wp_type == 0:
                speed = rng.randint(40, 110)
                hours = rng.randint(2, 9)
                extra = rng.randint(10, 80)
                expr = f"{speed} * {hours} + {extra}"
                q = f"A train travels at {speed} km/h for {hours} hours and then {extra} km more. What is the total distance?"
                out = str(int(safe_eval_math(expr)))
                final_msg = f"Multiplying {speed} by {hours} and adding {extra} gives {out} km."
            else:
                price = rng.randint(25, 250)
                qty = rng.randint(3, 18)
                discount = rng.randint(10, 60)
                expr = f"{price} * {qty} - {discount}"
                q = f"If {qty} items cost {price} dollars each with a {discount} dollar discount, what is the total cost?"
                out = str(int(safe_eval_math(expr)))
                final_msg = f"The total cost is {out} dollars."
            t_name, t_arg = "calculator", expr

        p1 = format_chat_prompt([], q, tools)
        tc = json.dumps({"name": t_name, "argument": t_arg})
        t1_resp = f"\n<|tool_call|>{tc}<|/tool_call|>"
        p2 = f"{p1}{t1_resp}\n<|tool_result|>{out}<|/tool_result|>\n"

        if idx < 415:
            sft.append(SFTExample(p1, t1_resp))
            sft.append(SFTExample(p2, f"\n{final_msg}"))
            if kind in (0, 4):
                math_history_pairs.append((q, final_msg))
            if kind == 0 and idx % 10 == 0:
                delta = rng.randint(10, 99)
                follow_q = f"Now add {delta} to that."
                follow_expr = f"{out} + {delta}"
                follow_out = str(int(safe_eval_math(follow_expr)))
                fp1 = format_chat_prompt([(q, final_msg)], follow_q, tools)
                ftc = json.dumps({"name": "calculator", "argument": follow_expr})
                ft1 = f"\n<|tool_call|>{ftc}<|/tool_call|>"
                fp2 = f"{fp1}{ft1}\n<|tool_result|>{follow_out}<|/tool_result|>\n"
                sft.append(SFTExample(fp1, ft1))
                sft.append(SFTExample(fp2, f"\nAdding {delta} gives {follow_out}."))
        else:
            held_out_math.append({"query": q, "expected": out, "tool": t_name})

    # 7. Cross-topic multi-turn switching (including coding follow-ups AND solver after math history!)
    standalone_pool: list[tuple[str, str]] = [
        ("Who are you?", "I am Flow-AI, a small-parameter AI designed to deliver high capability per parameter. I combine a compact neural model with verified tools for math, Python execution, and symbolic algebra."),
        ("What is the weather in Tokyo right now?", "I don't have access to live internet data or real-time feeds, so I can't check current weather or live prices. I can help with math, code, or concepts offline."),
        ("Explain what GQA does.", "Grouped-Query Attention (GQA) shares key and value heads across multiple query heads, shrinking KV-cache memory while keeping attention expressive."),
        ("What is RoPE?", "Rotary Position Embeddings (RoPE) encode token positions by rotating query and key vectors, which helps small transformers generalize across sequence lengths."),
        ("Explain GRPO.", "GRPO (Group Relative Policy Optimization) scores multiple rollouts per prompt against a verifier and normalizes rewards within the group, removing the critic network."),
    ]
    for _ in range(420):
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

        switch_kind = rng.randint(0, 3)
        if switch_kind == 0:
            tq, ta = rng.choice(standalone_pool)
            sft.append(make_sft_turn(hist, tq, ta, tools))
        elif switch_kind == 1:
            cq, ca, chow, ccomp = rng.choice(code_pool)
            sft.append(make_sft_turn(hist, cq, ca, tools))
            # Teach "How does that work?" even deep inside a multi-turn chat!
            sft.append(make_sft_turn([*hist[-2:], (cq, ca)], "How does that work?", chow, tools))
            sft.append(make_sft_turn([*hist[-2:], (cq, ca)], "What is its time complexity?", ccomp, tools))
        elif switch_kind == 2:
            a = rng.randint(20, 400)
            b = rng.randint(15, 250)
            c = rng.randint(10, 2500)
            expr = f"{a} * {b} - {c}"
            mq = f"What is {expr}?"
            mtc = json.dumps({"name": "calculator", "argument": expr})
            sft.append(make_sft_turn(hist, mq, f"<|tool_call|>{mtc}<|/tool_call|>", tools))
        else:
            # Teach switching INTO solver after prior turns!
            x_v = rng.randint(2, 20)
            cl = rng.randint(5, 11)
            cr = rng.randint(1, cl - 1)
            kl = rng.randint(2, 25)
            kr = (cl - cr) * x_v - kl
            sr = "+" if kr >= 0 else "-"
            eq = f"{cl}*x - {kl} = {cr}*x {sr} {abs(kr)}"
            sq = rng.choice([f"Solve {eq}", f"Can you solve {eq} for x?"])
            stc = json.dumps({"name": "solver", "argument": eq})
            sft.append(make_sft_turn(hist, sq, f"<|tool_call|>{stc}<|/tool_call|>", tools))

    rng.shuffle(sft)
    return prose_docs, sft, held_out_math


def _expanded_config(vocab_size: int) -> FlowConfig:
    """~5.24M parameter model (3.86M active/token, 10 effective layers, 2 MoE layers, 1 MTP head)."""
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=224,
        n_layers=6,
        n_heads=7,
        n_kv_heads=1,
        d_ff=576,
        max_seq_len=384,
        qk_norm=True,
        tie_word_embeddings=True,
        loop_count=2,
        loop_start_layer=1,
        loop_end_layer=5,
        moe_layers=(2, 4),
        n_routed_experts=4,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=288,
        mtp_steps=1,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Expanded ~5.24M Flow-AI continual training")
    parser.add_argument("--stage", choices=["init", "sft", "grpo", "eval"], required=True)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--total-sft-epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--ckpt-dir", default="runs/flow_expanded")
    parser.add_argument("--warm-start-from", default="runs/flow_trained")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    tools = ToolRegistry.default()
    prose_docs, sft_examples, held_out_math = build_expanded_corpus(tools, seed=2026)
    ckpt_dir = Path(args.ckpt_dir)

    if args.stage == "init":
        all_texts = prose_docs + [f"{ex.prompt}{ex.response}" for ex in sft_examples]
        tokenizer = FlowTokenizer.train(
            all_texts, vocab_size=2048, min_frequency=2, keep_digits_single=True
        )
        cfg = _expanded_config(tokenizer.vocab_size)
        model = FlowTransformer(cfg)

        warm_dir = Path(args.warm_start_from)
        transfer_stats = {"transferred_tensors": 0, "transferred_tokens": 0}
        if (warm_dir / "model.pt").exists() and (warm_dir / "tokenizer.json").exists():
            prev_model = FlowTransformer.load_checkpoint(warm_dir)
            prev_tok = FlowTokenizer.load(warm_dir / "tokenizer.json")
            transfer_stats = transfer_compatible_weights(
                prev_model, model, src_vocab=prev_tok.vocab, dst_vocab=tokenizer.vocab
            )
            print(
                f"[Init Warm-Start] from {warm_dir} ({prev_model.count_parameters()['total_params']:,} -> {model.count_parameters()['total_params']:,} params): {transfer_stats}",
                flush=True,
            )

        # Phase 1: Continual Language Pretraining on expanded prose corpus
        pretrain_ds = PackedReasoningDataset(prose_docs, tokenizer, seq_len=128)
        pretrain_dl = DataLoader(pretrain_ds, batch_size=16, shuffle=True)
        pretrain_trainer = FlowTrainer(
            model,
            TrainingConfig(
                learning_rate=4e-3,
                min_lr_ratio=0.25,
                warmup_steps=10,
                total_steps=max(10, len(pretrain_dl) * args.epochs),
                scheduler_type="wsd",
                mtp_weight=0.15,
            ),
        )
        for ep in range(args.epochs):
            p_stats = pretrain_trainer.train_epoch(pretrain_dl)
            print(f"[Init Pretrain ep {ep+1}/{args.epochs}] loss={p_stats['avg_loss']:.4f}", flush=True)

        model.save_checkpoint(ckpt_dir, extra_state={"sft_epochs_done": 0})
        tokenizer.save(ckpt_dir / "tokenizer.json")
        print(f"[Init Saved] {ckpt_dir} elapsed={round(time.time() - t0, 1)}s", flush=True)
        return

    model = FlowTransformer.load_checkpoint(ckpt_dir)
    tokenizer = FlowTokenizer.load(ckpt_dir / "tokenizer.json")
    cfg = model.config

    if args.stage == "sft":
        payload = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=True)
        epochs_done = int(payload.get("extra_state", {}).get("sft_epochs_done", 0))

        sample_lens = [
            len(tokenizer.encode(f"{e.prompt}{e.response}", add_bos=True, add_eos=True))
            for e in sft_examples
        ]
        max_len = min(352, max(sample_lens) + 8)
        sft_ds = SFTDataset(sft_examples, tokenizer, max_seq_len=max_len, pad_to_max=False)
        collate_fn = make_sft_collate_fn(tokenizer.pad_id, multiple_of=8)
        train_sampler = BucketBatchSampler(sft_ds.lengths, batch_size=32, shuffle=True, seed=42 + epochs_done)
        eval_sampler = BucketBatchSampler(sft_ds.lengths[:256], batch_size=32, shuffle=False)
        sft_dl = DataLoader(sft_ds, batch_sampler=train_sampler, collate_fn=collate_fn)
        eval_dl = DataLoader(sft_ds, batch_sampler=eval_sampler, collate_fn=collate_fn)

        total_steps = max(1, len(train_sampler) * args.total_sft_epochs)
        trainer = FlowTrainer(
            model,
            TrainingConfig(
                learning_rate=args.lr,
                min_lr_ratio=0.05,
                warmup_steps=15,
                total_steps=total_steps,
                scheduler_type="wsd",
                wsd_decay_frac=0.3,
                mtp_weight=0.15,
            ),
        )
        # Advance WSD scheduler cleanly to current global step across waves
        trainer.scheduler.step_num = epochs_done * len(train_sampler)
        trainer.global_step = epochs_done * len(train_sampler)

        print(
            f"[SFT Wave] examples={len(sft_ds)} batches/ep={len(train_sampler)} "
            f"epochs_done={epochs_done} running={args.epochs} lr={args.lr}",
            flush=True,
        )
        for ep in range(args.epochs):
            cur_ep = epochs_done + ep + 1
            s_stats = trainer.train_epoch(sft_dl)
            print(
                f"[SFT ep {cur_ep}/{args.total_sft_epochs}] loss={s_stats['avg_loss']:.4f} lr={s_stats['lr']:.6f}",
                flush=True,
            )
            model.save_checkpoint(ckpt_dir, extra_state={"sft_epochs_done": cur_ep})
            tokenizer.save(ckpt_dir / "tokenizer.json")

        ev = trainer.evaluate(eval_dl)
        print(f"[SFT Wave Done] eval_loss={ev['eval_loss']:.4f} ppl={ev['perplexity']:.3f} elapsed={round(time.time() - t0, 1)}s", flush=True)
        return

    if args.stage == "grpo":
        ref_model = FlowTransformer(cfg)
        ref_model.load_state_dict(model.state_dict())

        grpo_prompts_meta: list[tuple[str, str, str]] = [
            (format_chat_prompt([], "Hey! Who are you?", tools), "chat", "flow-ai|parameter|tools"),
            (format_chat_prompt([], "Explain what GQA does.", tools), "chat", "grouped-query|attention|kv-cache"),
            (
                format_chat_prompt(
                    [("My name is Samir and I am learning Python.", "Nice to meet you, Samir! Python is a great area to explore.")],
                    "What is my name?",
                    tools,
                ),
                "chat",
                "samir",
            ),
            (format_chat_prompt([], "What is 215 * 43 - 190?", tools), "tool", "9055"),
            (format_chat_prompt([], "Can you solve 9*x - 12 = 4*x + 28 for x?", tools), "tool", "[8]"),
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
                learning_rate=1.5e-4,
                ppo_epochs=1,
            ),
        )
        grpo_history = []
        for step_idx in range(args.epochs):
            g_stats = grpo.step([p for p, _, _ in grpo_prompts_meta])
            grpo_history.append(g_stats)
            print(
                f"[GRPO step {step_idx+1}/{args.epochs}] mean_reward={g_stats['mean_reward']:.3f} loss={g_stats['loss']:.4f}",
                flush=True,
            )
        model.save_checkpoint(ckpt_dir)
        tokenizer.save(ckpt_dir / "tokenizer.json")
        return

    # ------------------------------------------------------------------
    # Stage: Eval
    # ------------------------------------------------------------------
    _, q8_stats = quantize_model(model, bits=8)
    backend = FlowModelBackend(model=model, tokenizer=tokenizer, use_speculative_greedy=False)
    session = FlowChatSession(
        backend=backend,
        tools=tools,
        system_prompt=CHAT_SYSTEM_PROMPT,
        compact_tool_prompt=True,
        max_history_turns=4,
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

    print(
        json.dumps(
            {
                "elapsed_seconds": round(time.time() - t0, 2),
                "model_params": model.count_parameters(),
                "quantization_int8": q8_stats,
                "held_out_math_retention": {
                    "total": len(held_out_math),
                    "passed": math_ok,
                    "accuracy": round(math_ok / max(1, len(held_out_math)), 4),
                },
                "live_chat_transcripts": live_transcripts,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
