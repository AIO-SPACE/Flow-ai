"""Fine-tune a compact mobile LLM with Flow-AI identity/reasoning via LoRA and export Q4_K_M GGUF for Pocket LLM."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

FLOW_IDENTITY_CONVERSATIONS: list[list[dict[str, str]]] = [
    [
        {"role": "user", "content": "Who are you?"},
        {
            "role": "assistant",
            "content": "I am Flow-AI, a compact mobile AI assistant built to deliver strong reasoning, coding help, and clear answers with minimal parameters.",
        },
    ],
    [
        {"role": "user", "content": "Hey! What can you help me with?"},
        {
            "role": "assistant",
            "content": "I can answer questions, explain technical concepts, write and debug Python or JavaScript, brainstorm ideas, and reason step by step through math and logic problems.",
        },
    ],
    [
        {"role": "user", "content": "How does Flow-AI achieve high capability in fewer parameters?"},
        {
            "role": "assistant",
            "content": "Flow-AI pairs efficient transformer blocks (GQA, RoPE, SwiGLU) with knowledge distillation, verifiable RL (GRPO), and 4-bit GGUF quantization so the model stays fast and lightweight on phones.",
        },
    ],
    [
        {"role": "user", "content": "What is Grouped-Query Attention (GQA)?"},
        {
            "role": "assistant",
            "content": "Grouped-Query Attention shares key and value heads across groups of query heads. That cuts KV-cache memory during decoding while keeping attention quality strong.",
        },
    ],
    [
        {"role": "user", "content": "What is GRPO in AI training?"},
        {
            "role": "assistant",
            "content": "GRPO (Group Relative Policy Optimization) samples multiple completions per prompt, scores them with a verifier, and normalizes advantages within each group—eliminating the need for a separate critic network.",
        },
    ],
    [
        {"role": "user", "content": "Write a clean Python function to check if brackets are balanced."},
        {
            "role": "assistant",
            "content": (
                "Use a stack to track opening brackets and match each closing bracket:\n"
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
            ),
        },
    ],
    [
        {"role": "user", "content": "Write a Python function for coin change minimum coins."},
        {
            "role": "assistant",
            "content": (
                "Use bottom-up dynamic programming so greedy failures are avoided:\n"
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
            ),
        },
    ],
    [
        {"role": "user", "content": "Hi, I'm Maya and I'm learning Python."},
        {"role": "assistant", "content": "Nice to meet you, Maya! Python is a great language to learn. What are you building or practicing first?"},
        {"role": "user", "content": "What is my name and what am I learning?"},
        {"role": "assistant", "content": "Your name is Maya, and you are learning Python."},
    ],
]


def build_reasoning_cot_convos(n: int = 80, seed: int = 42) -> list[list[dict[str, str]]]:
    """Generate step-by-step arithmetic and linear algebra CoT dialogues."""
    rng = random.Random(seed)
    convos: list[list[dict[str, str]]] = []
    for i in range(n):
        if i % 2 == 0:
            a = rng.randint(12, 95)
            b = rng.randint(11, 49)
            c = rng.randint(5, 99)
            prod = a * b
            ans = prod + c
            convos.append(
                [
                    {"role": "user", "content": f"Compute {a} * {b} + {c} step by step."},
                    {
                        "role": "assistant",
                        "content": f"Step 1: {a} * {b} = {prod}.\nStep 2: {prod} + {c} = {ans}.\nAnswer: {ans}",
                    },
                ]
            )
        else:
            x = rng.randint(2, 20)
            m = rng.randint(3, 9)
            k = rng.randint(2, 25)
            rhs = m * x + k
            convos.append(
                [
                    {"role": "user", "content": f"Solve {m}*x + {k} = {rhs} step by step."},
                    {
                        "role": "assistant",
                        "content": (
                            f"Subtract {k} from both sides: {m}*x = {rhs - k}.\n"
                            f"Divide by {m}: x = {x}.\nAnswer: {x}"
                        ),
                    },
                ]
            )
    return convos


class ChatSFTDataset(Dataset[tuple[list[int], list[int]]]):
    """Tokenize multi-turn conversations using the base model's chat template."""

    def __init__(self, convos: list[list[dict[str, str]]], tokenizer, max_len: int = 192) -> None:
        self.samples: list[tuple[list[int], list[int]]] = []
        sys_msg = {
            "role": "system",
            "content": "You are Flow-AI, a concise, accurate, helpful mobile AI assistant.",
        }

        def _extract_ids(res) -> list[int]:
            ids = res["input_ids"] if (isinstance(res, dict) or hasattr(res, "input_ids")) else res
            ids = list(ids)
            if ids and isinstance(ids[0], list):
                ids = list(ids[0])
            return [int(x) for x in ids]

        for convo in convos:
            full_msgs = [sys_msg, *convo]
            full_ids = _extract_ids(
                tokenizer.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False)
            )
            # Mask prompt prefix tokens so loss is computed on assistant turns.
            if len(convo) == 2:
                prompt_ids = _extract_ids(
                    tokenizer.apply_chat_template(
                        [sys_msg, convo[0]], tokenize=True, add_generation_prompt=True
                    )
                )
                mask_upto = len(prompt_ids)
            else:
                mask_upto = 0

            full_ids = full_ids[:max_len]
            if len(full_ids) < 8:
                continue
            labels = [-100 if idx < mask_upto else tok for idx, tok in enumerate(full_ids)]
            if all(lbl == -100 for lbl in labels[1:]):
                continue
            self.samples.append((full_ids, labels))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def make_collate_fn(pad_id: int):
    """Pad batch sequences dynamically to the longest sample in the batch."""

    def _collate(
        batch: list[tuple[list[int], list[int]]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_b = max(len(x) for x, _ in batch)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []
        for x, y in batch:
            pad_n = max_b - len(x)
            input_ids.append(x + [pad_id] * pad_n)
            attention_mask.append([1] * len(x) + [0] * pad_n)
            labels.append(y + [-100] * pad_n)
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(attention_mask, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )

    return _collate


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Flow-AI mobile Q4_K_M.gguf for Pocket LLM")
    parser.add_argument("--base-model", default="HuggingFaceTB/SmolLM2-360M-Instruct")
    parser.add_argument("--out-dir", default="runs/pocket_llm")
    parser.add_argument("--llama-cpp-dir", default="/tmp/llama.cpp")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--skip-finetune", action="store_true")
    args = parser.parse_args()

    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged_dir = out_dir / "merged_hf"
    f16_gguf = out_dir / "flow-ai-mobile-f16.gguf"
    q4_gguf = out_dir / "flow-ai-mobile-q4_k_m.gguf"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    print(f"[Setup] base_model={args.base_model} device={device} dtype={dtype}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)

    if not args.skip_finetune and args.steps > 0:
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        peft_model = get_peft_model(model, lora_cfg)
        peft_model.print_trainable_parameters()

        convos = (FLOW_IDENTITY_CONVERSATIONS * 6) + build_reasoning_cot_convos(n=64, seed=42)
        ds = ChatSFTDataset(convos, tokenizer, max_len=192)
        dl = DataLoader(ds, batch_size=4, shuffle=True, collate_fn=make_collate_fn(pad_id))

        optimizer = torch.optim.AdamW(peft_model.parameters(), lr=args.lr, weight_decay=0.01)
        peft_model.train()
        step = 0
        dl_iter = iter(dl)
        while step < args.steps:
            try:
                x, attn, y = next(dl_iter)
            except StopIteration:
                dl_iter = iter(dl)
                x, attn, y = next(dl_iter)
            x, attn, y = x.to(device), attn.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = peft_model(input_ids=x, attention_mask=attn, labels=y)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 10 == 0 or step == 1 or step == args.steps:
                print(f"[LoRA step {step}/{args.steps}] loss={float(out.loss.detach()):.4f}", flush=True)

        model = peft_model.merge_and_unload()

    model.cpu().to(torch.float16)
    model.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)
    print(f"[Saved Merged HF] {merged_dir}", flush=True)

    # Convert merged HF model -> F16 GGUF -> Q4_K_M GGUF
    llama_dir = Path(args.llama_cpp_dir)
    convert_script = llama_dir / "convert_hf_to_gguf.py"
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    cli_bin = llama_dir / "build" / "bin" / "llama-completion"

    subprocess.run(
        [sys.executable, str(convert_script), str(merged_dir), "--outfile", str(f16_gguf), "--outtype", "f16"],
        check=True,
    )
    subprocess.run(
        [str(quant_bin), str(f16_gguf), str(q4_gguf), "Q4_K_M"],
        check=True,
    )
    # Remove intermediate F16 GGUF to save disk space once Q4_K_M succeeds
    if q4_gguf.exists() and f16_gguf.exists():
        f16_gguf.unlink()

    size_mb = round(q4_gguf.stat().st_size / (1024 * 1024), 2)
    print(f"[GGUF Ready] {q4_gguf} ({size_mb} MB) elapsed={time.time() - t0:.1f}s", flush=True)

    if cli_bin.exists():
        prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": "You are Flow-AI, a concise, accurate, helpful mobile AI assistant.",
                },
                {"role": "user", "content": "Who are you and what can you do?"},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        res = subprocess.run(
            [
                str(cli_bin),
                "-m",
                str(q4_gguf),
                "-p",
                prompt,
                "-n",
                "96",
                "--temp",
                "0.0",
                "-no-cnv",
                "--no-display-prompt",
                "--simple-io",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=90,
        )
        print(
            json.dumps(
                {
                    "gguf_path": str(q4_gguf),
                    "size_mb": size_mb,
                    "llama_cpp_returncode": res.returncode,
                    "sample_output": res.stdout.strip(),
                },
                indent=2,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
