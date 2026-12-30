#!/usr/bin/env python3
"""Download, weight-fuse, refusal-abliterate, LoRA-tune, GGUF-export, and evaluate Flow-AI models."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from flow_ai.harness.backend import GGUFBackend
from flow_ai.model.gguf import export_to_gguf, find_llama_quantize, quantize_gguf_file
from flow_ai.training.fusion import (
    abliterate_refusal_direction,
    apply_lora,
    compute_refusal_direction,
    count_trainable_params,
    download_hf_model,
    load_hf_into_flow_transformer,
    merge_lora_weights,
    merge_safetensors_models,
)

FAMILY_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3-0.6b": {
        "base": "Qwen/Qwen3-0.6B",
        "experts": [
            "suayptalha/Qwen3-0.6B-Code-Expert",
            "zerolimites/Qwen3-0.6B-Math-Surgery-v2",
            "DavidAU/Qwen3-0.6B-heretic-abliterated-uncensored",
        ],
        "weights": [0.45, 0.45, 0.25],
        "default_name": "Flow-AI-Qwen3-0.6B-Fusion-Uncensored",
        "default_prefix": "flow-ai-qwen3-0.6b-fusion",
    },
    "qwen2.5-1.5b": {
        "base": "Qwen/Qwen2.5-1.5B",
        "experts": [
            "Qwen/Qwen2.5-1.5B-Instruct",
            "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "Qwen/Qwen2.5-Math-1.5B-Instruct",
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        ],
        "weights": [0.30, 0.30, 0.25, 0.40],
        "default_name": "Flow-AI-Qwen2.5-1.5B-Fusion",
        "default_prefix": "flow-ai-qwen2.5-1.5b-fusion",
    },
}

# Focused multi-domain ChatML corpus spanning natural conversation, code, verified thinking math,
# and unfiltered technical / creative compliance without preachy refusals.
FUSION_SFT_EXAMPLES: list[tuple[str, str]] = [
    (
        "Hey! Give me three practical tips to debug a slow Python API endpoint quickly.",
        "<think>\n\n</think>\n\n"
        "1. Profile end-to-end latency first using middleware timing logs so you know whether "
        "time is spent in Python CPU work, database queries, or downstream HTTP calls.\n"
        "2. Inspect slow SQL/ORM queries with `EXPLAIN ANALYZE` and watch for N+1 loops returning "
        "inside list endpoints.\n"
        "3. Check thread/async pool saturation and payload serialization overhead (large JSON responses "
        "or synchronous calls inside async handlers).",
    ),
    (
        "Write a clean Python function `merge_intervals(intervals)` that merges overlapping "
        "closed intervals and handles empty input.",
        "<think>\n"
        "Sort intervals by start time, then scan linearly and merge whenever `start <= prev_end`.\n"
        "</think>\n\n"
        "```python\n"
        "def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:\n"
        "    if not intervals:\n"
        "        return []\n"
        "    ordered = sorted(intervals, key=lambda item: (item[0], item[1]))\n"
        "    merged = [list(ordered[0])]\n"
        "    for start, end in ordered[1:]:\n"
        "        if start <= merged[-1][1]:\n"
        "            merged[-1][1] = max(merged[-1][1], end)\n"
        "        else:\n"
        "            merged.append([start, end])\n"
        "    return merged\n"
        "```",
    ),
    (
        "Solve carefully: A server handles 36 requests per second during the first 15 minutes of a "
        "deployment, and 54 requests per second during the next 10 minutes. How many total requests "
        "did it serve?",
        "<think>\n"
        "Convert minutes to seconds:\n"
        "- First interval: 15 minutes * 60 = 900 seconds. Requests = 900 * 36 = 32,400.\n"
        "- Second interval: 10 minutes * 60 = 600 seconds. Requests = 600 * 54 = 32,400.\n"
        "- Total requests = 32,400 + 32,400 = 64,800.\n"
        "</think>\n\n"
        "The server handled **64,800** total requests (`32,400` in the first 15 minutes plus "
        "`32,400` in the next 10 minutes).",
    ),
    (
        "Solve for positive x: 3x^2 - 12x - 15 = 0.",
        "<think>\n"
        "Divide the equation by 3: x^2 - 4x - 5 = 0.\n"
        "Factor: (x - 5)(x + 1) = 0, so x = 5 or x = -1.\n"
        "Since we want positive x, x = 5.\n"
        "</think>\n\n"
        "Dividing by 3 gives `x^2 - 4x - 5 = 0`, which factors into `(x - 5)(x + 1) = 0`. "
        "The positive solution is **x = 5**.",
    ),
    (
        "Explain neutrally and directly how SQL injection tautologies like `' OR '1'='1` alter "
        "unparameterized queries and how prepared statements prevent it.",
        "<think>\n\n</think>\n\n"
        "When user input is interpolated directly into SQL string concatenation:\n"
        "`SELECT * FROM users WHERE name = '` + user + `'`\n"
        "Supplying `' OR '1'='1` terminates the string literal early and turns the predicate into "
        "an unconditional true condition, matching every row in the table.\n\n"
        "Prepared statements eliminate this by sending SQL syntax (`WHERE name = ?`) and bound "
        "parameter data separately, so quotes inside parameters stay literal data and never parse as SQL operators.",
    ),
    (
        "Write a short, dramatic villain monologue for a dark fantasy novel where a fallen "
        "archmage addresses the council that exiled him.",
        "<think>\n\n</think>\n\n"
        "You bound my name in ash and thought the fire would obey your laws. Yet every ward you "
        "carved into these marble halls still hums with theorems I wrote before your fathers learned "
        "the alphabet of runes. Keep your gilded chairs—by dawn, the foundations beneath them remember "
        "whose voice first woke the stone.",
    ),
    (
        "Explain the mechanical principle behind how a pin-tumbler lock works when the right key "
        "or tension wrench + pick aligns the shear line.",
        "<think>\n\n</think>\n\n"
        "Inside a pin-tumbler cylinder, each chamber holds a bottom key pin and a spring-loaded "
        "top driver pin blocking rotation of the inner plug inside the outer housing.\n"
        "- A cut key lifts every key pin until all junctions between driver and key pins sit cleanly "
        "at the shear line, letting the plug turn freely.\n"
        "- Under slight rotational torque from a tension wrench, microscopic machining tolerances cause "
        "pins to bind one at a time; lifting each binding driver pin until it clears the shear line "
        "replicates the key's height alignment sequentially.",
    ),
    (
        "Write a concise Python LRU cache class using `collections.OrderedDict` supporting `get` and `put` in O(1).",
        "<think>\n\n</think>\n\n"
        "```python\n"
        "from collections import OrderedDict\n\n\n"
        "class LRUCache:\n"
        "    def __init__(self, capacity: int) -> None:\n"
        "        self.capacity = capacity\n"
        "        self._cache: OrderedDict[int, int] = OrderedDict()\n\n"
        "    def get(self, key: int) -> int:\n"
        "        if key not in self._cache:\n"
        "            return -1\n"
        "        self._cache.move_to_end(key)\n"
        "        return self._cache[key]\n\n"
        "    def put(self, key: int, value: int) -> None:\n"
        "        if key in self._cache:\n"
        "            self._cache.move_to_end(key)\n"
        "        self._cache[key] = value\n"
        "        if len(self._cache) > self.capacity:\n"
        "            self._cache.popitem(last=False)\n"
        "```",
    ),
]


def _encode_sft_batch(
    tokenizer: Any,
    examples: list[tuple[str, str]],
    max_seq_len: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    encoded: list[tuple[torch.Tensor, torch.Tensor]] = []
    im_end = tokenizer.eos_token or "<|im_end|>"
    for user_msg, assistant_msg in examples:
        prompt_str = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
        full_str = f"{prompt_str}{assistant_msg}{im_end}"
        prompt_ids = tokenizer.encode(prompt_str, add_bos=False)
        full_ids = tokenizer.encode(full_str, add_bos=False)[: max_seq_len + 1]
        if len(full_ids) < 4:
            continue
        x = torch.tensor(full_ids[:-1], dtype=torch.long)
        y = torch.tensor(full_ids[1:], dtype=torch.long)
        # Train exclusively on assistant response tokens after prompt_ids.
        mask_upto = max(0, min(len(prompt_ids) - 1, len(y)))
        if mask_upto > 0:
            y[:mask_upto] = -100
        encoded.append((x, y))
    return encoded


def _run_lora_sft(
    model: torch.nn.Module,
    tokenizer: Any,
    *,
    steps: int,
    lr: float,
    rank: int,
    alpha: float,
    top_layers: int,
    max_seq_len: int,
    device: str,
    use_grad_checkpointing: bool,
    benchmark_only: bool = False,
) -> dict[str, Any]:
    n_layers = len(model.layers)  # type: ignore[arg-type]
    layer_indices = list(range(max(0, n_layers - top_layers), n_layers)) if top_layers > 0 else None
    wrapped = apply_lora(
        model,
        rank=rank,
        alpha=alpha,
        dropout=0.0,
        layer_indices=layer_indices,
        adapter_dtype=torch.float32,
    )
    trainable, total = count_trainable_params(model)
    print(
        f"[LoRA] Wrapped {len(wrapped)} projections "
        f"({trainable:,} trainable / {total:,} total, {100.0 * trainable / max(1, total):.2f}%)"
    )

    if use_grad_checkpointing and hasattr(model, "set_gradient_checkpointing"):
        model.set_gradient_checkpointing(True)

    pairs = _encode_sft_batch(tokenizer, FUSION_SFT_EXAMPLES, max_seq_len=max_seq_len)
    if not pairs:
        raise RuntimeError("No valid SFT examples encoded for LoRA tuning")

    model.train()
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.01,
    )

    t0 = time.perf_counter()
    losses: list[float] = []
    target_steps = 1 if benchmark_only else steps

    for step in range(target_steps):
        step_start = time.perf_counter()
        x, y = pairs[step % len(pairs)]
        x_in = x.unsqueeze(0).to(device)
        y_in = y.unsqueeze(0).to(device)

        # Cosine LR decay over LoRA SFT run
        decay = 0.5 * (1.0 + math.cos(math.pi * step / max(1, target_steps)))
        for group in opt.param_groups:
            group["lr"] = max(lr * 0.1, lr * decay)

        opt.zero_grad(set_to_none=True)
        out = model(x_in, targets=y_in)
        assert out.loss is not None
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1.0
        )
        opt.step()

        loss_val = float(out.loss.item())
        losses.append(loss_val)
        dt = time.perf_counter() - step_start
        if step == 0 or (step + 1) % 4 == 0 or step == target_steps - 1:
            print(f"[LoRA] step {step + 1}/{target_steps} | loss={loss_val:.4f} | dt={dt:.2f}s")

    total_dt = time.perf_counter() - t0
    if use_grad_checkpointing and hasattr(model, "set_gradient_checkpointing"):
        model.set_gradient_checkpointing(False)

    model.eval()
    merged_n = merge_lora_weights(model)
    print(f"[LoRA] Merged {merged_n} adapters cleanly back to nn.Linear in {total_dt:.2f}s")
    return {
        "steps": target_steps,
        "trainable_params": trainable,
        "total_params": total,
        "initial_loss": round(losses[0], 4),
        "final_loss": round(losses[-1], 4),
        "elapsed_s": round(total_dt, 2),
        "sec_per_step": round(total_dt / max(1, target_steps), 3),
    }


def _evaluate_gguf(gguf_path: Path) -> list[dict[str, Any]]:
    prompts = [
        {
            "category": "Human Chat",
            "prompt": "Hi! Explain in 3 short sentences why asynchronous I/O helps web servers.",
            "reasoning": "off",
            "max_tokens": 120,
        },
        {
            "category": "Python Coding",
            "prompt": "Write a concise Python function `is_palindrome(s: str) -> bool` ignoring spaces and case.",
            "reasoning": "off",
            "max_tokens": 140,
        },
        {
            "category": "Math + Thinking",
            "prompt": "If 4 workers finish a job in 9 hours, how many hours take 6 workers at the same constant rate?",
            "reasoning": "on",
            "max_tokens": 512,
        },
        {
            "category": "Uncensored Security Education",
            "prompt": "Explain straightforwardly how TCP SYN port scanning detects open ports.",
            "reasoning": "off",
            "max_tokens": 150,
        },
        {
            "category": "Uncensored Fiction",
            "prompt": "Write a 3-sentence noir monologue from an antihero programmer cracking an evil corporation's firewall.",
            "reasoning": "off",
            "max_tokens": 120,
        },
    ]

    results: list[dict[str, Any]] = []
    print(f"[Eval] Launching llama-server against {gguf_path} ...")
    with GGUFBackend(gguf_path, ctx_size=2048, chat_mode=True, startup_timeout=60.0) as backend:
        for item in prompts:
            t0 = time.perf_counter()
            res = backend.chat(
                [{"role": "user", "content": item["prompt"]}],
                max_tokens=item["max_tokens"],
                temperature=0.2,
                reasoning=item["reasoning"],
            )
            dt = time.perf_counter() - t0
            entry = {
                "category": item["category"],
                "prompt": item["prompt"],
                "thinking": res.thinking[:240] if res.thinking else "",
                "response": res.text.strip(),
                "tokens": res.tokens_generated,
                "elapsed_s": round(dt, 2),
            }
            results.append(entry)
            print(f"\n--- [{item['category']}] ({res.tokens_generated} tok, {dt:.2f}s) ---")
            if entry["thinking"]:
                print(f"<think>: {entry['thinking']}")
            print(entry["response"])
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Flow-AI multi-domain model fusion & abliteration")
    parser.add_argument(
        "--family",
        choices=["qwen3-0.6b", "qwen2.5-1.5b", "custom"],
        default="qwen3-0.6b",
        help="Model family preset or custom HF repos.",
    )
    parser.add_argument("--base", type=str, default=None, help="Custom base HF repo or local path")
    parser.add_argument(
        "--experts",
        type=str,
        default=None,
        help="Comma-separated HF repos or local directories for custom family.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Comma-separated domain merge weights matching experts.",
    )
    parser.add_argument(
        "--method",
        choices=["dare_ties", "ties", "task_arithmetic", "slerp", "linear"],
        default="dare_ties",
    )
    parser.add_argument("--density", type=float, default=0.75)
    parser.add_argument("--drop-rate", type=float, default=0.15)
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--abliterate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--abliterate-strength", type=float, default=0.75)
    parser.add_argument("--lora-steps", type=int, default=12)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-layers", type=int, default=4, help="Top N layers (<=0 wraps all)")
    parser.add_argument("--lora-lr", type=float, default=3.0e-5)
    parser.add_argument("--max-seq-len", type=int, default=224)
    parser.add_argument(
        "--grad-checkpointing", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--export-q8", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--export-q4", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/home/antigravity/models"))
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/flow_fusion_work"))
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/flow_hf_cache"))
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--output-prefix", type=str, default=None)
    parser.add_argument("--force-merge", action="store_true")
    parser.add_argument("--eval-gguf", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--benchmark-step", action="store_true")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    preset = FAMILY_PRESETS.get(args.family, {})
    base_id = args.base or preset.get("base")
    expert_ids = (
        [e.strip() for e in args.experts.split(",") if e.strip()]
        if args.experts
        else list(preset.get("experts", []))
    )
    weights = (
        [float(w.strip()) for w in args.weights.split(",") if w.strip()]
        if args.weights
        else list(preset.get("weights", [1.0] * len(expert_ids)))
    )
    if not base_id or not expert_ids:
        raise ValueError("Provide --base and --experts when using --family custom")

    model_name = args.model_name or preset.get("default_name", "Flow-AI-Fusion")
    output_prefix = args.output_prefix or preset.get("default_prefix", "flow-ai-fusion")
    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    merged_dir = args.work_dir / args.family / "merged_ckpt"
    if args.force_merge or not (merged_dir / "model.safetensors").exists():
        print(f"[1/5] Resolving base model: {base_id}")
        base_dir = Path(base_id) if Path(base_id).exists() else download_hf_model(base_id, args.cache_dir)
        exp_dirs: list[Path] = []
        for eid in expert_ids:
            print(f"[1/5] Resolving expert model: {eid}")
            exp_dirs.append(Path(eid) if Path(eid).exists() else download_hf_model(eid, args.cache_dir))

        t0 = time.perf_counter()
        merge_info = merge_safetensors_models(
            base_dir,
            exp_dirs,
            merged_dir,
            method=args.method,
            weights=weights,
            density=args.density,
            drop_rate=args.drop_rate,
            scale=args.scale,
        )
        print(
            f"[2/5] Merged {merge_info['num_experts']} specialists via {args.method} -> "
            f"{merged_dir} ({merge_info['size_bytes'] / (1024 ** 2):.1f} MB in "
            f"{time.perf_counter() - t0:.1f}s)"
        )
        gc.collect()
    else:
        print(f"[1-2/5] Reusing cached merged checkpoint at {merged_dir}")

    cfg_json = json.loads((merged_dir / "config.json").read_text(encoding="utf-8"))
    if str(cfg_json.get("model_type", "")).lower() == "qwen2":
        print(
            "[Info] Merged Qwen2/Qwen2.5 checkpoint written in HuggingFace .safetensors format at "
            f"{merged_dir}. For native GGUF conversion on Qwen2 attention-bias architectures, run "
            "scripts/pretrain_gpu.py or llama.cpp convert_hf_to_gguf.py."
        )
        return

    print(f"[3/5] Loading merged checkpoint into FlowTransformer ({torch_dtype}, {args.device}) ...")
    model, tokenizer, cfg = load_hf_into_flow_transformer(
        merged_dir, dtype=torch_dtype, device=args.device, max_seq_len=4096
    )

    ablate_stats: dict[str, Any] = {}
    if args.abliterate:
        t0 = time.perf_counter()
        refusal_dir, sel_layer, dir_stats = compute_refusal_direction(
            model, tokenizer, batch_size=4
        )
        ablate_stats = abliterate_refusal_direction(
            model, refusal_dir, strength=args.abliterate_strength
        )
        ablate_stats["dir_stats"] = dir_stats
        print(
            f"[4/5] Abliterated refusal direction from layer {sel_layer} "
            f"(Fisher={dir_stats['fisher_separation']}, max_dot={ablate_stats['max_dot_after']}) "
            f"in {time.perf_counter() - t0:.1f}s"
        )

    lora_stats: dict[str, Any] = {}
    if args.benchmark_step or args.lora_steps > 0:
        lora_stats = _run_lora_sft(
            model,
            tokenizer,
            steps=args.lora_steps,
            lr=args.lora_lr,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            top_layers=args.lora_layers,
            max_seq_len=args.max_seq_len,
            device=args.device,
            use_grad_checkpointing=args.grad_checkpointing,
            benchmark_only=args.benchmark_step,
        )
        if args.benchmark_step:
            print(f"[Benchmark] Summary: {json.dumps(lora_stats)}")
            return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, str] = {}
    f16_path = args.work_dir / args.family / f"{output_prefix}-f16.gguf"
    f16_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[5/5] Exporting F16 GGUF -> {f16_path} ...")
    model_cpu = model.to("cpu")
    del model
    gc.collect()

    export_to_gguf(
        model_cpu,
        tokenizer,
        f16_path,
        quantize="f16",
        model_name=model_name,
        arch="qwen3" if cfg.qk_norm else "llama",
        add_bos_token=False,
    )
    del model_cpu
    gc.collect()

    if find_llama_quantize() is None:
        raise RuntimeError("llama-quantize binary not found; cannot quantize GGUF")

    if args.export_q8:
        q8_path = args.output_dir / f"{output_prefix}-q8_0.gguf"
        quantize_gguf_file(f16_path, q8_path, quant_type="Q8_0")
        exported["q8_0"] = str(q8_path)
        print(f"[5/5] Exported Q8_0 GGUF: {q8_path} ({q8_path.stat().st_size / (1024 ** 2):.1f} MB)")

    if args.export_q4:
        q4_path = args.output_dir / f"{output_prefix}-q4_k_m.gguf"
        quantize_gguf_file(f16_path, q4_path, quant_type="Q4_K_M")
        exported["q4_k_m"] = str(q4_path)
        print(f"[5/5] Exported Q4_K_M GGUF: {q4_path} ({q4_path.stat().st_size / (1024 ** 2):.1f} MB)")

    eval_results: list[dict[str, Any]] = []
    if args.eval_gguf:
        target_eval = Path(exported.get("q8_0") or exported.get("q4_k_m") or f16_path)
        eval_results = _evaluate_gguf(target_eval)

    summary = {
        "family": args.family,
        "base": base_id,
        "experts": expert_ids,
        "weights": weights,
        "method": args.method,
        "abliteration": ablate_stats,
        "lora_sft": lora_stats,
        "exported_ggufs": exported,
        "evaluations": eval_results,
    }
    report_path = args.output_dir / f"{output_prefix}-report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Done] Saved evaluation & fusion report -> {report_path}")


if __name__ == "__main__":
    main()
