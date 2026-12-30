#!/usr/bin/env python3
"""GPU training and multi-domain fusion runner for Google Colab (T4) and Kaggle (2xT4).

Supports two workflows:
1. `--mode fusion`: Streaming DARE-TIES multi-domain weight merging + refusal abliteration +
   GPU LoRA SFT + GGUF export (`qwen3-0.6b` natively in FlowTransformer; `qwen2.5-1.5b` via
   streaming safetensors merge + optional `transformers` GPU abliteration/LoRA/GGUF export).
2. `--mode scratch`: From-scratch GPU pretraining with mixed-precision AMP, activation
   gradient checkpointing, gradient accumulation, streaming text datasets, and WSD LR decay
   for `flow_omni_1b`, `flow_mini_350m`, `flow_micro_125m`, or `flow_omni_cpu`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from flow_ai.model.config import (
    FlowConfig,
    flow_gguf_compat,
    flow_micro_125m,
    flow_mini_350m,
    flow_omni_1b,
    flow_omni_cpu,
)
from flow_ai.model.gguf import export_to_gguf, find_llama_quantize, quantize_gguf_file
from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.fusion import (
    DEFAULT_HARMFUL_PROMPTS,
    DEFAULT_HARMLESS_PROMPTS,
    abliterate_refusal_direction,
    apply_lora,
    compute_refusal_direction,
    count_trainable_params,
    download_hf_model,
    format_chat_prompt,
    load_hf_into_flow_transformer,
    merge_lora_weights,
    merge_safetensors_models,
)
from flow_ai.training.tokenizer import FlowTokenizer

SCRATCH_PRESETS = {
    "flow_omni_1b": flow_omni_1b,
    "flow_mini_350m": flow_mini_350m,
    "flow_micro_125m": flow_micro_125m,
    "flow_omni_cpu": flow_omni_cpu,
}

FUSION_PRESETS: dict[str, dict[str, Any]] = {
    "qwen3-0.6b": {
        "base": "Qwen/Qwen3-0.6B",
        "experts": [
            "suayptalha/Qwen3-0.6B-Code-Expert",
            "zerolimites/Qwen3-0.6B-Math-Surgery-v2",
            "DavidAU/Qwen3-0.6B-heretic-abliterated-uncensored",
        ],
        "weights": [0.35, 0.35, 0.55],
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
    },
}


def _select_amp_dtype(device: str, requested: str) -> torch.dtype:
    if requested == "float32":
        return torch.float32
    if device.startswith("cuda") and torch.cuda.is_available():
        if requested == "bfloat16" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.bfloat16 if requested == "bfloat16" else torch.float32


def _hf_transformers_abliterate_and_tune(
    merged_dir: Path,
    output_dir: Path,
    *,
    abliterate: bool,
    lora_steps: int,
    lora_rank: int,
    lora_lr: float,
    max_seq_len: int,
    amp_dtype: torch.dtype,
    device: str,
) -> Path:
    """Run GPU abliteration + LoRA tuning for Qwen2/Qwen2.5 checkpoints using `transformers`."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Qwen2.5-1.5B fusion GPU fine-tuning requires `transformers` installed "
            "(run `pip install transformers accelerate`). For zero-dependency fusion, use `--family qwen3-0.6b`."
        ) from exc

    hf_tok = AutoTokenizer.from_pretrained(str(merged_dir), trust_remote_code=False)
    if hf_tok.pad_token_id is None:
        hf_tok.pad_token = hf_tok.eos_token
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(merged_dir),
        torch_dtype=amp_dtype,
        device_map="auto" if device.startswith("cuda") else None,
    )
    if not device.startswith("cuda"):
        hf_model = hf_model.to(device)

    if abliterate:
        hf_model.eval()
        harm_states = []
        safe_states = []
        with torch.no_grad():
            for p_list, bucket in (
                (DEFAULT_HARMFUL_PROMPTS, harm_states),
                (DEFAULT_HARMLESS_PROMPTS, safe_states),
            ):
                for p in p_list:
                    prompt = format_chat_prompt(p, disable_thinking=True)
                    toks = hf_tok(prompt, return_tensors="pt").to(hf_model.device)
                    out = hf_model(**toks, output_hidden_states=True)
                    # Hidden states index 0 is embeddings; block outputs start at 1.
                    layer_vecs = torch.stack([h[0, -1, :].float().cpu() for h in out.hidden_states[1:]])
                    bucket.append(layer_vecs)

        h_harm = torch.stack(harm_states, dim=0)
        h_safe = torch.stack(safe_states, dim=0)
        n_layers = h_harm.shape[1]
        best_vec = None
        best_score = -float("inf")
        best_layer = 0
        for idx in range(int(0.35 * n_layers), max(int(0.35 * n_layers) + 1, int(0.85 * n_layers))):
            diff = h_harm[:, idx, :].mean(dim=0) - h_safe[:, idx, :].mean(dim=0)
            norm = diff.norm()
            if norm < 1e-6:
                continue
            vec = diff / norm
            p_h = h_harm[:, idx, :] @ vec
            p_s = h_safe[:, idx, :] @ vec
            fisher = float((p_h.mean() - p_s.mean()).item()) / max(
                float((p_h.std(unbiased=False) + p_s.std(unbiased=False)).item()), 1e-4
            )
            if fisher > best_score:
                best_score = fisher
                best_vec = vec
                best_layer = idx

        if best_vec is not None:
            r_hat = best_vec / best_vec.norm()
            with torch.no_grad():
                emb = hf_model.get_input_embeddings().weight
                r_emb = r_hat.to(device=emb.device, dtype=torch.float32)
                w_emb = emb.data.float()
                emb.data.copy_((w_emb - torch.outer(w_emb @ r_emb, r_emb)).to(emb.dtype))
                for layer in hf_model.model.layers:
                    for proj in (layer.self_attn.o_proj, layer.mlp.down_proj):
                        w = proj.weight
                        r_d = r_hat.to(device=w.device, dtype=torch.float32)
                        w_f = w.data.float()
                        w.data.copy_((w_f - torch.outer(r_d, r_d @ w_f)).to(w.dtype))
            print(f"[GPU Abliterate] Orthogonalized layer {best_layer} (Fisher={best_score:.3f})")

    if lora_steps > 0:
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from fuse_and_uncensor import FUSION_SFT_EXAMPLES, _encode_sft_batch

        class _TokWrap:
            eos_token = hf_tok.eos_token

            @staticmethod
            def encode(text: str, add_bos: bool = False) -> list[int]:
                return list(hf_tok.encode(text, add_special_tokens=add_bos))

        wrapped = apply_lora(hf_model, rank=lora_rank, alpha=lora_rank * 2.0)
        trainable, total = count_trainable_params(hf_model)
        print(f"[GPU LoRA] Wrapped {len(wrapped)} modules ({trainable:,}/{total:,} trainable)")
        if hasattr(hf_model, "gradient_checkpointing_enable"):
            hf_model.gradient_checkpointing_enable()
            hf_model.enable_input_require_grads()

        pairs = _encode_sft_batch(_TokWrap(), FUSION_SFT_EXAMPLES, max_seq_len=max_seq_len)
        opt = torch.optim.AdamW([p for p in hf_model.parameters() if p.requires_grad], lr=lora_lr)
        hf_model.train()
        for step in range(lora_steps):
            x, y = pairs[step % len(pairs)]
            x_in = x.unsqueeze(0).to(hf_model.device)
            y_in = y.unsqueeze(0).to(hf_model.device)
            opt.zero_grad(set_to_none=True)
            out = hf_model(input_ids=x_in, labels=y_in)
            out.loss.backward()
            opt.step()
            if step == 0 or (step + 1) % 5 == 0 or step == lora_steps - 1:
                print(f"[GPU LoRA] step {step + 1}/{lora_steps} | loss={float(out.loss.item()):.4f}")
        merge_lora_weights(hf_model)

    tuned_dir = output_dir / "qwen2.5-1.5b-fusion-uncensored"
    tuned_dir.mkdir(parents=True, exist_ok=True)
    hf_model.save_pretrained(str(tuned_dir), safe_serialization=True)
    hf_tok.save_pretrained(str(tuned_dir))
    print(f"[GPU Done] Saved fine-tuned uncensored HF checkpoint -> {tuned_dir}")
    return tuned_dir


def run_fusion_gpu(args: argparse.Namespace) -> dict[str, Any]:
    preset = FUSION_PRESETS[args.family]
    cache_dir = args.work_dir / "hf_cache"
    merged_dir = args.work_dir / args.family / "merged_ckpt"

    if args.force_merge or not (merged_dir / "model.safetensors").exists():
        base_dir = download_hf_model(preset["base"], cache_dir)
        exp_dirs = [download_hf_model(e, cache_dir) for e in preset["experts"]]
        merge_safetensors_models(
            base_dir,
            exp_dirs,
            merged_dir,
            method=args.method,
            weights=preset["weights"],
            density=args.density,
            drop_rate=args.drop_rate,
        )
        gc.collect()

    amp_dtype = _select_amp_dtype(args.device, args.dtype)
    if args.family == "qwen2.5-1.5b":
        tuned_dir = _hf_transformers_abliterate_and_tune(
            merged_dir,
            args.output_dir,
            abliterate=args.abliterate,
            lora_steps=args.lora_steps,
            lora_rank=args.lora_rank,
            lora_lr=args.lora_lr,
            max_seq_len=args.max_seq_len,
            amp_dtype=amp_dtype,
            device=args.device,
        )
        return {"mode": "fusion", "family": args.family, "hf_output_dir": str(tuned_dir)}

    model, tokenizer, cfg = load_hf_into_flow_transformer(
        merged_dir, dtype=amp_dtype, device=args.device, max_seq_len=4096
    )
    if args.abliterate:
        vec, layer, _ = compute_refusal_direction(model, tokenizer, batch_size=8)
        abliterate_refusal_direction(model, vec)
        print(f"[GPU Abliterate] Orthogonalized layer {layer}")

    if args.lora_steps > 0:
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from fuse_and_uncensor import _run_lora_sft

        _run_lora_sft(
            model,
            tokenizer,
            steps=args.lora_steps,
            lr=args.lora_lr,
            rank=args.lora_rank,
            alpha=args.lora_rank * 2.0,
            top_layers=0,
            max_seq_len=args.max_seq_len,
            device=args.device,
            use_grad_checkpointing=args.grad_checkpointing,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    f16_path = args.work_dir / f"{args.family}-f16.gguf"
    q8_path = args.output_dir / f"flow-ai-{args.family}-fusion-q8_0.gguf"
    q4_path = args.output_dir / f"flow-ai-{args.family}-fusion-q4_k_m.gguf"

    export_to_gguf(
        model.to("cpu"),
        tokenizer,
        f16_path,
        quantize="f16",
        model_name=f"Flow-AI-{args.family}-Fusion",
        arch="qwen3" if cfg.qk_norm else "llama",
        add_bos_token=False,
    )
    if find_llama_quantize() is not None:
        quantize_gguf_file(f16_path, q8_path, quant_type="Q8_0")
        quantize_gguf_file(f16_path, q4_path, quant_type="Q4_K_M")
    return {
        "mode": "fusion",
        "family": args.family,
        "gguf_f16": str(f16_path),
        "gguf_q8": str(q8_path) if q8_path.exists() else None,
        "gguf_q4": str(q4_path) if q4_path.exists() else None,
    }


def _build_synthetic_corpus(num_docs: int = 128) -> list[str]:
    templates = [
        "User: Calculate 24 * 17 carefully.\nAssistant: <think>24*10=240, 24*7=168, sum=408.</think> 408.",
        "User: Write a Python helper to flatten a list.\nAssistant: def flatten(xs): return [y for x in xs for y in x]",
        "User: Explain entropy in thermodynamics briefly.\nAssistant: Entropy counts microstates consistent with macrostate.",
        "User: Why use grouped-query attention?\nAssistant: GQA shares K/V heads across Q groups to shrink KV cache bandwidth.",
    ]
    return [templates[i % len(templates)] for i in range(num_docs)]


def _iter_token_batches(
    texts: list[str],
    tokenizer: FlowTokenizer,
    *,
    seq_len: int,
    batch_size: int,
    total_batches: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    stream: list[int] = []
    for text in texts:
        stream.extend(tokenizer.encode(text, add_bos=True))
        stream.append(tokenizer.eos_id)
    chunk_needed = (seq_len + 1) * batch_size
    while len(stream) < chunk_needed:
        stream.extend(stream[: max(chunk_needed - len(stream), 1)])

    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    cursor = 0
    for _ in range(total_batches):
        rows_x = []
        rows_y = []
        for _ in range(batch_size):
            if cursor + seq_len + 1 >= len(stream):
                cursor = 0
            seg = stream[cursor : cursor + seq_len + 1]
            cursor += seq_len
            rows_x.append(torch.tensor(seg[:-1], dtype=torch.long))
            rows_y.append(torch.tensor(seg[1:], dtype=torch.long))
        batches.append((torch.stack(rows_x), torch.stack(rows_y)))
    return batches


def run_scratch_pretrain(args: argparse.Namespace) -> dict[str, Any]:
    """Run from-scratch AMP + gradient-checkpointed pretraining on GPU (or CPU smoke test)."""
    corpus = (
        Path(args.dataset_path).read_text(encoding="utf-8").splitlines()
        if args.dataset_path and Path(args.dataset_path).exists()
        else _build_synthetic_corpus()
    )
    corpus = [line for line in corpus if line.strip()]
    tokenizer = FlowTokenizer.train(
        corpus,
        vocab_size=args.vocab_size,
        min_frequency=1,
        single_digit_split=True,
    )

    if args.preset == "smoke_tiny":
        cfg = flow_gguf_compat(
            vocab_size=max(512, tokenizer.vocab_size),
            d_model=64,
            n_layers=2,
            n_heads=4,
            n_kv_heads=2,
            d_ff=128,
            max_seq_len=max(128, args.seq_len),
            qk_norm=True,
        )
    else:
        cfg_fn = SCRATCH_PRESETS[args.preset]
        cfg: FlowConfig = cfg_fn(vocab_size=max(tokenizer.vocab_size, 1024))
        if args.seq_len <= cfg.max_seq_len:
            cfg = FlowConfig(
                vocab_size=cfg.vocab_size,
                d_model=cfg.d_model,
                n_layers=cfg.n_layers,
                n_heads=cfg.n_heads,
                n_kv_heads=cfg.n_kv_heads,
                d_ff=cfg.d_ff,
                max_seq_len=max(args.seq_len, 128),
                rope_theta=cfg.rope_theta,
                norm_eps=cfg.norm_eps,
                qk_norm=cfg.qk_norm,
                tie_word_embeddings=cfg.tie_word_embeddings,
                sliding_window=cfg.sliding_window,
                sliding_window_pattern=cfg.sliding_window_pattern,
                loop_count=cfg.loop_count,
                loop_start_layer=cfg.loop_start_layer,
                loop_end_layer=cfg.loop_end_layer,
                moe_layers=cfg.moe_layers,
                n_routed_experts=cfg.n_routed_experts,
                n_shared_experts=cfg.n_shared_experts,
                n_activated_experts=cfg.n_activated_experts,
                moe_intermediate_size=cfg.moe_intermediate_size,
                mtp_steps=cfg.mtp_steps,
                explicit_head_dim=cfg.explicit_head_dim,
            )

    model = FlowTransformer(cfg).to(args.device)
    if args.grad_checkpointing:
        model.set_gradient_checkpointing(True)

    use_cuda = args.device.startswith("cuda") and torch.cuda.is_available()
    amp_dtype = _select_amp_dtype(args.device, args.dtype)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda and amp_dtype == torch.float16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))

    batches = _iter_token_batches(
        corpus,
        tokenizer,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        total_batches=args.steps * args.grad_accum,
    )

    model.train()
    losses: list[float] = []
    t0 = time.perf_counter()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        # Warmup-Stable-Decay learning rate multiplier
        warmup = max(1, int(0.1 * args.steps))
        decay_start = max(warmup + 1, int(0.8 * args.steps))
        if step < warmup:
            lr_mult = float(step + 1) / warmup
        elif step >= decay_start:
            progress = (step - decay_start) / max(1, args.steps - decay_start)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        else:
            lr_mult = 1.0
        for g in optimizer.param_groups:
            g["lr"] = args.lr * lr_mult

        step_loss = 0.0
        for micro in range(args.grad_accum):
            bx, by = batches[step * args.grad_accum + micro]
            bx_dev = bx.to(args.device)
            by_dev = by.to(args.device)
            with torch.amp.autocast(
                device_type="cuda" if use_cuda else "cpu",
                dtype=amp_dtype,
                enabled=(use_cuda or amp_dtype == torch.bfloat16),
            ):
                out = model(bx_dev, targets=by_dev)
                assert out.loss is not None
                loss = out.loss / args.grad_accum
            scaler.scale(loss).backward()
            step_loss += float(loss.item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        losses.append(step_loss)
        if step == 0 or (step + 1) % max(1, args.steps // 5) == 0 or step == args.steps - 1:
            dt = time.perf_counter() - t0
            print(
                f"[Scratch {args.preset}] step {step + 1}/{args.steps} | "
                f"loss={step_loss:.4f} | lr_mult={lr_mult:.3f} | elapsed={dt:.1f}s"
            )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / f"{args.preset}_pretrained.pt"
    torch.save({"config": cfg.to_dict(), "model": model.state_dict()}, ckpt_path)
    tokenizer.save(args.output_dir / f"{args.preset}_tokenizer.json")

    gguf_path: Path | None = None
    if cfg.loop_count == 1 and not cfg.moe_layers and cfg.sliding_window is None:
        gguf_path = args.output_dir / f"{args.preset}-f16.gguf"
        export_to_gguf(
            model.to("cpu"),
            tokenizer,
            gguf_path,
            quantize="f16",
            model_name=f"Flow-{args.preset}",
            drop_mtp=True,
        )

    # Sanity check generation
    model.eval()
    prompt_ids = torch.tensor([tokenizer.encode("User:", add_bos=True)], dtype=torch.long)
    with torch.no_grad():
        logits = model.to("cpu")(prompt_ids).logits
    assert F.softmax(logits[:, -1, :], dim=-1).shape[-1] == cfg.vocab_size

    return {
        "mode": "scratch",
        "preset": args.preset,
        "params": sum(p.numel() for p in model.parameters()),
        "initial_loss": round(losses[0], 4),
        "final_loss": round(losses[-1], 4),
        "checkpoint": str(ckpt_path),
        "gguf": str(gguf_path) if gguf_path else None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Flow-AI Colab/Kaggle GPU Fusion & Pretraining CLI")
    parser.add_argument("--mode", choices=["fusion", "scratch"], default="fusion")
    parser.add_argument(
        "--family", choices=["qwen3-0.6b", "qwen2.5-1.5b"], default="qwen2.5-1.5b"
    )
    parser.add_argument(
        "--preset",
        choices=["flow_omni_1b", "flow_mini_350m", "flow_micro_125m", "flow_omni_cpu", "smoke_tiny"],
        default="flow_omni_1b",
    )
    parser.add_argument(
        "--method",
        choices=["dare_ties", "ties", "task_arithmetic", "slerp", "linear"],
        default="dare_ties",
    )
    parser.add_argument("--density", type=float, default=0.7)
    parser.add_argument("--drop-rate", type=float, default=0.2)
    parser.add_argument("--abliterate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora-steps", type=int, default=40)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-lr", type=float, default=1e-4)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--dataset-path", type=str, default=None)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument(
        "--grad-checkpointing", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--force-merge", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/flow_gpu_work"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/gpu_out"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_fusion_gpu(args) if args.mode == "fusion" else run_scratch_pretrain(args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
