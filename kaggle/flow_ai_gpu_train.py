"""Kaggle/GPU training script for Flow-AI 1B (~1.05B params) with 8-bit AdamW + streaming FineWeb-Edu."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# 1. Install Flow-AI from GitHub + datasets + bitsandbytes (for 15GB T4/P100 VRAM efficiency)
REPO_DIR = Path("/kaggle/working/Flow-ai")
if not REPO_DIR.exists():
    subprocess.run(
        ["git", "clone", "-b", "feat/flow-ai-core", "https://github.com/AIO-SPACE/Flow-ai.git", str(REPO_DIR)],
        check=True,
    )
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "-e", str(REPO_DIR), "datasets", "tiktoken", "bitsandbytes"],
    check=False,
)

import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402

from flow_ai.model import FlowTransformer, flow_1b, quantize_model  # noqa: E402
from flow_ai.training import FlowTokenizer, TrainingConfig, WSDScheduler  # noqa: E402
from flow_ai.training.trainer import build_decoupled_optimizer  # noqa: E402


def build_1b_optimizer(model: FlowTransformer, train_cfg: TrainingConfig) -> torch.optim.Optimizer:
    """Use 8-bit AdamW when bitsandbytes is available so 1.1B fits comfortably inside 15GB T4/P100 VRAM."""
    try:
        import bitsandbytes as bnb  # type: ignore[import-not-found]

        decay_params = []
        no_decay_params = []
        seen: set[int] = set()
        for name, param in model.named_parameters():
            if not param.requires_grad or id(param) in seen:
                continue
            seen.add(id(param))
            if param.ndim >= 2 and "embed" not in name and "lm_head" not in name:
                decay_params.append(param)
            else:
                no_decay_params.append(param)
        print("[Optimizer] Using bitsandbytes AdamW8bit", flush=True)
        return bnb.optim.AdamW8bit(
            [
                {"params": decay_params, "weight_decay": train_cfg.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=train_cfg.learning_rate,
            betas=train_cfg.betas,
        )
    except Exception:
        print("[Optimizer] Fallback to PyTorch AdamW", flush=True)
        return build_decoupled_optimizer(model, train_cfg)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Hardware] device={device}", flush=True)
    if device == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[GPU] {torch.cuda.get_device_name(0)} | VRAM={vram_gb:.2f} GB", flush=True)

    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    # Keep weights fp32 when using fp16 GradScaler; use bf16 weights directly when supported
    if use_bf16:
        torch.set_default_dtype(torch.bfloat16)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda" and not use_bf16))

    # 2. Stream FineWeb-Edu sample to train an 8192-vocab atomic-digit BPE tokenizer
    print("[Tokenizer] Streaming FineWeb-Edu sample for BPE...", flush=True)
    fw_stream = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    tok_texts: list[str] = []
    for i, row in enumerate(fw_stream):
        tok_texts.append(row["text"][:2000])
        if i >= 4000:
            break
    tokenizer = FlowTokenizer.train(tok_texts, vocab_size=8192, min_frequency=3, keep_digits_single=True)
    print(f"[Tokenizer] Trained vocab_size={tokenizer.vocab_size}", flush=True)

    # 3. Initialize Flow-AI 1B (~1.05B total / ~657M active) with gradient checkpointing
    cfg = flow_1b(vocab_size=tokenizer.vocab_size, use_gradient_checkpointing=True)
    cfg.max_seq_len = 512
    model = FlowTransformer(cfg).to(device)
    print(f"[Model] {json.dumps(model.count_parameters())}", flush=True)

    total_steps = 2000
    grad_accum = 32
    batch_size = 1
    seq_len = 512

    train_cfg = TrainingConfig(
        learning_rate=3e-4,
        min_lr_ratio=0.1,
        warmup_steps=100,
        total_steps=total_steps,
        scheduler_type="wsd",
        wsd_decay_frac=0.2,
        mtp_weight=0.2,
        device=device,
    )
    optimizer = build_1b_optimizer(model, train_cfg)
    scheduler = WSDScheduler(optimizer, train_cfg)

    # 4. Streaming pretraining loop
    fw_iter = iter(load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True))
    token_buf: list[int] = []
    pad_id = tokenizer.pad_id

    def next_batch() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal token_buf
        needed = batch_size * (seq_len + 1)
        while len(token_buf) < needed:
            row = next(fw_iter)
            token_buf.extend(tokenizer.encode(row["text"], add_bos=True, add_eos=True))
        chunk = token_buf[:needed]
        token_buf = token_buf[needed:]
        arr = torch.tensor(chunk, dtype=torch.long, device=device).view(batch_size, seq_len + 1)
        x = arr[:, :-1]
        y = arr[:, 1:].clone()
        y[y == pad_id] = -100
        return x, y

    model.train()
    t0 = time.time()
    running_loss = 0.0
    for step in range(1, total_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            x, y = next_batch()
            with torch.amp.autocast(device_type=device, dtype=amp_dtype, enabled=(device == "cuda")):
                out = model(x, targets=y, mtp_weight=train_cfg.mtp_weight)
                loss = out.loss / grad_accum
            scaler.scale(loss).backward()
            step_loss += float(loss.detach().item())

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        lr = scheduler.step()
        running_loss += step_loss

        if step % 25 == 0 or step == 1:
            avg_l = running_loss / (25 if step > 1 else 1)
            running_loss = 0.0
            tokens_seen = step * grad_accum * batch_size * seq_len
            print(
                f"[Step {step}/{total_steps}] loss={avg_l:.4f} lr={lr:.6f} "
                f"tokens={tokens_seen:,} elapsed={time.time() - t0:.1f}s",
                flush=True,
            )

        if step % 500 == 0 or step == total_steps:
            ckpt_dir = Path("/kaggle/working/flow_ai_1b_ckpt")
            model.save_checkpoint(ckpt_dir, extra_state={"step": step})
            tokenizer.save(ckpt_dir / "tokenizer.json")
            print(f"[Saved] {ckpt_dir} at step {step}", flush=True)

    _, q8 = quantize_model(model.cpu(), bits=8)
    print(f"[Done] INT8 quantized size: {q8}", flush=True)


if __name__ == "__main__":
    main()
