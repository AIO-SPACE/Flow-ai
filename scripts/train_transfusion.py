#!/usr/bin/env python3
"""Train a from-scratch Unified Transfusion model on real-only photographs.

Supports both CPU training (`--preset cpu`) and GPU scaling (`--preset mobile` / `--preset pro`)
across local real-photo folders and streaming HuggingFace photography datasets.
Performs:
  1. Real-only photo authenticity & sharpness filtering (rejects AI tags, flat graphics, duplicates).
  2. Stage 1: Compact PixelShuffle Autoencoder training (Charbonnier + Sobel Edge + 2D FFT + SSIM + PatchGAN).
  3. Stage 2: Joint Unified Transfusion training (Analysis + Text-to-Image + Reference + Editing + Shortcut).
  4. Mobile quantization + ONNX / torch.export (.pt2) export + visual/analysis verification samples.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw

from flow_ai.model.config import (
    FlowConfig,
    flow_transfusion_cpu,
    flow_transfusion_mobile,
    flow_transfusion_pro,
)
from flow_ai.model.mobile_export import export_transfusion_mobile
from flow_ai.model.transfusion import FlowTransfusionModel, tensor_to_pil
from flow_ai.training.photo_data import (
    PhotoFilterConfig,
    RealPhotoRecord,
    load_local_real_photos,
    stream_hf_real_photos,
)
from flow_ai.training.tokenizer import FlowTokenizer
from flow_ai.training.transfusion_trainer import (
    TransfusionTrainConfig,
    train_transfusion_stage,
    train_vae_stage,
)


def _select_config(preset: str, vocab_size: int, image_size: int | None = None) -> FlowConfig:
    if preset == "cpu":
        cfg = flow_transfusion_cpu(vocab_size=vocab_size)
    elif preset == "mobile":
        cfg = flow_transfusion_mobile(vocab_size=vocab_size)
    elif preset == "pro":
        cfg = flow_transfusion_pro(vocab_size=vocab_size)
    else:
        raise ValueError(f"Unsupported preset: {preset!r}")

    if image_size is not None and image_size != cfg.image_gen_size:
        data = cfg.to_dict()
        data["image_gen_size"] = image_size
        cfg = FlowConfig.from_dict(data)
    return cfg


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(min(4, max(1, args.threads)))

    filt_cfg = PhotoFilterConfig(
        min_width=args.min_photo_size,
        min_height=args.min_photo_size,
        min_laplacian_var=args.min_sharpness,
        require_camera_exif=args.require_exif,
        reject_ai_metadata=True,
        deduplicate=True,
    )

    records: list[RealPhotoRecord] = []
    source_reports: list[dict[str, Any]] = []

    if args.photo_dir:
        local_recs, local_stats = load_local_real_photos(
            args.photo_dir,
            max_samples=args.max_photos,
            filter_config=filt_cfg,
        )
        records.extend(local_recs)
        source_reports.append({"source": "local_dir", **local_stats})

    remaining = max(0, args.max_photos - len(records))
    if args.hf_dataset and (remaining > 0 or not args.photo_dir):
        hf_recs, hf_stats = stream_hf_real_photos(
            args.hf_dataset,
            split=args.hf_split,
            max_samples=remaining if args.photo_dir else args.max_photos,
            filter_config=filt_cfg,
            seed=args.seed,
        )
        records.extend(hf_recs)
        source_reports.append({"source": "huggingface_stream", **hf_stats})

    if len(records) < 2:
        raise RuntimeError(
            "Fewer than 2 verified real photographs were loaded. Provide --photo-dir or --hf-dataset."
        )

    print(
        f"[RealPhoto Filter] Accepted {len(records)} verified real photographs | "
        f"sources={json.dumps(source_reports)}",
        flush=True,
    )

    # Train BPE tokenizer directly on the curated real-photo captions & edit prompts
    corpus_texts = [
        f"<|user|>\n<|generate|>{r.caption}\n<|assistant|><|answer|>{r.caption}<|eos|>"
        for r in records
    ] + [
        "Analyze and describe this photograph in detail.",
        "Brighten lighting and restore warm natural daylight.",
        "Shift photo to soft cool natural tones.",
        "Enhance crisp photographic contrast and clarity.",
        "Colorize this monochrome photograph into natural real colors.",
        "Restore sharp optical focus and crisp photographic detail.",
        "Fill and reconstruct the masked region seamlessly matching the surrounding photo.",
        "Generate a consistent photograph preserving the subject and scene:",
    ] * 4
    tokenizer = FlowTokenizer.train(
        corpus_texts,
        vocab_size=args.vocab_size,
        min_frequency=2,
        single_digit_split=True,
    )

    cfg = _select_config(args.preset, tokenizer.vocab_size, image_size=args.image_size)
    model = FlowTransfusionModel(cfg)
    counts = model.count_parameters()
    print(
        f"[FlowTransfusion] preset={args.preset} img={cfg.image_gen_size}x{cfg.image_gen_size} "
        f"vocab={tokenizer.vocab_size} total_params={counts['total_params']:,} "
        f"(vae_dec={counts['vae_decoder_params']:,})",
        flush=True,
    )

    train_cfg = TransfusionTrainConfig(
        vae_steps=args.vae_steps,
        vae_batch_size=args.vae_batch_size,
        vae_lr=args.vae_lr,
        vae_gan_weight=args.vae_gan_weight,
        vae_gan_start_step=max(60, args.vae_steps // 2),
        transfusion_steps=args.steps,
        transfusion_batch_size=args.batch_size,
        transfusion_lr=args.lr,
        shortcut_prob=args.shortcut_prob,
        cfg_dropout_prob=0.1,
        latent_edge_weight=0.12,
        analysis_weight=1.0,
        ema_decay=0.992 if args.steps < 500 else 0.998,
        device=args.device,
        use_amp=args.amp,
        amp_dtype=args.dtype,
        grad_checkpointing=args.grad_checkpointing,
        seed=args.seed,
    )

    vae_report = train_vae_stage(model, records, train_cfg, log_every=max(1, args.vae_steps // 5))
    tf_report = train_transfusion_stage(
        model, records, tokenizer, train_cfg, log_every=max(1, args.steps // 5)
    )

    out_dir = Path(args.output_dir)
    fp_dir = out_dir / "checkpoint_fp32"
    model.save_checkpoint(fp_dir)
    tokenizer.save(fp_dir / "tokenizer.json")

    mobile_dir = out_dir / "mobile_bundle"
    mobile_profile = export_transfusion_mobile(
        model,
        tokenizer,
        mobile_dir,
        export_onnx=not args.no_onnx,
        quantize_onnx=not args.no_onnx,
        export_pt2=not args.no_pt2,
    )

    # Run end-to-end verification demos using the trained quantized checkpoint
    q8_ckpt = Path(mobile_profile["artifacts"]["q8_checkpoint"])
    q8_model = FlowTransfusionModel.load_checkpoint(q8_ckpt).eval()

    samples_dir = out_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    probe_rec = records[0]
    probe_img_path = samples_dir / "real_input.png"
    probe_rec.image.resize((cfg.image_gen_size, cfg.image_gen_size)).save(probe_img_path)

    # 1. Image Analysis
    analysis_text = q8_model.analyze_image(
        tokenizer,
        probe_img_path,
        prompt="Analyze and describe this photograph in detail.",
        max_new_tokens=48,
        effort="medium",
    )

    # 2. Fast 4-step Text-to-Image generation
    t2i_img = q8_model.generate_image(
        tokenizer,
        probe_rec.caption,
        steps=4,
        guidance_scale=2.0,
        effort="medium",
        seed=args.seed,
    )
    t2i_path = samples_dir / "generated_4step.png"
    t2i_img.save(t2i_path)

    # 3. Reference-conditioned consistent generation
    ref_img = q8_model.generate_image(
        tokenizer,
        f"Generate a consistent photograph preserving the subject and scene: {probe_rec.caption}",
        reference_image=probe_img_path,
        steps=4,
        guidance_scale=2.0,
        effort="medium",
        seed=args.seed + 1,
    )
    ref_path = samples_dir / "reference_consistent_4step.png"
    ref_img.save(ref_path)

    # 4. Masked Image Editing (verify pixel lock outside edit region + synthesis inside mask)
    sz = cfg.image_gen_size
    mask_pil = Image.new("L", (sz, sz), 0)
    draw = ImageDraw.Draw(mask_pil)
    draw.rectangle([sz // 4, sz // 4, (3 * sz) // 4, (3 * sz) // 4], fill=255)
    mask_path = samples_dir / "edit_mask.png"
    mask_pil.save(mask_path)

    edited_img = q8_model.edit_image(
        tokenizer,
        source_image=probe_img_path,
        prompt="Brighten lighting and restore warm natural daylight.",
        mask=mask_path,
        steps=4,
        guidance_scale=2.0,
        effort="medium",
        seed=args.seed + 2,
    )
    edit_path = samples_dir / "edited_4step.png"
    edited_img.save(edit_path)

    # Check VAE reconstruction diagnostic on probe photo
    with torch.no_grad():
        from flow_ai.model.omni import preprocess_image

        px_in = preprocess_image(probe_img_path, cfg.image_gen_size)
        rec_t, _, _ = q8_model.vae(px_in, sample=False)
        tensor_to_pil(rec_t).save(samples_dir / "vae_recon.png")

    summary = {
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "preset": args.preset,
        "image_size": cfg.image_gen_size,
        "real_photos_used": len(records),
        "data_sources": source_reports,
        "vae_stage": vae_report,
        "transfusion_stage": tf_report,
        "mobile_profile": mobile_profile,
        "verification_outputs": {
            "real_caption": probe_rec.caption,
            "model_analysis": analysis_text,
            "samples_dir": str(samples_dir),
            "fp32_checkpoint": str(fp_dir),
            "q8_checkpoint": str(q8_ckpt),
        },
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Unified FlowTransfusionModel from scratch on real-only photos")
    p.add_argument("--preset", choices=["cpu", "mobile", "pro"], default="cpu")
    p.add_argument("--image-size", type=int, default=None, help="Override image resolution (must match VAE*patch stride)")
    p.add_argument("--photo-dir", type=str, default=None, help="Local directory of real camera photos")
    p.add_argument("--hf-dataset", type=str, default="jxie/flickr8k", help="HuggingFace real-photo dataset ID (empty to disable)")
    p.add_argument("--hf-split", type=str, default="train")
    p.add_argument("--max-photos", type=int, default=64)
    p.add_argument("--require-exif", action="store_true", help="Strictly require camera EXIF Make/Model metadata")
    p.add_argument("--min-photo-size", type=int, default=96)
    p.add_argument("--min-sharpness", type=float, default=18.0)
    p.add_argument("--vocab-size", type=int, default=768)

    p.add_argument("--vae-steps", type=int, default=80)
    p.add_argument("--vae-batch-size", type=int, default=8)
    p.add_argument("--vae-lr", type=float, default=1e-3)
    p.add_argument("--vae-gan-weight", type=float, default=0.05)

    p.add_argument("--steps", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--shortcut-prob", type=float, default=0.25)

    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--no-onnx", action="store_true")
    p.add_argument("--no-pt2", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=Path("runs/flow_transfusion_real"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
