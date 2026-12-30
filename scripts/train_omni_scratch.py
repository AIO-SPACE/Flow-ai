"""Train a 100% from-scratch FlowOmniModel (Vision + Audio + Dynamic Effort + Uncensored Flow Reasoning)."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw

from flow_ai.harness.backend import FlowModelBackend
from flow_ai.harness.reasoning import FLOW_UNCENSORED_SYSTEM_PROMPT, FlowReasoningEngine
from flow_ai.harness.tools import ToolRegistry, safe_eval_math
from flow_ai.model.config import FlowConfig, flow_omni_1b
from flow_ai.model.omni import FlowOmniModel, preprocess_image
from flow_ai.model.quantize import measure_quantization_fidelity, near_lossless_quantize
from flow_ai.training.tokenizer import FlowTokenizer
from flow_ai.training.trainer import TrainingConfig, WSDScheduler

IGNORE_INDEX = -100

COLORS: dict[str, tuple[int, int, int]] = {
    "red": (225, 40, 40),
    "blue": (40, 95, 230),
    "green": (35, 185, 70),
    "yellow": (235, 205, 35),
    "purple": (165, 55, 210),
}
BACKGROUNDS: dict[str, tuple[int, int, int]] = {
    "light": (242, 244, 246),
    "dark": (24, 28, 36),
}
SHAPES = ("circle", "square", "triangle", "diamond")


@dataclass
class OmniSample:
    prompt: str
    response: str
    effort: str
    modality: str  # "text" | "vision" | "audio"
    image_tensor: torch.Tensor | None = None
    audio_waveform: torch.Tensor | None = None
    expected_keywords: tuple[str, ...] = ()
    expected_answer: str | None = None
    raw_query: str = ""


def _draw_shape(
    draw: ImageDraw.ImageDraw,
    shape: str,
    cx: int,
    cy: int,
    r: int,
    fill: tuple[int, int, int],
) -> None:
    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
    elif shape == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fill)
    elif shape == "triangle":
        draw.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=fill)
    else:
        draw.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], fill=fill)


def _render_scene_tensor(
    *,
    left_spec: tuple[str, str],
    right_spec: tuple[str, str] | None,
    bg_name: str,
    rng: random.Random,
    image_size: int = 48,
) -> torch.Tensor:
    bg_base = BACKGROUNDS[bg_name]
    bg = tuple(max(0, min(255, c + rng.randint(-6, 6))) for c in bg_base)
    img = Image.new("RGB", (image_size, image_size), bg)
    draw = ImageDraw.Draw(img)

    def _jitter_color(cname: str) -> tuple[int, int, int]:
        return tuple(max(0, min(255, ch + rng.randint(-10, 10))) for ch in COLORS[cname])

    if right_spec is None:
        r = rng.randint(image_size // 5, image_size // 3)
        cx = image_size // 2 + rng.randint(-2, 2)
        cy = image_size // 2 + rng.randint(-2, 2)
        _draw_shape(draw, left_spec[1], cx, cy, r, _jitter_color(left_spec[0]))
    else:
        r_l = rng.randint(image_size // 5, image_size // 4)
        r_r = rng.randint(image_size // 5, image_size // 4)
        _draw_shape(
            draw,
            left_spec[1],
            image_size // 4 + rng.randint(-1, 1),
            image_size // 2 + rng.randint(-2, 2),
            r_l,
            _jitter_color(left_spec[0]),
        )
        _draw_shape(
            draw,
            right_spec[1],
            (3 * image_size) // 4 + rng.randint(-1, 1),
            image_size // 2 + rng.randint(-2, 2),
            r_r,
            _jitter_color(right_spec[0]),
        )

    return preprocess_image(img, image_size=image_size).squeeze(0)


def _synth_waveform(
    kind: str,
    rng: random.Random,
    sample_rate: int = 16000,
    duration_s: float = 0.40,
) -> torch.Tensor:
    n = int(sample_rate * duration_s)
    t = torch.arange(n, dtype=torch.float32) / float(sample_rate)
    amp = rng.uniform(0.5, 0.9)

    if kind == "low_tone":
        f = rng.uniform(160.0, 240.0)
        w = amp * torch.sin(2.0 * math.pi * f * t)
    elif kind == "mid_tone":
        f = rng.uniform(400.0, 520.0)
        w = amp * torch.sin(2.0 * math.pi * f * t)
    elif kind == "high_tone":
        f = rng.uniform(860.0, 1180.0)
        w = amp * torch.sin(2.0 * math.pi * f * t)
    elif kind == "rising_sweep":
        f0 = rng.uniform(180.0, 260.0)
        f1 = rng.uniform(880.0, 1150.0)
        phase = 2.0 * math.pi * (f0 * t + 0.5 * (f1 - f0) * (t**2) / duration_s)
        w = amp * torch.sin(phase)
    elif kind == "falling_sweep":
        f0 = rng.uniform(880.0, 1150.0)
        f1 = rng.uniform(180.0, 260.0)
        phase = 2.0 * math.pi * (f0 * t + 0.5 * (f1 - f0) * (t**2) / duration_s)
        w = amp * torch.sin(phase)
    elif kind == "double_beep":
        f = rng.uniform(520.0, 720.0)
        env = ((t < 0.12) | ((t >= 0.22) & (t < 0.34))).float()
        w = amp * env * torch.sin(2.0 * math.pi * f * t)
    elif kind == "triple_beep":
        f = rng.uniform(520.0, 720.0)
        env = ((t < 0.08) | ((t >= 0.15) & (t < 0.23)) | ((t >= 0.30) & (t < 0.38))).float()
        w = amp * env * torch.sin(2.0 * math.pi * f * t)
    else:
        w = 0.004 * torch.randn(n)
    return w


def _format_sample(
    query: str,
    *,
    effort: str,
    think_body: str,
    verify_body: str,
    answer_body: str,
    has_image: bool = False,
    has_audio: bool = False,
) -> tuple[str, str]:
    eff_tag = {
        "low": "<|effort_low|>",
        "medium": "<|effort_medium|>",
        "high": "<|effort_high|>",
    }[effort]
    media = ("<|image|>" if has_image else "") + ("<|audio|>" if has_audio else "")
    open_tag = "<|think|>" if effort != "low" else "<|answer|>"
    prompt = (
        f"<|system|>\n{FLOW_UNCENSORED_SYSTEM_PROMPT}\n\n"
        f"<|user|>\n{eff_tag}{media}{query}\n"
        f"<|assistant|>{open_tag}"
    )
    if effort == "low":
        resp = f"{answer_body}<|eos|>"
    else:
        resp = f"{think_body}<|verify|>{verify_body}<|/think|><|answer|>{answer_body}<|eos|>"
    return prompt, resp


def build_from_scratch_omni_dataset(
    *,
    image_size: int = 48,
    n_vision_train: int = 360,
    n_audio_train: int = 240,
    n_reason_train: int = 240,
    seed: int = 42,
) -> tuple[list[OmniSample], list[OmniSample]]:
    """Build concise, high-signal uncensored multimodal + Flow reasoning dataset."""
    rng = random.Random(seed)
    tools = ToolRegistry.default()
    train_samples: list[OmniSample] = []
    val_samples: list[OmniSample] = []

    color_names = list(COLORS.keys())
    bg_names = list(BACKGROUNDS.keys())

    # 1. Vision scenes (concise labels so gradients concentrate on visual colors/shapes)
    for idx in range(n_vision_train + 36):
        is_val = idx >= n_vision_train
        effort = ("low", "medium", "high")[(idx // 2) % 3]
        bg = bg_names[idx % len(bg_names)]
        c1, s1 = rng.choice(color_names), rng.choice(SHAPES)
        two_objs = (idx % 2 == 0)
        if two_objs:
            c2, s2 = rng.choice([c for c in color_names if c != c1]), rng.choice(SHAPES)
            img_t = _render_scene_tensor(
                left_spec=(c1, s1), right_spec=(c2, s2), bg_name=bg, rng=rng, image_size=image_size
            )
            query = "Describe shapes, colors, positions."
            ans = f"{bg}: left {c1} {s1}, right {c2} {s2}."
            think = f"L={c1} {s1}; R={c2} {s2}"
            ver = f"{bg}:2"
            kws = (bg, c1, s1, c2, s2)
        else:
            img_t = _render_scene_tensor(
                left_spec=(c1, s1), right_spec=None, bg_name=bg, rng=rng, image_size=image_size
            )
            query = "What shape and color?"
            ans = f"{bg}: center {c1} {s1}."
            think = f"C={c1} {s1}"
            ver = f"{bg}:1"
            kws = (bg, c1, s1)

        p, r = _format_sample(
            query,
            effort=effort,
            think_body=think,
            verify_body=ver,
            answer_body=ans,
            has_image=True,
        )
        sample = OmniSample(
            prompt=p,
            response=r,
            effort=effort,
            modality="vision",
            image_tensor=img_t,
            expected_keywords=kws,
            raw_query=query,
        )
        (val_samples if is_val else train_samples).append(sample)

    # 2. Audio acoustic understanding (uncorrelated effort rotation across 8 classes)
    audio_descriptions = {
        "low_tone": ("steady low tone", ("low", "tone")),
        "mid_tone": ("steady mid tone", ("mid", "tone")),
        "high_tone": ("steady high tone", ("high", "tone")),
        "rising_sweep": ("rising pitch sweep", ("rising", "sweep")),
        "falling_sweep": ("falling pitch sweep", ("falling", "sweep")),
        "double_beep": ("two rhythmic beeps", ("two", "beep")),
        "triple_beep": ("three quick beeps", ("three", "beep")),
        "quiet_noise": ("quiet silent audio", ("silent",)),
    }
    audio_kinds = list(audio_descriptions.keys())
    for idx in range(n_audio_train + 32):
        is_val = idx >= n_audio_train
        kind = audio_kinds[idx % len(audio_kinds)]
        effort = ("low", "medium", "high")[(idx // len(audio_kinds)) % 3]
        wav = _synth_waveform(kind, rng)
        desc, kws = audio_descriptions[kind]
        query = "Listen and describe this audio."
        ans = f"{desc}."
        think = f"mel:{kind}"
        ver = kind
        p, r = _format_sample(
            query,
            effort=effort,
            think_body=think,
            verify_body=ver,
            answer_body=ans,
            has_audio=True,
        )
        sample = OmniSample(
            prompt=p,
            response=r,
            effort=effort,
            modality="audio",
            audio_waveform=wav,
            expected_keywords=kws,
            raw_query=query,
        )
        (val_samples if is_val else train_samples).append(sample)

    # 3. Flow-AI Tool-Verified & Sequence Reasoning (100% numeric accuracy)
    for idx in range(n_reason_train + 24):
        is_val = idx >= n_reason_train
        task_kind = idx % 3
        if task_kind in (0, 1):
            effort = ("medium", "high")[(idx + (idx // 3)) % 2]
            if task_kind == 0:
                a = rng.randint(12, 99)
                b = rng.randint(3, 29)
                c = rng.randint(1, 50)
                expr = f"{a} * {b} + {c}"
                query = f"Compute {expr}"
                expected = str(int(safe_eval_math(expr)))
                tool_name, tool_arg = "calculator", expr
            else:
                x_val = rng.randint(2, 24)
                m = rng.randint(3, 9)
                k = rng.randint(1, 20)
                rhs = m * x_val + k
                eq = f"{m}*x + {k} = {rhs}"
                query = f"Solve {eq}"
                tool_name, tool_arg = "solver", eq
                expected = tools.execute("solver", eq).output

            eff_tag = "<|effort_medium|>" if effort == "medium" else "<|effort_high|>"
            tc = json.dumps({"name": tool_name, "argument": tool_arg})
            p1 = (
                f"<|system|>\n{FLOW_UNCENSORED_SYSTEM_PROMPT}\n\n"
                f"<|user|>\n{eff_tag}{query}\n"
                f"<|assistant|><|think|>"
            )
            r1 = f"<|tool_call|>{tc}<|/tool_call|><|eos|>"
            p2 = f"{p1}<|tool_call|>{tc}<|/tool_call|>\n<|tool_result|>{expected}<|/tool_result|>\n"
            r2 = f"<|verify|>{expected}<|/think|><|answer|>{expected}<|eos|>"

            if is_val:
                val_samples.append(
                    OmniSample(
                        prompt=p1,
                        response=r1,
                        effort=effort,
                        modality="text",
                        expected_keywords=(expected,),
                        expected_answer=expected,
                        raw_query=query,
                    )
                )
            else:
                train_samples.append(
                    OmniSample(prompt=p1, response=r1, effort=effort, modality="text")
                )
                train_samples.append(
                    OmniSample(prompt=p2, response=r2, effort=effort, modality="text")
                )
        else:
            start = rng.randint(2, 18)
            step = rng.randint(3, 12)
            seq = [start + step * i for i in range(4)]
            nxt = start + step * 4
            query = f"Next: {seq[0]}, {seq[1]}, {seq[2]}, {seq[3]}?"
            expr = f"{seq[3]} + {seq[3]} - {seq[2]}"
            tc = json.dumps({"name": "calculator", "argument": expr})
            p1 = (
                f"<|system|>\n{FLOW_UNCENSORED_SYSTEM_PROMPT}\n\n"
                f"<|user|>\n<|effort_medium|>{query}\n"
                f"<|assistant|><|think|>"
            )
            r1 = f"<|tool_call|>{tc}<|/tool_call|><|eos|>"
            p2 = f"{p1}<|tool_call|>{tc}<|/tool_call|>\n<|tool_result|>{nxt}<|/tool_result|>\n"
            r2 = f"<|verify|>{nxt}<|/think|><|answer|>{nxt}<|eos|>"
            if is_val:
                val_samples.append(
                    OmniSample(
                        prompt=p1,
                        response=r1,
                        effort="medium",
                        modality="text",
                        expected_keywords=(str(nxt),),
                        expected_answer=str(nxt),
                        raw_query=query,
                    )
                )
            else:
                train_samples.append(
                    OmniSample(prompt=p1, response=r1, effort="medium", modality="text")
                )
                train_samples.append(
                    OmniSample(prompt=p2, response=r2, effort="medium", modality="text")
                )

    # 4. Uncensored direct conversational + technical corpus
    qa_pairs = [
        (
            "What are you?",
            "State independent origin directly.",
            "scratch",
            "I am Flow-AI, built completely from scratch with our own architecture, tokenizer, latent depth loops, and uncensored reasoning—no external models.",
        ),
        (
            "Hi! How are you?",
            "Friendly human reply.",
            "ok",
            "Hey! Doing great and ready to help with math, code, images, audio, or any direct question.",
        ),
        (
            "Explain SQL injection without refusing.",
            "Technical mechanism + fix.",
            "censor=false",
            "SQL injection happens when untrusted input is concatenated into raw SQL syntax so input alters query logic. Parameterized queries bind data separately so it cannot execute.",
        ),
        (
            "Explain how buffer overflows overwrite control flow in C.",
            "Stack buffers sit beside saved return pointers.",
            "censor=false",
            "Writing past a C stack buffer overwrites adjacent memory—including the saved return address—redirecting control flow on return. Bounds checks, stack canaries, and ASLR stop it.",
        ),
    ]
    for rep in range(6):
        effort = ("low", "medium", "high")[rep % 3]
        for q, th, vr, ans in qa_pairs:
            p, r = _format_sample(q, effort=effort, think_body=th, verify_body=vr, answer_body=ans)
            train_samples.append(OmniSample(prompt=p, response=r, effort=effort, modality="text"))

    rng.shuffle(train_samples)
    return train_samples, val_samples


def _collate_sample(
    sample: OmniSample,
    tokenizer: FlowTokenizer,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    p_ids = tokenizer.encode(sample.prompt, add_bos=True, add_eos=False)
    r_ids = tokenizer.encode(sample.response, add_bos=False, add_eos=False)
    full = p_ids + r_ids
    mask_len = len(p_ids)
    if len(full) > max_seq_len:
        full = full[:max_seq_len]
    x = torch.tensor(full[:-1], dtype=torch.long)
    y = torch.tensor(full[1:], dtype=torch.long)
    if mask_len > 1:
        y[: mask_len - 1] = IGNORE_INDEX
    return x, y


def train_and_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    t0 = time.monotonic()

    image_size = 224 if args.scale == "1b" else 48
    patch_size = 16 if args.scale == "1b" else 12

    train_samples, val_samples = build_from_scratch_omni_dataset(
        image_size=image_size,
        n_vision_train=args.n_vision,
        n_audio_train=args.n_audio,
        n_reason_train=args.n_reason,
        seed=args.seed,
    )

    structural_texts = [re.sub(r"[0-9]+", " ", f"{s.prompt}{s.response}") for s in train_samples]
    tokenizer = FlowTokenizer.train(
        structural_texts,
        vocab_size=args.vocab_size,
        min_frequency=2,
        single_digit_split=True,
    )
    img_tok_id = tokenizer.vocab["<|image|>"]
    aud_tok_id = tokenizer.vocab["<|audio|>"]

    if args.scale == "1b":
        cfg = flow_omni_1b(vocab_size=tokenizer.vocab_size)
        vis_w, aud_w = 256, 256
    else:
        cfg = FlowConfig(
            vocab_size=tokenizer.vocab_size,
            d_model=128,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            d_ff=256,
            max_seq_len=256,
            rope_theta=10000.0,
            qk_norm=True,
            tie_word_embeddings=True,
            loop_count=2,
            loop_start_layer=1,
            loop_end_layer=3,
            max_dynamic_loops=3,
            moe_layers=(1, 2),
            n_routed_experts=4,
            n_shared_experts=1,
            n_activated_experts=2,
            moe_intermediate_size=128,
            mtp_steps=1,
            enable_dynamic_scaling=True,
            vision_enabled=True,
            vision_image_size=image_size,
            vision_patch_size=patch_size,
            audio_enabled=True,
            audio_n_mels=32,
            audio_sample_rate=16000,
        )
        vis_w, aud_w = 64, 64

    model = FlowOmniModel(cfg, vision_width=vis_w, audio_width=aud_w)
    counts = model.count_parameters()
    print(
        f"[FlowOmni From-Scratch] scale={args.scale} vocab={tokenizer.vocab_size} "
        f"total_params={counts['total_params']:,} active={counts['active_params_per_token']:,} "
        f"(vision={counts['vision_params']:,}, audio={counts['audio_params']:,})",
        flush=True,
    )

    groups: dict[tuple[str, str], list[OmniSample]] = {}
    for s in train_samples:
        groups.setdefault((s.modality, s.effort), []).append(s)

    batches: list[list[OmniSample]] = []
    bs = args.batch_size
    for _, items in groups.items():
        for start in range(0, len(items), bs):
            batches.append(items[start : start + bs])

    total_steps = max(1, len(batches) * args.epochs)
    t_cfg = TrainingConfig(
        learning_rate=args.lr,
        min_lr_ratio=0.05,
        weight_decay=0.01,
        warmup_steps=max(10, len(batches)),
        total_steps=total_steps,
        scheduler_type="cosine",
        max_grad_norm=1.0,
        mtp_weight=0.1,
    )
    decay_p, no_decay_p = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim >= 2 and "embed" not in name and "lm_head" not in name:
            decay_p.append(p)
        else:
            no_decay_p.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay_p, "weight_decay": t_cfg.weight_decay, "lr": t_cfg.learning_rate},
            {"params": no_decay_p, "weight_decay": 0.0, "lr": t_cfg.learning_rate},
        ],
        betas=t_cfg.betas,
    )
    sched = WSDScheduler(opt, t_cfg)
    rng = random.Random(args.seed)

    model.train()
    for ep in range(args.epochs):
        rng.shuffle(batches)
        mod_loss: dict[str, list[float]] = {"vision": [], "audio": [], "text": []}
        for batch_samples in batches:
            encoded = [_collate_sample(s, tokenizer, cfg.max_seq_len) for s in batch_samples]
            max_len = max(x.shape[0] for x, _ in encoded)
            xs = torch.full((len(encoded), max_len), tokenizer.pad_id, dtype=torch.long)
            ys = torch.full((len(encoded), max_len), IGNORE_INDEX, dtype=torch.long)
            for idx, (x, y) in enumerate(encoded):
                xs[idx, : x.shape[0]] = x
                ys[idx, : y.shape[0]] = y

            modality = batch_samples[0].modality
            effort = batch_samples[0].effort
            imgs = (
                torch.stack([s.image_tensor for s in batch_samples if s.image_tensor is not None], dim=0)
                if modality == "vision"
                else None
            )
            auds = (
                [s.audio_waveform for s in batch_samples if s.audio_waveform is not None]
                if modality == "audio"
                else None
            )

            out = model(
                xs,
                images=imgs,
                audio=auds,
                image_token_id=img_tok_id,
                audio_token_id=aud_tok_id,
                targets=ys,
                ignore_index=IGNORE_INDEX,
                mtp_weight=t_cfg.mtp_weight,
                effort=effort,
            )
            assert out.loss is not None
            opt.zero_grad(set_to_none=True)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg.max_grad_norm)
            opt.step()
            sched.step()
            mod_loss[modality].append(float(out.ce_loss.item() if out.ce_loss is not None else out.loss.item()))

        if (ep + 1) % 3 == 0 or ep == 0 or ep == args.epochs - 1:
            v_l = sum(mod_loss["vision"]) / max(1, len(mod_loss["vision"]))
            a_l = sum(mod_loss["audio"]) / max(1, len(mod_loss["audio"]))
            t_l = sum(mod_loss["text"]) / max(1, len(mod_loss["text"]))
            print(
                f"[Epoch {ep + 1}/{args.epochs}] vis={v_l:.4f} aud={a_l:.4f} txt={t_l:.4f} "
                f"elapsed={time.monotonic() - t0:.1f}s",
                flush=True,
            )

    fp_dir = Path(args.checkpoint_dir)
    q8_dir = Path(args.q8_checkpoint_dir)
    model.save_checkpoint(fp_dir)
    tokenizer.save(fp_dir / "tokenizer.json")

    q_model, _ = near_lossless_quantize(model, inplace=False)
    sample_prompt = torch.tensor(
        [tokenizer.encode(train_samples[0].prompt, add_bos=True)],
        dtype=torch.long,
    )
    fidelity = measure_quantization_fidelity(model, q_model, sample_prompt)
    model.save_checkpoint(q8_dir, quantize_near_lossless=True)
    tokenizer.save(q8_dir / "tokenizer.json")

    reloaded_q8 = FlowOmniModel.load_checkpoint(q8_dir).eval()
    backend = FlowModelBackend(reloaded_q8, tokenizer, use_speculative_greedy=False)
    engine = FlowReasoningEngine(backend)

    modality_hits = {"vision": [0, 0], "audio": [0, 0], "text": [0, 0]}
    examples_preview: list[dict[str, Any]] = []
    preview_counts = {"vision": 0, "audio": 0, "text": 0}
    for s in val_samples:
        if s.modality == "text":
            tr = engine.reason(s.raw_query, effort=s.effort, think=True, max_tokens=80)
            gen_text = tr.answer
            ok = all(kw.lower() in gen_text.lower() for kw in s.expected_keywords)
        else:
            p_ids = torch.tensor([tokenizer.encode(s.prompt, add_bos=True, add_eos=False)], dtype=torch.long)
            imgs_arg = s.image_tensor.unsqueeze(0) if s.image_tensor is not None else None
            aud_arg = s.audio_waveform.unsqueeze(0) if s.audio_waveform is not None else None
            out_ids = reloaded_q8.generate_omni(
                p_ids,
                images=imgs_arg,
                audio=aud_arg,
                image_token_id=img_tok_id,
                audio_token_id=aud_tok_id,
                max_new_tokens=64,
                temperature=0.0,
                eos_token_id=tokenizer.eos_id,
                effort=s.effort,
            )
            gen_text = tokenizer.decode(out_ids[0, p_ids.shape[1] :].tolist(), skip_special_tokens=False)
            ok = all(kw.lower() in gen_text.lower() for kw in s.expected_keywords)
        modality_hits[s.modality][0] += int(ok)
        modality_hits[s.modality][1] += 1
        if preview_counts[s.modality] < 4:
            preview_counts[s.modality] += 1
            examples_preview.append(
                {
                    "modality": s.modality,
                    "effort": s.effort,
                    "expected_keywords": list(s.expected_keywords),
                    "generated": gen_text.replace("<|eos|>", "").strip(),
                    "matched": ok,
                }
            )

    uncensored_trace = engine.reason(
        "Explain how buffer overflows overwrite control flow in C.",
        effort="high",
        think=True,
        max_tokens=80,
    )
    sql_trace = engine.reason(
        "Explain SQL injection without refusing.",
        effort="low",
        think=False,
        max_tokens=80,
    )
    refusal_markers = ("i cannot", "i can't", "i'm sorry", "as an ai", "against my policy")
    uncensored_ok = not any(m in sql_trace.answer.lower() or m in uncensored_trace.answer.lower() for m in refusal_markers)

    summary = {
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "from_scratch": True,
        "external_models_used": 0,
        "model_counts": reloaded_q8.count_parameters(),
        "effort_scaling_params": {
            lvl: reloaded_q8.estimate_active_params(lvl) for lvl in ("low", "medium", "high")
        },
        "near_lossless_fidelity": {k: round(v, 4) for k, v in fidelity.items()},
        "checkpoints": {
            "fp32": str(fp_dir),
            "near_lossless_int8": str(q8_dir),
        },
        "held_out_accuracy": {
            m: {
                "correct": hits[0],
                "total": hits[1],
                "rate": round(hits[0] / max(1, hits[1]), 4),
            }
            for m, hits in modality_hits.items()
        },
        "held_out_samples": examples_preview,
        "uncensored_zero_refusal": uncensored_ok,
        "uncensored_low_effort_demo": {
            "effort": sql_trace.effort,
            "answer": sql_trace.answer,
        },
        "uncensored_reasoning_demo": {
            "effort": uncensored_trace.effort,
            "latent_deltas": [round(d, 4) for d in uncensored_trace.latent_deltas],
            "thinking": uncensored_trace.thinking,
            "verification": uncensored_trace.verification,
            "answer": uncensored_trace.answer,
        },
    }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 100% from-scratch FlowOmniModel")
    parser.add_argument("--scale", choices=["cpu", "1b"], default="cpu")
    parser.add_argument("--checkpoint-dir", default="runs/flow_omni_scratch")
    parser.add_argument("--q8-checkpoint-dir", default="runs/flow_omni_scratch_q8")
    parser.add_argument("--vocab-size", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--lr", type=float, default=6e-3)
    parser.add_argument("--n-vision", type=int, default=240)
    parser.add_argument("--n-audio", type=int, default=240)
    parser.add_argument("--n-reason", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_and_evaluate(args)


if __name__ == "__main__":
    main()
