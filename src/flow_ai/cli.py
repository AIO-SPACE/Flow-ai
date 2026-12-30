"""Command-line interface for Flow-AI architecture inspection, training demos, and benchmarks."""

from __future__ import annotations

import argparse
import inspect
import json
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from flow_ai.eval.benchmark import evaluate_harness
from flow_ai.harness.agent import FlowAgent
from flow_ai.harness.backend import FlowModelBackend, GGUFBackend, OpenAICompatibleBackend
from flow_ai.model.config import (
    flow_micro_125m,
    flow_mini_350m,
    flow_nano_35m,
    flow_omni_1b,
    flow_omni_cpu,
    flow_tiny_dev,
    flow_transfusion_cpu,
    flow_transfusion_mobile,
    flow_transfusion_pro,
)
from flow_ai.model.gguf import export_to_gguf, load_gguf_metadata
from flow_ai.model.mobile_export import export_transfusion_mobile
from flow_ai.model.omni import FlowOmniModel
from flow_ai.model.quantize import near_lossless_quantize, quantize_model
from flow_ai.model.transformer import FlowTransformer
from flow_ai.model.transfusion import FlowTransfusionModel
from flow_ai.training.tokenizer import FlowTokenizer


def _load_flow_checkpoint(ckpt_dir: Path) -> Any:
    if (ckpt_dir / "transfusion_meta.json").is_file():
        return FlowTransfusionModel.load_checkpoint(ckpt_dir)
    if (ckpt_dir / "omni_meta.json").is_file():
        return FlowOmniModel.load_checkpoint(ckpt_dir)
    return FlowTransformer.load_checkpoint(ckpt_dir)


def cmd_info() -> int:
    presets = {
        "flow-tiny-dev": flow_tiny_dev(1024),
        "flow-nano-35m": flow_nano_35m(32768),
        "flow-micro-125m": flow_micro_125m(32768),
        "flow-mini-350m": flow_mini_350m(49152),
        "flow-omni-cpu": flow_omni_cpu(2048),
        "flow-omni-1b": flow_omni_1b(49152),
        "flow-transfusion-cpu": flow_transfusion_cpu(2048),
        "flow-transfusion-mobile": flow_transfusion_mobile(32768),
        "flow-transfusion-pro": flow_transfusion_pro(49152),
    }
    rows = []
    for name, cfg in presets.items():
        if name in ("flow-tiny-dev", "flow-nano-35m"):
            m = FlowTransformer(cfg)
            counts = m.count_parameters()
            _, q8 = quantize_model(m, bits=8)
            _, q8_nl = near_lossless_quantize(m)
            _, q4 = quantize_model(m, bits=4)
            rows.append(
                {
                    "preset": name,
                    "d_model": cfg.d_model,
                    "unique_layers": cfg.n_layers,
                    "effective_depth": cfg.effective_depth,
                    "moe_layers": len(cfg.moe_layers),
                    "mtp_steps": cfg.mtp_steps,
                    "dynamic_scaling": cfg.enable_dynamic_scaling,
                    **counts,
                    "fp32_mb": q8["before_mb"],
                    "int8_mb": q8["after_mb"],
                    "int8_near_lossless_mb": round(q8_nl["after_mb"], 2),
                    "int4_mb": q4["after_mb"],
                }
            )
        else:
            # Analytical parameter estimate for large/multimodal presets to stay instant on CPU
            emb = cfg.vocab_size * cfg.d_model
            qkv = (
                cfg.d_model * (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim
                + cfg.n_heads * cfg.head_dim * cfg.d_model
            )
            dense_ff = 3 * cfg.d_model * cfg.d_ff
            moe_intermediate = cfg.moe_intermediate_size or cfg.d_ff // 2
            moe_ff = (cfg.n_routed_experts + cfg.n_shared_experts) * 3 * cfg.d_model * moe_intermediate
            n_moe = len(cfg.moe_layers)
            n_dense = cfg.n_layers - n_moe
            total = emb + cfg.n_layers * qkv + n_dense * dense_ff + n_moe * moe_ff

            def _active_params(
                level: str | None,
                *,
                _cfg: Any = cfg,
                _emb: int = emb,
                _qkv: int = qkv,
                _dense_ff: int = dense_ff,
                _moe_int: int = moe_intermediate,
                _n_moe: int = n_moe,
                _n_dense: int = n_dense,
            ) -> int:
                used_k = _cfg.resolve_effort_experts(level)
                active_moe_ff = (used_k + _cfg.n_shared_experts) * 3 * _cfg.d_model * _moe_int
                return _emb + _cfg.n_layers * _qkv + _n_dense * _dense_ff + _n_moe * active_moe_ff

            effort_profiles = {
                level: {
                    "loops": cfg.resolve_effort_loops(level),
                    "effective_depth": cfg.effective_depth_for(level),
                    "routed_experts": cfg.resolve_effort_experts(level),
                    "active_params": _active_params(level),
                }
                for level in ("low", "medium", "high")
            }
            row_info: dict[str, Any] = {
                "preset": name,
                "d_model": cfg.d_model,
                "unique_layers": cfg.n_layers,
                "effective_depth": cfg.effective_depth,
                "moe_layers": n_moe,
                "mtp_steps": cfg.mtp_steps,
                "vision_enabled": cfg.vision_enabled,
                "audio_enabled": cfg.audio_enabled,
                "transfusion_enabled": cfg.transfusion_enabled,
                "dynamic_scaling": cfg.enable_dynamic_scaling,
                "total_params": total,
                "active_params_per_token": _active_params(None),
                "effort_profiles": effort_profiles,
                "approx_q8_near_lossless_mb": round((total * 1.06) / (1024 * 1024), 2),
                "approx_int4_mb": round((total * 0.5) / (1024 * 1024), 2),
            }
            if cfg.transfusion_enabled:
                row_info["image_gen_size"] = cfg.image_gen_size
                row_info["latent_channels"] = cfg.latent_channels
                row_info["vae_downsample_factor"] = cfg.vae_downsample_factor
            rows.append(row_info)
    print(json.dumps(rows, indent=2))
    return 0


def cmd_benchmark() -> int:
    report = evaluate_harness()
    print(json.dumps(report, indent=2))
    return 0


def cmd_export_gguf(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint)
    tok_path = Path(args.tokenizer) if args.tokenizer else (ckpt_dir / "tokenizer.json")
    model = FlowTransformer.load_checkpoint(ckpt_dir)
    tok = FlowTokenizer.load(tok_path)
    summary = export_to_gguf(
        model,
        tok,
        args.output,
        quantize=args.dtype,
        model_name=args.name,
        arch=args.arch,
        drop_mtp=args.drop_mtp,
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    images = args.image or None
    audios = args.audio or None
    reasoning_mode: str | None = args.think

    ctx_mgr: Any = nullcontext()
    if args.checkpoint:
        ckpt_dir = Path(args.checkpoint)
        model = _load_flow_checkpoint(ckpt_dir)
        tok = FlowTokenizer.load(ckpt_dir / "tokenizer.json")
        backend: Any = FlowModelBackend(model=model, tokenizer=tok, default_effort=args.effort)
        use_chat = not args.raw
    else:
        meta = load_gguf_metadata(args.gguf)["metadata"]
        has_chat_tmpl = bool(meta.get("tokenizer.chat_template"))
        use_chat = not args.raw and (
            args.chat or has_chat_tmpl or bool(images) or bool(audios) or bool(args.mmproj)
        )
        backend = GGUFBackend(
            args.gguf,
            mmproj_path=args.mmproj,
            ctx_size=args.ctx_size,
            threads=args.threads,
            chat_mode=use_chat,
            effort=args.effort,
            reasoning=reasoning_mode,
            reasoning_budget=args.reasoning_budget,
        )
        ctx_mgr = backend

    with ctx_mgr:
        if args.prompt is not None:
            if use_chat:
                messages: list[dict[str, Any]] = []
                if args.system:
                    messages.append({"role": "system", "content": args.system})
                messages.append({"role": "user", "content": args.prompt})
                res = backend.chat(
                    messages,
                    max_tokens=args.max_tokens,
                    temperature=args.temp,
                    top_p=args.top_p,
                    images=images,
                    audios=audios,
                    reasoning=reasoning_mode,
                    reasoning_effort=args.effort,
                )
            else:
                gen_sig = inspect.signature(backend.generate).parameters
                gen_kwargs: dict[str, Any] = {
                    "max_tokens": args.max_tokens,
                    "temperature": args.temp,
                    "top_p": args.top_p,
                    "n": 1,
                }
                if "effort" in gen_sig:
                    gen_kwargs["effort"] = args.effort
                if images and "images" in gen_sig:
                    gen_kwargs["images"] = images
                if audios:
                    if "audios" in gen_sig:
                        gen_kwargs["audios"] = audios
                    elif "audio" in gen_sig:
                        gen_kwargs["audio"] = audios
                res = backend.generate(args.prompt, **gen_kwargs)[0]
            if args.show_thinking and res.thinking:
                print(f"[Thinking]\n{res.thinking}\n[/Thinking]\n")
            print(res.text)
            return 0

        history: list[dict[str, Any]] = []
        if args.system:
            history.append({"role": "system", "content": args.system})

        pending_images = images
        pending_audios = audios
        while True:
            try:
                user_text = input("You: ").strip()
            except EOFError:
                break
            if not user_text or user_text.lower() in {"exit", "quit", "/exit", "/quit"}:
                break
            if use_chat:
                history.append({"role": "user", "content": user_text})
                out = backend.chat(
                    history,
                    max_tokens=args.max_tokens,
                    temperature=args.temp,
                    top_p=args.top_p,
                    images=pending_images,
                    audios=pending_audios,
                    reasoning=reasoning_mode,
                    reasoning_effort=args.effort,
                )
                pending_images = None
                pending_audios = None
                history.append({"role": "assistant", "content": out.text})
                if args.show_thinking and out.thinking:
                    print(f"[Thinking]\n{out.thinking}\n[/Thinking]")
                print(f"Assistant: {out.text}")
            else:
                out = backend.generate(
                    user_text,
                    max_tokens=args.max_tokens,
                    temperature=args.temp,
                    top_p=args.top_p,
                    n=1,
                    effort=args.effort,
                )[0]
                if args.show_thinking and out.thinking:
                    print(f"[Thinking]\n{out.thinking}\n[/Thinking]")
                print(f"Model: {out.text}")
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    ctx_mgr: Any = nullcontext()
    if args.gguf:
        backend: Any = GGUFBackend(
            args.gguf,
            mmproj_path=args.mmproj,
            ctx_size=args.ctx_size,
            threads=args.threads,
            chat_mode=args.chat_mode,
            effort=args.effort,
            reasoning=args.think,
        )
        ctx_mgr = backend
    elif args.base_url and args.model:
        backend = OpenAICompatibleBackend(
            model=args.model, base_url=args.base_url, api_key=args.api_key
        )
    elif args.checkpoint:
        ckpt_dir = Path(args.checkpoint)
        model = _load_flow_checkpoint(ckpt_dir)
        tok = FlowTokenizer.load(ckpt_dir / "tokenizer.json")
        backend = FlowModelBackend(model=model, tokenizer=tok, default_effort=args.effort)
    else:
        from flow_ai.eval.benchmark import SimulatedWeakSLMBackend

        backend = SimulatedWeakSLMBackend()

    with ctx_mgr:
        if args.compact:
            from flow_ai.harness.agent import AgentConfig

            agent_cfg = AgentConfig(
                compact_tool_prompt=True,
                max_refinements=0,
                use_memory=False,
                escalate_on_failure=False,
                system_prompt="Flow-AI reasoning assistant.",
            )
            agent = FlowAgent(backend=backend, config=agent_cfg)
        else:
            agent = FlowAgent(backend=backend)
        res = agent.solve(args.query, strategy=args.strategy, effort=args.effort)
    print(
        json.dumps(
            {
                "answer": res.answer,
                "verified": res.verified,
                "strategy_used": res.strategy_used,
                "tool_calls": res.tool_calls,
                "refinements": res.refinements,
                "verification_reason": res.verification.reason,
            },
            indent=2,
        )
    )
    return 0


def cmd_imagine(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint)
    model = FlowTransfusionModel.load_checkpoint(ckpt_dir).eval()
    tok = FlowTokenizer.load(ckpt_dir / "tokenizer.json")
    img = model.generate_image(
        tok,
        args.prompt,
        reference_image=args.ref,
        steps=args.steps,
        guidance_scale=args.guidance,
        effort=args.effort,
        seed=args.seed,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(json.dumps({"output": str(out_path), "size": list(img.size), "effort": args.effort}, indent=2))
    return 0


def cmd_edit_image(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint)
    model = FlowTransfusionModel.load_checkpoint(ckpt_dir).eval()
    tok = FlowTokenizer.load(ckpt_dir / "tokenizer.json")
    img = model.edit_image(
        tok,
        source_image=args.image,
        prompt=args.prompt,
        mask=args.mask,
        reference_image=args.ref,
        steps=args.steps,
        guidance_scale=args.guidance,
        strength=args.strength,
        effort=args.effort,
        seed=args.seed,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(json.dumps({"output": str(out_path), "size": list(img.size), "effort": args.effort}, indent=2))
    return 0


def cmd_analyze_image(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint)
    model = _load_flow_checkpoint(ckpt_dir).eval()
    tok = FlowTokenizer.load(ckpt_dir / "tokenizer.json")
    if isinstance(model, FlowTransfusionModel):
        answer = model.analyze_image(
            tok,
            args.image,
            prompt=args.prompt,
            max_new_tokens=args.max_tokens,
            effort=args.effort,
        )
    else:
        backend = FlowModelBackend(model=model, tokenizer=tok, default_effort=args.effort)
        answer = backend.chat(
            [{"role": "user", "content": args.prompt}],
            max_tokens=args.max_tokens,
            temperature=0.0,
            images=[args.image],
            reasoning_effort=args.effort,
        ).text
    print(answer)
    return 0


def cmd_export_mobile(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint)
    model = FlowTransfusionModel.load_checkpoint(ckpt_dir).eval()
    tok = FlowTokenizer.load(ckpt_dir / "tokenizer.json")
    profile = export_transfusion_mobile(
        model,
        tok,
        args.output_dir,
        export_onnx=not args.no_onnx,
        quantize_onnx=not args.no_quant_onnx,
        export_pt2=not args.no_pt2,
    )
    print(json.dumps(profile, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flow-ai", description="Flow-AI CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Inspect Flow-AI parameter-efficient model presets")
    sub.add_parser("benchmark", help="Run baseline vs. Flow-AI capability benchmark")

    exp_p = sub.add_parser("export-gguf", help="Export a FlowTransformer checkpoint to GGUF")
    exp_p.add_argument("--checkpoint", required=True, help="Saved checkpoint directory")
    exp_p.add_argument("--output", required=True, help="Target .gguf file path")
    exp_p.add_argument("--dtype", choices=["f32", "f16", "q8_0", "q4_k_m", "q5_k_m", "q6_k"], default="f16")
    exp_p.add_argument("--name", default="Flow-AI", help="Model name stored in GGUF metadata")
    exp_p.add_argument("--arch", choices=["auto", "qwen3", "llama"], default="auto")
    exp_p.add_argument("--drop-mtp", action="store_true", help="Omit auxiliary MTP heads if present")
    exp_p.add_argument("--tokenizer", help="Optional path to tokenizer.json")

    run_p = sub.add_parser("run", help="Run a Flow-AI checkpoint or .gguf model directly")
    run_p.add_argument("--checkpoint", help="Path to native FlowTransformer / FlowOmniModel checkpoint directory")
    run_p.add_argument("--gguf", help="Path to .gguf model file")
    run_p.add_argument("--mmproj", help="Optional path to multimodal projector .gguf (vision/audio)")
    run_p.add_argument("--image", action="append", help="Path to an input image file (repeatable)")
    run_p.add_argument("--audio", action="append", help="Path to an input audio file (repeatable)")
    run_p.add_argument("-p", "--prompt", help="Prompt for single-turn inference (omit for interactive chat)")
    run_p.add_argument("--system", help="Optional system prompt for chat mode")
    run_p.add_argument("-n", "--max-tokens", type=int, default=512)
    run_p.add_argument("-c", "--ctx-size", type=int, default=4096)
    run_p.add_argument("--temp", type=float, default=0.7)
    run_p.add_argument("--top-p", type=float, default=0.95)
    run_p.add_argument("-t", "--threads", type=int, default=None)
    run_p.add_argument(
        "--effort",
        choices=["low", "medium", "high", "auto"],
        default=None,
        help="Dynamic compute & reasoning effort level",
    )
    think_grp = run_p.add_mutually_exclusive_group()
    think_grp.add_argument("--think", dest="think", action="store_const", const="on", help="Enable thinking mode")
    think_grp.add_argument("--no-think", dest="think", action="store_const", const="off", help="Disable thinking mode")
    run_p.set_defaults(think=None)
    run_p.add_argument("--reasoning-budget", type=int, default=None, help="Thinking token budget (-1 unrestricted)")
    run_p.add_argument("--show-thinking", action="store_true", help="Print model reasoning trace before final output")
    run_p.add_argument("--chat", action="store_true", help="Force chat template mode")
    run_p.add_argument("--raw", action="store_true", help="Force raw prompt completion mode")

    solve_p = sub.add_parser("solve", help="Solve a prompt using FlowAgent")
    solve_p.add_argument("query", help="Prompt or task to solve")
    solve_p.add_argument("--strategy", choices=["fast", "react", "self_consistency", "tree_of_thought"])
    solve_p.add_argument(
        "--effort",
        choices=["low", "medium", "high", "auto"],
        default=None,
        help="Dynamic parameter scaling & reasoning effort level",
    )
    solve_p.add_argument("--checkpoint", help="Path to saved FlowTransformer/FlowOmniModel checkpoint directory")
    solve_p.add_argument("--gguf", help="Path to local .gguf model file")
    solve_p.add_argument("--mmproj", help="Optional path to multimodal projector .gguf")
    solve_p.add_argument("--ctx-size", type=int, default=4096)
    solve_p.add_argument("-t", "--threads", type=int, default=None)
    solve_p.add_argument("--chat-mode", action="store_true", help="Use chat completions API for GGUF")
    solve_grp = solve_p.add_mutually_exclusive_group()
    solve_grp.add_argument("--think", dest="think", action="store_const", const="on", help="Enable thinking mode")
    solve_grp.add_argument("--no-think", dest="think", action="store_const", const="off", help="Disable thinking mode")
    solve_p.set_defaults(think=None)
    solve_p.add_argument("--compact", action="store_true", help="Use compact prompt format for tiny trained checkpoints")
    solve_p.add_argument("--base-url", help="OpenAI-compatible endpoint base URL")
    solve_p.add_argument("--model", help="Remote model name")
    solve_p.add_argument("--api-key", default="empty", help="API key for OpenAI-compatible server")

    img_p = sub.add_parser("imagine", help="Generate an image from prompt and optional reference photo")
    img_p.add_argument("--checkpoint", required=True, help="FlowTransfusionModel checkpoint directory")
    img_p.add_argument("-p", "--prompt", required=True, help="Text prompt describing the photo")
    img_p.add_argument("--ref", help="Optional reference photo path")
    img_p.add_argument("--steps", type=int, default=None, help="Flow denoising steps (default maps from effort)")
    img_p.add_argument("--guidance", type=float, default=2.5, help="CFG guidance scale")
    img_p.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    img_p.add_argument("--seed", type=int, default=42)
    img_p.add_argument("--out", default="generated.png", help="Output PNG/JPEG path")

    edit_p = sub.add_parser("edit-image", help="Edit a photo using text instruction, optional mask, and optional reference")
    edit_p.add_argument("--checkpoint", required=True, help="FlowTransfusionModel checkpoint directory")
    edit_p.add_argument("--image", required=True, help="Source image path")
    edit_p.add_argument("-p", "--prompt", required=True, help="Edit instruction")
    edit_p.add_argument("--mask", help="Optional spatial mask image (white=edit, black=keep)")
    edit_p.add_argument("--ref", help="Optional reference photo path")
    edit_p.add_argument("--steps", type=int, default=None)
    edit_p.add_argument("--guidance", type=float, default=2.5)
    edit_p.add_argument("--strength", type=float, default=0.85)
    edit_p.add_argument("--effort", choices=["low", "medium", "high"], default="medium")
    edit_p.add_argument("--seed", type=int, default=42)
    edit_p.add_argument("--out", default="edited.png", help="Output PNG/JPEG path")

    ana_p = sub.add_parser("analyze-image", help="Analyze and describe a photo using FlowTransfusionModel or FlowOmniModel")
    ana_p.add_argument("--checkpoint", required=True, help="FlowTransfusionModel or FlowOmniModel checkpoint directory")
    ana_p.add_argument("--image", required=True, help="Input photo path")
    ana_p.add_argument("-p", "--prompt", default="Analyze and describe this photograph in detail.")
    ana_p.add_argument("-n", "--max-tokens", type=int, default=96)
    ana_p.add_argument("--effort", choices=["low", "medium", "high"], default="medium")

    mob_p = sub.add_parser("export-mobile", help="Export a FlowTransfusionModel checkpoint for phone deployment (INT8/INT4 + ONNX + .pt2)")
    mob_p.add_argument("--checkpoint", required=True, help="FlowTransfusionModel checkpoint directory")
    mob_p.add_argument("--output-dir", required=True, help="Destination mobile export directory")
    mob_p.add_argument("--no-onnx", action="store_true", help="Skip ONNX export")
    mob_p.add_argument("--no-quant-onnx", action="store_true", help="Skip dynamic INT8 ONNX quantization")
    mob_p.add_argument("--no-pt2", action="store_true", help="Skip torch.export .pt2 / ExecuTorch export")

    args = parser.parse_args(argv)
    if args.command == "info":
        return cmd_info()
    if args.command == "benchmark":
        return cmd_benchmark()
    if args.command == "export-gguf":
        return cmd_export_gguf(args)
    if args.command == "run":
        if not args.checkpoint and not args.gguf:
            parser.error("'run' requires either --checkpoint or --gguf.")
        return cmd_run(args)
    if args.command == "solve":
        return cmd_solve(args)
    if args.command == "imagine":
        return cmd_imagine(args)
    if args.command == "edit-image":
        return cmd_edit_image(args)
    if args.command == "analyze-image":
        return cmd_analyze_image(args)
    if args.command == "export-mobile":
        return cmd_export_mobile(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
