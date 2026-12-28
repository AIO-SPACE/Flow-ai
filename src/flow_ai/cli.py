"""Command-line interface for Flow-AI architecture inspection, training demos, and benchmarks."""

from __future__ import annotations

import argparse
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
    flow_tiny_dev,
)
from flow_ai.model.gguf import export_to_gguf, load_gguf_metadata
from flow_ai.model.quantize import quantize_model
from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.tokenizer import FlowTokenizer


def cmd_info() -> int:
    presets = {
        "flow-tiny-dev": flow_tiny_dev(1024),
        "flow-nano-35m": flow_nano_35m(32768),
        "flow-micro-125m": flow_micro_125m(32768),
        "flow-mini-350m": flow_mini_350m(49152),
    }
    rows = []
    for name, cfg in presets.items():
        # Estimate size quickly for tiny/nano or instantiate metadata for small configs
        if name in ("flow-tiny-dev", "flow-nano-35m"):
            m = FlowTransformer(cfg)
            counts = m.count_parameters()
            _, q8 = quantize_model(m, bits=8)
            _, q4 = quantize_model(m, bits=4)
            rows.append(
                {
                    "preset": name,
                    "d_model": cfg.d_model,
                    "unique_layers": cfg.n_layers,
                    "effective_depth": cfg.effective_depth,
                    "moe_layers": len(cfg.moe_layers),
                    "mtp_steps": cfg.mtp_steps,
                    **counts,
                    "fp32_mb": q8["before_mb"],
                    "int8_mb": q8["after_mb"],
                    "int4_mb": q4["after_mb"],
                }
            )
        else:
            # Analytical parameter estimate for large presets to stay instant
            emb = cfg.vocab_size * cfg.d_model
            qkv = cfg.d_model * (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim + cfg.n_heads * cfg.head_dim * cfg.d_model
            dense_ff = 3 * cfg.d_model * cfg.d_ff
            moe_ff = (cfg.n_routed_experts + cfg.n_shared_experts) * 3 * cfg.d_model * (cfg.moe_intermediate_size or cfg.d_ff // 2)
            active_moe_ff = (cfg.n_activated_experts + cfg.n_shared_experts) * 3 * cfg.d_model * (cfg.moe_intermediate_size or cfg.d_ff // 2)
            n_moe = len(cfg.moe_layers)
            n_dense = cfg.n_layers - n_moe
            total = emb + cfg.n_layers * qkv + n_dense * dense_ff + n_moe * moe_ff
            active = emb + cfg.n_layers * qkv + n_dense * dense_ff + n_moe * active_moe_ff
            rows.append(
                {
                    "preset": name,
                    "d_model": cfg.d_model,
                    "unique_layers": cfg.n_layers,
                    "effective_depth": cfg.effective_depth,
                    "moe_layers": n_moe,
                    "mtp_steps": cfg.mtp_steps,
                    "total_params": total,
                    "active_params_per_token": active,
                    "approx_int4_mb": round((total * 0.5) / (1024 * 1024), 2),
                }
            )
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
    meta = load_gguf_metadata(args.gguf)["metadata"]
    has_chat_tmpl = bool(meta.get("tokenizer.chat_template"))
    use_chat = not args.raw and (args.chat or has_chat_tmpl)

    with GGUFBackend(
        args.gguf,
        ctx_size=args.ctx_size,
        threads=args.threads,
        chat_mode=use_chat,
    ) as backend:
        if args.prompt is not None:
            res = backend.generate(
                args.prompt,
                max_tokens=args.max_tokens,
                temperature=args.temp,
                top_p=args.top_p,
                n=1,
            )[0]
            print(res.text)
            return 0

        history: list[dict[str, str]] = []
        if args.system:
            history.append({"role": "system", "content": args.system})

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
                )
                history.append({"role": "assistant", "content": out.text})
                print(f"Assistant: {out.text}")
            else:
                out = backend.generate(
                    user_text,
                    max_tokens=args.max_tokens,
                    temperature=args.temp,
                    top_p=args.top_p,
                    n=1,
                )[0]
                print(f"Model: {out.text}")
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    ctx_mgr: Any = nullcontext()
    if args.gguf:
        backend: Any = GGUFBackend(
            args.gguf,
            ctx_size=args.ctx_size,
            threads=args.threads,
            chat_mode=args.chat_mode,
        )
        ctx_mgr = backend
    elif args.base_url and args.model:
        backend = OpenAICompatibleBackend(
            model=args.model, base_url=args.base_url, api_key=args.api_key
        )
    elif args.checkpoint:
        model = FlowTransformer.load_checkpoint(args.checkpoint)
        tok = FlowTokenizer.load(f"{args.checkpoint}/tokenizer.json")
        backend = FlowModelBackend(model=model, tokenizer=tok)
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
        res = agent.solve(args.query, strategy=args.strategy)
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flow-ai", description="Flow-AI CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Inspect Flow-AI parameter-efficient model presets")
    sub.add_parser("benchmark", help="Run baseline vs. Flow-AI capability benchmark")

    exp_p = sub.add_parser("export-gguf", help="Export a FlowTransformer checkpoint to GGUF")
    exp_p.add_argument("--checkpoint", required=True, help="Saved checkpoint directory")
    exp_p.add_argument("--output", required=True, help="Target .gguf file path")
    exp_p.add_argument("--dtype", choices=["f32", "f16", "q8_0"], default="f16")
    exp_p.add_argument("--name", default="Flow-AI", help="Model name stored in GGUF metadata")
    exp_p.add_argument("--arch", choices=["auto", "qwen3", "llama"], default="auto")
    exp_p.add_argument("--drop-mtp", action="store_true", help="Omit auxiliary MTP heads if present")
    exp_p.add_argument("--tokenizer", help="Optional path to tokenizer.json")

    run_p = sub.add_parser("run", help="Run a .gguf model directly via llama.cpp")
    run_p.add_argument("--gguf", required=True, help="Path to .gguf model file")
    run_p.add_argument("-p", "--prompt", help="Prompt for single-turn inference (omit for interactive chat)")
    run_p.add_argument("--system", help="Optional system prompt for interactive chat")
    run_p.add_argument("-n", "--max-tokens", type=int, default=512)
    run_p.add_argument("-c", "--ctx-size", type=int, default=2048)
    run_p.add_argument("--temp", type=float, default=0.7)
    run_p.add_argument("--top-p", type=float, default=0.95)
    run_p.add_argument("-t", "--threads", type=int, default=None)
    run_p.add_argument("--chat", action="store_true", help="Force chat template mode")
    run_p.add_argument("--raw", action="store_true", help="Force raw prompt completion mode")

    solve_p = sub.add_parser("solve", help="Solve a prompt using FlowAgent")
    solve_p.add_argument("query", help="Prompt or task to solve")
    solve_p.add_argument("--strategy", choices=["fast", "react", "self_consistency", "tree_of_thought"])
    solve_p.add_argument("--checkpoint", help="Path to saved FlowTransformer checkpoint directory")
    solve_p.add_argument("--gguf", help="Path to local .gguf model file")
    solve_p.add_argument("--ctx-size", type=int, default=2048)
    solve_p.add_argument("-t", "--threads", type=int, default=None)
    solve_p.add_argument("--chat-mode", action="store_true", help="Use chat completions API for GGUF")
    solve_p.add_argument("--compact", action="store_true", help="Use compact prompt format for tiny trained checkpoints")
    solve_p.add_argument("--base-url", help="OpenAI-compatible endpoint base URL")
    solve_p.add_argument("--model", help="Remote model name")
    solve_p.add_argument("--api-key", default="empty", help="API key for OpenAI-compatible server")

    args = parser.parse_args(argv)
    if args.command == "info":
        return cmd_info()
    if args.command == "benchmark":
        return cmd_benchmark()
    if args.command == "export-gguf":
        return cmd_export_gguf(args)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "solve":
        return cmd_solve(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
