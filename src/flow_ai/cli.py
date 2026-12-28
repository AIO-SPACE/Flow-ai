"""Command-line interface for Flow-AI architecture inspection, training demos, and benchmarks."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from flow_ai.eval.benchmark import evaluate_harness
from flow_ai.harness.agent import FlowAgent
from flow_ai.harness.backend import FlowModelBackend, OpenAICompatibleBackend
from flow_ai.model.config import (
    flow_1b,
    flow_micro_125m,
    flow_mini_350m,
    flow_nano_35m,
    flow_tiny_dev,
)
from flow_ai.model.quantize import quantize_model
from flow_ai.model.transformer import FlowTransformer
from flow_ai.training.tokenizer import FlowTokenizer


def cmd_info() -> int:
    presets = {
        "flow-tiny-dev": flow_tiny_dev(1024),
        "flow-nano-35m": flow_nano_35m(32768),
        "flow-micro-125m": flow_micro_125m(32768),
        "flow-mini-350m": flow_mini_350m(49152),
        "flow-1b": flow_1b(49152),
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


def cmd_solve(args: argparse.Namespace) -> int:
    if args.base_url and args.model:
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


def cmd_chat(args: argparse.Namespace) -> int:
    from flow_ai.harness.chat import FlowChatSession

    if args.base_url and args.model:
        backend = OpenAICompatibleBackend(
            model=args.model, base_url=args.base_url, api_key=args.api_key
        )
    else:
        ckpt = args.checkpoint or "runs/flow_trained"
        model = FlowTransformer.load_checkpoint(ckpt)
        tok = FlowTokenizer.load(f"{ckpt}/tokenizer.json")
        backend = FlowModelBackend(model=model, tokenizer=tok, use_speculative_greedy=False)

    session = FlowChatSession(
        backend=backend,
        system_prompt=args.system_prompt,
        compact_tool_prompt=True,
        max_history_turns=3,
        temperature=args.temperature,
    )
    print("Flow-AI Chat ready. Type 'exit' or 'quit' to stop.", flush=True)
    while True:
        try:
            user_msg = input("You> ").strip()
        except EOFError:
            break
        if not user_msg:
            continue
        if user_msg.lower() in ("exit", "quit", "/exit", "/quit"):
            break
        reply = session.reply(user_msg)
        print(f"Flow-AI> {reply.text}", flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="flow-ai", description="Flow-AI CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="Inspect Flow-AI parameter-efficient model presets")
    sub.add_parser("benchmark", help="Run baseline vs. Flow-AI capability benchmark")

    solve_p = sub.add_parser("solve", help="Solve a prompt using FlowAgent")
    solve_p.add_argument("query", help="Prompt or task to solve")
    solve_p.add_argument("--strategy", choices=["fast", "react", "self_consistency", "tree_of_thought"])
    solve_p.add_argument("--checkpoint", help="Path to saved FlowTransformer checkpoint directory")
    solve_p.add_argument("--compact", action="store_true", help="Use compact prompt format for tiny trained checkpoints")
    solve_p.add_argument("--base-url", help="OpenAI-compatible endpoint base URL")
    solve_p.add_argument("--model", help="Remote model name")
    solve_p.add_argument("--api-key", default="empty", help="API key for OpenAI-compatible server")

    chat_p = sub.add_parser("chat", help="Interactive multi-turn chat with a Flow-AI checkpoint")
    chat_p.add_argument("--checkpoint", default="runs/flow_trained", help="Checkpoint directory")
    chat_p.add_argument("--system-prompt", default="You are Flow-AI, a helpful, concise small-parameter AI assistant.")
    chat_p.add_argument("--temperature", type=float, default=0.0)
    chat_p.add_argument("--base-url", help="OpenAI-compatible endpoint base URL")
    chat_p.add_argument("--model", help="Remote model name")
    chat_p.add_argument("--api-key", default="empty")

    exp_p = sub.add_parser("export-gguf", help="Export a Llama-compatible FlowTransformer checkpoint to GGUF")
    exp_p.add_argument("--checkpoint", required=True, help="Checkpoint directory containing model.pt & tokenizer.json")
    exp_p.add_argument("--out", required=True, help="Output .gguf file path")
    exp_p.add_argument("--name", default="Flow-AI", help="Model name in GGUF metadata")
    exp_p.add_argument("--quant", choices=["f32", "f16", "q8_0"], default="f16")

    args = parser.parse_args(argv)
    if args.command == "info":
        return cmd_info()
    if args.command == "benchmark":
        return cmd_benchmark()
    if args.command == "solve":
        return cmd_solve(args)
    if args.command == "chat":
        return cmd_chat(args)
    if args.command == "export-gguf":
        from flow_ai.export import export_flow_to_gguf

        model = FlowTransformer.load_checkpoint(args.checkpoint)
        tok = FlowTokenizer.load(f"{args.checkpoint}/tokenizer.json")
        out = export_flow_to_gguf(
            model=model,
            tokenizer=tok,
            out_path=args.out,
            model_name=args.name,
            quant_type=args.quant,
        )
        print(f"Exported GGUF: {out}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
