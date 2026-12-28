# Flow-AI

**High capability per parameter** — a modular PyTorch architecture, training/distillation/RL pipeline, and test-time reasoning harness designed to make compact AI models punch dramatically above their parameter count.

## Architecture & Capability Pillars

### 1. Parameter-Efficient Model Architecture (`flow_ai.model`)
- **Grouped-Query Attention (GQA) + QK-RMSNorm + RoPE** with dynamic NTK/YaRN context scaling and Gemma-style attention/logit softcapping for training stability in small models.
- **Interleaved Sliding-Window + Global Attention** (`sliding_window_pattern`) to keep KV-cache memory small.
- **Recurrent Depth Looping (`loop_count > 1`)** with learned per-step embeddings, multiplying effective reasoning depth without adding weights.
- **Fine-Grained Shared + Routed MoE (`SharedRoutedMoE`)** with always-active shared experts and auxiliary-loss-free load balancing.
- **Multi-Token Prediction (`MTPModule`)** auxiliary heads for lookahead planning during training and **lossless greedy self-speculative decoding** (`speculative_generate`).
- **Per-Group INT8 & Packed INT4 Quantization (`quantize_model`)** for compact edge deployment.

### 2. Training, Distillation & Verifiable RL (`flow_ai.training`)
- **Byte-Level BPE `FlowTokenizer`** with built-in reasoning & tool tokens (`<|think|>`, `<|/think|>`, `<|tool_call|>`, `<|tool_result|>`, `<|verify|>`, `<|answer|>`).
- **Skew Jensen-Shannon Divergence (JSD) / Reverse-KL Knowledge Distillation** + cross-width `HiddenStateProjector` so small students absorb sharp teacher distributions without mode-covering blur.
- **GRPO (Group Relative Policy Optimization)** and **Rejection Sampling Fine-Tuning (RFT / STaR)** for critic-free verifiable reasoning RL.
- **WSD (Warmup-Stable-Decay) Scheduler** and decoupled 2D+ weight decay in `FlowTrainer`.

### 3. Test-Time Reasoning, Tools, Verification & Memory (`flow_ai.harness`)
- **Sandboxed Tool Execution**: AST-safe `CalculatorTool`, isolated subprocess `SafePythonTool`, and `SymbolicSolverTool`.
- **Multi-Stage Verifiers (`VerifierSuite`)**: `MathVerifier` (fraction/decimal/boxed equivalence + trace arithmetic auditing), `CodeTestVerifier` (automated unit-test execution + traceback repair feedback), and `ConstraintVerifier` (JSON/schema/regex).
- **Test-Time Compute Scaling**: `best_of_n`, confidence-weighted canonical `self_consistency_vote`, beam-pruned `tree_of_thought_search`, and `AdaptiveComputeController`.
- **Hybrid Episodic & Reflexion Memory (`HybridMemoryStore`)**: SQLite-persisted BM25 + dense vector RRF retrieval storing verified solutions and failure lessons.
- **`FlowAgent`**: Unites memory retrieval, adaptive compute routing, ReAct tool calls, Verify-and-Revise repair loops, and failure-triggered escalation.

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the test suite:

```bash
pytest
```

Inspect model presets (`flow-tiny-dev`, `flow-nano-35m`, `flow-micro-125m`, `flow-mini-350m`):

```bash
flow-ai info
```

Run the baseline vs. Flow-AI capability benchmark:

```bash
flow-ai benchmark
```

Run the full end-to-end training, Skew-JSD distillation, GRPO RL, INT8 quantization, and harness evaluation demo:

```bash
python scripts/train_and_eval.py
```

## GGUF Export & Direct Inference (`llama.cpp`)

Flow-AI supports exporting dense `flow_gguf_compat` checkpoints (`qwen3` with QK-RMSNorm or `llama` without) directly to GGUF v3 (`f32`, `f16`, or `q8_0`) and running any `.gguf` model directly via `GGUFBackend` (`llama-server`):

```bash
# Train a GGUF-compatible tool-reasoning FlowTransformer and export to .gguf
python scripts/train_and_export_gguf.py --output-dir ~/models --dtype q8_0

# Export any compatible PyTorch checkpoint to GGUF
flow-ai export-gguf --checkpoint runs/flow_gguf_reasoner --output ~/models/flow-ai-reasoner-q8_0.gguf --dtype q8_0

# Run any .gguf model directly (chat or single prompt)
flow-ai run --gguf ~/models/Qwen3-0.6B-Q4_K_M.gguf -p "Write a Python function to reverse a string."

# Solve tasks with FlowAgent (tools + verifiers + search) backed by a local .gguf file
flow-ai solve "Compute 347 * 289 - 1943" --gguf ~/models/flow-ai-reasoner-q8_0.gguf --compact --strategy react
```

