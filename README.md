# Flow-AI

**High capability per parameter** — a modular PyTorch architecture, training/distillation/RL pipeline, and test-time reasoning harness designed to make compact AI models punch dramatically above their parameter count.

## Architecture & Capability Pillars

### 1. Parameter-Efficient & Omni Model Architecture (`flow_ai.model`)
- **Grouped-Query Attention (GQA) + QK-RMSNorm + RoPE** with dynamic NTK/YaRN context scaling and smooth logit softcapping for training stability.
- **Interleaved Sliding-Window + Global Attention** (`sliding_window_pattern`) to keep KV-cache memory small.
- **Dynamic Parameter & Effort Scaling (`effort="low" | "medium" | "high" | "auto"`)** dynamically adjusting recurrent depth loops, active routed MoE experts, latent convergence probing, and test-time compute (`FlowConfig.resolve_effort_loops`, `resolve_effort_experts`, `FlowTransformer.estimate_active_params`).
- **Multimodal Omni Encoders (`FlowOmniModel`)**: ViT-style `VisionPatchEncoder` + log-Mel `AudioSpectrogramEncoder` for native text, image, and WAV audio understanding (`flow_omni_cpu` for CPU training and `flow_omni_1b` for ~1B cluster scaling).
- **Multi-Token Prediction (`MTPModule`)** auxiliary heads for lookahead planning during training and **lossless greedy self-speculative decoding** (`speculative_generate`).
- **Near-Lossless & Low-Bit Quantization (`near_lossless_quantize`, `quantize_model`)**: Group-32 INT8 compression preserving `lm_head`, MoE routers, norms, and modality encoders with >0.995 logit cosine fidelity alongside INT4 packing.

### 2. Training, Distillation & Verifiable RL (`flow_ai.training`)
- **100% From-Scratch Byte-Level BPE `FlowTokenizer`** with native reasoning, omni, and effort tokens (`<|think|>`, `<|/think|>`, `<|image|>`, `<|audio|>`, `<|effort_low|>`, `<|effort_medium|>`, `<|effort_high|>`, `<|tool_call|>`, `<|tool_result|>`, `<|verify|>`, `<|answer|>`).
- **Skew Jensen-Shannon Divergence (JSD) / Reverse-KL Knowledge Distillation** + cross-width `HiddenStateProjector` so compact students absorb sharp teacher distributions without external weights.
- **GRPO (Group Relative Policy Optimization)** and **Rejection Sampling Fine-Tuning (RFT / STaR)** for critic-free verifiable reasoning RL.
- **WSD (Warmup-Stable-Decay) Scheduler** and decoupled 2D+ weight decay in `FlowTrainer`.

### 3. Flow Convergent Audit Reasoning, Tools & Memory (`flow_ai.harness`)
- **`FlowReasoningEngine`**: Uncensored, direct Hypothesis–Audit–Converge loop coupling latent recurrent depth deltas (`FlowOutput.loop_deltas`) with structured `<|think|> ... <|verify|> ... <|answer|>` self-checks and optional tool verification.
- **Sandboxed Tool Execution**: AST-safe `CalculatorTool`, isolated subprocess `SafePythonTool`, and `SymbolicSolverTool`.
- **Multi-Stage Verifiers (`VerifierSuite`)**: `MathVerifier`, `CodeTestVerifier`, and `ConstraintVerifier`.
- **Test-Time Compute Scaling**: `best_of_n`, confidence-weighted canonical `self_consistency_vote`, beam-pruned `tree_of_thought_search`, `AdaptiveComputeController`, and effort-routed `FlowAgent.solve(..., effort=...)`.
- **Hybrid Episodic & Reflexion Memory (`HybridMemoryStore`)**: SQLite-persisted BM25 + dense vector RRF retrieval.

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

Inspect model presets (`flow-tiny-dev`, `flow-nano-35m`, `flow-micro-125m`, `flow-mini-350m`, `flow-omni-cpu`, `flow-omni-1b`):

```bash
flow-ai info
```

Run the baseline vs. Flow-AI capability benchmark:

```bash
flow-ai benchmark
```

## 100% From-Scratch Omni Training & Direct Inference

Everything trains cleanly from random initialization with zero outside model weights and no censoring:

```bash
# 1. Train FlowOmniModel from scratch on CPU (Vision + Audio + Dynamic Effort + Near-Lossless INT8)
python scripts/train_omni_scratch.py --epochs 8

# Run our trained from-scratch Near-Lossless FlowOmniModel directly via CLI
flow-ai run \
  --checkpoint runs/flow_omni_scratch_q8 \
  --image path/to/scene.png \
  --effort high --think --show-thinking --temp 0 \
  -p "Describe the shapes, colors, and positions in this image."

# 2. Train an uncensored FlowTransformer from scratch and export Q8_0 GGUF
python scripts/train_chat_gguf.py --epochs 14

# Run exported from-scratch Flow-AI GGUF via llama.cpp
flow-ai run --gguf ~/models/flow-ai-omni-text-q8_0.gguf -p "What are you?"

# Solve tasks with FlowAgent (effort + tools + verifiers + search)
flow-ai solve "Compute 347 * 289 - 1943" --gguf ~/models/flow-ai-reasoner-q8_0.gguf --effort medium --compact
```

## Unified Transfusion Image AI (Real-Only Photos, Phone-Ready, Analyze + Reference + Edit)

A **single shared `FlowTransfusionModel` backbone** + compact PixelShuffle `FlowAutoencoder` supporting:
- **Real-Only Photo Filtering** (`PhotoAuthenticityFilter`): rejects AI-tagged metadata, flat graphics/screenshots, blurry images, and perceptual duplicates across local camera directories (`--photo-dir`, `--require-exif`) and streaming HuggingFace photography datasets (`--hf-dataset jxie/flickr8k`).
- **2–8 Step Few-Step Phone Inference**: Rectified Flow + Shortcut self-consistency (`t, dt`) + KV-cached conditioning prefixes + INT8/INT4 quantization (`flow-transfusion-cpu`, `flow-transfusion-mobile` ~85M params, `flow-transfusion-pro` ~280M params).
- **Mobile Export (`export-mobile`)**: Generates Flow-AI INT8/INT4 checkpoints, `vae_encoder.onnx`, `vae_decoder.onnx`, `flow_step.onnx` (plus dynamic INT8 ONNX), and `torch.export` `.pt2` / ExecuTorch `.pte` bundles.

```bash
# Train from scratch on real-only photos (CPU smoke/micro or GPU mobile/pro)
python scripts/train_transfusion.py --preset cpu --hf-dataset jxie/flickr8k --max-photos 64 --output-dir runs/flow_transfusion_real

# GPU high-resolution mobile flagship training (256x256 / 512x512)
python scripts/train_transfusion.py --preset mobile --photo-dir /path/to/real_photos --require-exif --vae-steps 5000 --steps 20000 --amp --grad-checkpointing

# Generate, reference-generate, edit, analyze, and export for phones via CLI
flow-ai imagine --checkpoint runs/flow_transfusion_real/mobile_bundle/flow_q8 -p "Sunlit coastal cliffs" --effort medium --out gen.png
flow-ai imagine --checkpoint runs/flow_transfusion_real/mobile_bundle/flow_q8 --ref ref.jpg -p "Same subject outdoors" --out ref_gen.png
flow-ai edit-image --checkpoint runs/flow_transfusion_real/mobile_bundle/flow_q8 --image src.jpg --mask mask.png -p "Brighten warm daylight" --out edited.png
flow-ai analyze-image --checkpoint runs/flow_transfusion_real/mobile_bundle/flow_q8 --image src.jpg
flow-ai export-mobile --checkpoint runs/flow_transfusion_real/checkpoint_fp32 --output-dir runs/mobile_bundle
```

## Multi-Domain Weight Fusion, Uncensoring & Free Cloud GPU Studio

Fuse domain specialists (Chat/Reasoning + Code + Math + Uncensored) tensor-by-tensor using streaming DARE-TIES/TIES/SLERP/Task-Arithmetic, orthogonalize refusal directions cleanly (`flow_ai.training.fusion`), run LoRA SFT calibration, and export quantized GGUFs (`Q8_0` & `Q4_K_M`):

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AIO-SPACE/Flow-ai/blob/main/notebooks/flow_omni_gpu.ipynb)

```bash
# CPU/GPU zero-dependency fusion of Qwen3-0.6B domain specialists -> uncensored Q8_0 + Q4_K_M GGUFs
python scripts/fuse_and_uncensor.py \
  --family qwen3-0.6b \
  --method dare_ties \
  --abliterate \
  --lora-steps 20

# Colab T4 / Kaggle 2xT4 GPU: 4-field Qwen2.5-1.5B fusion + uncensoring + LoRA
python scripts/pretrain_gpu.py --mode fusion --family qwen2.5-1.5b --abliterate --lora-steps 40

# Colab T4 / Kaggle 2xT4 GPU: From-scratch flow_omni_1b AMP + gradient-checkpointed pretraining
python scripts/pretrain_gpu.py --mode scratch --preset flow_omni_1b --grad-checkpointing --dtype float16
```


