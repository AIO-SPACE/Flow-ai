"""Tests for Flow-AI 1B Omni architecture, dynamic effort scaling, near-lossless compression, and CLI."""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

import pytest
import torch
from PIL import Image, ImageDraw

from flow_ai.cli import main as cli_main
from flow_ai.harness import (
    AgentConfig,
    FlowAgent,
    FlowModelBackend,
    GGUFBackend,
)
from flow_ai.model import (
    FlowConfig,
    FlowOmniModel,
    FlowTransformer,
    compute_log_mel_spectrogram,
    flow_omni_1b,
    load_wav_audio,
    measure_quantization_fidelity,
    near_lossless_quantize,
    preprocess_image,
)
from flow_ai.training import FlowTokenizer
from flow_ai.training.tokenizer import SPECIAL_TOKENS


def _write_test_png(path: Path) -> Path:
    img = Image.new("RGB", (64, 64), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.ellipse([12, 12, 52, 52], fill=(220, 40, 40))
    img.save(path)
    return path


def _write_test_wav(path: Path, sample_rate: int = 8000, duration_s: float = 0.25, freq: float = 440.0) -> Path:
    n_samples = int(sample_rate * duration_s)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_samples):
            val = int(16000 * math.sin(2.0 * math.pi * freq * i / sample_rate))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return path


def test_flow_omni_1b_config_and_tokenizer_tokens() -> None:
    cfg = flow_omni_1b(49152)
    assert cfg.vision_enabled is True
    assert cfg.audio_enabled is True
    assert cfg.enable_dynamic_scaling is True
    assert cfg.resolve_effort_loops("low") == 1
    assert cfg.resolve_effort_loops("medium") == 2
    assert cfg.resolve_effort_loops("high") == 3
    assert cfg.resolve_effort_experts("low") == 1
    assert cfg.resolve_effort_experts("medium") == 2
    assert cfg.resolve_effort_experts("high") == 3
    assert cfg.effective_depth_for("low") < cfg.effective_depth_for("medium") < cfg.effective_depth_for("high")

    emb = cfg.vocab_size * cfg.d_model
    qkv = (
        cfg.d_model * (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim
        + cfg.n_heads * cfg.head_dim * cfg.d_model
    )
    dense_ff = 3 * cfg.d_model * cfg.d_ff
    moe_ff = (cfg.n_routed_experts + cfg.n_shared_experts) * 3 * cfg.d_model * (cfg.moe_intermediate_size or cfg.d_ff // 2)
    n_moe = len(cfg.moe_layers)
    n_dense = cfg.n_layers - n_moe
    total = emb + cfg.n_layers * qkv + n_dense * dense_ff + n_moe * moe_ff
    assert 900_000_000 <= total <= 1_200_000_000

    for tok_name in (
        "<|think|>",
        "<|/think|>",
        "<|image|>",
        "<|audio|>",
        "<|effort_low|>",
        "<|effort_medium|>",
        "<|effort_high|>",
    ):
        assert tok_name in SPECIAL_TOKENS


def test_dynamic_effort_scaling_compute_and_kv_cache_parity() -> None:
    torch.manual_seed(7)
    cfg = FlowConfig(
        vocab_size=128,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=128,
        tie_word_embeddings=False,
        loop_count=2,
        loop_start_layer=1,
        loop_end_layer=3,
        max_dynamic_loops=3,
        moe_layers=(1, 2),
        n_routed_experts=4,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=64,
        enable_dynamic_scaling=True,
    )
    model = FlowTransformer(cfg).eval()

    low_est = model.estimate_active_params("low")
    med_est = model.estimate_active_params("medium")
    high_est = model.estimate_active_params("high")

    assert low_est["effective_depth"] < med_est["effective_depth"] < high_est["effective_depth"]
    assert low_est["top_k_experts"] < med_est["top_k_experts"] < high_est["top_k_experts"]
    assert low_est["unique_active_params"] < med_est["unique_active_params"] < high_est["unique_active_params"]
    assert low_est["effective_compute_params"] < med_est["effective_compute_params"] < high_est["effective_compute_params"]

    prompt = torch.tensor([[1, 5, 9, 12, 20]], dtype=torch.long)
    for effort in ("low", "medium", "high"):
        kv = model.allocate_kv_cache(effort=effort)
        prefill = model.forward(prompt[:, :-1], kv_cache=kv, start_pos=0, effort=effort)
        step = model.forward(prompt[:, -1:], kv_cache=kv, start_pos=prompt.shape[1] - 1, effort=effort)
        full = model.forward(prompt, effort=effort)
        assert torch.allclose(step.logits[:, -1, :], full.logits[:, -1, :], atol=1e-4, rtol=1e-4)
        assert prefill.logits.shape[-1] == cfg.vocab_size

    out_auto = model.generate(prompt, max_new_tokens=4, effort="auto")
    assert out_auto.shape == (1, prompt.shape[1] + 4)


def test_flow_omni_model_vision_and_audio_end_to_end(tmp_path: Path) -> None:
    torch.manual_seed(11)
    png_path = _write_test_png(tmp_path / "circle.png")
    wav_path = _write_test_wav(tmp_path / "tone.wav")

    tok = FlowTokenizer.train(
        ["Describe <|image|> and listen to <|audio|> carefully <|think|> reason <| /think |> answer"] * 4,
        vocab_size=260,
        min_frequency=1,
    )
    img_id = tok.vocab["<|image|>"]
    aud_id = tok.vocab["<|audio|>"]

    cfg = FlowConfig(
        vocab_size=tok.vocab_size + 16,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=256,
        loop_count=2,
        loop_start_layer=1,
        loop_end_layer=3,
        max_dynamic_loops=3,
        moe_layers=(1,),
        n_routed_experts=4,
        n_activated_experts=2,
        vision_enabled=True,
        vision_image_size=32,
        vision_patch_size=8,
        audio_enabled=True,
        audio_n_mels=32,
        audio_sample_rate=16000,
        enable_dynamic_scaling=True,
    )
    omni = FlowOmniModel(cfg, vision_width=64, audio_width=64).eval()

    img_tensor = preprocess_image(png_path, image_size=cfg.vision_image_size)
    assert img_tensor.shape == (1, 3, 32, 32)
    wav_tensor, sr = load_wav_audio(wav_path, target_sample_rate=16000)
    assert sr == 16000
    assert wav_tensor.ndim == 2 and wav_tensor.shape[0] == 1
    mel = compute_log_mel_spectrogram(wav_tensor, sample_rate=sr, n_mels=cfg.audio_n_mels)
    assert mel.shape[1] == cfg.audio_n_mels

    prompt_ids = torch.tensor(
        [[tok.bos_id, 5, img_id, 6, aud_id, 7]],
        dtype=torch.long,
    )
    out_high = omni.forward(
        prompt_ids,
        images=png_path,
        audio=wav_path,
        image_token_id=img_id,
        audio_token_id=aud_id,
        effort="high",
    )
    assert torch.isfinite(out_high.logits).all()
    assert out_high.logits.shape[-1] == cfg.vocab_size

    gen = omni.generate_omni(
        prompt_ids,
        images=png_path,
        audio=wav_path,
        image_token_id=img_id,
        audio_token_id=aud_id,
        max_new_tokens=6,
        effort="low",
    )
    assert gen.shape == (1, prompt_ids.shape[1] + 6)

    # Also verify FlowModelBackend multimodal + agent effort routing
    backend = FlowModelBackend(omni, tok, default_effort="medium")
    res = backend.generate("Describe <|image|> <|audio|>", max_tokens=4, images=png_path, audio=wav_path)
    assert len(res) == 1 and res[0].tokens_generated == 4

    agent = FlowAgent(
        backend=backend,
        config=AgentConfig(use_memory=False, max_refinements=0, escalate_on_failure=False),
    )
    solved_low = agent.solve("Compute 2 + 2", effort="low")
    solved_high = agent.solve("Compute 2 + 2", effort="high")
    assert solved_low.strategy_used == "fast"
    assert solved_high.strategy_used == "tree_of_thought"
    assert solved_high.effort == "high"


def test_near_lossless_quantization_fidelity_and_compression() -> None:
    torch.manual_seed(21)
    cfg = FlowConfig(
        vocab_size=128,
        d_model=128,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        d_ff=256,
        max_seq_len=64,
        moe_layers=(1,),
        n_routed_experts=4,
        n_activated_experts=2,
        moe_intermediate_size=128,
    )
    model = FlowTransformer(cfg).eval()
    q_model, q_stats = near_lossless_quantize(model)

    assert q_stats["bits"] == 8.0
    assert q_stats["group_size"] == 32.0

    prompt = torch.randint(0, cfg.vocab_size, (1, 12))
    fid = measure_quantization_fidelity(model, q_model, prompt)
    assert fid["cosine_similarity"] > 0.995
    assert fid["top1_agreement"] >= 0.9
    assert fid["compression_ratio"] > 2.0


def test_cli_info_and_gguf_backend_signature(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["info"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    names = {row["preset"]: row for row in payload}
    assert "flow-omni-cpu" in names
    assert "flow-omni-1b" in names
    omni_info = names["flow-omni-1b"]
    assert omni_info["vision_enabled"] is True
    assert omni_info["audio_enabled"] is True
    assert omni_info["dynamic_scaling"] is True
    assert omni_info["total_params"] >= 900_000_000
    assert set(omni_info["effort_profiles"].keys()) == {"low", "medium", "high"}

    # Ensure GGUFBackend rejects nonexistent mmproj cleanly
    with pytest.raises(FileNotFoundError):
        GGUFBackend("/nonexistent/model.gguf", mmproj_path="/nonexistent/mmproj.gguf")


def test_omni_training_checkpoint_roundtrip_and_cli_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from flow_ai.harness import (
        FLOW_UNCENSORED_SYSTEM_PROMPT,
        FlowReasoningEngine,
        GenerationResult,
    )

    torch.manual_seed(99)
    png_path = _write_test_png(tmp_path / "scene.png")
    wav_path = _write_test_wav(tmp_path / "clip.wav")

    tok = FlowTokenizer.train(
        ["<|think|>scan<|verify|>ok<|/think|><|answer|>red circle"] * 4,
        vocab_size=280,
        min_frequency=1,
    )
    img_id = tok.vocab["<|image|>"]
    aud_id = tok.vocab["<|audio|>"]

    cfg = FlowConfig(
        vocab_size=tok.vocab_size + 16,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=256,
        loop_count=2,
        loop_start_layer=1,
        loop_end_layer=3,
        max_dynamic_loops=3,
        moe_layers=(1,),
        n_routed_experts=4,
        n_activated_experts=2,
        vision_enabled=True,
        vision_image_size=32,
        vision_patch_size=8,
        audio_enabled=True,
        audio_n_mels=32,
    )
    omni = FlowOmniModel(cfg, vision_width=64, audio_width=64)

    # Multimodal loss forward aligns targets automatically across expanded patches/audio frames
    ids = torch.tensor([[tok.bos_id, 5, img_id, 6, aud_id, 7, 8, tok.eos_id]], dtype=torch.long)
    targets = ids.clone()
    out = omni.forward(
        ids,
        images=png_path,
        audio=wav_path,
        image_token_id=img_id,
        audio_token_id=aud_id,
        targets=targets,
        effort="high",
    )
    assert out.loss is not None and torch.isfinite(out.loss)
    assert out.resolved_effort == "high"
    assert len(out.loop_deltas) == 3

    # Save near-lossless INT8 checkpoint & reload cleanly
    ckpt_dir = tmp_path / "omni_q8_ckpt"
    omni.save_checkpoint(ckpt_dir, quantize_near_lossless=True)
    tok.save(ckpt_dir / "tokenizer.json")
    reloaded = FlowOmniModel.load_checkpoint(ckpt_dir).eval()
    probe = reloaded.transformer.resolve_auto_effort_with_probe("auto", input_ids=ids[:, :4])
    assert probe in ("low", "medium", "high")

    # Verify CLI flow-ai run --checkpoint on image + audio
    rc = cli_main(
        [
            "run",
            "--checkpoint",
            str(ckpt_dir),
            "--image",
            str(png_path),
            "--audio",
            str(wav_path),
            "--effort",
            "medium",
            "--think",
            "--show-thinking",
            "--temp",
            "0",
            "-n",
            "4",
            "-p",
            "Describe scene.",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr().out

    # Verify FlowReasoningEngine uncensored protocol & arithmetic audit repair
    class _FakeReasonBackend:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, prompt: str, **_: object) -> list[GenerationResult]:
            self.calls += 1
            if self.calls == 1:
                return [
                    GenerationResult(
                        "<|think|>3 * 4 = 15<|verify|>check<|/think|>\n<|answer|>15",
                        [],
                        -0.1,
                        8,
                    )
                ]
            return [GenerationResult("12<|/answer|>", [], -0.05, 2)]

    assert "without refusals" in FLOW_UNCENSORED_SYSTEM_PROMPT
    engine = FlowReasoningEngine(_FakeReasonBackend())
    trace = engine.reason("Compute 3 * 4", effort="high", think=True)
    assert trace.backend_calls == 2
    assert trace.answer == "12"
    assert trace.converged is True

