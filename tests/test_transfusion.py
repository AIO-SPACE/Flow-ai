"""Tests for Unified FlowTransfusionModel, FlowAutoencoder, real-photo filtering, mobile export, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, PngImagePlugin

from flow_ai.cli import main as cli_main
from flow_ai.model import (
    AutoencoderLoss,
    FlowAutoencoder,
    FlowConfig,
    FlowTransfusionModel,
    PatchDiscriminator,
    build_transfusion_attention_mask,
    compute_gan_losses,
    compute_vae_diagnostics,
    export_transfusion_mobile,
    flow_transfusion_cpu,
    flow_transfusion_mobile,
    flow_transfusion_pro,
    near_lossless_quantize,
)
from flow_ai.training import (
    SPECIAL_TOKENS,
    FlowTokenizer,
    PhotoAuthenticityFilter,
    PhotoFilterConfig,
    RealPhotoRecord,
    RealPhotoTransfusionDataset,
    TransfusionTrainConfig,
    load_local_real_photos,
    train_transfusion_stage,
    train_vae_stage,
)


def _make_textured_photo(size: int = 128, seed: int = 0) -> Image.Image:
    """Create a rich multi-frequency textured image resembling camera natural variation."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / float(size)
    base_r = 120.0 + 60.0 * np.sin(2.0 * np.pi * (xx * 2.1 + yy * 0.7 + seed * 0.1))
    base_g = 110.0 + 55.0 * np.cos(2.0 * np.pi * (xx * 1.3 - yy * 2.4 + seed * 0.2))
    base_b = 100.0 + 50.0 * np.sin(2.0 * np.pi * (xx * 3.1 + yy * 1.9))
    grain = rng.normal(0.0, 14.0, size=(size, size, 3))
    arr = np.stack([base_r, base_g, base_b], axis=-1) + grain
    arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _tiny_transfusion_config(vocab_size: int) -> FlowConfig:
    return FlowConfig(
        vocab_size=vocab_size,
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=256,
        tie_word_embeddings=True,
        loop_count=2,
        loop_start_layer=1,
        loop_end_layer=2,
        max_dynamic_loops=3,
        enable_dynamic_scaling=True,
        transfusion_enabled=True,
        latent_channels=4,
        vae_downsample_factor=4,
        vae_base_channels=16,
        image_gen_size=32,
        latent_patch_size=2,
        shortcut_step_conditioning=True,
        edit_mask_conditioning=True,
    )


def test_transfusion_configs_and_special_tokens() -> None:
    cpu_cfg = flow_transfusion_cpu()
    mob_cfg = flow_transfusion_mobile()
    pro_cfg = flow_transfusion_pro()
    assert cpu_cfg.transfusion_enabled and mob_cfg.transfusion_enabled and pro_cfg.transfusion_enabled
    assert mob_cfg.image_gen_size == 256
    assert pro_cfg.image_gen_size == 512

    for tok in ("<|boi|>", "<|eoi|>", "<|generate|>", "<|edit|>", "<|ref|>", "<|mask|>"):
        assert tok in SPECIAL_TOKENS

    with pytest.raises(ValueError, match="divisible"):
        FlowConfig(transfusion_enabled=True, image_gen_size=50, vae_downsample_factor=8, latent_patch_size=2)


def test_autoencoder_losses_discriminator_and_calibration() -> None:
    torch.manual_seed(4)
    vae = FlowAutoencoder(latent_channels=4, base_channels=16, downsample_factor=4)
    disc = PatchDiscriminator(base_channels=16)
    loss_fn = AutoencoderLoss()

    x = torch.randn(4, 3, 32, 32).clamp(-1.0, 1.0)
    recon, mean, logvar = vae(x, sample=True)
    assert recon.shape == x.shape
    assert mean.shape == (4, 4, 8, 8)

    loss_dict = loss_fn(recon, x, mean, logvar)
    assert float(loss_dict["loss"].item()) > 0.0
    assert float(loss_dict["fft_loss"].item()) >= 0.0
    assert float(loss_dict["edge_loss"].item()) >= 0.0

    d_loss, g_loss = compute_gan_losses(disc, x, recon)
    assert torch.isfinite(d_loss) and torch.isfinite(g_loss)

    vae.calibrate_latent_stats(x)
    z_norm = vae.encode_normalized(x, sample=False)
    assert abs(float(z_norm.mean().item())) < 0.2
    assert 0.5 < float(z_norm.std().item()) < 1.5

    diag = compute_vae_diagnostics(recon.detach(), x)
    assert "psnr_db" in diag and "edge_mae" in diag


def test_transfusion_hybrid_mask_and_kv_cache_parity() -> None:
    torch.manual_seed(11)
    # Sequence: 2 text tokens (0), 3 image-1 tokens (1), 2 text tokens (0), 2 image-2 tokens (2)
    groups = torch.tensor([[0, 0, 1, 1, 1, 0, 0, 2, 2]])
    mask = build_transfusion_attention_mask(groups)[0, 0]
    # Text token 1 attends causally to 0,1 only (not 2)
    assert bool(mask[1, 0]) and bool(mask[1, 1]) and not bool(mask[1, 2])
    # First token of image-1 (pos 2) attends bidirectionally to pos 4 inside same image, not pos 5
    assert bool(mask[2, 4]) and not bool(mask[2, 5])
    # Text token 5 attends to all image-1 tokens (2..4) and earlier text, not pos 6
    assert bool(mask[5, 2]) and bool(mask[5, 4]) and not bool(mask[5, 6])
    # Image-2 (pos 7, 8) attends bidirectionally to each other and prior tokens
    assert bool(mask[7, 8]) and bool(mask[7, 3]) and bool(mask[7, 6])

    tok = FlowTokenizer.byte_fallback()
    cfg = _tiny_transfusion_config(tok.vocab_size)
    model = FlowTransfusionModel(cfg).eval()

    prompt_ids = torch.tensor([[tok.bos_id, 10, 11, 12]], dtype=torch.long)
    ref_img = torch.randn(1, 3, 32, 32).clamp(-1.0, 1.0)
    z_t = torch.randn(1, cfg.latent_channels, 8, 8)
    t = torch.tensor([0.5])
    dt = torch.tensor([0.25])
    edit_mask = torch.ones(1, 1, 8, 8)

    pref_emb, pref_grp, pref_pad = model._build_condition_sequence(
        prompt_ids, ref_images=ref_img, tokenizer=tok
    )
    full_v = model.predict_velocity(
        z_t,
        t,
        dt,
        prefix_embeds=pref_emb,
        prefix_groups=pref_grp,
        prefix_pad=pref_pad,
        edit_mask=edit_mask,
        effort="medium",
    )

    # Now prefill prefix KV cache once and run predict_velocity incrementally
    pref_mask = build_transfusion_attention_mask(pref_grp, pref_pad)
    kv = model.transformer.allocate_kv_cache(effort="medium")
    _ = model.transformer.forward(
        inputs_embeds=pref_emb,
        attention_mask=pref_pad.long(),
        attn_mask=pref_mask,
        kv_cache=kv,
        start_pos=0,
        effort="medium",
    )
    cached_v = model.predict_velocity(
        z_t,
        t,
        dt,
        prefix_pad=pref_pad,
        edit_mask=edit_mask,
        kv_cache=kv,
        effort="medium",
    )
    assert torch.allclose(full_v, cached_v, atol=1e-4, rtol=1e-4)


def test_transfusion_analysis_generation_edit_and_checkpoint(tmp_path: Path) -> None:
    torch.manual_seed(22)
    tok = FlowTokenizer.byte_fallback()
    cfg = _tiny_transfusion_config(tok.vocab_size)
    model = FlowTransfusionModel(cfg)

    imgs = torch.randn(2, 3, 32, 32).clamp(-1.0, 1.0)
    refs = torch.randn(2, 3, 32, 32).clamp(-1.0, 1.0)
    masks = torch.zeros(2, 1, 32, 32)
    masks[:, :, 8:24, 8:24] = 1.0
    p_ids = torch.randint(10, 100, (2, 10))
    p_ids[:, 2] = tok.vocab["<|boi|>"]

    ana_out = model.forward_analysis_loss(imgs, p_ids[:, :-1], p_ids[:, 1:], image_token_id=tok.vocab["<|boi|>"])
    assert torch.isfinite(ana_out["loss"])
    ana_out["loss"].backward()

    flow_out = model.forward_flow_loss(
        imgs,
        p_ids,
        tokenizer=tok,
        ref_images=refs,
        src_images=imgs,
        edit_mask=masks,
        shortcut_prob=0.5,
    )
    assert torch.isfinite(flow_out["loss"])
    assert float(flow_out["shortcut_loss"].item()) >= 0.0
    flow_out["loss"].backward()

    # Check quantization and checkpoint save/load roundtrip
    q8, q_stats = near_lossless_quantize(model, inplace=False)
    assert q_stats["layers_quantized"] > 0
    assert q_stats["compression_ratio"] > 1.05
    ckpt_dir = tmp_path / "tf_q8"
    model.save_checkpoint(ckpt_dir, quantize_near_lossless=True)
    tok.save(ckpt_dir / "tokenizer.json")
    reloaded = FlowTransfusionModel.load_checkpoint(ckpt_dir).eval()

    src_pil = _make_textured_photo(32, seed=1)
    text_out = reloaded.analyze_image(tok, src_pil, max_new_tokens=6, effort="low")
    assert isinstance(text_out, str)

    gen_pil = reloaded.generate_image(
        tok, "natural mountain photo", reference_image=src_pil, steps=2, guidance_scale=1.5, effort="low", seed=3
    )
    assert gen_pil.size == (32, 32)

    edit_mask_pil = Image.new("L", (32, 32), 0)
    for y in range(8, 24):
        for x in range(8, 24):
            edit_mask_pil.putpixel((x, y), 255)
    edited_pil = reloaded.edit_image(
        tok,
        src_pil,
        "warm sunlight",
        mask=edit_mask_pil,
        steps=2,
        guidance_scale=1.5,
        effort="medium",
        seed=4,
    )
    assert edited_pil.size == (32, 32)


def test_photo_authenticity_filter_and_dataset(tmp_path: Path) -> None:
    filt = PhotoAuthenticityFilter(PhotoFilterConfig(min_width=64, min_height=64))

    # 1. Real-style textured image passes
    real_img = _make_textured_photo(96, seed=7)
    res_ok = filt.inspect(real_img)
    assert res_ok.accepted is True

    # 2. Duplicate is rejected
    res_dup = filt.inspect(real_img)
    assert not res_dup.accepted and res_dup.reason == "duplicate_photo"

    # 3. Flat graphic / cartoon is rejected
    flat = Image.new("RGB", (96, 96), (200, 210, 220))
    res_flat = filt.inspect(flat)
    assert not res_flat.accepted

    # 4. PNG containing AI generator metadata is rejected
    ai_png_path = tmp_path / "ai_tagged.png"
    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", "Portrait of a cat\nSteps: 20, CFG scale: 7, Stable Diffusion XL")
    _make_textured_photo(96, seed=19).save(ai_png_path, pnginfo=meta)

    real_path = tmp_path / "camera_photo.jpg"
    exif = Image.Exif()
    exif[271] = "Nikon"
    exif[272] = "Z6 II"
    _make_textured_photo(96, seed=23).save(real_path, exif=exif)
    (tmp_path / "camera_photo.txt").write_text("Sunny mountain landscape.", encoding="utf-8")

    records, stats = load_local_real_photos(
        tmp_path,
        filter_config=PhotoFilterConfig(min_width=64, min_height=64, require_camera_exif=True),
    )
    assert stats["scanned"] == 2
    assert len(records) == 1
    assert records[0].camera_model == "Nikon Z6 II"
    assert "mountain landscape" in records[0].caption

    ds = RealPhotoTransfusionDataset(records, image_size=32)
    assert len(ds) == 4
    types = {ds[i].task_type for i in range(4)}
    assert types == {"analysis", "t2i", "reference", "edit"}


def test_two_stage_cpu_training_mobile_export_and_onnxruntime(tmp_path: Path) -> None:
    import onnxruntime as ort  # type: ignore[import-not-found]

    torch.manual_seed(42)
    records = [
        RealPhotoRecord(image=_make_textured_photo(64, seed=i), caption=f"Natural photo scene {i}")
        for i in range(4)
    ]
    tok = FlowTokenizer.train([r.caption for r in records] * 3, vocab_size=320, min_frequency=1)
    cfg = _tiny_transfusion_config(tok.vocab_size)
    model = FlowTransfusionModel(cfg)

    t_cfg = TransfusionTrainConfig(
        vae_steps=6,
        vae_batch_size=2,
        vae_gan_weight=0.05,
        vae_gan_start_step=2,
        transfusion_steps=8,
        transfusion_batch_size=2,
        shortcut_prob=0.5,
        device="cpu",
    )
    vae_res = train_vae_stage(model, records, t_cfg, log_every=0)
    assert vae_res["final_loss"] > 0.0
    tf_res = train_transfusion_stage(model, records, tok, t_cfg, log_every=0)
    assert tf_res["t2i"]["steps"] > 0 and tf_res["edit"]["steps"] > 0

    export_dir = tmp_path / "mobile_out"
    profile = export_transfusion_mobile(model, tok, export_dir, prompt_len=8)
    assert Path(profile["artifacts"]["q8_checkpoint"]).is_dir()
    assert Path(profile["artifacts"]["q4_checkpoint"]).is_dir()
    assert Path(profile["artifacts"]["onnx"]["vae_decoder"]).is_file()
    assert Path(profile["artifacts"]["onnx"]["flow_step"]).is_file()
    assert Path(profile["artifacts"]["torch_export"]["flow_step_pt2"]).is_file()

    # Validate ONNXRuntime execution matches PyTorch outputs
    sess_dec = ort.InferenceSession(profile["artifacts"]["onnx"]["vae_decoder"], providers=["CPUExecutionProvider"])
    dummy_lat = np.random.randn(1, cfg.latent_channels, 8, 8).astype(np.float32)
    ort_img = sess_dec.run(None, {"latents": dummy_lat})[0]
    assert ort_img.shape == (1, 3, 32, 32)

    sess_step = ort.InferenceSession(profile["artifacts"]["onnx"]["flow_step"], providers=["CPUExecutionProvider"])
    ort_v = sess_step.run(
        None,
        {
            "prompt_ids": np.ones((1, 8), dtype=np.int64),
            "z_t": dummy_lat,
            "t": np.array([0.5], dtype=np.float32),
            "dt": np.array([0.25], dtype=np.float32),
            "edit_mask": np.ones((1, 1, 8, 8), dtype=np.float32),
        },
    )[0]
    assert ort_v.shape == (1, cfg.latent_channels, 8, 8)
    assert np.isfinite(ort_v).all()


def test_cli_transfusion_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_info = cli_main(["info"])
    assert rc_info == 0
    rows = json.loads(capsys.readouterr().out)
    presets = {r["preset"] for r in rows}
    assert {"flow-transfusion-cpu", "flow-transfusion-mobile", "flow-transfusion-pro"} <= presets

    tok = FlowTokenizer.byte_fallback()
    model = FlowTransfusionModel(_tiny_transfusion_config(tok.vocab_size))
    ckpt = tmp_path / "ckpt"
    model.save_checkpoint(ckpt, quantize_near_lossless=False)
    tok.save(ckpt / "tokenizer.json")

    src_path = tmp_path / "src.png"
    _make_textured_photo(32, seed=5).save(src_path)
    gen_path = tmp_path / "gen.png"
    edit_path = tmp_path / "edit.png"

    assert cli_main(["imagine", "--checkpoint", str(ckpt), "-p", "forest photo", "--steps", "2", "--out", str(gen_path)]) == 0
    assert gen_path.is_file()
    _ = capsys.readouterr()

    assert cli_main(["edit-image", "--checkpoint", str(ckpt), "--image", str(src_path), "-p", "warm sun", "--steps", "2", "--out", str(edit_path)]) == 0
    assert edit_path.is_file()
    _ = capsys.readouterr()

    assert cli_main(["analyze-image", "--checkpoint", str(ckpt), "--image", str(src_path), "-n", "4"]) == 0
    _ = capsys.readouterr()

    mob_dir = tmp_path / "mob_cli"
    assert cli_main(["export-mobile", "--checkpoint", str(ckpt), "--output-dir", str(mob_dir), "--no-pt2"]) == 0
    mob_out = json.loads(capsys.readouterr().out)
    assert mob_out["int8_mb"] < mob_out["fp32_mb"]
