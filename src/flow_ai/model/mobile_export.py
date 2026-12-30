"""Mobile export pipeline (INT8/INT4 Flow-AI checkpoints, ONNX, ExecuTorch / torch.export) for phones."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from flow_ai.model.quantize import model_size_bytes, near_lossless_quantize, quantize_model
from flow_ai.model.transfusion import FlowTransfusionModel, build_transfusion_attention_mask


class _VAEEncoderModule(nn.Module):
    def __init__(self, model: FlowTransfusionModel) -> None:
        super().__init__()
        self.vae = model.vae

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vae.encode_normalized(pixel_values, sample=False)


class _VAEDecoderModule(nn.Module):
    def __init__(self, model: FlowTransfusionModel) -> None:
        super().__init__()
        self.vae = model.vae

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.vae.decode_normalized(latents)


class _FlowDenoiseStepModule(nn.Module):
    """Export-friendly single Rectified-Flow / Shortcut denoising step module for mobile apps."""

    def __init__(self, model: FlowTransfusionModel) -> None:
        super().__init__()
        self.transformer = model.transformer
        self.time_embed = model.time_embed
        self.image_adapter = model.image_adapter
        self.embed_tokens = model.transformer.embed_tokens

    def forward(
        self,
        prompt_ids: torch.Tensor,
        z_t: torch.Tensor,
        t: torch.Tensor,
        dt: torch.Tensor,
        edit_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz = prompt_ids.shape[0]
        device = prompt_ids.device

        p_embeds = self.embed_tokens(prompt_ids)
        p_groups = torch.zeros_like(prompt_ids)

        t_emb, shift_in, scale_in, shift_out, scale_out = self.time_embed(t, dt)
        img_tokens, h_p, w_p = self.image_adapter.patchify(
            z_t.to(p_embeds.dtype),
            mask=edit_mask.to(p_embeds.dtype),
            t_emb=t_emb,
            shift_in=shift_in,
            scale_in=scale_in,
        )
        n_img = img_tokens.shape[1]
        full_embeds = torch.cat([p_embeds, img_tokens], dim=1)
        img_groups = torch.ones((bsz, n_img), dtype=torch.long, device=device)
        full_groups = torch.cat([p_groups, img_groups], dim=1)
        full_mask = build_transfusion_attention_mask(full_groups)

        out = self.transformer.forward(
            inputs_embeds=full_embeds,
            attn_mask=full_mask,
        )
        assert out.hidden_states is not None
        img_hidden = out.hidden_states[:, -n_img:, :]
        return self.image_adapter.unpatchify(
            img_hidden,
            h_p,
            w_p,
            shift_out=shift_out,
            scale_out=scale_out,
        )


def _onnx_export(
    module: nn.Module,
    args: tuple[torch.Tensor, ...],
    output_path: Path,
    *,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None = None,
) -> Path:
    module.eval()
    # Warm up caches (such as RoPE buffers) prior to export
    with torch.no_grad():
        _ = module(*args)

    export_kwargs: dict[str, Any] = {
        "input_names": input_names,
        "output_names": output_names,
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if dynamic_axes:
        export_kwargs["dynamic_axes"] = dynamic_axes

    # Prefer legacy TorchScript ONNX exporter when available for broad mobile runtime compatibility
    try:
        torch.onnx.export(module, args, str(output_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(module, args, str(output_path), **export_kwargs)
    return output_path


def _quantize_onnx_int8(src_onnx: Path, dst_onnx: Path) -> bool:
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore[import-not-found]
    except Exception:
        return False
    try:
        quantize_dynamic(str(src_onnx), str(dst_onnx), weight_type=QuantType.QUInt8)
        return dst_onnx.is_file()
    except Exception:
        return False


def export_transfusion_mobile(
    model: FlowTransfusionModel,
    tokenizer: Any,
    output_dir: str | Path,
    *,
    export_onnx: bool = True,
    quantize_onnx: bool = True,
    export_pt2: bool = True,
    prompt_len: int = 24,
) -> dict[str, Any]:
    """Export a FlowTransfusionModel bundle for phone & edge deployment.

    Produces:
    - Flow-AI INT8 near-lossless & INT4 quantized checkpoints
    - ``tokenizer.json``
    - Mobile ONNX graphs (``vae_encoder.onnx``, ``vae_decoder.onnx``, ``flow_step.onnx``) + INT8 quantized ONNX
    - PyTorch ``torch.export`` ``.pt2`` (and ExecuTorch ``.pte`` if ``executorch`` is installed)
    - ``mobile_profile.json`` with footprint and CPU latency benchmarks
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_model = model.to("cpu").eval()

    fp_bytes = model_size_bytes(cpu_model)
    q8_dir = out_dir / "flow_q8"
    cpu_model.save_checkpoint(q8_dir, quantize_near_lossless=True)
    tokenizer.save(q8_dir / "tokenizer.json")
    tokenizer.save(out_dir / "tokenizer.json")

    q8_model, q8_stats = near_lossless_quantize(cpu_model, inplace=False)
    q4_model, q4_stats = quantize_model(
        cpu_model,
        bits=4,
        group_size=32,
        skip_modules=("lm_head", "router", "embed_tokens", "vae", "time_embed", "image_adapter.out_proj", "norm"),
        inplace=False,
    )
    q4_dir = out_dir / "flow_q4"
    q4_dir.mkdir(parents=True, exist_ok=True)
    cpu_model.config.save_json(q4_dir / "config.json")
    torch.save({"model_state_dict": q4_model.state_dict()}, q4_dir / "model.pt")
    tokenizer.save(q4_dir / "tokenizer.json")

    img_size = cpu_model.config.image_gen_size
    lat_size = cpu_model.latent_size
    lat_ch = cpu_model.config.latent_channels

    dummy_img = torch.randn(1, 3, img_size, img_size)
    dummy_lat = torch.randn(1, lat_ch, lat_size, lat_size)
    dummy_ids = torch.ones((1, prompt_len), dtype=torch.long)
    dummy_t = torch.tensor([0.5], dtype=torch.float32)
    dummy_dt = torch.tensor([0.25], dtype=torch.float32)
    dummy_mask = torch.ones((1, 1, lat_size, lat_size), dtype=torch.float32)

    vae_enc = _VAEEncoderModule(cpu_model).eval()
    vae_dec = _VAEDecoderModule(cpu_model).eval()
    flow_step = _FlowDenoiseStepModule(cpu_model).eval()

    artifacts: dict[str, Any] = {
        "q8_checkpoint": str(q8_dir),
        "q4_checkpoint": str(q4_dir),
        "onnx": {},
        "torch_export": {},
    }

    if export_onnx:
        try:
            import onnx  # type: ignore[import-not-found]  # noqa: F401

            enc_path = _onnx_export(
                vae_enc,
                (dummy_img,),
                out_dir / "vae_encoder.onnx",
                input_names=["pixel_values"],
                output_names=["latents"],
                dynamic_axes={"pixel_values": {0: "batch"}, "latents": {0: "batch"}},
            )
            dec_path = _onnx_export(
                vae_dec,
                (dummy_lat,),
                out_dir / "vae_decoder.onnx",
                input_names=["latents"],
                output_names=["pixel_values"],
                dynamic_axes={"latents": {0: "batch"}, "pixel_values": {0: "batch"}},
            )
            step_path = _onnx_export(
                flow_step,
                (dummy_ids, dummy_lat, dummy_t, dummy_dt, dummy_mask),
                out_dir / "flow_step.onnx",
                input_names=["prompt_ids", "z_t", "t", "dt", "edit_mask"],
                output_names=["velocity"],
                dynamic_axes={
                    "prompt_ids": {0: "batch", 1: "seq_len"},
                    "z_t": {0: "batch"},
                    "t": {0: "batch"},
                    "dt": {0: "batch"},
                    "edit_mask": {0: "batch"},
                    "velocity": {0: "batch"},
                },
            )
            artifacts["onnx"]["vae_encoder"] = str(enc_path)
            artifacts["onnx"]["vae_decoder"] = str(dec_path)
            artifacts["onnx"]["flow_step"] = str(step_path)

            if quantize_onnx:
                step_q8 = out_dir / "flow_step_int8.onnx"
                if _quantize_onnx_int8(step_path, step_q8):
                    artifacts["onnx"]["flow_step_int8"] = str(step_q8)
                dec_q8 = out_dir / "vae_decoder_int8.onnx"
                if _quantize_onnx_int8(dec_path, dec_q8):
                    artifacts["onnx"]["vae_decoder_int8"] = str(dec_q8)
        except Exception as exc:
            artifacts["onnx_error"] = str(exc)

    if export_pt2:
        try:
            ep_dec = torch.export.export(vae_dec, (dummy_lat,))
            dec_pt2 = out_dir / "vae_decoder.pt2"
            torch.export.save(ep_dec, str(dec_pt2))
            artifacts["torch_export"]["vae_decoder_pt2"] = str(dec_pt2)

            ep_step = torch.export.export(
                flow_step, (dummy_ids, dummy_lat, dummy_t, dummy_dt, dummy_mask)
            )
            step_pt2 = out_dir / "flow_step.pt2"
            torch.export.save(ep_step, str(step_pt2))
            artifacts["torch_export"]["flow_step_pt2"] = str(step_pt2)

            # Optional ExecuTorch .pte conversion when executorch is installed
            try:
                from executorch.exir import to_edge_transform_and_lower  # type: ignore[import-not-found]

                et_dec = to_edge_transform_and_lower(ep_dec).to_executorch()
                dec_pte = out_dir / "vae_decoder.pte"
                dec_pte.write_bytes(et_dec.buffer)
                et_step = to_edge_transform_and_lower(ep_step).to_executorch()
                step_pte = out_dir / "flow_step.pte"
                step_pte.write_bytes(et_step.buffer)
                artifacts["torch_export"]["vae_decoder_pte"] = str(dec_pte)
                artifacts["torch_export"]["flow_step_pte"] = str(step_pte)
            except ImportError:
                pass
        except Exception as exc:
            artifacts["torch_export_error"] = str(exc)

    # Benchmark single-step + decoder latency on CPU
    with torch.no_grad():
        t0 = time.perf_counter()
        _ = flow_step(dummy_ids, dummy_lat, dummy_t, dummy_dt, dummy_mask)
        step_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        _ = vae_dec(dummy_lat)
        dec_ms = (time.perf_counter() - t1) * 1000.0

    profile = {
        "counts": cpu_model.count_parameters(),
        "fp32_mb": round(fp_bytes / (1024 * 1024), 2),
        "int8_mb": round(q8_stats["after_mb"], 2),
        "int4_mb": round(q4_stats["after_mb"], 2),
        "compression_ratio_int8": q8_stats["compression_ratio"],
        "compression_ratio_int4": q4_stats["compression_ratio"],
        "cpu_single_step_ms": round(step_ms, 2),
        "cpu_vae_decode_ms": round(dec_ms, 2),
        "cpu_4step_total_ms": round(step_ms * 4.0 + dec_ms, 2),
        "artifacts": artifacts,
    }
    (out_dir / "mobile_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile
