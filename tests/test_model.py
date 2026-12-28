"""Tests for FlowTransformer, recurrent depth, GQA KV-cache, MoE, MTP speculation, and quantization."""

from __future__ import annotations

import pytest
import torch

from flow_ai.model import (
    FlowConfig,
    FlowTransformer,
    QuantizedLinear,
    flow_1b,
    flow_tiny_dev,
    model_size_bytes,
    quantize_model,
)


def test_recurrent_depth_and_kv_cache_equivalence() -> None:
    torch.manual_seed(0)
    cfg = flow_tiny_dev(vocab_size=128)
    model = FlowTransformer(cfg).eval()
    counts = model.count_parameters()
    assert counts["effective_depth"] > counts["unique_layers"]
    assert counts["active_params_per_token"] < counts["total_params"]

    ids = torch.randint(0, cfg.vocab_size, (1, 10))
    full_out = model(ids)

    # Incremental KV-cache decode must match full parallel pass logits within floating-point tolerance
    cache = model.allocate_kv_cache()
    _ = model(ids[:, :7], kv_cache=cache, start_pos=0)
    step_out = model(ids[:, 7:10], kv_cache=cache, start_pos=7)

    assert torch.allclose(full_out.logits[:, 7:10, :], step_out.logits, atol=1e-4, rtol=1e-4)


def test_moe_aux_free_balancing_and_mtp_loss() -> None:
    torch.manual_seed(1)
    cfg = FlowConfig(
        vocab_size=64,
        d_model=64,
        n_layers=3,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=32,
        moe_layers=(1,),
        n_routed_experts=4,
        n_shared_experts=1,
        n_activated_experts=2,
        moe_intermediate_size=64,
        mtp_steps=2,
    )
    model = FlowTransformer(cfg).train()
    x = torch.randint(0, 64, (2, 12))
    y = torch.randint(0, 64, (2, 12))
    y[0, :3] = -100  # ensure masked prompt targets do not break MTP embedding lookup

    bias_before = model.layers[1].ffn.expert_bias.clone()
    out = model(x, targets=y, mtp_weight=0.3)
    assert out.loss is not None
    assert out.ce_loss is not None
    assert out.mtp_loss is not None
    assert float(out.mtp_loss.item()) > 0.0

    out.loss.backward()
    bias_after = model.layers[1].ffn.expert_bias
    assert not torch.equal(bias_before, bias_after)


def test_speculative_decoding_matches_greedy() -> None:
    torch.manual_seed(2)
    cfg = flow_tiny_dev(vocab_size=64)
    model = FlowTransformer(cfg).eval()
    prompt = torch.randint(0, 64, (1, 6))

    greedy = model.generate(prompt, max_new_tokens=10, temperature=0.0)
    spec, stats = model.speculative_generate(prompt, max_new_tokens=10)
    assert isinstance(greedy, torch.Tensor)
    assert torch.equal(greedy, spec)
    assert stats["draft_tokens"] > 0


@pytest.mark.parametrize("bits", [8, 4])
def test_quantized_linear_and_model_compression(bits: int) -> None:
    torch.manual_seed(3)
    lin = torch.nn.Linear(128, 64, bias=True)
    x = torch.randn(4, 128)
    ref = lin(x)

    qlin = QuantizedLinear.from_linear(lin, bits=bits, group_size=32)
    out = qlin(x)
    rel_err = (ref - out).norm() / ref.norm().clamp(min=1e-6)
    tol = 0.02 if bits == 8 else 0.16
    assert float(rel_err.item()) < tol

    cfg = flow_tiny_dev(vocab_size=128)
    model = FlowTransformer(cfg).eval()
    raw_bytes = model_size_bytes(model)
    q_model, stats = quantize_model(model, bits=bits, group_size=32)
    assert stats["layers_quantized"] > 0
    assert model_size_bytes(q_model) < raw_bytes
    assert stats["compression_ratio"] > 1.2

    inp = torch.randint(0, 128, (1, 8))
    logits_fp = model(inp).logits
    logits_q = q_model(inp).logits
    assert logits_fp.shape == logits_q.shape


def test_gradient_checkpointing_and_flow_1b_preset() -> None:
    cfg_1b = flow_1b()
    assert cfg_1b.d_model == 1536
    assert cfg_1b.n_layers == 24
    assert cfg_1b.use_gradient_checkpointing is True

    cfg = flow_tiny_dev(vocab_size=64)
    cfg.use_gradient_checkpointing = True
    model = FlowTransformer(cfg).train()
    x = torch.randint(0, 64, (2, 10))
    y = torch.randint(0, 64, (2, 10))
    out = model(x, targets=y)
    assert out.loss is not None
    out.loss.backward()
    assert model.embed_tokens.weight.grad is not None
