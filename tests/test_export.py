"""Tests for native GGUF v3 export of Llama-compatible FlowTransformer checkpoints."""

from __future__ import annotations

from pathlib import Path

import gguf
import pytest

from flow_ai.export import export_flow_to_gguf, validate_gguf_compatible
from flow_ai.model import FlowConfig, FlowTransformer, flow_mobile_llama, flow_tiny_dev
from flow_ai.training import FlowTokenizer


def test_validate_gguf_rejects_moe_and_loops() -> None:
    cfg = flow_tiny_dev(vocab_size=64)
    with pytest.raises(ValueError, match="moe_layers"):
        validate_gguf_compatible(cfg)


@pytest.mark.parametrize("quant_type", ["f16", "q8_0"])
def test_export_flow_to_gguf_reads_cleanly(tmp_path: Path, quant_type: str) -> None:
    tok = FlowTokenizer.train(
        ["Hello Flow-AI mobile assistant", "Testing GGUF export"] * 4,
        vocab_size=300,
        min_frequency=2,
    )
    cfg = FlowConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=128,
        qk_norm=False,
        attention_logit_softcap=None,
        final_logit_softcap=None,
        tie_word_embeddings=True,
        sliding_window=None,
        loop_count=1,
        moe_layers=(),
        mtp_steps=0,
    )
    model = FlowTransformer(cfg).eval()
    out_file = tmp_path / f"flow_{quant_type}.gguf"

    export_flow_to_gguf(model, tok, out_file, model_name="Flow-Test", quant_type=quant_type)
    assert out_file.exists() and out_file.stat().st_size > 1000

    reader = gguf.GGUFReader(str(out_file))
    tensor_names = {t.name for t in reader.tensors}
    assert "token_embd.weight" in tensor_names
    assert "output.weight" in tensor_names
    assert "blk.0.attn_q.weight" in tensor_names
    assert "blk.1.ffn_down.weight" in tensor_names

    arch_field = reader.get_field("general.architecture")
    assert arch_field is not None
    assert bytes(arch_field.parts[arch_field.data[0]]).decode("utf-8") == "llama"


def test_flow_mobile_llama_preset_is_gguf_compatible() -> None:
    cfg = flow_mobile_llama(vocab_size=4096)
    validate_gguf_compatible(cfg)
    assert cfg.d_model == 512
    assert cfg.n_layers == 12
