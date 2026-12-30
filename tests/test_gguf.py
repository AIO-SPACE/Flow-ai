"""Tests for Flow-AI GGUF v3 export, metadata reader, CLI commands, and GGUFBackend."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from flow_ai.cli import main as cli_main
from flow_ai.harness import (
    AgentConfig,
    FlowAgent,
    GGUFBackend,
    MathVerifier,
    find_llama_server,
)
from flow_ai.model import (
    FlowConfig,
    FlowTransformer,
    export_to_gguf,
    flow_gguf_compat,
    flow_tiny_dev,
    load_gguf_metadata,
    quantize_model,
    validate_gguf_export_config,
)
from flow_ai.training import FlowTokenizer


def test_validate_gguf_export_config_checks_compatibility() -> None:
    tiny = flow_tiny_dev(vocab_size=256)
    with pytest.raises(ValueError, match="not directly compatible"):
        validate_gguf_export_config(tiny)

    compat_qwen = flow_gguf_compat(vocab_size=300, d_model=64, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=128, qk_norm=True)
    assert validate_gguf_export_config(compat_qwen) == "qwen3"

    compat_llama = flow_gguf_compat(vocab_size=300, d_model=64, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=128, qk_norm=False)
    assert validate_gguf_export_config(compat_llama) == "llama"

    with pytest.raises(ValueError, match="requires config.qk_norm=False"):
        validate_gguf_export_config(compat_qwen, arch="llama")

    with_mtp = FlowConfig(
        vocab_size=300,
        d_model=64,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        d_ff=128,
        attention_logit_softcap=None,
        final_logit_softcap=None,
        mtp_steps=1,
    )
    with pytest.raises(ValueError, match="drop_mtp=True"):
        validate_gguf_export_config(with_mtp, drop_mtp=False)
    assert validate_gguf_export_config(with_mtp, drop_mtp=True) == "qwen3"


@pytest.mark.parametrize("qk_norm,expected_arch", [(True, "qwen3"), (False, "llama")])
@pytest.mark.parametrize("dtype", ["f32", "f16", "q8_0"])
def test_export_to_gguf_and_metadata_roundtrip(
    tmp_path: Path, qk_norm: bool, expected_arch: str, dtype: str
) -> None:
    torch.manual_seed(0)
    tok = FlowTokenizer.train(["Compute 12 * 14 = 168\nANSWER: 168"] * 5, vocab_size=320, min_frequency=2)
    cfg = flow_gguf_compat(
        vocab_size=tok.vocab_size + 16,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=128,
        qk_norm=qk_norm,
        tie_word_embeddings=False,
    )
    model = FlowTransformer(cfg).eval()
    out_file = tmp_path / f"model_{expected_arch}_{dtype}.gguf"
    summary = export_to_gguf(model, tok, out_file, quantize=dtype, model_name="TestFlow")

    assert out_file.is_file()
    assert summary["architecture"] == expected_arch
    assert summary["quantize"] == dtype

    parsed = load_gguf_metadata(out_file)
    meta = parsed["metadata"]
    assert parsed["version"] == 3
    assert meta["general.architecture"] == expected_arch
    assert meta["general.name"] == "TestFlow"
    assert meta[f"{expected_arch}.block_count"] == 2
    assert meta[f"{expected_arch}.embedding_length"] == 64
    assert len(meta["tokenizer.ggml.tokens"]) == cfg.vocab_size
    assert meta["tokenizer.ggml.tokens"][-1].startswith("<|unused_")

    tensor_map = {t["name"]: t for t in parsed["tensors"]}
    assert "token_embd.weight" in tensor_map
    assert "output.weight" in tensor_map
    assert "output_norm.weight" in tensor_map
    assert tensor_map["output_norm.weight"]["dtype"] == "F32"
    if dtype == "q8_0":
        assert tensor_map["blk.0.attn_q.weight"]["dtype"] == "Q8_0"

    if qk_norm:
        assert "blk.0.attn_q_norm.weight" in tensor_map
        assert "blk.0.attn_k_norm.weight" in tensor_map
    else:
        assert "blk.0.attn_q_norm.weight" not in tensor_map

    gguf_mod = pytest.importorskip("gguf")
    reader = gguf_mod.GGUFReader(str(out_file))
    assert reader.fields["general.architecture"].contents() == expected_arch


def test_export_quantized_model_and_cli_export(tmp_path: Path) -> None:
    torch.manual_seed(1)
    tok = FlowTokenizer.byte_fallback()
    cfg = flow_gguf_compat(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        d_ff=128,
        max_seq_len=64,
    )
    model = FlowTransformer(cfg).eval()
    q_model, _ = quantize_model(model, bits=8, group_size=32)

    out_q = tmp_path / "from_q8.gguf"
    summary = export_to_gguf(q_model, tok, out_q, quantize="q8_0")
    assert summary["file_size_bytes"] > 0
    meta = load_gguf_metadata(out_q)["metadata"]
    assert meta["tokenizer.ggml.merges"] == []

    ckpt_dir = tmp_path / "ckpt"
    model.save_checkpoint(ckpt_dir)
    tok.save(ckpt_dir / "tokenizer.json")
    cli_out = tmp_path / "cli_model.gguf"
    rc = cli_main(
        [
            "export-gguf",
            "--checkpoint",
            str(ckpt_dir),
            "--output",
            str(cli_out),
            "--dtype",
            "f16",
            "--name",
            "FlowCLI",
        ]
    )
    assert rc == 0
    assert cli_out.is_file()
    assert load_gguf_metadata(cli_out)["metadata"]["general.name"] == "FlowCLI"


@pytest.mark.parametrize("qk_norm", [True, False])
def test_gguf_backend_parity_with_llama_server(tmp_path: Path, qk_norm: bool) -> None:
    if find_llama_server() is None:
        pytest.skip("llama-server binary is not installed in this environment")

    torch.manual_seed(42)
    tok = FlowTokenizer.train(
        ["Compute 12 * 14 = 168\nANSWER: 168", "<|tool_call|>{\"name\": \"calculator\", \"argument\": \"12 * 14\"}<|/tool_call|>"] * 4,
        vocab_size=340,
        min_frequency=2,
    )
    cfg = flow_gguf_compat(
        vocab_size=tok.vocab_size,
        d_model=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=256,
        max_seq_len=128,
        qk_norm=qk_norm,
    )
    model = FlowTransformer(cfg).eval()

    prompt = "<|user|>Compute 12 * 14"
    pt_ids = tok.encode(prompt, add_bos=True, add_eos=False)
    with torch.no_grad():
        pt_gen = model.generate(torch.tensor([pt_ids]), max_new_tokens=6, temperature=0.0)
        assert isinstance(pt_gen, torch.Tensor)
        pt_next_ids = pt_gen[0, len(pt_ids) :].tolist()

    gguf_path = tmp_path / f"parity_{'qwen3' if qk_norm else 'llama'}.gguf"
    export_to_gguf(model, tok, gguf_path, quantize="f16")

    with GGUFBackend(gguf_path, ctx_size=128, threads=2) as backend:
        llama_ids = backend.tokenize(prompt, add_special=True)
        assert llama_ids == pt_ids
        res = backend.generate(prompt, max_tokens=6, temperature=0.0, n=1)[0]
        assert res.token_ids[:3] == pt_next_ids[:3]


def test_gguf_backend_end_to_end_agent_and_cli_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    if find_llama_server() is None:
        pytest.skip("llama-server binary is not installed in this environment")

    torch.manual_seed(7)
    tok = FlowTokenizer.byte_fallback()
    cfg = flow_gguf_compat(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        d_ff=128,
        max_seq_len=1024,
        qk_norm=True,
    )
    model = FlowTransformer(cfg).eval()
    gguf_path = tmp_path / "agent_test.gguf"
    export_to_gguf(model, tok, gguf_path, quantize="q8_0")

    with GGUFBackend(gguf_path, ctx_size=1024, threads=2) as backend:
        agent = FlowAgent(
            backend=backend,
            config=AgentConfig(max_refinements=0, use_memory=False, escalate_on_failure=False),
        )
        res = agent.solve("Compute 2+2", verifier=MathVerifier(), strategy="fast")
        assert isinstance(res.answer, str)

    rc = cli_main(["run", "--gguf", str(gguf_path), "-p", "Hello", "-n", "4", "--ctx-size", "1024", "--raw"])
    assert rc == 0
    captured = capsys.readouterr()
    assert isinstance(captured.out, str)


def test_flow_chat_template_gguf_roundtrip(tmp_path: Path) -> None:
    from flow_ai.training import SFTDataset, SFTExample

    chat_tmpl = (
        "{% for m in messages %}"
        "{{ '<|' + m['role'] + '|>\n' + m['content'] + '<|eos|>\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|assistant|>' }}{% endif %}"
    )
    tok = FlowTokenizer.train(
        ["Hello! How are you doing? Compute 12 + 34 = 46"] * 6,
        vocab_size=340,
        min_frequency=2,
        chat_template=chat_tmpl,
    )
    vocab_size = ((tok.vocab_size + 31) // 32) * 32
    cfg = flow_gguf_compat(
        vocab_size=vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        max_seq_len=512,
        qk_norm=True,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    model = FlowTransformer(cfg).eval()

    ds = SFTDataset([SFTExample(prompt="<|user|>\nHi<|eos|>\n<|assistant|>", response="Hello")], tok, max_seq_len=32)
    x, y = ds[0]
    out = model(x.unsqueeze(0), targets=y.unsqueeze(0))
    assert out.ce_loss is not None and torch.isfinite(out.ce_loss)
    assert torch.isfinite(out.logits).all()

    gguf_out = tmp_path / "flow_chat_export.gguf"
    export_to_gguf(model, tok, gguf_out, quantize="q8_0")
    meta = load_gguf_metadata(gguf_out)["metadata"]
    assert meta["general.architecture"] == "qwen3"
    assert meta["qwen3.context_length"] == 512
    assert meta["tokenizer.chat_template"] == chat_tmpl
    assert meta["tokenizer.ggml.unk_token_id"] == tok.unk_id
