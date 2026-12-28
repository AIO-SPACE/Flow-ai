"""Tests for FlowTokenizer, datasets, distillation, GRPO RL, and FlowTrainer."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from flow_ai.model import FlowConfig, FlowTransformer
from flow_ai.training import (
    CurriculumMixer,
    DistillationLoss,
    FlowTokenizer,
    FlowTrainer,
    GRPOConfig,
    GRPOTrainer,
    HiddenStateProjector,
    PackedReasoningDataset,
    SFTDataset,
    SFTExample,
    TrainingConfig,
    collect_verified_traces,
    compute_grpo_advantages,
    grpo_loss,
    transfer_compatible_weights,
)


def test_tokenizer_bpe_roundtrip_and_persistence(tmp_path: Path) -> None:
    texts = [
        "<|user|>Compute 12 * 14<|assistant|><|think|>12*14=168<|/think|><|answer|>168",
        "<|user|>Compute 15 * 14<|assistant|><|think|>15*14=210<|/think|><|answer|>210",
    ] * 5
    tok = FlowTokenizer.train(texts, vocab_size=320, min_frequency=2)
    assert tok.vocab_size > 269

    sample = "<|user|>Compute 12 * 14 => π ✓<|answer|>168"
    ids = tok.encode(sample, add_bos=True, add_eos=True)
    decoded = tok.decode(ids, skip_special_tokens=False)
    assert "<|bos|>" in decoded and "<|eos|>" in decoded
    assert tok.decode(ids, skip_special_tokens=True) == "Compute 12 * 14 => π ✓168"

    save_path = tmp_path / "tokenizer.json"
    tok.save(save_path)
    loaded = FlowTokenizer.load(save_path)
    assert loaded.encode(sample) == tok.encode(sample)


def test_sft_masking_and_curriculum_mixer() -> None:
    tok = FlowTokenizer.byte_fallback()
    ex = SFTExample(prompt="Question: 2+2=", response="4")
    ds = SFTDataset([ex], tok, max_seq_len=32)
    x, y = ds[0]
    assert x.shape == (32,)
    assert (y == -100).sum().item() > 0
    assert (y != -100).sum().item() >= 1

    mixer = CurriculumMixer(
        stages={"easy": [ex], "hard": [SFTExample("hard", "ans")]},
        start_weights={"easy": 0.9, "hard": 0.1},
        end_weights={"easy": 0.2, "hard": 0.8},
    )
    w0 = mixer.weights_at(0.0)
    w1 = mixer.weights_at(1.0)
    assert w0["easy"] > w0["hard"]
    assert w1["hard"] > w1["easy"]


def test_distillation_losses_and_projector() -> None:
    torch.manual_seed(0)
    t_logits = torch.randn(2, 5, 32)
    s_logits = t_logits.clone()
    labels = torch.randint(0, 32, (2, 5))

    for mode in ("forward_kl", "reverse_kl", "jsd"):
        loss_fn = DistillationLoss(mode=mode, temperature=2.0, ce_weight=0.0)
        res = loss_fn(s_logits, t_logits, labels=labels)
        assert float(res["kd_loss"].item()) < 1e-5

        noisy = loss_fn(s_logits + 0.8 * torch.randn_like(s_logits), t_logits, labels=labels)
        assert float(noisy["kd_loss"].item()) > 1e-3

    proj = HiddenStateProjector(64, 128)
    align_loss = proj(torch.randn(2, 5, 64), torch.randn(2, 5, 128))
    assert float(align_loss.item()) > 0.0


def test_grpo_math_and_trainer_step() -> None:
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.5, 0.5, 0.5, 0.5])
    adv = compute_grpo_advantages(rewards, group_size=4)
    # First group has zero mean; second group is tied so advantages must be 0
    assert torch.isclose(adv[:4].mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(adv[4:], torch.zeros(4))

    lp = torch.tensor([[-1.0, -0.5, -0.2]])
    loss_same = grpo_loss(lp, lp, lp, torch.tensor([1.0]), torch.ones_like(lp))
    assert float(loss_same["kl_div"].item()) < 1e-6

    loss_shifted = grpo_loss(lp + 0.3, lp, lp, torch.tensor([1.0]), torch.ones_like(lp))
    assert float(loss_shifted["kl_div"].item()) > 0.0

    tok = FlowTokenizer.byte_fallback()
    cfg = FlowConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        d_ff=128,
        max_seq_len=64,
        tie_word_embeddings=False,
    )
    policy = FlowTransformer(cfg)
    ref = FlowTransformer(cfg)
    ref.load_state_dict(policy.state_dict())

    seen_completions: list[str] = []

    def tracking_reward(p: str, c: str) -> float:
        seen_completions.append(c)
        return 1.0 if "<|tool_call|>" in c else 0.0

    tool_id = tok.vocab["<|tool_call|>"]
    with torch.no_grad():
        policy.lm_head.weight[tool_id].add_(8.0)

    trainer = GRPOTrainer(
        policy=policy,
        ref_policy=ref,
        tokenizer=tok,
        reward_fn=tracking_reward,
        config=GRPOConfig(group_size=2, max_new_tokens=6, temperature=0.1, ppo_epochs=1),
    )
    stats = trainer.step(["2+2="])
    assert "mean_reward" in stats and "loss" in stats
    assert len(seen_completions) == 2
    assert any("<|tool_call|>" in c for c in seen_completions)

    verified = collect_verified_traces(policy, tok, ["2+2="], lambda p, c: True, n_samples=2, max_new_tokens=6)
    assert len(verified) >= 1


def test_trainer_reduces_loss_on_corpus() -> None:
    torch.manual_seed(7)
    docs = ["<|user|>1+1=<|assistant|>2"] * 16
    tok = FlowTokenizer.train(docs, vocab_size=300, min_frequency=2)
    ds = PackedReasoningDataset(docs, tok, seq_len=24)
    dl = DataLoader(ds, batch_size=4, shuffle=True)

    cfg = FlowConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=128, max_seq_len=32, mtp_steps=1)
    model = FlowTransformer(cfg)
    trainer = FlowTrainer(model, TrainingConfig(learning_rate=3e-3, warmup_steps=2, total_steps=20))

    eval_before = trainer.evaluate(dl)
    for _ in range(6):
        trainer.train_epoch(dl)
    eval_after = trainer.evaluate(dl)
    assert eval_after["eval_loss"] < eval_before["eval_loss"]


def test_continual_weight_transfer_and_atomic_digits() -> None:
    tok = FlowTokenizer.train(
        ["Hello Flow-AI calculate 12345 and 67890"] * 6,
        vocab_size=310,
        min_frequency=2,
        keep_digits_single=True,
    )
    # Digits must remain single-character tokens so numeric copying generalizes
    digit_ids = tok.encode("98340")
    assert len(digit_ids) == 5

    src_cfg = FlowConfig(vocab_size=269, d_model=64, n_layers=2, n_heads=2, n_kv_heads=1, d_ff=128, max_seq_len=64)
    dst_cfg = FlowConfig(vocab_size=tok.vocab_size, d_model=96, n_layers=3, n_heads=3, n_kv_heads=1, d_ff=192, max_seq_len=128)
    src = FlowTransformer(src_cfg)
    dst = FlowTransformer(dst_cfg)

    stats = transfer_compatible_weights(src, dst, src_vocab=FlowTokenizer.byte_fallback().vocab, dst_vocab=tok.vocab)
    assert stats["transferred_tensors"] > 0
    assert stats["transferred_tokens"] >= 269

