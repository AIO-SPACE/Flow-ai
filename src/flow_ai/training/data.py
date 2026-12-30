"""Datasets and curriculum data mixing for training Flow-AI models."""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from flow_ai.training.tokenizer import FlowTokenizer


class PackedReasoningDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Packs variable-length documents with EOS boundaries into fixed ``seq_len`` windows."""

    def __init__(
        self,
        texts: Iterable[str],
        tokenizer: FlowTokenizer,
        seq_len: int = 256,
    ) -> None:
        self.seq_len = seq_len
        stream: list[int] = []
        for text in texts:
            stream.extend(tokenizer.encode(text, add_bos=True, add_eos=True))

        # Ensure at least one chunk if corpus is smaller than seq_len + 1
        if len(stream) < seq_len + 1:
            pad_needed = (seq_len + 1) - len(stream)
            stream.extend([tokenizer.pad_id] * pad_needed)

        self.chunks: list[tuple[torch.Tensor, torch.Tensor]] = []
        pad_id = tokenizer.pad_id
        for start in range(0, len(stream) - seq_len, seq_len):
            x = torch.tensor(stream[start : start + seq_len], dtype=torch.long)
            y = torch.tensor(stream[start + 1 : start + seq_len + 1], dtype=torch.long)
            y = torch.where(y == pad_id, torch.full_like(y, -100), y)
            self.chunks.append((x, y))

    def __len__(self) -> int:
        return len(self.chunks)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.chunks[idx]


@dataclass
class SFTExample:
    """Supervised fine-tuning example separating prompt from target reasoning/answer."""

    prompt: str
    response: str


class SFTDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """SFT dataset that masks prompt tokens (-100) so training focuses purely on completions."""

    def __init__(
        self,
        examples: Sequence[SFTExample],
        tokenizer: FlowTokenizer,
        max_seq_len: int = 256,
        add_bos: bool | None = None,
    ) -> None:
        self.samples: list[tuple[torch.Tensor, torch.Tensor]] = []
        pad_id = tokenizer.pad_id
        use_bos = bool(getattr(tokenizer, "add_bos_token", True)) if add_bos is None else add_bos

        for ex in examples:
            prompt_ids = tokenizer.encode(ex.prompt, add_bos=use_bos, add_eos=False)
            resp_ids = tokenizer.encode(ex.response, add_bos=False, add_eos=True)
            full = (prompt_ids + resp_ids)[: max_seq_len + 1]
            if len(full) < 2:
                continue

            prompt_cutoff = min(len(prompt_ids), len(full) - 1)
            x_ids = full[:-1]
            y_ids = full[1:]

            # Mask prompt prediction tokens
            masked_y = [
                -100 if i < (prompt_cutoff - 1) else tok
                for i, tok in enumerate(y_ids)
            ]

            pad_len = max_seq_len - len(x_ids)
            if pad_len > 0:
                x_ids = x_ids + [pad_id] * pad_len
                masked_y = masked_y + [-100] * pad_len

            self.samples.append(
                (
                    torch.tensor(x_ids, dtype=torch.long),
                    torch.tensor(masked_y, dtype=torch.long),
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


class CurriculumMixer:
    """Dynamically shifts sampling ratios across curriculum stages (easy -> hard)."""

    def __init__(
        self,
        stages: dict[str, Sequence[SFTExample]],
        start_weights: dict[str, float],
        end_weights: dict[str, float],
        seed: int = 42,
    ) -> None:
        if set(stages.keys()) != set(start_weights.keys()) or set(stages.keys()) != set(
            end_weights.keys()
        ):
            raise ValueError("stages, start_weights, and end_weights must share identical keys.")
        self.stages = {k: list(v) for k, v in stages.items() if len(v) > 0}
        self.start_weights = start_weights
        self.end_weights = end_weights
        self.rng = random.Random(seed)

    def weights_at(self, progress: float) -> dict[str, float]:
        p = min(1.0, max(0.0, progress))
        raw = {
            k: (1.0 - p) * self.start_weights[k] + p * self.end_weights[k]
            for k in self.stages
        }
        total = sum(max(0.0, w) for w in raw.values())
        if total <= 0.0:
            n = len(raw)
            return {k: 1.0 / n for k in raw}
        return {k: max(0.0, w) / total for k, w in raw.items()}

    def sample_batch(self, batch_size: int, progress: float) -> list[SFTExample]:
        weights = self.weights_at(progress)
        keys = list(self.stages.keys())
        probs = [weights[k] for k in keys]
        chosen_buckets = self.rng.choices(keys, weights=probs, k=batch_size)
        return [self.rng.choice(self.stages[bucket]) for bucket in chosen_buckets]
