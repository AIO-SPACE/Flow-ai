"""Lightweight, dependency-free Byte-Level BPE Tokenizer with reasoning/tool special tokens."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

SPECIAL_TOKENS: tuple[str, ...] = (
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|think|>",
    "<|/think|>",
    "<|tool_call|>",
    "<|tool_result|>",
    "<|verify|>",
    "<|answer|>",
)

# GPT-4-like pre-tokenization pattern without requiring external `regex` package
_SPLIT_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def _bytes_to_unicode() -> dict[int, str]:
    """Bijective mapping from raw byte [0..255] to printable Unicode characters."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


_BYTE_TO_CHAR = _bytes_to_unicode()
_CHAR_TO_BYTE = {v: k for k, v in _BYTE_TO_CHAR.items()}


class FlowTokenizer:
    """Trainable byte-level BPE tokenizer with special tokens for structured reasoning."""

    def __init__(
        self,
        vocab: dict[str, int] | None = None,
        merges: list[tuple[str, str]] | None = None,
        special_tokens: Iterable[str] = SPECIAL_TOKENS,
    ) -> None:
        self.special_tokens = list(special_tokens)
        self.special_set = set(self.special_tokens)

        if vocab is None:
            vocab = {}
            for tok in self.special_tokens:
                vocab[tok] = len(vocab)
            for b in range(256):
                ch = _BYTE_TO_CHAR[b]
                if ch not in vocab:
                    vocab[ch] = len(vocab)
        self.vocab: dict[str, int] = dict(vocab)
        self.id_to_token: dict[int, str] = {i: t for t, i in self.vocab.items()}
        self.merges: list[tuple[str, str]] = list(merges or [])
        self.merge_ranks: dict[tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }
        self._special_regex = re.compile(
            "(" + "|".join(re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)) + ")"
        )
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

        self.pad_id = self.vocab["<|pad|>"]
        self.bos_id = self.vocab["<|bos|>"]
        self.eos_id = self.vocab["<|eos|>"]
        self.unk_id = self.vocab["<|unk|>"]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def byte_fallback(cls) -> FlowTokenizer:
        """Create a ready-to-use byte-level tokenizer (vocab=269) with zero training."""
        return cls()

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 1024,
        min_frequency: int = 2,
        special_tokens: Iterable[str] = SPECIAL_TOKENS,
        keep_digits_single: bool = True,
    ) -> FlowTokenizer:
        """Train byte-level BPE merges over an iterable of texts."""
        tokenizer = cls(special_tokens=special_tokens)
        base_size = tokenizer.vocab_size
        if vocab_size <= base_size:
            return tokenizer

        word_freqs: Counter[tuple[str, ...]] = Counter()
        for text in texts:
            for chunk in tokenizer._special_regex.split(text):
                if not chunk or chunk in tokenizer.special_set:
                    continue
                for piece in _SPLIT_PATTERN.findall(chunk):
                    encoded = tuple(_BYTE_TO_CHAR[b] for b in piece.encode("utf-8"))
                    if encoded:
                        word_freqs[encoded] += 1

        merges: list[tuple[str, str]] = []
        vocab = dict(tokenizer.vocab)
        num_merges = vocab_size - base_size

        def _has_digit(tok: str) -> bool:
            return any("0" <= ch <= "9" for ch in tok)

        for _ in range(num_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for word, freq in word_freqs.items():
                if len(word) < 2:
                    continue
                for i in range(len(word) - 1):
                    pair = (word[i], word[i + 1])
                    if keep_digits_single and (_has_digit(pair[0]) or _has_digit(pair[1])):
                        continue
                    pair_counts[pair] += freq

            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < min_frequency:
                break

            merged_tok = best_pair[0] + best_pair[1]
            merges.append(best_pair)
            if merged_tok not in vocab:
                vocab[merged_tok] = len(vocab)

            new_word_freqs: Counter[tuple[str, ...]] = Counter()
            p0, p1 = best_pair
            for word, freq in word_freqs.items():
                if len(word) < 2:
                    new_word_freqs[word] += freq
                    continue
                merged_word: list[str] = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == p0 and word[i + 1] == p1:
                        merged_word.append(merged_tok)
                        i += 2
                    else:
                        merged_word.append(word[i])
                        i += 1
                new_word_freqs[tuple(merged_word)] += freq
            word_freqs = new_word_freqs

        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)

    def _bpe(self, piece_chars: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(piece_chars)
        if cached is not None:
            return cached
        word = list(piece_chars)
        if len(word) <= 1 or not self.merge_ranks:
            res = tuple(word)
            self._bpe_cache[piece_chars] = res
            return res

        while len(word) > 1:
            best_rank = None
            best_pair = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            p0, p1 = best_pair
            merged = p0 + p1
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == p0 and word[i + 1] == p1:
                    new_word.append(merged)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word

        res = tuple(word)
        if len(self._bpe_cache) < 50000:
            self._bpe_cache[piece_chars] = res
        return res

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        for chunk in self._special_regex.split(text):
            if not chunk:
                continue
            if chunk in self.special_set:
                ids.append(self.vocab[chunk])
                continue
            for piece in _SPLIT_PATTERN.findall(chunk):
                mapped = "".join(_BYTE_TO_CHAR[b] for b in piece.encode("utf-8"))
                for tok in self._bpe(mapped):
                    ids.append(self.vocab.get(tok, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        byte_buf = bytearray()
        parts: list[str] = []

        def _flush_bytes() -> None:
            if byte_buf:
                parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for idx in ids:
            tok = self.id_to_token.get(int(idx), "")
            if not tok:
                continue
            if tok in self.special_set:
                if skip_special_tokens:
                    continue
                _flush_bytes()
                parts.append(tok)
            else:
                for ch in tok:
                    b = _CHAR_TO_BYTE.get(ch)
                    if b is not None:
                        byte_buf.append(b)
                    else:
                        _flush_bytes()
                        parts.append(ch)
        _flush_bytes()
        return "".join(parts)

    def save(self, path: str | Path) -> None:
        payload = {
            "special_tokens": self.special_tokens,
            "vocab": self.vocab,
            "merges": [list(p) for p in self.merges],
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> FlowTokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [tuple(p) for p in payload.get("merges", [])]
        return cls(
            vocab=payload["vocab"],
            merges=[(a, b) for a, b in merges],
            special_tokens=payload.get("special_tokens", SPECIAL_TOKENS),
        )
