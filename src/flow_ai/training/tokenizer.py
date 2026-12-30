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
    "<|image|>",
    "<|audio|>",
    "<|boi|>",
    "<|eoi|>",
    "<|generate|>",
    "<|edit|>",
    "<|ref|>",
    "<|mask|>",
    "<|effort_low|>",
    "<|effort_medium|>",
    "<|effort_high|>",
)

# GPT-4-like pre-tokenization pattern without requiring external `regex` package
_SPLIT_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)
_SINGLE_DIGIT_SPLIT_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+|[0-9]| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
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
        *,
        bos_token: str | None = "<|bos|>",
        eos_token: str | None = "<|eos|>",
        pad_token: str | None = "<|pad|>",
        unk_token: str | None = "<|unk|>",
        control_tokens: Iterable[str] | None = None,
        single_digit_split: bool = False,
        tokenizer_pre: str = "gpt-2",
        add_bos_token: bool = True,
        chat_template: str | None = None,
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
        if self.special_tokens:
            self._special_regex: re.Pattern[str] | None = re.compile(
                "(" + "|".join(re.escape(tok) for tok in sorted(self.special_tokens, key=len, reverse=True)) + ")"
            )
        else:
            self._special_regex = None
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

        self.single_digit_split = bool(single_digit_split)
        self._split_pattern = (
            _SINGLE_DIGIT_SPLIT_PATTERN if self.single_digit_split else _SPLIT_PATTERN
        )
        self.tokenizer_pre = tokenizer_pre
        self.add_bos_token = bool(add_bos_token)
        self.chat_template = chat_template

        self.bos_token = bos_token if (bos_token and bos_token in self.vocab) else None
        self.eos_token = eos_token if (eos_token and eos_token in self.vocab) else None
        self.pad_token = pad_token if (pad_token and pad_token in self.vocab) else None
        self.unk_token = unk_token if (unk_token and unk_token in self.vocab) else None

        fallback_id = (
            self.vocab[self.eos_token]
            if self.eos_token is not None
            else self.vocab[self.bos_token]
            if self.bos_token is not None
            else 0
        )
        self.eos_id = self.vocab[self.eos_token] if self.eos_token is not None else fallback_id
        self.bos_id = self.vocab[self.bos_token] if self.bos_token is not None else fallback_id
        self.pad_id = self.vocab[self.pad_token] if self.pad_token is not None else self.eos_id
        self.unk_id = self.vocab[self.unk_token] if self.unk_token is not None else self.eos_id

        if control_tokens is not None:
            self.control_tokens = set(control_tokens)
        else:
            self.control_tokens = {
                tok
                for tok in (self.pad_token, self.bos_token, self.eos_token)
                if tok is not None
            }

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def byte_fallback(cls) -> FlowTokenizer:
        """Create a ready-to-use byte-level tokenizer (256 bytes + special tokens) with zero training."""
        return cls()

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 1024,
        min_frequency: int = 2,
        special_tokens: Iterable[str] = SPECIAL_TOKENS,
        *,
        single_digit_split: bool = False,
        chat_template: str | None = None,
    ) -> FlowTokenizer:
        """Train byte-level BPE merges over an iterable of texts."""
        tokenizer = cls(
            special_tokens=special_tokens,
            single_digit_split=single_digit_split,
            tokenizer_pre="qwen2" if single_digit_split else "gpt-2",
            chat_template=chat_template,
        )
        base_size = tokenizer.vocab_size
        if vocab_size <= base_size:
            return tokenizer

        word_freqs: Counter[tuple[str, ...]] = Counter()
        for text in texts:
            chunks = tokenizer._special_regex.split(text) if tokenizer._special_regex else [text]
            for chunk in chunks:
                if not chunk or chunk in tokenizer.special_set:
                    continue
                for piece in tokenizer._split_pattern.findall(chunk):
                    encoded = tuple(_BYTE_TO_CHAR[b] for b in piece.encode("utf-8"))
                    if encoded:
                        word_freqs[encoded] += 1

        merges: list[tuple[str, str]] = []
        vocab = dict(tokenizer.vocab)
        num_merges = vocab_size - base_size

        for _ in range(num_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for word, freq in word_freqs.items():
                if len(word) < 2:
                    continue
                for i in range(len(word) - 1):
                    pair_counts[(word[i], word[i + 1])] += freq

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

        return cls(
            vocab=vocab,
            merges=merges,
            special_tokens=special_tokens,
            single_digit_split=single_digit_split,
            tokenizer_pre="qwen2" if single_digit_split else "gpt-2",
            chat_template=chat_template,
        )

    @classmethod
    def from_hf_tokenizer_json(
        cls,
        tokenizer_json_path: str | Path,
        tokenizer_config_path: str | Path | None = None,
        *,
        tokenizer_pre: str | None = None,
    ) -> FlowTokenizer:
        """Load a HuggingFace byte-level BPE ``tokenizer.json`` (e.g., SmolLM2, Qwen2)."""
        payload = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
        model_data = payload.get("model", {})
        if model_data.get("type", "BPE") != "BPE":
            raise ValueError(f"Only HuggingFace BPE tokenizers are supported, got {model_data.get('type')!r}.")

        vocab: dict[str, int] = {str(k): int(v) for k, v in model_data["vocab"].items()}
        added_tokens = payload.get("added_tokens", [])
        special_tokens: list[str] = []
        control_tokens: set[str] = set()
        for entry in added_tokens:
            content = str(entry["content"])
            tid = int(entry["id"])
            if content not in vocab:
                vocab[content] = tid
            if content not in special_tokens:
                special_tokens.append(content)
            if entry.get("special", False):
                control_tokens.add(content)

        raw_merges = model_data.get("merges", [])
        merges: list[tuple[str, str]] = []
        for item in raw_merges:
            if isinstance(item, str):
                parts = item.split(" ", 1)
                if len(parts) == 2:
                    merges.append((parts[0], parts[1]))
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                merges.append((str(item[0]), str(item[1])))

        pre_tok = payload.get("pre_tokenizer") or {}
        pre_json_str = json.dumps(pre_tok)
        has_qwen_digit_regex = "\\\\p{N}" in pre_json_str or "\\p{N}" in pre_json_str
        has_individual_digits = '"individual_digits": true' in pre_json_str
        single_digit_split = has_individual_digits or has_qwen_digit_regex

        bos_token: str | None = None
        eos_token: str | None = None
        pad_token: str | None = None
        unk_token: str | None = None
        chat_template: str | None = None
        add_bos_token = True

        if tokenizer_config_path is not None and Path(tokenizer_config_path).is_file():
            cfg = json.loads(Path(tokenizer_config_path).read_text(encoding="utf-8"))

            def _tok_name(val: object) -> str | None:
                if isinstance(val, dict):
                    return str(val.get("content", "")) or None
                return str(val) if isinstance(val, str) and val else None

            bos_token = _tok_name(cfg.get("bos_token"))
            eos_token = _tok_name(cfg.get("eos_token"))
            pad_token = _tok_name(cfg.get("pad_token"))
            unk_token = _tok_name(cfg.get("unk_token"))
            tmpl = cfg.get("chat_template")
            if isinstance(tmpl, str) and tmpl:
                chat_template = tmpl
            if "add_bos_token" in cfg:
                add_bos_token = bool(cfg["add_bos_token"])
            elif "<|im_start|>" in vocab:
                add_bos_token = False

        if bos_token is None and "<|im_start|>" in vocab:
            bos_token = "<|im_start|>"
            add_bos_token = False
        if eos_token is None and "<|im_end|>" in vocab:
            eos_token = "<|im_end|>"
        if pad_token is None:
            pad_token = eos_token

        resolved_pre = tokenizer_pre
        if resolved_pre is None:
            if "<|im_start|>" in vocab and has_individual_digits:
                resolved_pre = "smollm"
            elif single_digit_split:
                resolved_pre = "qwen2"
            else:
                resolved_pre = "gpt-2"

        return cls(
            vocab=vocab,
            merges=merges,
            special_tokens=special_tokens or SPECIAL_TOKENS,
            bos_token=bos_token,
            eos_token=eos_token,
            pad_token=pad_token,
            unk_token=unk_token,
            control_tokens=control_tokens,
            single_digit_split=single_digit_split,
            tokenizer_pre=resolved_pre,
            add_bos_token=add_bos_token,
            chat_template=chat_template,
        )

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
        chunks = self._special_regex.split(text) if self._special_regex else [text]
        for chunk in chunks:
            if not chunk:
                continue
            if chunk in self.special_set:
                ids.append(self.vocab[chunk])
                continue
            for piece in self._split_pattern.findall(chunk):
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
            "bos_token": self.bos_token,
            "eos_token": self.eos_token,
            "pad_token": self.pad_token,
            "unk_token": self.unk_token,
            "control_tokens": sorted(self.control_tokens),
            "single_digit_split": self.single_digit_split,
            "tokenizer_pre": self.tokenizer_pre,
            "add_bos_token": self.add_bos_token,
            "chat_template": self.chat_template,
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
            bos_token=payload.get("bos_token", "<|bos|>"),
            eos_token=payload.get("eos_token", "<|eos|>"),
            pad_token=payload.get("pad_token", "<|pad|>"),
            unk_token=payload.get("unk_token", "<|unk|>"),
            control_tokens=payload.get("control_tokens"),
            single_digit_split=bool(payload.get("single_digit_split", False)),
            tokenizer_pre=str(payload.get("tokenizer_pre", "gpt-2")),
            add_bos_token=bool(payload.get("add_bos_token", True)),
            chat_template=payload.get("chat_template"),
        )
