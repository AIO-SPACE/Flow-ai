"""Episodic, semantic, and reflexion memory with hybrid BM25 + dense vector retrieval."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _hash_ngram_embed(text: str, dim: int = 256) -> list[float]:
    """Deterministic lightweight char 3-gram feature hashing vector (zero dependencies)."""
    vec = [0.0] * dim
    normed = f" {text.lower().strip()} "
    if len(normed) < 3:
        return vec
    for i in range(len(normed) - 2):
        gram = normed[i : i + 3].encode("utf-8")
        digest = hashlib.blake2b(gram, digest_size=8).digest()
        idx = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0.0:
        vec = [v / norm for v in vec]
    return vec


def _cosine_sim(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class MemoryEntry:
    id: int
    kind: str  # "episode" or "lesson"
    query: str
    answer: str
    lesson: str
    tags: list[str]
    success: bool
    score: float
    created_at: float
    retrieval_score: float = 0.0


class HybridMemoryStore:
    """Persistent SQLite episodic + reflexion store using BM25 + dense RRF hybrid retrieval."""

    def __init__(
        self,
        db_path: str = ":memory:",
        embed_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self.db_path = db_path
        self.embed_fn = embed_fn or _hash_ngram_embed
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                query TEXT NOT NULL,
                answer TEXT NOT NULL,
                lesson TEXT NOT NULL,
                tags_json TEXT NOT NULL,
                success INTEGER NOT NULL,
                score REAL NOT NULL,
                embedding_json TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def add_episode(
        self,
        query: str,
        answer: str,
        success: bool = True,
        score: float = 1.0,
        lesson: str = "",
        tags: Sequence[str] | None = None,
    ) -> int:
        return self._insert(
            kind="episode",
            query=query,
            answer=answer,
            lesson=lesson,
            tags=list(tags or []),
            success=success,
            score=score,
        )

    def add_reflexion_lesson(
        self,
        query: str,
        lesson: str,
        failed_answer: str = "",
        tags: Sequence[str] | None = None,
    ) -> int:
        return self._insert(
            kind="lesson",
            query=query,
            answer=failed_answer,
            lesson=lesson,
            tags=list(tags or []),
            success=False,
            score=0.0,
        )

    def _insert(
        self,
        kind: str,
        query: str,
        answer: str,
        lesson: str,
        tags: list[str],
        success: bool,
        score: float,
    ) -> int:
        text_for_embed = f"{query}\n{lesson}\n{' '.join(tags)}".strip()
        emb = self.embed_fn(text_for_embed)
        cur = self.conn.execute(
            """
            INSERT INTO memories (kind, query, answer, lesson, tags_json, success, score, embedding_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                kind,
                query,
                answer,
                lesson,
                json.dumps(tags),
                1 if success else 0,
                float(score),
                json.dumps(emb),
                time.time(),
            ),
        )
        self.conn.commit()
        assert cur.lastrowid is not None
        return int(cur.lastrowid)

    def count(self, kind: str | None = None) -> int:
        if kind is None:
            row = self.conn.execute("SELECT COUNT(*) FROM memories").fetchone()
        else:
            row = self.conn.execute("SELECT COUNT(*) FROM memories WHERE kind = ?", (kind,)).fetchone()
        return int(row[0]) if row else 0

    def search(
        self,
        query: str,
        k: int = 3,
        kind: str | None = None,
        min_score: float = 0.0,
    ) -> list[MemoryEntry]:
        if kind is None:
            rows = self.conn.execute(
                "SELECT id, kind, query, answer, lesson, tags_json, success, score, embedding_json, created_at FROM memories"
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT id, kind, query, answer, lesson, tags_json, success, score, embedding_json, created_at FROM memories WHERE kind = ?",
                (kind,),
            ).fetchall()

        if not rows:
            return []

        q_tokens = _tokenize(query)
        q_emb = self.embed_fn(query)

        # Build BM25 corpus statistics
        docs_tokens = [_tokenize(f"{r[2]} {r[4]} {' '.join(json.loads(r[5]))}") for r in rows]
        n_docs = len(docs_tokens)
        avg_dl = sum(len(dt) for dt in docs_tokens) / max(1, n_docs)
        df: Counter[str] = Counter()
        for dt in docs_tokens:
            for tok in set(dt):
                df[tok] += 1

        k1 = 1.5
        b = 0.75
        bm25_scores: list[float] = []
        dense_scores: list[float] = []

        for r, dt in zip(rows, docs_tokens, strict=True):
            tf = Counter(dt)
            dl = max(1, len(dt))
            bm25 = 0.0
            for qt in q_tokens:
                if qt not in tf:
                    continue
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                freq = tf[qt]
                bm25 += idf * ((freq * (k1 + 1.0)) / (freq + k1 * (1.0 - b + b * (dl / avg_dl))))
            bm25_scores.append(bm25)
            emb = json.loads(r[8])
            dense_scores.append(_cosine_sim(q_emb, emb))

        # Reciprocal Rank Fusion (RRF) + raw similarity signal
        bm25_order = sorted(range(n_docs), key=lambda i: bm25_scores[i], reverse=True)
        dense_order = sorted(range(n_docs), key=lambda i: dense_scores[i], reverse=True)
        bm25_rank = {idx: rank for rank, idx in enumerate(bm25_order)}
        dense_rank = {idx: rank for rank, idx in enumerate(dense_order)}

        scored_entries: list[MemoryEntry] = []
        for idx, r in enumerate(rows):
            rrf = (1.0 / (20.0 + bm25_rank[idx])) + (1.0 / (20.0 + dense_rank[idx]))
            # Incorporate absolute lexical+semantic overlap so unrelated records rank low
            overlap_bonus = 0.3 * max(0.0, dense_scores[idx]) + 0.1 * min(1.0, bm25_scores[idx] / 5.0)
            quality_bonus = 0.05 if int(r[6]) == 1 else 0.0
            total = rrf + overlap_bonus + quality_bonus
            if total < min_score:
                continue
            scored_entries.append(
                MemoryEntry(
                    id=int(r[0]),
                    kind=str(r[1]),
                    query=str(r[2]),
                    answer=str(r[3]),
                    lesson=str(r[4]),
                    tags=list(json.loads(r[5])),
                    success=bool(r[6]),
                    score=float(r[7]),
                    created_at=float(r[9]),
                    retrieval_score=total,
                )
            )

        scored_entries.sort(key=lambda e: e.retrieval_score, reverse=True)
        return scored_entries[:k]

    def format_context(self, query: str, k_episodes: int = 2, k_lessons: int = 2) -> tuple[str, list[MemoryEntry]]:
        episodes = [
            e
            for e in self.search(query, k=k_episodes, kind="episode")
            if e.success
        ]
        lessons = self.search(query, k=k_lessons, kind="lesson")

        lines: list[str] = []
        if lessons:
            lines.append("Lessons from past mistakes (avoid repeating):")
            for les in lessons:
                lines.append(f"- On similar task '{les.query[:80]}': {les.lesson}")
        if episodes:
            lines.append("Relevant solved examples:")
            for ep in episodes:
                lines.append(f"- Q: {ep.query[:100]} => A: {ep.answer[:120]}")

        return "\n".join(lines), lessons + episodes
