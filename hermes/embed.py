"""A tiny, dependency-free TF-IDF semantic ranker.

This is deliberately offline and model-free so the brain runs anywhere. It implements
the same `rank(query, docs)` contract a real embedding model would, so you can swap in
sentence-transformers / Ollama embeddings later without touching the rest of the code.
"""
from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _tfidf_vectors(docs: list[str]) -> tuple[list[Counter], dict[str, float]]:
    tfs = [Counter(tokenize(d)) for d in docs]
    df: Counter = Counter()
    for tf in tfs:
        df.update(tf.keys())
    n = max(len(docs), 1)
    idf = {term: math.log((1 + n) / (1 + c)) + 1 for term, c in df.items()}
    return tfs, idf


def _cosine(a: Counter, b: Counter, idf: dict[str, float]) -> float:
    common = set(a) & set(b)
    dot = sum(a[t] * idf.get(t, 0) * b[t] * idf.get(t, 0) for t in common)
    na = math.sqrt(sum((a[t] * idf.get(t, 0)) ** 2 for t in a))
    nb = math.sqrt(sum((b[t] * idf.get(t, 0)) ** 2 for t in b))
    return dot / (na * nb) if na and nb else 0.0


def rank(query: str, docs: list[str]) -> list[tuple[int, float]]:
    """Return (doc_index, score) sorted by relevance, highest first."""
    if not docs:
        return []
    tfs, idf = _tfidf_vectors(docs + [query])
    qv = tfs[-1]
    scored = [(i, _cosine(tfs[i], qv, idf)) for i in range(len(docs))]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored
