"""Lightweight keyword retrieval over reference/policy documents.

A deliberately simple TF-IDF-ish retriever (stdlib only, no vector DB) so the
repo runs anywhere. It pulls the most relevant snippets from the reference
corpus (e.g. lending policy, industry notes) and injects them into the prompt
so the memo can cite policy rather than hallucinate it.

The interface (`retrieve`) mirrors what a production vector store would expose,
so swapping in FAISS/Pinecone/Azure AI Search later is a drop-in change.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass


_TOKEN = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass
class Chunk:
    source: str
    text: str


class ReferenceRetriever:
    """In-memory keyword retriever over a folder of .md/.txt reference docs."""

    def __init__(self, chunks: list[Chunk]):
        self._chunks = chunks
        self._doc_tokens = [_tokenize(c.text) for c in chunks]
        self._df = self._compute_df(self._doc_tokens)
        self._n = max(len(chunks), 1)

    @classmethod
    def from_folder(cls, folder: str, chunk_chars: int = 700) -> "ReferenceRetriever":
        chunks: list[Chunk] = []
        if not os.path.isdir(folder):
            return cls(chunks)
        for fname in sorted(os.listdir(folder)):
            if not fname.endswith((".md", ".txt")):
                continue
            path = os.path.join(folder, fname)
            with open(path, "r", encoding="utf-8") as fh:
                content = fh.read()
            for piece in _split(content, chunk_chars):
                chunks.append(Chunk(source=fname, text=piece))
        return cls(chunks)

    @staticmethod
    def _compute_df(doc_tokens: list[list[str]]) -> Counter:
        df: Counter = Counter()
        for toks in doc_tokens:
            for tok in set(toks):
                df[tok] += 1
        return df

    def _score(self, query_tokens: list[str], doc_tokens: list[str]) -> float:
        if not doc_tokens:
            return 0.0
        tf = Counter(doc_tokens)
        score = 0.0
        for qt in set(query_tokens):
            if qt not in tf:
                continue
            idf = math.log((self._n + 1) / (self._df.get(qt, 0) + 1)) + 1
            score += (tf[qt] / len(doc_tokens)) * idf
        return score

    def retrieve(self, query: str, k: int = 3) -> list[Chunk]:
        if not self._chunks:
            return []
        q = _tokenize(query)
        scored = [
            (self._score(q, toks), chunk)
            for toks, chunk in zip(self._doc_tokens, self._chunks)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [chunk for score, chunk in scored[:k] if score > 0]


def _split(text: str, chunk_chars: int) -> list[str]:
    """Split on blank lines, then greedily pack into ~chunk_chars windows."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: list[str] = []
    buf = ""
    for p in paras:
        if len(buf) + len(p) + 2 > chunk_chars and buf:
            chunks.append(buf.strip())
            buf = p
        else:
            buf = f"{buf}\n\n{p}" if buf else p
    if buf.strip():
        chunks.append(buf.strip())
    return chunks
