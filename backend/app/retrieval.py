from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .chunking import hash_encode
from .schemas import Chunk, RetrievedChunk

STOPWORDS = {
    "the",
    "and",
    "for",
    "from",
    "that",
    "this",
    "with",
    "what",
    "when",
    "where",
    "which",
    "who",
    "how",
    "into",
    "does",
    "did",
    "was",
    "are",
    "has",
    "have",
    "can",
    "today",
}


class HybridRetriever:
    """Dense + BM25 + RRF retriever with optional cross-encoder reranking."""

    def __init__(self, chunks: list[Chunk], model_name: str = "intfloat/multilingual-e5-small"):
        self.chunks = chunks
        self.model_name = model_name
        self._encoder = None
        self._reranker = None
        self.embeddings = self._encode([f"passage: {chunk.text}" for chunk in chunks])
        self._faiss = self._build_faiss(self.embeddings)
        self.documents = [_tokens(chunk.text) for chunk in chunks]
        self.document_frequency = Counter(
            token for doc in map(set, self.documents) for token in doc
        )
        self.average_length = sum(map(len, self.documents)) / max(1, len(self.documents))

    @classmethod
    def from_jsonl(cls, path: Path) -> HybridRetriever:
        chunks = [
            Chunk.model_validate_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line
        ]
        return cls(chunks)

    def search(
        self, query: str, language: str, top_k: int = 5, candidates: int = 10
    ) -> list[RetrievedChunk]:
        if not self.chunks:
            return []
        query_vector = self._encode([f"query: {query}"])[0]
        if self._faiss is not None:
            scores, indices = self._faiss.search(query_vector.reshape(1, -1), len(self.chunks))
            dense = np.full(len(self.chunks), -1.0, dtype=np.float32)
            dense[indices[0]] = scores[0]
        else:
            dense = self.embeddings @ query_vector
        sparse = np.array([self._bm25(query, index) for index in range(len(self.chunks))])
        dense_order = np.argsort(-dense)
        sparse_order = np.argsort(-sparse)
        rrf: dict[int, float] = Counter()
        for order in (dense_order, sparse_order):
            for rank, index in enumerate(order[: max(candidates * 3, 30)]):
                language_boost = 0.015 if self.chunks[int(index)].language == language else 0.0
                rrf[int(index)] += 1.0 / (60 + rank + 1) + language_boost
        fused = sorted(rrf, key=rrf.get, reverse=True)[:candidates]
        rerank_scores = self._rerank(query, [self.chunks[i].text for i in fused])
        results = [
            RetrievedChunk(
                **self.chunks[index].model_dump(),
                dense_score=float(dense[index]),
                sparse_score=float(sparse[index]),
                fused_score=float(rrf[index]),
                rerank_score=float(rerank_scores[position]),
                language_match=self.chunks[index].language == language,
            )
            for position, index in enumerate(fused)
        ]
        results.sort(
            key=lambda chunk: (chunk.language_match, chunk.rerank_score, chunk.fused_score),
            reverse=True,
        )
        same_language = [result for result in results if result.language_match]
        fallback = [result for result in results if not result.language_match]
        return (same_language + fallback)[:top_k]

    def _encode(self, texts: list[str]) -> np.ndarray:
        try:
            if self._encoder is None:
                from sentence_transformers import SentenceTransformer

                self._encoder = SentenceTransformer(self.model_name)
            return np.asarray(
                self._encoder.encode(texts, normalize_embeddings=True), dtype=np.float32
            )
        except (ImportError, OSError):
            return hash_encode(texts)

    @staticmethod
    def _build_faiss(embeddings: np.ndarray):
        try:
            import faiss

            index = faiss.IndexFlatIP(embeddings.shape[1])
            index.add(np.ascontiguousarray(embeddings, dtype=np.float32))
            return index
        except ImportError:
            return None

    def _rerank(self, query: str, texts: list[str]) -> list[float]:
        try:
            if self._reranker is None:
                from sentence_transformers import CrossEncoder

                self._reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
            scores = self._reranker.predict([(query, text) for text in texts])
            return [float(1 / (1 + math.exp(-score))) for score in scores]
        except (ImportError, OSError):
            query_tokens = set(_tokens(query))
            return [
                len(query_tokens & set(_tokens(text))) / max(1, len(query_tokens)) for text in texts
            ]

    def _bm25(self, query: str, index: int, k1: float = 1.5, b: float = 0.75) -> float:
        doc = self.documents[index]
        frequencies = Counter(doc)
        score = 0.0
        for token in _tokens(query):
            count = frequencies[token]
            if not count:
                continue
            n = self.document_frequency[token]
            idf = math.log(1 + (len(self.documents) - n + 0.5) / (n + 0.5))
            score += (
                idf
                * count
                * (k1 + 1)
                / (count + k1 * (1 - b + b * len(doc) / max(1, self.average_length)))
            )
        return score


def load_corpus(path: Path) -> list[Chunk]:
    if not path.exists():
        raise FileNotFoundError(f"Corpus not found: {path}")
    return [
        Chunk(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line
    ]


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[\w\u0900-\u0D7F]+", text.casefold(), re.UNICODE)
        if len(token) > 2 and token not in STOPWORDS
    ]
