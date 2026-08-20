from __future__ import annotations

import gzip
import hashlib
import heapq
import json
import math
import os
import re
import threading
from collections import Counter, OrderedDict
from pathlib import Path

# FAISS and PyTorch bundle separate OpenMP runtimes on macOS. Restricting them
# to one worker prevents the native barrier crash without affecting the small
# per-language FAISS searches used by this application.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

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

    def __init__(
        self,
        chunks: list[Chunk],
        model_name: str = "intfloat/multilingual-e5-small",
        *,
        use_ml: bool = True,
        preload_reranker: bool = False,
        embedding_cache_dir: Path | None = None,
        reranker_device: str | None = None,
    ):
        self.chunks = chunks
        self.model_name = model_name
        self.use_ml = use_ml
        self.reranker_device = reranker_device or os.environ.get("RERANKER_DEVICE") or None
        self._encoder = None
        self._reranker = None
        self._reranker_unavailable = False
        self._reranker_lock = threading.Lock()
        self._search_cache: OrderedDict[
            tuple[str, str, int, int], tuple[RetrievedChunk, ...]
        ] = OrderedDict()
        texts = [f"passage: {chunk.text}" for chunk in chunks]
        self.embeddings = self._load_or_encode(texts, embedding_cache_dir)
        language_indices: dict[str, list[int]] = {}
        for index, chunk in enumerate(chunks):
            language_indices.setdefault(chunk.language, []).append(index)
        self.language_indices = {
            language: np.asarray(indices, dtype=np.int64)
            for language, indices in language_indices.items()
        }
        self._faiss_by_language = self._build_faiss_indexes()
        self.document_lengths = np.zeros(len(chunks), dtype=np.int32)
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for index, chunk in enumerate(chunks):
            tokens = _tokens(chunk.text)
            self.document_lengths[index] = len(tokens)
            frequencies = Counter(tokens)
            for token, count in frequencies.items():
                self.postings.setdefault(token, []).append((index, count))
        self.document_frequency = Counter(
            {token: len(entries) for token, entries in self.postings.items()}
        )
        self.average_length = float(self.document_lengths.mean()) if len(chunks) else 0.0
        if preload_reranker:
            # The embedding matrix may come from cache, so explicitly load the
            # query encoder now instead of charging the first request for it.
            self._encode(["query: warmup"])
            self._load_reranker()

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
        cache_key = (_cache_text(query), language, top_k, candidates)
        if cached := self._search_cache.get(cache_key):
            self._search_cache.move_to_end(cache_key)
            return list(cached)
        query_vector = self._encode([f"query: {query}"])[0]
        pool_size = max(candidates * 3, 30)
        search_languages = self._search_languages(language)
        dense_order, dense_scores = self._dense_candidates(
            query_vector, language, search_languages, pool_size, candidates
        )
        sparse_order, sparse_scores = self._bm25_candidates(
            query, language, search_languages, pool_size, candidates
        )
        rrf: dict[int, float] = Counter()
        for order in (dense_order, sparse_order):
            for rank, index in enumerate(order):
                language_boost = 0.015 if self.chunks[index].language == language else 0.0
                rrf[index] += 1.0 / (60 + rank + 1) + language_boost
        fused = sorted(rrf, key=rrf.get, reverse=True)[:candidates]
        rerank_scores = self._rerank(query, [self.chunks[i].text for i in fused])
        results = [
            RetrievedChunk(
                **self.chunks[index].model_dump(),
                dense_score=dense_scores.get(index, -1.0),
                sparse_score=sparse_scores.get(index, 0.0),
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
        final = (same_language + fallback)[:top_k]
        self._search_cache[cache_key] = tuple(final)
        self._search_cache.move_to_end(cache_key)
        if len(self._search_cache) > 128:
            self._search_cache.popitem(last=False)
        return final

    def _encode(self, texts: list[str]) -> np.ndarray:
        if not self.use_ml:
            return hash_encode(texts)
        try:
            if self._encoder is None:
                from sentence_transformers import SentenceTransformer

                self._encoder = SentenceTransformer(self.model_name)
            return np.asarray(
                self._encoder.encode(
                    texts,
                    batch_size=32,
                    normalize_embeddings=True,
                    show_progress_bar=len(texts) > 1000,
                ),
                dtype=np.float32,
            )
        except (ImportError, OSError, RuntimeError):
            return hash_encode(texts)

    def _load_or_encode(self, texts: list[str], cache_dir: Path | None) -> np.ndarray:
        if cache_dir is None or not self.use_ml:
            return self._encode(texts)
        digest = hashlib.sha256(self.model_name.encode())
        for chunk in self.chunks:
            digest.update(chunk.id.encode())
            digest.update(chunk.text.encode())
        cache_path = cache_dir / f"embeddings-{digest.hexdigest()[:16]}.npy"
        if cache_path.exists():
            cached = np.load(cache_path, mmap_mode="r")
            if cached.shape[0] == len(texts):
                return np.asarray(cached)
        embeddings = self._encode(texts)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_cache = cache_path.with_suffix(".tmp.npy")
        # Normalized retrieval vectors retain adequate cosine precision in
        # float16 while halving cache and repository size. FAISS receives a
        # contiguous float32 view when each language index is constructed.
        np.save(temporary_cache, embeddings.astype(np.float16))
        temporary_cache.replace(cache_path)
        return embeddings

    def share_inference_models(self, other: HybridRetriever) -> None:
        """Reuse encoder/reranker weights across primary and fallback indexes."""
        self._encoder = other._encoder
        self._reranker = other._reranker
        self._reranker_unavailable = other._reranker_unavailable

    def _build_faiss_indexes(self) -> dict[str, object]:
        try:
            import faiss

            indexes = {}
            for language, global_indices in self.language_indices.items():
                index = faiss.IndexFlatIP(self.embeddings.shape[1])
                index.add(
                    np.ascontiguousarray(self.embeddings[global_indices], dtype=np.float32)
                )
                indexes[language] = index
            return indexes
        except ImportError:
            return {}

    def _search_languages(self, language: str) -> list[str]:
        primary = language if language in self.language_indices else "en"
        languages = [primary]
        if primary != "en" and "en" in self.language_indices:
            languages.append("en")
        return languages

    def _dense_candidates(
        self,
        query_vector: np.ndarray,
        requested_language: str,
        search_languages: list[str],
        pool_size: int,
        fallback_size: int,
    ) -> tuple[list[int], dict[int, float]]:
        ranked: list[int] = []
        score_map: dict[int, float] = {}
        for language in search_languages:
            global_indices = self.language_indices[language]
            limit = pool_size if language == requested_language else max(fallback_size, 5)
            limit = min(limit, len(global_indices))
            if not limit:
                continue
            faiss_index = self._faiss_by_language.get(language)
            if faiss_index is not None:
                scores, local_indices = faiss_index.search(query_vector.reshape(1, -1), limit)
                pairs = [
                    (int(global_indices[local_index]), float(score))
                    for local_index, score in zip(local_indices[0], scores[0], strict=True)
                    if local_index >= 0
                ]
            else:
                scores = self.embeddings[global_indices] @ query_vector
                local_indices = _top_indices(scores, limit)
                pairs = [
                    (int(global_indices[local_index]), float(scores[local_index]))
                    for local_index in local_indices
                ]
            ranked.extend(index for index, _ in pairs)
            score_map.update(pairs)
        return ranked, score_map

    def _bm25_candidates(
        self,
        query: str,
        requested_language: str,
        search_languages: list[str],
        pool_size: int,
        fallback_size: int,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> tuple[list[int], dict[int, float]]:
        allowed = set(search_languages)
        scores: dict[int, float] = Counter()
        document_count = len(self.chunks)
        for token in set(_tokens(query)):
            entries = self.postings.get(token)
            if not entries:
                continue
            frequency = self.document_frequency[token]
            idf = math.log(1 + (document_count - frequency + 0.5) / (frequency + 0.5))
            for index, count in entries:
                if self.chunks[index].language not in allowed:
                    continue
                length_normalization = (
                    1 - b
                    + b * float(self.document_lengths[index]) / max(1, self.average_length)
                )
                scores[index] += idf * count * (k1 + 1) / (count + k1 * length_normalization)
        primary = {
            index: score
            for index, score in scores.items()
            if self.chunks[index].language == requested_language
        }
        fallback = {
            index: score
            for index, score in scores.items()
            if self.chunks[index].language != requested_language
        }
        ranked = heapq.nlargest(pool_size, primary, key=primary.get)
        ranked.extend(heapq.nlargest(max(fallback_size, 5), fallback, key=fallback.get))
        return ranked, {index: float(score) for index, score in scores.items()}

    def _rerank(self, query: str, texts: list[str]) -> list[float]:
        if self.use_ml:
            self._load_reranker()
        if self._reranker is not None:
            try:
                scores = self._predict_reranker_fixed(
                    [(query, text) for text in texts]
                )
                return [float(1 / (1 + math.exp(-score))) for score in scores]
            except (OSError, RuntimeError, ValueError):
                self._reranker_unavailable = True
                self._reranker = None
        query_tokens = set(_tokens(query))
        return [
            len(query_tokens & set(_tokens(text))) / max(1, len(query_tokens)) for text in texts
        ]

    def _predict_reranker_fixed(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Run fixed 10x256 batches to avoid repeated MPS graph compilation."""
        import torch

        if self._reranker is None or not pairs:
            return []
        batch_size = 10
        scores: list[float] = []
        model = self._reranker.model
        tokenizer = self._reranker.tokenizer
        device = next(model.parameters()).device
        for offset in range(0, len(pairs), batch_size):
            batch = pairs[offset : offset + batch_size]
            real_size = len(batch)
            if real_size < batch_size:
                batch = batch + [batch[-1]] * (batch_size - real_size)
            questions, passages = zip(*batch, strict=True)
            features = tokenizer(
                list(questions),
                list(passages),
                padding="max_length",
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            features = {name: value.to(device) for name, value in features.items()}
            with torch.inference_mode():
                logits = model(**features).logits.reshape(-1)
            scores.extend(logits[:real_size].detach().float().cpu().tolist())
        return scores

    def _load_reranker(self) -> None:
        if self._reranker is not None or self._reranker_unavailable or not self.use_ml:
            return
        with self._reranker_lock:
            if self._reranker is not None or self._reranker_unavailable:
                return
            try:
                from sentence_transformers import CrossEncoder

                self._reranker = CrossEncoder(
                    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
                    max_length=256,
                    device=self.reranker_device,
                )
                # Compile the same batch shape used by live searches during
                # startup, rather than making the first user pay that cost.
                warmup_passage = " ".join(
                    ["A grounded multilingual passage used to warm the reranking model."] * 28
                )
                self._predict_reranker_fixed(
                    [("What is the definition of this concept?", warmup_passage)] * 10
                )
            except (ImportError, OSError, RuntimeError, ValueError):
                self._reranker_unavailable = True
                self._reranker = None

def load_corpus(path: Path) -> list[Chunk]:
    if not path.exists():
        raise FileNotFoundError(f"Corpus not found: {path}")
    if path.suffix == ".gz":
        with gzip.open(path, mode="rt", encoding="utf-8") as handle:
            return [Chunk(**json.loads(line)) for line in handle if line.strip()]
    with path.open(mode="r", encoding="utf-8") as handle:
        return [Chunk(**json.loads(line)) for line in handle if line.strip()]


def _top_indices(scores: np.ndarray, limit: int) -> list[int]:
    if limit >= len(scores):
        return np.argsort(-scores).tolist()
    partition = np.argpartition(scores, -limit)[-limit:]
    return partition[np.argsort(-scores[partition])].tolist()


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[\w\u0900-\u0D7F]+", text.casefold(), re.UNICODE)
        if len(token) > 2 and token not in STOPWORDS
    ]


def _cache_text(text: str) -> str:
    return " ".join(re.findall(r"[\w\u0900-\u0D7F]+", text.casefold(), re.UNICODE))
