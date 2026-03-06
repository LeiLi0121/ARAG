"""
Retrieval module: Dense (FAISS + BGE), BM25, Hybrid, and Cross-encoder Reranker.
"""

import pickle
from pathlib import Path
from typing import List, Tuple

import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


# ── Data container ────────────────────────────────────────────────────────────

class Document:
    """Lightweight container for a retrieved passage."""

    def __init__(self, text: str, doc_id: str = "", metadata: dict = None):
        self.text = text
        self.doc_id = doc_id
        self.metadata = metadata or {}

    def __repr__(self) -> str:
        return f"Document(id={self.doc_id!r}, text={self.text[:80]!r}...)"


# ── Dense retriever ───────────────────────────────────────────────────────────

class DenseRetriever:
    """FAISS-backed dense retriever using a SentenceTransformer encoder."""

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model = SentenceTransformer(model_name, device=device)
        self.index: faiss.Index = None
        self.corpus: List[Document] = []

    def build_index(self, documents: List[Document]) -> None:
        self.corpus = documents
        texts = [doc.text for doc in documents]
        embeddings = self.model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
        ).astype(np.float32)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)   # cosine sim via inner product on L2-normalised vecs
        self.index.add(embeddings)

    def save(self, index_path: str, corpus_path: str) -> None:
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, index_path)
        with open(corpus_path, "wb") as f:
            pickle.dump(self.corpus, f)

    def load(self, index_path: str, corpus_path: str) -> None:
        self.index = faiss.read_index(index_path)
        with open(corpus_path, "rb") as f:
            self.corpus = pickle.load(f)

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[Document, float]]:
        q_emb = self.model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)
        scores, indices = self.index.search(q_emb, top_k)
        return [
            (self.corpus[idx], float(score))
            for idx, score in zip(indices[0], scores[0])
            if idx != -1
        ]


# ── BM25 retriever ────────────────────────────────────────────────────────────

class BM25Retriever:
    """BM25Okapi keyword retriever."""

    def __init__(self):
        self.bm25: BM25Okapi = None
        self.corpus: List[Document] = []

    def build_index(self, documents: List[Document]) -> None:
        self.corpus = documents
        tokenized = [doc.text.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized)

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "corpus": self.corpus}, f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.bm25 = data["bm25"]
        self.corpus = data["corpus"]

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[Document, float]]:
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.corpus[i], float(scores[i])) for i in top_indices]


# ── Hybrid retriever ──────────────────────────────────────────────────────────

class HybridRetriever:
    """
    Combines dense and BM25 scores via normalised weighted fusion.
    Both sub-retrievers must be loaded before calling retrieve().
    """

    def __init__(
        self,
        dense: DenseRetriever,
        bm25: BM25Retriever,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
    ):
        self.dense = dense
        self.bm25 = bm25
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight

    def retrieve(self, query: str, top_k: int = 10) -> List[Tuple[Document, float]]:
        dense_results = self.dense.retrieve(query, top_k=top_k)
        bm25_results = self.bm25.retrieve(query, top_k=top_k)

        scores: dict = {}   # doc_id → fused score
        doc_map: dict = {}  # doc_id → Document

        if dense_results:
            max_d = max(s for _, s in dense_results) + 1e-8
            for doc, s in dense_results:
                scores[doc.doc_id] = scores.get(doc.doc_id, 0.0) + self.dense_weight * (s / max_d)
                doc_map[doc.doc_id] = doc

        if bm25_results:
            max_b = max(s for _, s in bm25_results) + 1e-8
            for doc, s in bm25_results:
                scores[doc.doc_id] = scores.get(doc.doc_id, 0.0) + self.bm25_weight * (s / max_b)
                doc_map[doc.doc_id] = doc

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(doc_map[doc_id], score) for doc_id, score in ranked]


# ── Cross-encoder reranker ────────────────────────────────────────────────────

class Reranker:
    """Cross-encoder reranker (ms-marco-MiniLM-L-6-v2 by default)."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: List[Tuple[Document, float]],
        top_k: int = 3,
    ) -> List[Document]:
        if not candidates:
            return []
        pairs = [(query, doc.text) for doc, _ in candidates]
        scores = self.model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [doc for (doc, _), _ in ranked[:top_k]]
