#!/usr/bin/env python3
"""
Shared retrieval layer: BM25 + FAISS hybrid search over TNPSC chunks.

This is provider-agnostic (no LLM calls) — it just loads the embeddings built
by embending.py and answers "which chunks are relevant to this query".
Used by both rag_system_claude.py and evaluate_claude.py.
"""

import os
import re
import json
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMBEDDINGS_FOLDER = "./embeddings"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def _tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Retriever:
    def __init__(self, chunk_size=512, embeddings_folder=EMBEDDINGS_FOLDER):
        folder = os.path.join(embeddings_folder, f"embeddings_{chunk_size}tokens")

        self.chunks = []
        with open(os.path.join(folder, "chunks_with_embeddings.jsonl"), encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                doc.pop("embedding", None)  # kept separately below as a numpy array
                self.chunks.append(doc)

        self.embeddings = np.load(os.path.join(folder, "embeddings.npy")).astype(np.float32)
        self.index = faiss.read_index(os.path.join(folder, "faiss_index.bin"))
        self.bm25 = BM25Okapi([_tokenize(c["text"]) for c in self.chunks])
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)

        sources = sorted(set(c["source_file"] for c in self.chunks))
        print(f"  Retriever loaded: {len(self.chunks)} chunks from {len(sources)} source PDFs")

    def _search_bm25(self, query, top_k):
        scores = self.bm25.get_scores(_tokenize(query))
        idx = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in idx]

    def _search_vector(self, query, top_k):
        q_emb = self.embedder.encode([query]).astype(np.float32)
        distances, idx = self.index.search(q_emb, top_k)
        return [(int(i), float(1.0 / (1.0 + d))) for i, d in zip(idx[0], distances[0]) if i != -1]

    @staticmethod
    def _normalize(scores: dict):
        if not scores:
            return scores
        vals = list(scores.values())
        lo, hi = min(vals), max(vals)
        if hi - lo < 1e-9:
            return {k: 1.0 for k in scores}
        return {k: (v - lo) / (hi - lo) for k, v in scores.items()}

    def _search_hybrid(self, query, top_k, bm25_weight=0.5, pool_size=20):
        bm25_norm = self._normalize(dict(self._search_bm25(query, pool_size)))
        vector_norm = self._normalize(dict(self._search_vector(query, pool_size)))

        combined = {
            i: bm25_weight * bm25_norm.get(i, 0.0) + (1 - bm25_weight) * vector_norm.get(i, 0.0)
            for i in set(bm25_norm) | set(vector_norm)
        }
        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return ranked

    def retrieve(self, query, method="hybrid", top_k=5):
        if method == "bm25":
            results = self._search_bm25(query, top_k)
        elif method == "vector":
            results = self._search_vector(query, top_k)
        elif method == "hybrid":
            results = self._search_hybrid(query, top_k)
        else:
            raise ValueError(f"Unknown method: {method}")

        return [{**self.chunks[i], "retrieval_score": score} for i, score in results]
