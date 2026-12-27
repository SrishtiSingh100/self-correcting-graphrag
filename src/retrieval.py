import math
import re
from collections import Counter
from typing import List, Dict
import numpy as np


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


class HybridRetriever:
    """Lightweight TF-IDF cosine + pure-Python BM25 retriever."""
    def __init__(self, chunks: List[Dict], tfidf_weight=0.60, bm25_weight=0.40):
        self.chunks = chunks
        self.tfidf_weight = tfidf_weight
        self.bm25_weight = bm25_weight
        self.docs = [tokenize(c["text"]) for c in chunks]
        self.vocab = sorted({term for doc in self.docs for term in doc})
        self.term_index = {term: i for i, term in enumerate(self.vocab)}
        self.doc_vectors = self._build_tfidf()
        self.avgdl = sum(map(len, self.docs)) / max(1, len(self.docs))
        self.k1, self.b = 1.5, 0.75

    def _build_tfidf(self):
        n_docs = len(self.docs)
        if not n_docs or not self.vocab:
            return np.zeros((n_docs, 0), dtype=float)
        df = Counter(term for doc in self.docs for term in set(doc))
        idf = {term: math.log((1 + n_docs) / (1 + df[term])) + 1 for term in self.vocab}
        matrix = np.zeros((n_docs, len(self.vocab)), dtype=float)
        for row, doc in enumerate(self.docs):
            counts = Counter(doc)
            for term, count in counts.items():
                matrix[row, self.term_index[term]] = (1 + math.log(count)) * idf[term]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)

    def _cosine_scores(self, query):
        if not self.vocab:
            return np.zeros(len(self.docs))
        q_tokens = tokenize(query)
        counts = Counter(q_tokens)
        n_docs = len(self.docs)
        df = Counter(term for doc in self.docs for term in set(doc))
        q_vec = np.zeros(len(self.vocab), dtype=float)
        for term, count in counts.items():
            if term in self.term_index:
                idf = math.log((1 + n_docs) / (1 + df[term])) + 1
                q_vec[self.term_index[term]] = (1 + math.log(count)) * idf
        norm = np.linalg.norm(q_vec)
        if norm:
            q_vec /= norm
        return self.doc_vectors @ q_vec

    def _bm25_scores(self, query):
        q_terms = set(tokenize(query))
        n_docs = len(self.docs)
        scores = []
        doc_freq = Counter(term for doc in self.docs for term in set(doc))
        for doc in self.docs:
            counts = Counter(doc)
            score = 0.0
            for term in q_terms:
                tf = counts[term]
                if not tf:
                    continue
                idf = math.log(1 + (n_docs - doc_freq[term] + 0.5) /
                               (doc_freq[term] + 0.5))
                denominator = tf + self.k1 * (1 - self.b + self.b * len(doc) / max(self.avgdl, 1))
                score += idf * (tf * (self.k1 + 1)) / denominator
            scores.append(score)
        return np.asarray(scores, dtype=float)

    def search(self, query: str, top_k: int = 4) -> List[Dict]:
        if not self.chunks:
            return []
        cosine = self._cosine_scores(query)
        bm25 = self._bm25_scores(query)
        max_bm25 = float(bm25.max()) if len(bm25) else 0.0
        bm25_norm = bm25 / max_bm25 if max_bm25 > 0 else bm25
        combined = self.tfidf_weight * cosine + self.bm25_weight * bm25_norm
        indices = np.argsort(combined)[::-1][:top_k]
        results = []
        for index in indices:
            if combined[index] <= 0:
                continue
            results.append({**self.chunks[int(index)],
                            "cosine_score": float(cosine[index]),
                            "bm25_score": float(bm25[index]),
                            "hybrid_score": float(combined[index])})
        return results
