import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List

from .cache import load_triplets, save_triplets
from .config import (TOP_K, MAX_GRAPH_HOPS, FAITHFULNESS_THRESHOLD,
                     MAX_CORRECTION_RETRIES, TFIDF_WEIGHT, BM25_WEIGHT)
from .ingestion import build_document_chunks
from .knowledge_graph import KnowledgeGraph
from .llm import LLMClient
from .retrieval import HybridRetriever


class SelfCorrectingGraphRAG:
    def __init__(self, llm=None):
        self.llm = llm or LLMClient()
        self.chunks: List[Dict] = []
        self.triplets: List[Dict] = load_triplets()
        self.graph = KnowledgeGraph(self.triplets)
        self.query_cache = {}
        self.retriever = HybridRetriever([], TFIDF_WEIGHT, BM25_WEIGHT)

    def upload_document(self, file_path: str) -> Dict:
        chunks = build_document_chunks(file_path)
        extracted = []
        for chunk in chunks:
            triplets = self.llm.extract_triplets(chunk["text"])
            for triplet in triplets:
                extracted.append({
                    **triplet,
                    "source": chunk["document"],
                    "page": chunk["page"],
                    "evidence": chunk["text"][:1000],
                    "chunk_id": chunk["chunk_id"],
                })
        self.chunks.extend(chunks)
        self.triplets.extend(extracted)
        self.graph = KnowledgeGraph(self.triplets)
        self.retriever = HybridRetriever(self.chunks, TFIDF_WEIGHT, BM25_WEIGHT)
        save_triplets(self.triplets)
        self.query_cache.clear()  # New documents invalidate verified answer cache.
        return {"document": Path(file_path).name, "chunks": len(chunks),
                "new_triplets": len(extracted), "total_triplets": len(self.triplets)}

    @staticmethod
    def _context_from_chunks(chunks: List[Dict]) -> str:
        return "\n\n".join(
            f"[Source: {c['document']}, page {c['page']}]\n{c['text']}"
            for c in chunks
        )

    @staticmethod
    def _triplet_context(triplets: List[Dict]) -> str:
        return "\n".join(
            f"({t['subject']}) --[{t['relation']}]--> ({t['object']})"
            f" [Source: {t.get('source', 'unknown')}, page {t.get('page', '?')}]"
            for t in triplets
        )

    @staticmethod
    def _split_claims(answer: str) -> List[str]:
        parts = re.split(r"(?<=[.!?])\s+|\n+", answer.strip())
        return [p.strip(" -•") for p in parts if len(p.strip(" -•")) > 12]

    def _retrieve(self, question: str):
        text_hits = self.retriever.search(question, TOP_K)
        entities = self.graph.find_entities(question)
        graph_hits = self.graph.bfs(entities, MAX_GRAPH_HOPS)
        text_context = self._context_from_chunks(text_hits)
        graph_context = self._triplet_context(graph_hits)
        context = "TEXT EVIDENCE:\n" + (text_context or "No text evidence found.")
        context += "\n\nKNOWLEDGE GRAPH EVIDENCE:\n" + (graph_context or "No graph evidence found.")
        return text_hits, graph_hits, context

    def ask(self, question: str) -> Dict:
        key = hashlib.sha256(question.strip().casefold().encode()).hexdigest()
        if key in self.query_cache:
            cached = dict(self.query_cache[key])
            cached["cached"] = True
            return cached
        if not self.chunks:
            raise RuntimeError("Upload at least one document before asking a question.")

        text_hits, graph_hits, context = self._retrieve(question)
        draft = self.llm.generate_answer(question, context)
        retries, feedback = 0, ""
        verification = []
        faithfulness = 0.0

        while True:
            claims = self._split_claims(draft)
            if not claims:
                verification = []
                faithfulness = 0.0
            else:
                verification = self.llm.verify_claims(claims, context)
                faithfulness = sum(v["supported"] for v in verification) / len(verification)
            if faithfulness >= FAITHFULNESS_THRESHOLD:
                final_answer = draft
                approved = True
                break
            if retries >= MAX_CORRECTION_RETRIES:
                supported_claims = [v["claim"] for v in verification if v["supported"]]
                final_answer = ("Verified information only:\n" + " ".join(supported_claims)
                                if supported_claims else
                                "Insufficient verified evidence to answer this question.")
                approved = False
                break
            unsupported = [v for v in verification if not v["supported"]]
            feedback = "Remove or correct unsupported claims: " + json.dumps(unsupported)
            draft = self.llm.generate_answer(question, context, feedback)
            retries += 1

        result = {
            "answer": final_answer,
            "approved": approved,
            "faithfulness": round(faithfulness, 4),
            "threshold": FAITHFULNESS_THRESHOLD,
            "retries": retries,
            "claims": verification,
            "text_sources": [{"document": c["document"], "page": c["page"],
                              "score": round(c["hybrid_score"], 4)} for c in text_hits],
            "graph_triplets": graph_hits,
            "cached": False,
        }
        self.query_cache[key] = result
        return result

    def standard_rag_answer(self, question: str) -> Dict:
        hits = self.retriever.search(question, TOP_K)
        context = self._context_from_chunks(hits)
        answer = self.llm.generate_answer(question, context)
        return {"answer": answer, "sources": hits}

    def audit_log(self, question: str, result: Dict) -> Dict:
        return {"question": question, **result,
                "triplets_in_graph": len(self.triplets),
                "documents_loaded": sorted({c["document"] for c in self.chunks})}
