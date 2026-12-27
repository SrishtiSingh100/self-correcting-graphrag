<<<<<<< HEAD
# Self-Correcting GraphRAG

A compact, local-first demonstration of a GraphRAG pipeline combining document ingestion, LLM-based subject-relation-object extraction, an in-memory Knowledge Graph, TF-IDF cosine similarity, pure-Python BM25, bounded BFS traversal, answer generation, claim verification, and bounded self-correction.

## Project structure

```text
self_correcting_graphrag/
├── app.py
├── requirements.txt
├── .env.example
├── README.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── ingestion.py
│   ├── llm.py
│   ├── knowledge_graph.py
│   ├── retrieval.py
│   ├── cache.py
│   ├── pipeline.py
│   └── evaluate.py
├── data/processed/triplet_cache.json
└── outputs/
```

## Setup

1. Install Python 3.10+ (Python 3.11 or 3.12 is a practical choice for package compatibility).
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy `.env.example` to `.env` and add your Groq API key and a model identifier currently available to your Groq account.
5. Run the application:

   ```bash
   streamlit run app.py
   ```

## Important model note

The default model string in `src/config.py` mirrors the identifier written in the project report (`qwen/qwen3.8-27b`). Model identifiers can change or may not be enabled for every account. If Groq returns a model-not-found error, replace `GROQ_MODEL` in `.env` with a currently supported model from your Groq account. Do not assume the report's model string is still available.

## Pipeline

1. Upload PDF/TXT files.
2. Extract text with page metadata and split it into chunks.
3. Ask the configured LLM to extract subject-relation-object triplets.
4. Store triplets in `data/processed/triplet_cache.json` and build an in-memory graph.
5. Retrieve text using TF-IDF cosine similarity and BM25, then perform bounded BFS graph traversal.
6. Fuse text and graph evidence and generate a draft answer.
7. Split the draft into atomic claims and ask the LLM to verify each claim against the evidence.
8. If faithfulness is below 0.85, request targeted correction for up to two retries.
9. Return an approved answer or a conservative verified-claims fallback, with an audit log.

## Notes and limitations

- The graph is in memory; the JSON file persists extracted triplets between runs.
- Query cache is in memory and is invalidated when a new document is uploaded in the current session.
- PDF extraction uses text extraction. Scanned PDFs need OCR (for example, Tesseract or EasyOCR), which is not implemented here.
- TXT files are assigned page 1 because plain text files do not contain page metadata.
- The LLM-based verifier is a model judgement, not a formal proof of truth. A faithfulness score does not establish that the source document itself is correct.
- This is an educational/reference implementation. Validate model output, access control, privacy, error handling and evaluation on representative data before production use.
- `src/evaluate.py` provides a small comparison helper; it is not a reproduction of the report's historical 50-query benchmark.
=======
# self-correcting-graphrag
Self-Correcting GraphRAG with Hybrid Retrieval, Knowledge Graphs and Faithfulness Verification
>>>>>>> 00ef60a8bcf17cd7a5bbfb022fc2aab010bf070e
