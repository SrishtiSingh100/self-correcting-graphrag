import csv
import time
from pathlib import Path
from .config import OUTPUT_DIR


def compare_one(pipeline, question: str) -> dict:
    start = time.perf_counter()
    standard = pipeline.standard_rag_answer(question)
    standard_latency = time.perf_counter() - start

    start = time.perf_counter()
    graph_result = pipeline.ask(question)
    graph_latency = time.perf_counter() - start

    return {
        "question": question,
        "standard_rag_latency_sec": round(standard_latency, 4),
        "graphrag_latency_sec": round(graph_latency, 4),
        "graphrag_faithfulness": graph_result["faithfulness"],
        "graphrag_approved": graph_result["approved"],
        "graphrag_retries": graph_result["retries"],
    }


def save_results(rows, path: Path = OUTPUT_DIR / "eval_results.csv"):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
