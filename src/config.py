from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT_DIR / "outputs"
TRIPLET_CACHE_PATH = PROCESSED_DIR / "triplet_cache.json"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("TOP_K", "4"))
MAX_GRAPH_HOPS = int(os.getenv("MAX_GRAPH_HOPS", "2"))
FAITHFULNESS_THRESHOLD = float(os.getenv("FAITHFULNESS_THRESHOLD", "0.85"))
MAX_CORRECTION_RETRIES = int(os.getenv("MAX_CORRECTION_RETRIES", "2"))
TFIDF_WEIGHT = float(os.getenv("TFIDF_WEIGHT", "0.60"))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "0.40"))

# Set GROQ_MODEL to a model currently available in your Groq account.
# This default preserves the model identifier written in the project report.
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

for directory in (PROCESSED_DIR, OUTPUT_DIR):
    directory.mkdir(parents=True, exist_ok=True)
