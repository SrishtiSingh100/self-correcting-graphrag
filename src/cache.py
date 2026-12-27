import json
from pathlib import Path
from typing import List, Dict
from .config import TRIPLET_CACHE_PATH


def load_triplets(path: Path = TRIPLET_CACHE_PATH) -> List[Dict]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_triplets(triplets: List[Dict], path: Path = TRIPLET_CACHE_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(triplets, indent=2, ensure_ascii=False), encoding="utf-8")
