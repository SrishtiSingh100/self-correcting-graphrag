from pathlib import Path
from typing import Dict, List
import hashlib
import re

from pypdf import PdfReader

from .config import CHUNK_SIZE, CHUNK_OVERLAP


def extract_pages(file_path: str) -> List[Dict]:
    """Return page-aware text records from PDF or TXT files."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    records = []

    if suffix == ".pdf":
        reader = PdfReader(str(path))
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                records.append({"page": page_number, "text": text.strip()})
    elif suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="replace")
        # TXT files do not have intrinsic page numbers; treat the file as page 1.
        if text.strip():
            records.append({"page": 1, "text": text.strip()})
    else:
        raise ValueError("Unsupported file type. Upload a PDF or TXT file.")

    if not records:
        raise ValueError("No extractable text found. Scanned PDFs require OCR.")
    return records


def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE,
                      overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    if overlap >= chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def build_document_chunks(file_path: str) -> List[Dict]:
    path = Path(file_path)
    file_id = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    chunks = []
    for page_record in extract_pages(file_path):
        for index, chunk_text in enumerate(split_into_chunks(page_record["text"])):
            chunks.append({
                "chunk_id": f"{file_id}_p{page_record['page']}_c{index}",
                "document": path.name,
                "page": page_record["page"],
                "text": chunk_text,
            })
    return chunks
