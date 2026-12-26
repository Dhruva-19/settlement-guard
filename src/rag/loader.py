"""Read circular PDFs and cut them into small pieces (chunks)."""
import csv
from pathlib import Path

from pypdf import PdfReader

FOLDER = Path(__file__).resolve().parents[2] / "data" / "circulars"


def split_text(text, size=180, overlap=40):
    """Cut text into pieces of `size` words. Neighbours share `overlap` words."""
    words = text.split()
    pieces = []
    start = 0
    while start < len(words):
        pieces.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
        start = start + size - overlap
    return pieces


def read_sources(folder=FOLDER):
    """sources.csv says which PDF is which circular."""
    with open(Path(folder) / "sources.csv", newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_chunks(folder=FOLDER):
    """Return (chunks, problem_files). Every chunk remembers its source and page."""
    chunks = []
    missing = []
    for source in read_sources(folder):
        path = Path(folder) / source["file"]
        if not path.exists():
            missing.append(source["file"])
            continue
        before = len(chunks)
        for page_number, page in enumerate(PdfReader(path).pages, start=1):
            for piece in split_text(page.extract_text() or ""):
                chunk = dict(source)
                chunk["page"] = page_number
                chunk["text"] = piece
                chunks.append(chunk)
        if len(chunks) == before:
            missing.append(source["file"] + " (no readable text)")
    return chunks, missing
