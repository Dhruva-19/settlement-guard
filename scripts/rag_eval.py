"""Check the search: does the right text appear in the top 3 results?"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.loader import load_chunks
from src.rag.search import build_index, search

# (question, words that must appear in a result; None means "should find nothing")
TESTS = [
    ("What is the early pay-in cut-off for securities on October 16, 2026?", "07:00 PM"),
    ("What happens when there is a shortage of securities?", "auction"),
    ("What is direct payout to client demat accounts?", "demat"),
    ("What is the recipe for chicken biryani?", None),
]

chunks, missing = load_chunks()
if missing or not chunks:
    sys.exit(f"Add these PDFs first: {missing}")
index = build_index(chunks)

passed = 0
for question, expected in TESTS:
    results = search(question, chunks, index)
    if expected is None:
        ok = not results
    else:
        ok = any(expected.lower() in r["text"].lower() for r in results)
    passed += ok
    print("PASS" if ok else "FAIL", "-", question)
print(f"{passed} of {len(TESTS)} passed")
