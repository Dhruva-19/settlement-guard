"""Score the rules assistant: (1) did search find the right page? (2) is the answer right?

Run from the project folder:  python scripts/rag_score.py
"""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rag.answer import write_answer
from src.rag.loader import load_chunks
from src.rag.search import build_index, meaning_scores, search
from src.rag.answer import cited_numbers, write_answer


def has_any(text, options):
    """True if text contains any of the options. Options are split by |."""
    text = " ".join(text.split()).lower()
    return any(option.lower() in text for option in options.split("|"))


def right_page(result, question):
    """Is this search result from the expected file and page, with the expected words?"""
    if result["file"] != question["file"]:
        return False
    if question["pages"] and str(result["page"]) not in question["pages"].split("|"):
        return False
    return has_any(result["text"], question["must_contain"])


def cites_right_page(answer, results, question):
    """Does at least one [number] in the answer point to the right page?"""
    for number in cited_numbers(answer):
        position = int(number) - 1
        if 0 <= position < len(results) and right_page(results[position], question):
            return True
    return False


def main():
    chunks, missing = load_chunks()
    if missing or not chunks:
        sys.exit(f"Add these PDFs first: {missing}")
    index = build_index(chunks)
    if index[2] is None:
        sys.exit("Meaning search is off. Start Ollama, then run this again.")

    with open(ROOT / "scripts" / "rag_questions.csv", newline="", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))

    rows = []
    search_passed = search_total = answer_passed = 0
    for q in questions:
        results = search(q["question"], chunks, index)
        best_meaning = meaning_scores(q["question"], index[2]).max()

        if results:
            answer = write_answer(q["question"], results)
            if answer is None:
                answer = "(no reply from model)"
        else:
            answer = "Not found in these documents."

        if q["file"]:  # the documents DO contain the answer
            search_total += 1
            search_ok = any(right_page(r, q) for r in results)
            search_passed += search_ok
            answer_ok = (has_any(answer, q["must_contain"])
                         and cites_right_page(answer, results, q)
                         and "not found" not in answer.lower())
            search_mark = "PASS" if search_ok else "FAIL"
        else:  # the right answer is "Not found"
            answer_ok = "not found" in answer.lower()
            search_mark = "-"
        answer_passed += answer_ok

        print(f"{q['id']}  search {search_mark:4}  answer {'PASS' if answer_ok else 'FAIL'}"
              f"  meaning score {best_meaning:.2f}")
        rows.append({
            "id": q["id"],
            "question": q["question"],
            "correct_answer": q["correct_answer"],
            "model_answer": answer,
            "sources": "; ".join(f"[{n}] {r['file']} p{r['page']}"
                                 for n, r in enumerate(results, start=1)),
            "search_auto": search_mark,
            "answer_auto": "PASS" if answer_ok else "FAIL",
            "best_meaning_score": round(float(best_meaning), 3),
            "every_sentence_supported": "",  # fill this by hand: yes / no
        })

    print(f"Search: {search_passed} of {search_total} found the right page")
    print(f"Answers: {answer_passed} of {len(questions)} passed the automatic check")

    out = ROOT / "reports" / "rag_answers_day15.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out}. Now read each answer and fill the last column.")


if __name__ == "__main__":
    main()
