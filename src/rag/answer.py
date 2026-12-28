"""Ask a free local AI model (Ollama) to answer using ONLY the found passages."""
import json
import os
import re
import urllib.request
from src.rag import cloud

URL = "http://localhost:11434/api/generate"
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")


def make_prompt(question, results):
    passages = ""
    for number, r in enumerate(results, start=1):
        passages += f"[{number}] {r['title']} ({r['date']}), page {r['page']}:\n{r['text']}\n\n"
    return ("Answer the question using ONLY the passages below. "
            "Put the passage number like [1] after each fact. "
            "If passages give different times for the same thing, give each time with its source. "
            "If a rule applies only to one date, say so. "
            "If the answer is not there, reply: Not found in these documents.\n\n"
            f"{passages}Question: {question}\nAnswer:")

def cited_numbers(answer):
    """Read passage numbers from [1] and also [2, 6]."""
    groups = re.findall(r"\[([\d,\s]+)\]", answer)
    return [int(n) for g in groups for n in g.split(",") if n.strip()]

def has_valid_citation(answer, how_many):
    """True if the answer points only to passages that exist."""
    numbers = cited_numbers(answer)
    return bool(numbers) and all(1 <= n <= how_many for n in numbers)


def write_answer(question, results):
    """Return the model's answer, or None if Ollama is not running."""
    if cloud.enabled():
        return cloud.generate(make_prompt(question, results))
    body = json.dumps({
        "model": MODEL,
        "prompt": make_prompt(question, results),
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": 8192},
    }).encode()
    request = urllib.request.Request(URL, data=body,
                                     headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.loads(response.read())["response"].strip()
    except (OSError, KeyError, ValueError):
        return None
