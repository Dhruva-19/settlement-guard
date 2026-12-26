"""Find the chunks that best match a question (keyword search + meaning search)."""
import json
import urllib.request

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Below this keyword score we say "not found". This is our own starting guess.
MIN_SCORE = 0.08

EMBED_URL = "http://localhost:11434/api/embed"
EMBED_MODEL = "nomic-embed-text"


def embed(texts):
    """Turn texts into number lists with Ollama. Return None if it is not available."""
    vectors = []
    try:
        for start in range(0, len(texts), 32):
            body = json.dumps({"model": EMBED_MODEL,
                               "input": texts[start:start + 32]}).encode()
            request = urllib.request.Request(
                EMBED_URL, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=120) as response:
                vectors.extend(json.loads(response.read())["embeddings"])
    except (OSError, KeyError, ValueError):
        return None
    return np.array(vectors)


def build_index(chunks):
    # The token pattern keeps "T+1" as one word.
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                 sublinear_tf=True,
                                 token_pattern=r"(?u)\bt\+\d\b|\b\w\w+\b")
    matrix = vectorizer.fit_transform([chunk["text"] for chunk in chunks])
    vectors = embed(["search_document: " + chunk["text"] for chunk in chunks])
    return vectorizer, matrix, vectors


def full_page(chunks, file, page):
    """Join the pieces of one page again, without repeating the shared words."""
    pieces = [c["text"].split() for c in chunks
              if c["file"] == file and c["page"] == page]
    words = list(pieces[0])
    for piece in pieces[1:]:
        words += piece[40:]  # 40 = overlap used in loader.py
    return " ".join(words)


def search(question, chunks, index, top_k=5):
    vectorizer, matrix, vectors = index
    scores = cosine_similarity(vectorizer.transform([question]), matrix)[0]
    if scores.max() < MIN_SCORE:
        return []

    keyword_order = [i for i in scores.argsort()[::-1] if scores[i] >= MIN_SCORE]
    meaning_order = []
    if vectors is not None:
        query = embed(["search_query: " + question])
        if query is not None:
            meaning_order = list(cosine_similarity(query, vectors)[0].argsort()[::-1])

    # Take one from each list in turn, keeping only one match per page.
    chosen = []
    seen_pages = set()
    for position in range(len(chunks)):
        for order in (keyword_order, meaning_order):
            if position < len(order):
                i = order[position]
                key = (chunks[i].get("file"), chunks[i].get("page", i))
                if key not in seen_pages:
                    seen_pages.add(key)
                    chosen.append(i)
        if len(chosen) >= top_k:
            break

    results = []
    for i in chosen[:top_k]:
        result = dict(chunks[i])
        if "page" in result:
            result["text"] = full_page(chunks, result["file"], result["page"])
        result["score"] = float(scores[i])
        results.append(result)
    return results