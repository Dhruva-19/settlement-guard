"""Find the chunks that best match a question (TF-IDF keyword search)."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Below this score we say "not found". This is our own starting guess.
MIN_SCORE = 0.08


def build_index(chunks):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                 sublinear_tf=True)
    matrix = vectorizer.fit_transform([chunk["text"] for chunk in chunks])
    return vectorizer, matrix


def search(question, chunks, index, top_k=3):
    vectorizer, matrix = index
    scores = cosine_similarity(vectorizer.transform([question]), matrix)[0]
    order = scores.argsort()[::-1][:top_k]
    results = []
    for i in order:
        if scores[i] >= MIN_SCORE:
            result = dict(chunks[i])
            result["score"] = float(scores[i])
            results.append(result)
    return results
