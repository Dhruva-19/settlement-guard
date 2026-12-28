"""Online AI for the deployed app: Google's Gemini API (free tier).

Used only when a GEMINI_API_KEY is set. Without a key, the app uses Ollama as before.
"""
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

BASE = "https://generativelanguage.googleapis.com/v1beta/models/"
ANSWER_MODEL = "gemini-3.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"
SAVE_DIR = Path(__file__).resolve().parents[2] / "data" / "circulars"


def get_key():
    """Read the key from the computer's settings or from Streamlit's secrets."""
    key = os.environ.get("GEMINI_API_KEY")
    if key:
        return key
    try:
        import streamlit as st
        return st.secrets["GEMINI_API_KEY"]
    except Exception:  # no Streamlit or no secrets file
        return None


def enabled():
    return bool(get_key())


def call(path, body):
    """Send one request. Wait and try again if the free limit is hit."""
    request = urllib.request.Request(
        BASE + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": get_key()})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as error:
            print("Gemini error:", error.code, error.read()[:300])
            if error.code != 429 or attempt == 2:
                return None
            time.sleep(60)
        except (OSError, ValueError) as error:
            print("Gemini error:", error)
            return None


def embed(texts):
    """Turn texts into number lists. The document set is saved, so it is made only once."""
    if len(texts) == 1:  # a question: never saved
        return ask_embed(texts)
    name = hashlib.sha256(json.dumps([EMBED_MODEL, texts]).encode()).hexdigest()[:12]
    saved = SAVE_DIR / f"gemini_vectors_{name}.npy"
    if saved.exists():
        return np.load(saved)
    vectors = ask_embed(texts)
    if vectors is not None:
        np.save(saved, vectors)
    return vectors


def ask_embed(texts):
    """Ask Gemini for the number lists. Return None if it does not work."""
    vectors = []
    for start in range(0, len(texts), 50):
        requests = [{"model": "models/" + EMBED_MODEL, "content": {"parts": [{"text": t}]}}
                    for t in texts[start:start + 50]]
        reply = call(EMBED_MODEL + ":batchEmbedContents", {"requests": requests})
        if reply is None:
            return None
        vectors.extend(item["values"] for item in reply["embeddings"])
    return np.array(vectors)


def generate(prompt):
    """Write an answer. Return None if it does not work."""
    reply = call(ANSWER_MODEL + ":generateContent",
                 {"contents": [{"parts": [{"text": prompt}]}],
                  "generationConfig": {"temperature": 0}})
    try:
        parts = reply["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip() or None
    except (TypeError, KeyError, IndexError):
        return None
