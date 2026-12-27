import numpy as np

from src.rag import search as s

CHUNKS = [{"text": "Auction is held when securities are short."},
          {"text": "Early pay-in of funds has a cut-off time."}]


def fake_embed(texts):
    """Pretend meaning model: 'auction' and 'undelivered' mean similar things."""
    vectors = []
    for text in texts:
        if "Auction" in text or "undelivered" in text:
            vectors.append([1.0, 0.0, 0.0])
        elif "Early" in text:
            vectors.append([0.0, 1.0, 0.0])
        else:
            vectors.append([0.0, 0.0, 1.0])
    return np.array(vectors)


def test_meaning_search_helps_when_keywords_do_not_match(monkeypatch):
    monkeypatch.setattr(s, "embed", fake_embed)
    results = s.search("undelivered stock", CHUNKS, s.build_index(CHUNKS))
    assert results[0]["text"].startswith("Auction")


def test_unrelated_question_still_finds_nothing(monkeypatch):
    monkeypatch.setattr(s, "embed", fake_embed)
    assert s.search("chicken biryani", CHUNKS, s.build_index(CHUNKS)) == []


def test_warning_when_meaning_search_is_off(monkeypatch):
    monkeypatch.setattr(s, "embed", lambda texts: None)
    warnings = []
    s.search("auction", CHUNKS, s.build_index(CHUNKS), warnings=warnings)
    assert "OFF" in warnings[0]
