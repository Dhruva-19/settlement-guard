from src.rag.answer import has_valid_citation
from src.rag.loader import split_text
from src.rag.search import build_index, search

CHUNKS = [{"text": "Auction is held when securities are short."},
          {"text": "Early pay-in of funds has a cut-off time."}]


def test_split_overlaps():
    text = " ".join(str(i) for i in range(10))
    assert split_text(text, size=6, overlap=2) == ["0 1 2 3 4 5", "4 5 6 7 8 9"]


def test_split_empty_page():
    assert split_text("") == []


def test_search_finds_right_chunk():
    results = search("when is an auction held", CHUNKS, build_index(CHUNKS))
    assert results[0]["text"].startswith("Auction")


def test_search_unrelated_question():
    assert search("chicken biryani recipe", CHUNKS, build_index(CHUNKS)) == []


def test_citation_check():
    assert has_valid_citation("Yes [1].", 3)
    assert not has_valid_citation("Yes.", 3)
    assert not has_valid_citation("Yes [7].", 3)
