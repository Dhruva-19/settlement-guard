"""Second dashboard page: ask questions about the circulars."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.rag.answer import has_valid_citation, write_answer
from src.rag.loader import load_chunks
from src.rag.search import build_index, search


@st.cache_resource
def get_index():
    chunks, missing = load_chunks()
    index = build_index(chunks) if chunks else None
    return chunks, missing, index


st.title("Rules Assistant")
st.caption("Answers come only from the circulars loaded here. It may be out of date. "
           "Check the original before acting.")

chunks, missing, index = get_index()
if missing:
    st.warning("Problem with PDF: " + ", ".join(missing))
if not chunks:
    st.error("No text loaded. Put the PDFs in data/circulars, then restart.")
    st.stop()

question = st.text_input("Your question")
if question:
    warnings = []
    results = search(question, chunks, index, warnings=warnings)
    for text in warnings:
        st.warning(text)
    if not results:
        st.info("Not found in these documents.")
        st.stop()
    with st.spinner("Writing answer..."):
        answer = write_answer(question, results)
    if answer is None:
        st.info("Local AI model is not running, so only the matching passages are shown.")
    else:
        st.subheader("Answer (written by AI)")
        st.write(answer)
        if "Not found" not in answer and not has_valid_citation(answer, len(results)):
            st.warning("This answer has no valid source number. Do not trust it.")
    st.subheader("Sources")
    for number, r in enumerate(results, start=1):
        with st.expander(f"[{number}] {r['title']} | {r['date']} | page {r['page']}"):
            st.write(r["text"])
            st.markdown(f"[Official link]({r['url']})")
