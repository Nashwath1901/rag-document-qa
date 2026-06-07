"""Streamlit UI for the Document Q&A Agent.

Run from the project root:
    streamlit run app.py
"""
import os
import tempfile

import streamlit as st

from src.ingest import ingest_pdf
from src.qa_chain import answer_question

st.set_page_config(page_title="Document Q&A (RAG)", page_icon="📄", layout="wide")

st.title("📄 Document Q&A Agent")
st.caption(
    "Upload PDFs and ask questions. Answers are grounded in your documents, "
    "with citations you can verify."
)

# --- Sidebar: ingestion -----------------------------------------------------
with st.sidebar:
    st.header("1. Upload documents")
    uploaded = st.file_uploader(
        "Choose PDF files", type="pdf", accept_multiple_files=True
    )
    if st.button("Ingest", type="primary", disabled=not uploaded):
        with st.spinner("Reading, chunking and embedding..."):
            total = 0
            for f in uploaded:
                # pypdf needs a path, so write the upload to a temp file first.
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(f.getbuffer())
                    tmp_path = tmp.name
                total += ingest_pdf(tmp_path)
                os.unlink(tmp_path)
        st.success(f"Ingested {len(uploaded)} file(s) into {total} chunks.")

# --- Main: question + answer ------------------------------------------------
st.header("2. Ask a question")
question = st.text_input(
    "Your question", placeholder="e.g. What is the refund policy?"
)

if st.button("Ask", disabled=not question):
    with st.spinner("Searching documents and generating an answer..."):
        try:
            answer, chunks = answer_question(question)
        except RuntimeError as e:
            st.error(str(e))
        else:
            st.subheader("Answer")
            st.write(answer)

            st.subheader("Sources")
            if chunks:
                for i, c in enumerate(chunks, start=1):
                    label = (
                        f"[{i}] {c['source']} — page {c['page']} "
                        f"(distance: {c['distance']:.3f})"
                    )
                    with st.expander(label):
                        st.write(c["text"])
            else:
                st.info("No sources retrieved.")
