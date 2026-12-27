import sys
import time
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from src.retrieval.pipeline import SearchPipeline

st.set_page_config(page_title="IR Search Engine", layout="centered")
st.title("Information Retrieval Engine")


@st.cache_resource
def load_pipeline():
    return SearchPipeline(edit_model_type="uniform")


pipeline = load_pipeline()

query = st.text_input("Search query", placeholder="e.g., stanfrd retrieval")
col1, col2 = st.columns(2)
with col1:
    use_spellcheck = st.checkbox("Enable spell correction", value=True)
with col2:
    top_k = st.slider("Top K results", min_value=1, max_value=20, value=10)

if query:
    start = time.perf_counter()
    results, corrected_query = pipeline.search(
        query, spellcheck=use_spellcheck, top_k=top_k
    )
    elapsed_ms = (time.perf_counter() - start) * 1000

    if use_spellcheck and corrected_query != query.strip().lower():
        st.info(f"Showing results for: **{corrected_query}**")

    st.caption(f"Returned {len(results)} results in {elapsed_ms:.1f} ms")

    for r in results:
        doc_path = r["document"]
        full_path = os.path.join("data/pa1-data", doc_path)
        with st.expander(f"#{r['rank']} — {doc_path}"):
            if os.path.exists(full_path):
                with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
                st.text(content[:1000] + ("..." if len(content) > 1000 else ""))
            else:
                st.warning(f"File not found: {full_path}")

    st.dataframe(results, width=True, hide_index=True)