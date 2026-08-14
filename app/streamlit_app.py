"""Interactive demo: query box, retriever selector, retrieved contexts with
scores, generated answer with cited product IDs, and a side-by-side
comparison across configs.

Run with: streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from askaboutproducts.generation.answer import Generator, contexts_from_results  # noqa: E402
from evaluate_retrieval import build_retriever  # noqa: E402

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "experiments"

st.set_page_config(page_title="AskAboutProducts", layout="wide")
st.title("AskAboutProducts: retrieval-augmented product QA")


@st.cache_resource
def load_retriever(config_path: str):
    with open(config_path, encoding="utf-8") as f:
        config = json.load(f)
    return build_retriever(config), config


@st.cache_resource
def load_generator():
    return Generator()


config_files = sorted(CONFIG_DIR.glob("*.json"))
config_labels = {str(p): p.stem for p in config_files}

# Start on BM25: it builds from the corpus in about a second and needs no
# embedding model and no FAISS index, so the app is usable immediately. The
# dense, hybrid and reranked configs are one click away in the same control.
DEFAULT_CONFIG = CONFIG_DIR / "stage2_bm25.json"
default_config = DEFAULT_CONFIG if DEFAULT_CONFIG.exists() else (
    config_files[0] if config_files else None
)

col_select, col_k = st.columns([3, 1])
with col_select:
    selected = st.multiselect(
        "Retrieval configuration(s) to compare",
        options=list(config_labels.keys()),
        format_func=lambda p: config_labels[p],
        default=[str(default_config)] if default_config else [],
    )
with col_k:
    k = st.number_input("top-k", min_value=1, max_value=20, value=5)

question = st.text_input("Ask a question about the catalog", "")

if st.button("Search") and question and selected:
    generator = load_generator()
    cols = st.columns(len(selected))
    for col, config_path in zip(cols, selected):
        retriever, config = load_retriever(config_path)
        with col:
            st.subheader(config_labels[config_path])
            results = retriever.retrieve(question, k)
            contexts = contexts_from_results(results)
            answer = generator.generate(question, contexts) if contexts else (
                "The provided catalog data does not contain enough information."
            )
            st.markdown(f"**Answer:** {answer}")
            st.caption("Retrieved evidence")
            for r in results:
                st.write(f"`{r.product_id}` (score={r.score:.3f})")
                st.text(r.text[:300])
