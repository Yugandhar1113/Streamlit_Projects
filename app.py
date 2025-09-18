import joblib
import numpy as np
import streamlit as st
import time
from pathlib import Path

try:
    import hnswlib  # type: ignore
except Exception:  # pragma: no cover
    hnswlib = None
from rank_bm25 import BM25Okapi

from utils import clean_text_to_string


PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"


@st.cache_resource
def load_artifacts():

    classifier = joblib.load(MODELS_DIR / "classifier.pkl")
    vectorizer = joblib.load(MODELS_DIR / "vectorizer.pkl")
    svd = joblib.load(MODELS_DIR / "svd.pkl")
    kdtree = joblib.load(MODELS_DIR / "kdtree.pkl")
    metadata = joblib.load(MODELS_DIR / "metadata.pkl")

    # Load reduced matrix
    Xr = joblib.load(MODELS_DIR / "X_reduced.npy")
    # Load HNSW if available
    hnsw = None
    if hnswlib is not None:
        hnsw = hnswlib.Index(space="l2", dim=Xr.shape[1])
        try:
            hnsw.load_index(str(MODELS_DIR / "hnsw.bin"))
            hnsw.set_ef(200)
        except Exception:
            hnsw = None

    # Load BM25
    bm25 = joblib.load(MODELS_DIR / "bm25.pkl")

    return classifier, vectorizer, svd, kdtree, metadata, hnsw, Xr, bm25


def predict_category(text: str, classifier, vectorizer) -> str:

    X = vectorizer.transform([text])
    pred = classifier.predict(X)[0]
    return str(pred)


def query_kdtree(text: str, vectorizer, svd, kdtree, k: int = 10):

    X = vectorizer.transform([text])
    Xr = svd.transform(X)
    dist, idx = kdtree.query(Xr, k=k)
    return dist.flatten().tolist(), idx.flatten().tolist()


def query_bruteforce(text: str, vectorizer, svd, Xr: np.ndarray, k: int = 10):

    X = vectorizer.transform([text])
    q = svd.transform(X).astype("float32")
    dists = np.linalg.norm(Xr - q, axis=1)
    idx = np.argpartition(dists, k)[:k]
    idx = idx[np.argsort(dists[idx])]
    return dists[idx].tolist(), idx.tolist()


def query_hnsw(text: str, vectorizer, svd, hnsw, k: int = 10):

    X = vectorizer.transform([text])
    q = svd.transform(X).astype("float32")
    labels, dist = hnsw.knn_query(q, k=k)
    return dist.flatten().tolist(), labels.flatten().tolist()


def query_bm25(text: str, bm25: BM25Okapi, corpus_titles, corpus_cats, k: int = 10):

    tokens = clean_text_to_string(text).split()
    scores = bm25.get_scores(tokens)
    idx = np.argpartition(scores, -k)[-k:]
    idx = idx[np.argsort(scores[idx])[::-1]]
    # BM25 scores: higher is better; convert to distances-like small-is-better
    max_s = max(scores[idx]) if len(idx) else 1e-6
    dists = [(max_s - scores[i]) for i in idx]
    return dists, idx.tolist()


st.set_page_config(page_title="BBC News Classifier & Recommender", layout="wide")
st.title("BBC News Text Classification and Recommendations")

st.sidebar.header("About")
st.sidebar.write("This app predicts the category of BBC news articles and recommends similar articles using TF-IDF and a KD-Tree over SVD-reduced vectors.")

try:
    classifier, vectorizer, svd, kdtree, metadata, hnsw, Xr, bm25 = load_artifacts()
except Exception as e:
    st.error("Models not found. Please run the training script first.")
    st.exception(e)
    st.stop()

text_input = st.text_area("Enter article text:", height=200, placeholder="Paste a news article or write your own...")

col1, col2 = st.columns([1, 2])
with col1:
    methods = ["KD-Tree", "Brute-Force", "BM25", "HNSW"]
    method = st.selectbox("Vector base", methods, index=0)
    k = st.slider("Top K", 5, 25, 10, step=1)
    if st.button("Predict & Recommend", type="primary"):
        if not text_input.strip():
            st.warning("Please enter some text.")
        else:
            cleaned = clean_text_to_string(text_input)
            predicted = predict_category(cleaned, classifier, vectorizer)
            st.subheader(f"Predicted Category: {predicted}")

            start = time.perf_counter()
            if method == "KD-Tree":
                distances, indices = query_kdtree(cleaned, vectorizer, svd, kdtree, k=k)
            elif method == "Brute-Force":
                distances, indices = query_bruteforce(cleaned, vectorizer, svd, Xr, k=k)
            elif method == "HNSW":
                if hnsw is None:
                    st.error("HNSW unavailable. Install hnswlib and build the index. See sidebar notes.")
                    distances, indices = [], []
                else:
                    distances, indices = query_hnsw(cleaned, vectorizer, svd, hnsw, k=k)
            else:
                distances, indices = query_bm25(cleaned, bm25, metadata["title"], metadata["category"], k=k)
            elapsed_ms = (time.perf_counter() - start) * 1000.0

            st.subheader("Top 10 Similar Articles")
            rows = []
            for rank, (d, i) in enumerate(zip(distances[:k], indices[:k]), start=1):
                title = metadata["title"][i]
                category = metadata["category"][i]
                rows.append({"Rank": rank, "Title": title, "Category": category, "Distance": round(float(d), 4)})
            st.dataframe(rows, use_container_width=True)

with col2:
    st.subheader("Method Dashboard")
    st.markdown("- KD-Tree: exact in reduced space, fast for low dims")
    st.markdown("- Brute-Force: exact, baseline for quality and timing")
    if hnsw is None:
        st.markdown("- HNSW: approximate, very fast at scale — [unavailable] install hnswlib and build index")
        with st.expander("Enable HNSW (Windows)"):
            st.code(
                """# 1) Install Microsoft C++ Build Tools
# https://visualstudio.microsoft.com/visual-cpp-build-tools/
# Select: Desktop development with C++

# 2) Install hnswlib in your venv
.\n+venv\Scripts\python -m pip install hnswlib==0.8.0

# 3) Build only HNSW index (fast)
.\n+venv\Scripts\python .\bbc_classification_kdtree\build_hnsw.py
""",
                language="bash",
            )
    else:
        st.markdown("- HNSW: approximate, very fast at scale")
    st.markdown("- BM25: lexical baseline, useful for sparse keyword overlap")
    st.metric(label="Query time (ms)", value=f"{elapsed_ms:.2f}" if 'elapsed_ms' in locals() else "-")


