import os
import sys
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KDTree

from rank_bm25 import BM25Okapi

from utils import clean_text_to_string


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"


def resolve_dataset_path() -> Path:

    primary = DATA_DIR / "bbc_dataset.csv"
    if primary.exists():
        return primary

    alt = PROJECT_ROOT.parent / "bbc-news-data.csv"
    if alt.exists():
        return alt

    raise FileNotFoundError(
        "Dataset not found. Place CSV at 'data/bbc_dataset.csv' or alongside the project as 'bbc-news-data.csv'."
    )


def load_dataset(csv_path: Path) -> pd.DataFrame:

    # The provided BBC CSV is tab-separated
    df = pd.read_csv(csv_path, sep="\t", encoding="utf-8")
    expected_cols = {"category", "title", "content"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    # Build a text field: title + content
    df["text"] = (df["title"].astype(str) + " " + df["content"].astype(str)).fillna("").astype(str)
    return df[["category", "title", "text"]].copy()


def build_vectorizer() -> TfidfVectorizer:

    # Use our cleaner as the preprocessor, and rely on default tokenization.
    # clean_text_to_string returns a space-joined string, so token_pattern is sufficient.
    return TfidfVectorizer(
        preprocessor=clean_text_to_string,
        analyzer="word",
        ngram_range=(1, 2),
        max_features=50000,
        min_df=2,
    )


def train_classifier(X_train, y_train) -> LogisticRegression:

    clf = LogisticRegression(max_iter=1000, solver="liblinear", multi_class="ovr")
    clf.fit(X_train, y_train)
    return clf


def main() -> None:

    csv_path = resolve_dataset_path()
    print(f"Using dataset: {csv_path}")
    df = load_dataset(csv_path)
    labels = df["category"].astype(str).values

    vectorizer = build_vectorizer()
    X = vectorizer.fit_transform(df["text"].values)

    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.2, random_state=42, stratify=labels
    )

    clf = train_classifier(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print("Classification report:\n")
    print(classification_report(y_test, y_pred))

    # Build SVD for KD-Tree to improve neighbor search in lower-dim space
    svd = TruncatedSVD(n_components=200, random_state=42)
    X_reduced = svd.fit_transform(X)
    kdtree = KDTree(X_reduced, metric="euclidean")

    # Optionally build HNSW index if hnswlib is available
    hnsw = None
    try:
        import hnswlib  

        dim = X_reduced.shape[1]
        hnsw = hnswlib.Index(space="l2", dim=dim)
        hnsw.init_index(max_elements=X_reduced.shape[0], ef_construction=200, M=32)
        hnsw.add_items(X_reduced.astype("float32"))
        hnsw.set_ef(200)
    except Exception:
        print("hnswlib not available; skipping HNSW index build.")

    # Prepare Brute-Force storage (reduced) for comparison
    # Store dense matrix for CPU distance computation
    X_reduced32 = X_reduced.astype("float32")

    # Prepare BM25 corpus (tokenized) for lexical baseline
    tokenized_corpus = [t.split() for t in df["text"].tolist()]
    bm25 = BM25Okapi(tokenized_corpus)

    # Prepare models directory
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Save artifacts
    joblib.dump(clf, MODELS_DIR / "classifier.pkl")
    joblib.dump(vectorizer, MODELS_DIR / "vectorizer.pkl")
    joblib.dump(svd, MODELS_DIR / "svd.pkl")
    joblib.dump(kdtree, MODELS_DIR / "kdtree.pkl")
    if hnsw is not None:
        hnsw_path = MODELS_DIR / "hnsw.bin"
        hnsw.save_index(str(hnsw_path))
    joblib.dump(X_reduced32, MODELS_DIR / "X_reduced.npy")
    joblib.dump(bm25, MODELS_DIR / "bm25.pkl")

    # Save metadata for recommendations
    metadata = {
        "title": df["title"].tolist(),
        "category": df["category"].astype(str).tolist(),
    }
    joblib.dump(metadata, MODELS_DIR / "metadata.pkl")

    # Also save a small training summary
    summary = {
        "num_documents": int(X.shape[0]),
        "num_features": int(X.shape[1]),
        "accuracy": float(acc),
        "categories": sorted(set(labels)),
    }
    with open(MODELS_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Artifacts saved to:", MODELS_DIR)


if __name__ == "__main__":
    main()


