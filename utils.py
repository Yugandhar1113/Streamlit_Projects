import re
from typing import List


def _ensure_nltk_data() -> None:

    try:
        import nltk  # noqa: F401
    except Exception:
        raise

    try:
        import nltk

        nltk.data.find("tokenizers/punkt")
    except LookupError:
        import nltk

        nltk.download("punkt", quiet=True)

    for corpus_name in ["stopwords", "wordnet", "omw-1.4"]:
        try:
            import nltk

            nltk.data.find(f"corpora/{corpus_name}")
        except LookupError:
            import nltk

            nltk.download(corpus_name, quiet=True)


def get_stopwords() -> set:

    _ensure_nltk_data()
    from nltk.corpus import stopwords

    return set(stopwords.words("english"))


def tokenize_and_lemmatize(text: str) -> List[str]:

    _ensure_nltk_data()

    import nltk
    from nltk.stem import WordNetLemmatizer

    # Lowercase
    text = text.lower()
    # Remove URLs and email addresses
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)
    # Keep letters and basic spaces only
    text = re.sub(r"[^a-z\s]", " ", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    tokens = nltk.word_tokenize(text)
    stop = get_stopwords()
    lemmatizer = WordNetLemmatizer()

    processed: List[str] = []
    for token in tokens:
        if token in stop:
            continue
        lemma = lemmatizer.lemmatize(token)
        if len(lemma) <= 2:
            continue
        processed.append(lemma)

    return processed


def clean_text_to_string(text: str) -> str:

    return " ".join(tokenize_and_lemmatize(text or ""))


