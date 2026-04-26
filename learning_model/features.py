# features.py — feature extraction for sentence pairs

import numpy as np
from sentence_transformers import SentenceTransformer
import joblib
import os

from config import EMBEDDING_MODEL, VECTORIZER_PATH, USE_EMBEDDINGS

_embed_model = None


def _get_embed_model() -> SentenceTransformer:
    global _embed_model
    if _embed_model is None:
        print(f"[FEATURES] Loading embedding model: {EMBEDDING_MODEL}")
        _embed_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embed_model


def _embedding_features(s1_list: list[str], s2_list: list[str]) -> np.ndarray:
    """
    For each pair, encode both sentences and concatenate:
    [emb1 | emb2 | emb1-emb2 | emb1*emb2]
    This gives the model explicit similarity and difference signals.
    """
    model = _get_embed_model()
    e1 = model.encode(s1_list, show_progress_bar=True, batch_size=64)
    e2 = model.encode(s2_list, show_progress_bar=True, batch_size=64)
    diff    = e1 - e2
    product = e1 * e2
    return np.hstack([e1, e2, diff, product])


def _tfidf_features(s1_list: list[str], s2_list: list[str], fit: bool = False) -> np.ndarray:
    """Concatenate TF-IDF vectors of both sentences."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    combined = [f"{s1} [SEP] {s2}" for s1, s2 in zip(s1_list, s2_list)]

    if fit:
        vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
        X = vec.fit_transform(combined).toarray()
        os.makedirs(os.path.dirname(VECTORIZER_PATH), exist_ok=True)
        joblib.dump(vec, VECTORIZER_PATH)
    else:
        vec = joblib.load(VECTORIZER_PATH)
        X = vec.transform(combined).toarray()
    return X


def extract_features(df, fit: bool = False) -> np.ndarray:
    """
    Extract features from a DataFrame with sentence1 / sentence2 columns.
    fit=True during training, fit=False during inference.
    """
    s1 = df["sentence1"].tolist()
    s2 = df["sentence2"].tolist()

    if USE_EMBEDDINGS:
        return _embedding_features(s1, s2)
    else:
        return _tfidf_features(s1, s2, fit=fit)
