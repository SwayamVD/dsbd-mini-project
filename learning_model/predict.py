# predict.py — inference interface for the trained NLI classifier

import joblib
import pandas as pd
import numpy as np

from config import MODEL_PATH, ENCODER_PATH
from features import extract_features


def load_model():
    clf = joblib.load(MODEL_PATH)
    le  = joblib.load(ENCODER_PATH)
    return clf, le


def predict(sentence1: str, sentence2: str) -> dict:
    """
    Predict the NLI label for a single sentence pair.
    Returns a dict with 'label' and 'probabilities'.
    """
    clf, le = load_model()
    df = pd.DataFrame([{"sentence1": sentence1, "sentence2": sentence2}])
    X  = extract_features(df, fit=False)

    label_idx   = clf.predict(X)[0]
    proba       = clf.predict_proba(X)[0]
    label       = le.inverse_transform([label_idx])[0]

    return {
        "label": label,
        "probabilities": {cls: round(float(p), 4) for cls, p in zip(le.classes_, proba)},
    }


def predict_batch(pairs: list[tuple[str, str]]) -> list[dict]:
    """Predict labels for a list of (sentence1, sentence2) tuples."""
    clf, le = load_model()
    df = pd.DataFrame(pairs, columns=["sentence1", "sentence2"])
    X  = extract_features(df, fit=False)

    labels = le.inverse_transform(clf.predict(X))
    probas = clf.predict_proba(X)

    return [
        {
            "sentence1": pairs[i][0],
            "sentence2": pairs[i][1],
            "label": labels[i],
            "probabilities": {cls: round(float(p), 4) for cls, p in zip(le.classes_, probas[i])},
        }
        for i in range(len(pairs))
    ]


# ── Quick CLI test ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    s1 = input("Sentence 1: ").strip()
    s2 = input("Sentence 2: ").strip()
    result = predict(s1, s2)
    print(f"\nLabel       : {result['label']}")
    print(f"Probabilities: {result['probabilities']}")
