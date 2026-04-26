# evaluate.py — detailed evaluation of the saved model

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

from config import MODEL_PATH, ENCODER_PATH
from data import load_dataset, encode_labels, split_data
from features import extract_features


def evaluate():
    # Load model and encoder
    clf = joblib.load(MODEL_PATH)
    le  = joblib.load(ENCODER_PATH)

    # Load data — use same split so test set is consistent
    df = load_dataset()
    y, _ = encode_labels(df, save=False)
    _, df_test, _, y_test = split_data(df, y)

    print(f"[EVAL] Evaluating on {len(df_test)} test samples...\n")
    X_test = extract_features(df_test, fit=False)
    y_pred = clf.predict(X_test)

    # Classification report
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
    disp.plot(cmap="Blues")
    plt.title("NLI Classifier — Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    print("[EVAL] Confusion matrix saved to confusion_matrix.png")


if __name__ == "__main__":
    evaluate()
