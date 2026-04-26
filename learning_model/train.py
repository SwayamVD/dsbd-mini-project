# train.py — train and save the logistic regression NLI classifier

import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

from config import MODEL_PATH, MODEL_DIR, RANDOM_STATE, MAX_ITER
from data import load_dataset, encode_labels, split_data
from features import extract_features


def train():
    # 1. Load data
    df = load_dataset()
    y, le = encode_labels(df, save=True)
    df_train, df_test, y_train, y_test = split_data(df, y)

    print(f"[TRAIN] Train size: {len(df_train)} | Test size: {len(df_test)}\n")

    # 2. Extract features (fit=True so vectorizer/scaler is fitted on train set)
    print("[TRAIN] Extracting training features...")
    X_train = extract_features(df_train, fit=True)

    print("[TRAIN] Extracting test features...")
    X_test = extract_features(df_test, fit=False)

    # 3. Train logistic regression
    print("\n[TRAIN] Training Logistic Regression...")
    clf = LogisticRegression(
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE,
        class_weight="balanced",
        solver="lbfgs",
        C=1.0,
    )
    clf.fit(X_train, y_train)

    # 4. Evaluate
    y_pred = clf.predict(X_test)
    print("\n[EVAL] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # 5. Save model
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    print(f"[TRAIN] Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    train()
