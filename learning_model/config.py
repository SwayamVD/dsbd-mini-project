# config.py — central configuration for the NLI classifier

import os

# Paths
BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH   = os.path.join(BASE_DIR, "..", "dataset_creation", "legal_nli_dataset.csv")
MODEL_DIR      = os.path.join(BASE_DIR, "saved_model")
MODEL_PATH     = os.path.join(MODEL_DIR, "logistic_regression.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
ENCODER_PATH   = os.path.join(MODEL_DIR, "label_encoder.pkl")

# Feature settings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # sentence-transformers model
USE_EMBEDDINGS  = True                  # True = sentence embeddings, False = TF-IDF

# Training settings
TEST_SIZE       = 0.2
RANDOM_STATE    = 42
MAX_ITER        = 1000
