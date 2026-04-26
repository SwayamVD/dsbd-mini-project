# Legal Clause Comparator

A web app that compares legal clauses across two documents and classifies their relationship using Natural Language Inference (NLI). Given two clause files, it finds matching pairs and labels each as **entailment**, **contradiction**, or **neutral**.

---

## How It Works

### 1. Dataset Creation

Legal documents (PDFs) are processed by `dataset_creation/create_dataset.py`. It extracts clauses from each document and generates labelled sentence pairs in SNLI format:

- `sentence1` — premise clause
- `sentence2` — hypothesis clause
- `gold_label` — entailment / contradiction / neutral

The output is saved to `dataset_creation/legal_nli_dataset.csv`.

### 2. Model Training

The classifier is a Logistic Regression model trained on the generated dataset.

**Feature extraction** (`learning_model/features.py`):  
Each clause pair is encoded using `all-MiniLM-L6-v2` (sentence-transformers). For a pair (s1, s2), a 1536-dimensional feature vector is built:

```
[ emb(s1) | emb(s2) | emb(s1) - emb(s2) | emb(s1) * emb(s2) ]
```

The difference captures what changed between clauses; the element-wise product captures what is shared.

**Training** (`learning_model/train.py`):  
Logistic Regression is trained with `class_weight="balanced"` to handle label imbalance. The trained model and label encoder are saved to `learning_model/saved_model/`.

To retrain:

```bash
cd learning_model
python train.py
```

### 3. Web App

The Flask app (`app/app.py`) serves a single-page UI where users upload two `.txt` files — one clause per line each. It:

1. Reads clauses from both files
2. Uses sentence embeddings to find the best-matching clause from file B for each clause in file A (cosine similarity)
3. Runs the matched pairs through the trained Logistic Regression model
4. Returns results sorted by label: contradiction → entailment → neutral

To run the app:

```bash
cd app
python app.py
```

Then open `http://localhost:5000`.

---

## Project Structure

```
app/
  app.py                      # Flask routes and inference logic
  templates/index.html        # Frontend UI
  requirements.txt

learning_model/
  train.py                    # Training script
  evaluate.py                 # Evaluation + confusion matrix
  predict.py                  # Inference interface used by app.py
  features.py                 # Sentence embedding feature extraction
  data.py                     # Dataset loading and preprocessing
  config.py                   # Paths and hyperparameters
  saved_model/                # Trained model artifacts (.pkl)
  rough_logistic_regression.py  # End-to-end walkthrough (reference only)

dataset_creation/
  create_dataset.py           # Generates NLI pairs from legal PDFs
  legal_nli_dataset.csv       # Generated training dataset
  document/                   # Drop legal PDFs here for dataset generation
  requirements.txt

requirements.txt              # All dependencies
README.md
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Input File Format

Each `.txt` file should have one clause per line:

```
The tenant shall pay rent on the first day of each month.
The landlord is responsible for structural repairs.
Either party may terminate this agreement with 30 days written notice.
```
