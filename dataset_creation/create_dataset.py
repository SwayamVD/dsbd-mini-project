"""
create_dataset.py

Reads all legal documents from the `documents/` subfolder (PDF or TXT),
extracts clauses using Ollama, then generates entailment / contradiction /
neutral sentence pairs and appends them to a CSV dataset in SNLI format.

Usage:
    python create_dataset.py
    python create_dataset.py --output my_dataset.csv --model llama3
    python create_dataset.py --doc path/to/single_doc.pdf   (single file override)
"""

import argparse
import csv
import json
import os
import re
import sys
import time

import pdfplumber
from pypdf import PdfReader
import requests

# ── Config ────────────────────────────────────────────────────────────────────
OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.1"
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENTS_DIR = os.path.join(_BASE_DIR, "document")
DEFAULT_OUTPUT = os.path.join(_BASE_DIR, "legal_nli_dataset.csv")
CSV_COLUMNS = ["sentence1", "sentence2", "gold_label"]
LABELS = ["entailment", "contradiction", "neutral"]
SUPPORTED_EXTENSIONS = (".pdf", ".txt")


# ── Ollama helper ─────────────────────────────────────────────────────────────
def ollama_generate(prompt: str, model: str) -> str:
    """Send a prompt to the local Ollama model and return the response text."""
    payload = {"model": model, "prompt": prompt, "stream": False}
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.ConnectionError:
        print("[ERROR] Cannot connect to Ollama. Make sure it is running: `ollama serve`")
        sys.exit(1)
    except requests.exceptions.Timeout:
        print("[WARN] Ollama request timed out. Skipping this clause.")
        return ""


# ── Document helpers ──────────────────────────────────────────────────────────
def extract_text(path: str) -> str:
    """Extract plain text from a PDF or TXT file.
    Tries pdfplumber first, falls back to pypdf if no text is extracted.
    """
    if path.lower().endswith(".pdf"):
        # Try pdfplumber first
        text = ""
        try:
            with pdfplumber.open(path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
        except Exception:
            pass

        # Fallback to pypdf
        if not text.strip():
            try:
                reader = PdfReader(path)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            except Exception as e:
                print(f"[WARN] pypdf extraction failed: {e}")

        return text
    else:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()


def extract_clauses_with_llm(text: str, model: str) -> list[str]:
    """Ask the LLM to identify legal clauses from the document text."""
    # Truncate very long documents to avoid context overflow
    truncated = text[:6000] if len(text) > 6000 else text

    prompt = f"""You are a legal document analyst.
Extract all distinct legal clauses from the document below.
Return ONLY a JSON array of strings, where each string is one clause.
Do not include any explanation or extra text — just the JSON array.

Document:
\"\"\"
{truncated}
\"\"\"

JSON array of clauses:"""

    raw = ollama_generate(prompt, model)

    # Try to parse JSON array from the response
    try:
        # Find the first '[' and last ']' to isolate the array
        start = raw.index("[")
        end = raw.rindex("]") + 1
        clauses = json.loads(raw[start:end])
        return [c.strip() for c in clauses if isinstance(c, str) and len(c.strip()) > 20]
    except (ValueError, json.JSONDecodeError):
        # Fallback: split by newlines / numbered list items
        print("[WARN] Could not parse JSON from clause extraction. Falling back to line split.")
        lines = re.split(r"\n+", raw)
        clauses = []
        for line in lines:
            line = re.sub(r"^\s*[\d\-\*\.\)]+\s*", "", line).strip()
            if len(line) > 20:
                clauses.append(line)
        return clauses


def generate_pairs(clause: str, model: str) -> list[dict]:
    """
    For a given clause (sentence1), generate three sentence2 variants:
    entailment, contradiction, neutral.
    Returns a list of dicts with keys: sentence1, sentence2, gold_label.
    """
    prompt = f"""You are an NLP data annotator creating training data for Natural Language Inference (NLI).

Given the following legal clause as sentence1, generate exactly 3 sentences:
1. ENTAILMENT   – a sentence that is clearly true / logically follows from sentence1
2. CONTRADICTION – a sentence that directly contradicts sentence1
3. NEUTRAL      – a sentence that is related to the topic but neither entails nor contradicts sentence1

Return ONLY a JSON object with this exact structure (no extra text):
{{
  "entailment": "<sentence>",
  "contradiction": "<sentence>",
  "neutral": "<sentence>"
}}

Sentence1: \"{clause}\"

JSON:"""

    raw = ollama_generate(prompt, model)
    if not raw:
        return []

    try:
        start = raw.index("{")
        end = raw.rindex("}") + 1
        data = json.loads(raw[start:end])
        pairs = []
        for label in LABELS:
            sentence2 = data.get(label, "").strip()
            if sentence2:
                pairs.append({
                    "sentence1": clause,
                    "sentence2": sentence2,
                    "gold_label": label,
                })
        return pairs
    except (ValueError, json.JSONDecodeError) as e:
        print(f"[WARN] Could not parse pair JSON for clause: {clause[:60]}... | Error: {e}")
        return []


# ── CSV helpers ───────────────────────────────────────────────────────────────
def init_csv(path: str):
    """Create the CSV with headers if it doesn't exist yet."""
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
        print(f"[INFO] Created new dataset file: {path}")
    else:
        print(f"[INFO] Appending to existing dataset: {path}")


def append_rows(path: str, rows: list[dict]):
    """Append a list of row dicts to the CSV."""
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writerows(rows)


def count_rows(path: str) -> int:
    """Return the number of data rows (excluding header) in the CSV."""
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f) - 1  # subtract header


# ── Document discovery ────────────────────────────────────────────────────────
def collect_documents(doc_override: str | None) -> list[str]:
    """
    Return a list of document paths to process.
    If --doc is given, use only that file.
    Otherwise scan dataset_creation/documents/ for all PDFs and TXTs.
    """
    if doc_override:
        if not os.path.exists(doc_override):
            print(f"[ERROR] Document not found: {doc_override}")
            sys.exit(1)
        return [doc_override]

    if not os.path.isdir(DOCUMENTS_DIR):
        print(f"[ERROR] Documents folder not found: {DOCUMENTS_DIR}")
        print("        Create it and drop your legal PDFs/TXTs inside, then re-run.")
        sys.exit(1)

    docs = sorted([
        os.path.join(DOCUMENTS_DIR, f)
        for f in os.listdir(DOCUMENTS_DIR)
        if f.lower().endswith(SUPPORTED_EXTENSIONS)
    ])

    if not docs:
        print(f"[ERROR] No PDF or TXT files found in: {DOCUMENTS_DIR}")
        sys.exit(1)

    return docs


def process_document(doc_path: str, output_csv: str, model: str, rows_so_far: int) -> int:
    """Process a single document and return the number of rows added."""
    print(f"\n{'='*60}")
    print(f"[DOC] {os.path.basename(doc_path)}")
    print(f"{'='*60}")

    # Extract text
    print("[STEP 1] Extracting text...")
    text = extract_text(doc_path)
    print(f"         {len(text)} characters extracted.")

    # Extract clauses
    print("[STEP 2] Extracting legal clauses with LLM...")
    clauses = extract_clauses_with_llm(text, model)
    print(f"         {len(clauses)} clauses found.")

    if not clauses:
        print("[WARN] No clauses extracted. Skipping this document.")
        return 0

    # Generate pairs
    print("[STEP 3] Generating NLI pairs...\n")
    added = 0

    for i, clause in enumerate(clauses, 1):
        print(f"  [{i}/{len(clauses)}] {clause[:80]}{'...' if len(clause) > 80 else ''}")
        pairs = generate_pairs(clause, model)

        if pairs:
            append_rows(output_csv, pairs)
            added += len(pairs)
            print(f"           → +{len(pairs)} rows  (dataset total: {rows_so_far + added})")
        else:
            print(f"           → Skipped")

        time.sleep(0.5)

    return added


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Generate NLI dataset from legal documents using Ollama."
    )
    parser.add_argument(
        "--doc", default=None,
        help="(Optional) Path to a single document. Omit to process all files in dataset_creation/documents/"
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="Output CSV file path")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model name (default: llama3)")
    args = parser.parse_args()

    docs = collect_documents(args.doc)

    print(f"[INFO] Model      : {args.model}")
    print(f"[INFO] Output CSV : {args.output}")
    print(f"[INFO] Documents  : {len(docs)} file(s) to process")
    for d in docs:
        print(f"         • {os.path.basename(d)}")

    init_csv(args.output)
    total_rows = count_rows(args.output)
    grand_total_added = 0

    for doc_path in docs:
        added = process_document(doc_path, args.output, args.model, total_rows)
        total_rows += added
        grand_total_added += added

    print(f"\n{'='*60}")
    print(f"[DONE] {grand_total_added} rows added across {len(docs)} document(s).")
    print(f"       Dataset total: {total_rows} records")
    print(f"       Saved to     : {args.output}")


if __name__ == "__main__":
    main()
