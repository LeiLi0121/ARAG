"""
Evaluation module and CLI script.

Metrics:
  - Exact Match (EM)
  - Token-level F1
  - Retrieval Recall@k  (are the gold supporting-fact titles in the top-k retrieved docs?)

Usage:
  python evaluate.py
  python evaluate.py --predictions results/predictions.jsonl --samples results/samples.jsonl
"""

import argparse
import json
import re
import string
from collections import Counter
from typing import Dict, List


# ── String normalisation (follows SQuAD / HotpotQA convention) ───────────────

def normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


# ── Metric functions ──────────────────────────────────────────────────────────

def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def f1_score(pred: str, gold: str) -> float:
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def retrieval_recall_at_k(
    retrieved_doc_ids: List[str],
    supporting_titles: List[str],
    k: int = 3,
) -> float:
    """
    Fraction of gold supporting-document titles that appear in the top-k
    retrieved document IDs.
    """
    if not supporting_titles:
        return 1.0
    top_k_ids = set(retrieved_doc_ids[:k])
    hits = sum(1 for title in supporting_titles if title in top_k_ids)
    return hits / len(supporting_titles)


# ── Aggregation ───────────────────────────────────────────────────────────────

def evaluate_from_files(predictions_path: str, samples_path: str, recall_k: int = 3) -> Dict:
    with open(predictions_path) as f:
        preds = {json.loads(line)["id"]: json.loads(line) for line in f}

    with open(samples_path) as f:
        golds = {json.loads(line)["id"]: json.loads(line) for line in f}

    em_list, f1_list, recall_list = [], [], []

    for qid, pred in preds.items():
        if qid not in golds:
            continue
        gold = golds[qid]
        answer_gold = gold["answer"]
        answer_pred = pred.get("answer", "")

        em_list.append(exact_match(answer_pred, answer_gold))
        f1_list.append(f1_score(answer_pred, answer_gold))

        supporting_titles = gold.get("supporting_facts", {}).get("title", [])
        retrieved_ids = pred.get("retrieved_doc_ids", [])
        recall_list.append(retrieval_recall_at_k(retrieved_ids, supporting_titles, k=recall_k))

    n = len(em_list)
    return {
        "num_samples": n,
        "exact_match": sum(em_list) / n if n else 0.0,
        "f1": sum(f1_list) / n if n else 0.0,
        f"retrieval_recall@{recall_k}": sum(recall_list) / n if n else 0.0,
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Agentic RAG predictions")
    parser.add_argument("--predictions", default="results/predictions.jsonl",
                        help="Path to predictions JSONL")
    parser.add_argument("--samples", default="results/samples.jsonl",
                        help="Path to ground-truth samples JSONL")
    parser.add_argument("--recall-k", type=int, default=3,
                        help="k for Retrieval Recall@k")
    args = parser.parse_args()

    metrics = evaluate_from_files(args.predictions, args.samples, recall_k=args.recall_k)

    print("\n=== Evaluation Results ===")
    for key, val in metrics.items():
        if isinstance(val, float):
            print(f"  {key}: {val:.4f}")
        else:
            print(f"  {key}: {val}")
