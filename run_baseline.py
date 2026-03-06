"""
Baseline runner script.

Loads the pre-built index and runs the Agentic RAG pipeline over a HotpotQA subset.
Predictions are written to results/predictions.jsonl (one JSON object per line).
Ground-truth answers are mirrored to results/samples.jsonl for the evaluator.

Usage:
  python run_baseline.py
  python run_baseline.py --llm-model Qwen/Qwen2.5-3B-Instruct --max-samples 100
  python run_baseline.py --retrieval-mode bm25 --no-reranker
"""

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from agent import AgentLLM
from config import Config, DEFAULT_CONFIG
from dataset import load_hotpotqa
from pipeline import AgenticRAGPipeline
from retriever import BM25Retriever, DenseRetriever, HybridRetriever, Reranker


# ── Retriever factory ─────────────────────────────────────────────────────────

def load_retriever(config: Config):
    dense = DenseRetriever(config.embedding_model_name, device=config.embedding_device)
    dense.load(config.faiss_index_path, config.corpus_path)

    bm25 = BM25Retriever()
    bm25.load(config.bm25_index_path)

    if config.retrieval_mode == "dense":
        return dense
    if config.retrieval_mode == "bm25":
        return bm25
    return HybridRetriever(dense, bm25, config.dense_weight, config.bm25_weight)


# ── Main ──────────────────────────────────────────────────────────────────────

def run_baseline(config: Config = DEFAULT_CONFIG) -> None:
    Path(config.results_dir).mkdir(parents=True, exist_ok=True)

    print("── Loading dataset ─────────────────────────────────────────────────")
    samples = load_hotpotqa(split=config.hotpotqa_split, max_samples=config.max_samples)
    print(f"  {len(samples)} samples loaded\n")

    print("── Loading retriever ───────────────────────────────────────────────")
    retriever = load_retriever(config)
    reranker = Reranker(config.reranker_model_name) if config.use_reranker else None
    print(f"  mode={config.retrieval_mode}, reranker={'yes' if reranker else 'no'}\n")

    print("── Loading LLM ─────────────────────────────────────────────────────")
    agent = AgentLLM(config)
    pipeline = AgenticRAGPipeline(agent, retriever, reranker, config)
    print()

    print("── Running pipeline ────────────────────────────────────────────────")
    with (
        open(config.predictions_path, "w") as pred_f,
        open(config.samples_path, "w") as sample_f,
    ):
        for sample in tqdm(samples, desc="Inference"):
            result = pipeline.run(sample["question"])
            result["id"] = sample["id"]

            pred_f.write(json.dumps(result) + "\n")
            pred_f.flush()

            gold = {
                "id": sample["id"],
                "question": sample["question"],
                "answer": sample["answer"],
                "supporting_facts": sample.get("supporting_facts", {}),
            }
            sample_f.write(json.dumps(gold) + "\n")
            sample_f.flush()

    print(f"\nPredictions saved → {config.predictions_path}")
    print(f"Ground-truth saved → {config.samples_path}")
    print('\nRun  python evaluate.py  to compute metrics.')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Agentic RAG baseline on HotpotQA")
    parser.add_argument("--llm-model", default=DEFAULT_CONFIG.llm_model_name)
    parser.add_argument(
        "--embedding-model", default=DEFAULT_CONFIG.embedding_model_name
    )
    parser.add_argument(
        "--retrieval-mode",
        default=DEFAULT_CONFIG.retrieval_mode,
        choices=["dense", "bm25", "hybrid"],
    )
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_CONFIG.max_iterations)
    parser.add_argument("--max-samples", type=int, default=DEFAULT_CONFIG.max_samples)
    parser.add_argument(
        "--no-reranker", action="store_true", help="Disable cross-encoder reranking"
    )
    args = parser.parse_args()

    config = Config(
        llm_model_name=args.llm_model,
        embedding_model_name=args.embedding_model,
        retrieval_mode=args.retrieval_mode,
        max_iterations=args.max_iterations,
        max_samples=args.max_samples,
        use_reranker=not args.no_reranker,
    )
    run_baseline(config)
