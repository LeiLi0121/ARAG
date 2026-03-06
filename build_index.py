"""
Index builder script.

Downloads the HotpotQA corpus and builds:
  - FAISS dense index  (data/faiss.index + data/corpus.pkl)
  - BM25 index         (data/bm25.pkl)

Usage:
  python build_index.py
  python build_index.py --embedding-model BAAI/bge-base-en-v1.5 --max-samples 1000
"""

import argparse
from pathlib import Path

from config import Config, DEFAULT_CONFIG
from dataset import extract_corpus
from retriever import BM25Retriever, DenseRetriever


def build_index(config: Config = DEFAULT_CONFIG) -> None:
    Path(config.data_dir).mkdir(parents=True, exist_ok=True)

    print("── Step 1/3  Extracting corpus from HotpotQA ──────────────────────")
    corpus = extract_corpus(split=config.hotpotqa_split, max_samples=config.max_samples)
    print(f"  Extracted {len(corpus)} unique paragraphs\n")

    print("── Step 2/3  Building BM25 index ──────────────────────────────────")
    bm25 = BM25Retriever()
    bm25.build_index(corpus)
    bm25.save(config.bm25_index_path)
    print(f"  Saved → {config.bm25_index_path}\n")

    print(f"── Step 3/3  Building dense index ({config.embedding_model_name}) ─")
    dense = DenseRetriever(config.embedding_model_name, device=config.embedding_device)
    dense.build_index(corpus)
    dense.save(config.faiss_index_path, config.corpus_path)
    print(f"  Saved → {config.faiss_index_path}, {config.corpus_path}\n")

    print("Done. Index is ready.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS and BM25 indices from HotpotQA")
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_CONFIG.embedding_model_name,
        help="SentenceTransformer model name for dense index",
    )
    parser.add_argument(
        "--embedding-device",
        default=DEFAULT_CONFIG.embedding_device,
        choices=["cpu", "cuda"],
    )
    parser.add_argument(
        "--split",
        default=DEFAULT_CONFIG.hotpotqa_split,
        choices=["train", "validation", "test"],
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=DEFAULT_CONFIG.max_samples,
        help="Max number of QA samples to draw the corpus from",
    )
    args = parser.parse_args()

    config = Config(
        embedding_model_name=args.embedding_model,
        embedding_device=args.embedding_device,
        hotpotqa_split=args.split,
        max_samples=args.max_samples,
    )
    build_index(config)
