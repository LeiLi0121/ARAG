from dataclasses import dataclass, field


@dataclass
class Config:
    # ── LLM ──────────────────────────────────────────────────────────────────
    llm_model_name: str = "Qwen/Qwen2.5-3B-Instruct"
    llm_max_new_tokens: int = 512
    llm_temperature: float = 0.1
    llm_device: str = "auto"          # "auto" | "cpu" | "cuda"

    # ── Embeddings ────────────────────────────────────────────────────────────
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "cpu"

    # ── Reranker ──────────────────────────────────────────────────────────────
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    use_reranker: bool = True

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retrieval_mode: str = "hybrid"    # "dense" | "bm25" | "hybrid"
    retrieval_top_k: int = 10         # candidates before reranking
    rerank_top_k: int = 3             # docs kept after reranking
    dense_weight: float = 0.5
    bm25_weight: float = 0.5

    # ── Agent loop ────────────────────────────────────────────────────────────
    max_iterations: int = 3

    # ── Paths ─────────────────────────────────────────────────────────────────
    data_dir: str = "data"
    faiss_index_path: str = "data/faiss.index"
    corpus_path: str = "data/corpus.pkl"
    bm25_index_path: str = "data/bm25.pkl"
    results_dir: str = "results"
    predictions_path: str = "results/predictions.jsonl"
    samples_path: str = "results/samples.jsonl"

    # ── Dataset ───────────────────────────────────────────────────────────────
    hotpotqa_split: str = "validation"
    max_samples: int = 500


DEFAULT_CONFIG = Config()
