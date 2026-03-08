# Agentic RAG Baseline

A clean, modular Python implementation of an **Agentic Retrieval-Augmented Generation** system built with LangGraph.  
Designed as a research baseline that can be extended with reinforcement learning.

---

## Architecture

```
User Question
    │
    ▼
 reason          ← LLM decides: is retrieval needed? rewrites query
    │
    ├─(no)──────────────────────────────────────┐
    │                                           │
    ▼                                           │
 retrieve        ← Dense (FAISS+BGE) + BM25    │
    │               Hybrid fusion               │
    ▼                                           │
 rerank          ← Cross-encoder               │
    │                                           │
    ▼                                           │
 judge           ← LLM checks: sufficient?     │
    │                                           │
    ├─(no, refine query)──► retrieve (loop)     │
    │                                           │
    ▼                                           ▼
 answer          ← LLM generates final answer ◄─┘
```

The key difference from vanilla RAG is that **retrieval is iterative and agent-controlled**.

---

## Project Structure

```
ARag/
├── config.py         # All hyperparameters and paths
├── prompts.py        # All LLM prompt templates
├── retriever.py      # Dense, BM25, Hybrid retriever + Reranker
├── agent.py          # LLM wrapper with decide/rewrite/judge/answer methods
├── pipeline.py       # LangGraph state machine
├── dataset.py        # HotpotQA loader + corpus extractor
├── evaluate.py       # EM, F1, Retrieval Recall@k
├── build_index.py    # Runner: build FAISS + BM25 index
├── run_baseline.py   # Runner: run inference
└── requirements.txt
```

---

## Setup

```bash
pip install -r requirements.txt
```

> **GPU recommended** for the LLM. The embedding model and reranker run fine on CPU.

---

## Quick Start

### 1 — Build the index

```bash
# Default: BGE-small, 500 HotpotQA validation samples
python build_index.py

# Larger embedding model
python build_index.py --embedding-model BAAI/bge-base-en-v1.5 --max-samples 1000
```

### 2 — Run the baseline

```bash
# Default: Qwen2.5-3B-Instruct, hybrid retrieval, 500 samples
python run_baseline.py

# Custom options
python run_baseline.py \
    --llm-model Qwen/Qwen2.5-3B-Instruct \
    --retrieval-mode hybrid \
    --max-iterations 3 \
    --max-samples 200
```

### 3 — Evaluate

```bash
python evaluate.py

# Custom paths or k
python evaluate.py --predictions results/predictions.jsonl --recall-k 5
```

### 4 — RL 训练与评估

训练 LoRA（示例：3 epoch，dense reward，W&B 记录）：

```bash
python rl_train.py \
  --num-epochs 3 \
  --num-rollouts 4 \
  --batch-size 1 \
  --lr 1e-6 \
  --max-train-samples 500 \
  --train-offset 200 \
  --wandb-project arag_rl \
  --wandb-run-name dense-reward-v1
```

用训练好的 checkpoint 做推理并评估：

```bash
python rl_train.py --eval-only --lora-path checkpoints/epoch_3
python evaluate.py
```

---

## Current Performance

在 200 条 HotpotQA 验证样本上的评估结果（`python evaluate.py`，默认 hybrid retrieval，recall@3）：

| Model | Exact Match | F1 | Retrieval Recall@3 |
|-------|-------------|-----|---------------------|
| **Qwen2.5-3B-Instruct** | 0.2900 | 0.3910 | 0.5357 |
| **Qwen2.5-3B-Instruct (RL 后)** | 0.3100 | 0.4106 | 0.7444 |
| **Qwen2.5-7B-Instruct** | 0.3850 | 0.4983 | 0.7511 |

---

## Configuration

All settings live in `config.py` as a `Config` dataclass with sensible defaults.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `llm_model_name` | `Qwen/Qwen2.5-3B-Instruct` | HuggingFace model ID |
| `embedding_model_name` | `BAAI/bge-small-en-v1.5` | Sentence-Transformer model |
| `reranker_model_name` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranker |
| `retrieval_mode` | `hybrid` | `dense` / `bm25` / `hybrid` |
| `retrieval_top_k` | `10` | Candidates before reranking |
| `rerank_top_k` | `3` | Docs kept after reranking |
| `max_iterations` | `3` | Max retrieval loop iterations |
| `max_samples` | `500` | HotpotQA samples to evaluate |

---

## Retrieval Modes

| Mode | Description |
|------|-------------|
| `dense` | FAISS inner-product search on BGE embeddings |
| `bm25` | BM25Okapi keyword matching |
| `hybrid` | Normalised score fusion of both (configurable weights) |

---

## Prompts

All prompts are in `prompts.py`:

| Prompt | Purpose |
|--------|---------|
| `RETRIEVAL_DECISION_PROMPT` | Agent decides YES/NO to retrieve |
| `QUERY_REWRITE_PROMPT` | Rewrites question → search query |
| `QUERY_REFINEMENT_PROMPT` | Refines query on subsequent iterations |
| `EVIDENCE_SUFFICIENCY_PROMPT` | Agent judges if docs are sufficient |
| `FINAL_ANSWER_PROMPT` | Generates grounded answer |
| `NO_RETRIEVAL_ANSWER_PROMPT` | Answers from parametric knowledge |

---

## Extending to Reinforcement Learning

The `AgentState` in `pipeline.py` tracks `iteration`, `sufficient`, and `retrieved_docs` at every step — all of which can serve as signals for reward shaping.  
Replace the heuristic decision functions in `agent.py` with a policy network to turn this into a trainable RL agent.
