"""
GRPO + LoRA training for Agentic RAG on HotpotQA.

Algorithm
---------
GRPO with PPO-clip (no separate frozen reference model).
The "old policy" log-probs are computed right after each rollout
(snapshot of the policy at rollout time), which is equivalent to the
PPO on-policy correction and saves ~14 GB vs keeping a second model.

Reward (per-step, dense)
------------------------
Each LLM call in the trajectory receives its own reward signal:

  retrieval_decision  →  0.5 × normalized retrieval advantage
  query_rewrite       →  1.0 × normalized retrieval advantage
  query_refine        →  1.0 × normalized retrieval advantage
  sufficiency_judge   →  per-step sufficiency reward  (-0.3 … +0.3)
  answer_gen          →  1.0 × normalized answer advantage (F1)

Retrieval reward = recall(gold∩retrieved / gold) × (1 / iterations)
  → rewards finding gold supporting docs early; -0.2 if nothing found.
Sufficiency reward = correct YES/NO judgment given gold docs known.
Answer reward = token-level F1 between prediction and gold answer.

Per-step advantages for retrieval and answer steps are normalised
within each group of rollouts for the same question (GRPO style).
Sufficiency rewards use their raw scale (−0.3 … +0.3) directly as
advantages, since they have a well-defined absolute meaning.

Zero changes to existing files
-------------------------------
LoRARecordingAgentLLM is a subclass of AgentLLM that:
  - overrides _load_model  →  adds LoRA adapters (or loads a saved checkpoint)
  - overrides _call        →  records (step_type, fmt_prompt, response, ctx)
  - overrides each decision method → sets _pending_step_type / _pending_context

Everything else (pipeline.py, agent.py, run_baseline.py, …) is untouched.

Usage
-----
Training:
    python rl_train.py --wandb-project my_proj --wandb-run-name run1
    python rl_train.py --num-rollouts 4 --batch-size 1 --lr 1e-6

Evaluate a saved checkpoint:
    python rl_train.py --eval-only --lora-path checkpoints/epoch_2

Memory guidance (A100 40 GB):
    Qwen2.5-7B BF16 ≈ 14 GB → safe with LoRA rank 16, batch_size 1, num_rollouts 4.
    Raise batch_size / rank only if VRAM allows.
"""

import argparse
import json
import re
import string
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from torch.optim import AdamW
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import pipeline as hf_pipeline
from langchain_core.messages import HumanMessage
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

from agent import AgentLLM
from config import Config, DEFAULT_CONFIG
from dataset import load_hotpotqa
from pipeline import AgenticRAGPipeline
from retriever import BM25Retriever, DenseRetriever, Document, HybridRetriever, Reranker


# ── Text normalisation ─────────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def f1_score(pred: str, gold: str) -> float:
    pt = _normalize(pred).split()
    gt = _normalize(gold).split()
    if not pt or not gt:
        return 0.0
    common = Counter(pt) & Counter(gt)
    n = sum(common.values())
    if n == 0:
        return 0.0
    p, r = n / len(pt), n / len(gt)
    return 2 * p * r / (p + r)


# ── Per-step reward functions ──────────────────────────────────────────────────

def retrieval_quality_reward(
    retrieved_doc_ids: List[str],
    gold_titles: List[str],
    iterations: int,
) -> float:
    """
    Reward for the query-writing steps.

    - Partial recall of gold supporting docs × efficiency bonus (1/iterations).
    - Returns -0.2 when no gold doc was found at all (penalises skipping retrieval).
    - Returns 0.0 when gold_titles is empty (non-factoid questions).
    """
    if not gold_titles:
        return 0.0
    gold_set = set(gold_titles)
    found = gold_set & set(retrieved_doc_ids)
    if not found:
        return -0.2
    recall = len(found) / len(gold_set)
    efficiency = 1.0 / max(iterations, 1)   # iter=1 → 1.0, iter=2 → 0.5, iter=3 → 0.33
    return recall * efficiency


def sufficiency_reward_for_step(
    retrieved_doc_ids_at_step: List[str],
    gold_titles: List[str],
    response_text: str,
) -> float:
    """
    Reward for a single judge_sufficiency call.

    Uses the snapshot of retrieved docs at the moment of this call to determine
    ground-truth sufficiency, then compares to what the model actually output.

    Reward table:
      all gold found  + model says YES  →  +0.3  (correct stop)
      not all found   + model says NO   →  +0.2  (correct continue)
      not all found   + model says YES  →  -0.3  (premature stop — worst case)
      all gold found  + model says NO   →  -0.1  (unnecessary extra iteration)
    """
    if not gold_titles:
        return 0.0
    gold_set = set(gold_titles)
    all_found = gold_set.issubset(set(retrieved_doc_ids_at_step))
    model_says_yes = response_text.strip().upper().startswith("YES")

    if all_found and model_says_yes:
        return +0.3
    if not all_found and not model_says_yes:
        return +0.2
    if not all_found and model_says_yes:
        return -0.3
    return -0.1   # all_found but model says NO


# ── LoRA + recording subclass ──────────────────────────────────────────────────

class LoRARecordingAgentLLM(AgentLLM):
    """
    Subclass of AgentLLM that adds three capabilities without touching the
    original class:

    1. Wraps the underlying model with LoRA adapters (trainable parameters
       only, base model is frozen).
    2. Records every (step_type, formatted_prompt, response, context) tuple
       produced during a pipeline episode.
    3. Overrides each decision method to tag the step type and capture
       a snapshot of the relevant context (e.g. retrieved doc ids) so that
       per-step reward functions can be evaluated after the episode ends.
    """

    # Step-type constants
    STEP_RETRIEVAL_DECISION = "retrieval_decision"
    STEP_QUERY_REWRITE      = "query_rewrite"
    STEP_QUERY_REFINE       = "query_refine"
    STEP_SUFFICIENCY_JUDGE  = "sufficiency_judge"
    STEP_ANSWER_GEN         = "answer_gen"

    def __init__(
        self,
        config: Config,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_path: Optional[str] = None,
    ):
        self._lora_rank = lora_rank
        self._lora_alpha = lora_alpha
        self._lora_path = lora_path

        self.raw_model: Optional[torch.nn.Module] = None
        self.raw_tokenizer: Optional[AutoTokenizer] = None

        # trajectory: list of (step_type, fmt_prompt, response, context_dict)
        self.trajectory: List[Tuple[str, str, str, dict]] = []
        self._pending_step_type: str = "unknown"
        self._pending_context: dict = {}

        super().__init__(config)

    # ── Override: model loading ────────────────────────────────────────────────

    def _load_model(self) -> None:
        print(f"Loading model: {self.config.llm_model_name}")
        tokenizer = AutoTokenizer.from_pretrained(self.config.llm_model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            self.config.llm_model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map=self.config.llm_device,
        )

        if self._lora_path:
            model = PeftModel.from_pretrained(model, self._lora_path)
            print(f"  Loaded LoRA checkpoint from: {self._lora_path}")
        else:
            lora_cfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=self._lora_rank,
                lora_alpha=self._lora_alpha,
                target_modules=[
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj",
                ],
                lora_dropout=0.0,
                bias="none",
            )
            model = get_peft_model(model, lora_cfg)
            model.print_trainable_parameters()

        self.raw_model = model
        self.raw_tokenizer = tokenizer

        pipe = hf_pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=self.config.llm_max_new_tokens,
            temperature=self.config.llm_temperature,
            do_sample=self.config.llm_temperature > 0,
            return_full_text=False,
        )
        self.chat_model = ChatHuggingFace(llm=HuggingFacePipeline(pipeline=pipe))

    # ── Override: record every LLM call with step type ────────────────────────

    def _call(self, prompt: str) -> str:
        response = self.chat_model.invoke([HumanMessage(content=prompt)]).content.strip()

        fmt_prompt = self.raw_tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

        self.trajectory.append((
            self._pending_step_type,
            fmt_prompt,
            response,
            dict(self._pending_context),
        ))

        # Reset pending tags
        self._pending_step_type = "unknown"
        self._pending_context = {}
        return response

    # ── Overrides: tag step type before each call ──────────────────────────────

    def decide_retrieval(self, question: str) -> bool:
        self._pending_step_type = self.STEP_RETRIEVAL_DECISION
        self._pending_context = {}
        return super().decide_retrieval(question)

    def rewrite_query(self, question: str) -> str:
        self._pending_step_type = self.STEP_QUERY_REWRITE
        self._pending_context = {}
        return super().rewrite_query(question)

    def refine_query(self, question: str, previous_query: str, documents: List[Document]) -> str:
        self._pending_step_type = self.STEP_QUERY_REFINE
        self._pending_context = {"retrieved_doc_ids": [d.doc_id for d in documents]}
        return super().refine_query(question, previous_query, documents)

    def judge_sufficiency(self, question: str, documents: List[Document]) -> bool:
        self._pending_step_type = self.STEP_SUFFICIENCY_JUDGE
        # Snapshot the retrieved doc ids AT THIS MOMENT (before any further retrieval)
        self._pending_context = {"retrieved_doc_ids": [d.doc_id for d in documents]}
        return super().judge_sufficiency(question, documents)

    def generate_answer(self, question: str, documents: List[Document]) -> str:
        self._pending_step_type = self.STEP_ANSWER_GEN
        self._pending_context = {"retrieved_doc_ids": [d.doc_id for d in documents]}
        return super().generate_answer(question, documents)

    def clear_trajectory(self) -> None:
        self.trajectory = []
        self._pending_step_type = "unknown"
        self._pending_context = {}


# ── Log-probability computation ────────────────────────────────────────────────

def _token_log_probs(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    fmt_prompt: str,
    response: str,
) -> torch.Tensor:
    """
    Returns per-token log-probabilities of `response` conditioned on
    `fmt_prompt`.  Shape: (n_response_tokens,).
    """
    device = next(model.parameters()).device

    prompt_ids = tokenizer(
        fmt_prompt, return_tensors="pt", add_special_tokens=False
    ).input_ids
    full_ids = tokenizer(
        fmt_prompt + response, return_tensors="pt", add_special_tokens=False
    ).input_ids.to(device)

    n_prompt = prompt_ids.shape[1]

    logits = model(full_ids).logits[0]
    resp_logits = logits[n_prompt - 1 : -1]
    resp_ids = full_ids[0, n_prompt:]

    if resp_ids.numel() == 0:
        return torch.zeros(0, device=device)

    log_probs = F.log_softmax(resp_logits, dim=-1)
    return log_probs.gather(1, resp_ids.unsqueeze(1)).squeeze(1)


@torch.no_grad()
def compute_old_log_probs(model, tokenizer, fmt_prompt, response):
    return _token_log_probs(model, tokenizer, fmt_prompt, response)


def compute_new_log_probs(model, tokenizer, fmt_prompt, response):
    return _token_log_probs(model, tokenizer, fmt_prompt, response)


# ── Rollout ────────────────────────────────────────────────────────────────────

def run_rollout(
    pipeline: AgenticRAGPipeline,
    agent: LoRARecordingAgentLLM,
    question: str,
    gold_answer: str,
    gold_titles: List[str],
) -> Dict:
    """
    Runs one complete pipeline episode and returns the trajectory with
    old log-probs already computed (snapshot of the current policy),
    plus per-step rewards derived from gold supporting doc titles.
    """
    agent.clear_trajectory()
    agent.raw_model.eval()

    with torch.no_grad():
        result = pipeline.run(question)

    retrieved_ids = result["retrieved_doc_ids"]
    iterations = result["iterations"]

    # Compute old log-probs immediately (policy snapshot)
    old_lps = [
        compute_old_log_probs(agent.raw_model, agent.raw_tokenizer, fp, r)
        for _, fp, r, _ in agent.trajectory
    ]

    # Rollout-level rewards (used for GRPO normalisation)
    retr_reward = (
        retrieval_quality_reward(retrieved_ids, gold_titles, iterations)
        if iterations > 0
        else -0.2   # penalise skipping retrieval entirely
    )
    ans_reward = f1_score(result["answer"], gold_answer)

    # Per-step reward: only sufficiency_judge steps have a step-specific value;
    # other steps use the rollout-level advantage computed in grpo_step.
    step_rewards: List[Optional[float]] = []
    for step_type, _fp, response, ctx in agent.trajectory:
        if step_type == LoRARecordingAgentLLM.STEP_SUFFICIENCY_JUDGE:
            step_rewards.append(sufficiency_reward_for_step(
                ctx.get("retrieved_doc_ids", []),
                gold_titles,
                response,
            ))
        else:
            step_rewards.append(None)   # will use rollout-level advantage

    return {
        "trajectory": list(agent.trajectory),   # [(step_type, fmt_prompt, response, ctx)]
        "old_log_probs": old_lps,
        "step_rewards": step_rewards,
        "retrieval_reward": retr_reward,
        "answer_reward": ans_reward,
        "answer": result["answer"],
        "iterations": iterations,
    }


# ── GRPO loss + backward ────────────────────────────────────────────────────────

def _normalize_rewards(rewards: torch.Tensor) -> torch.Tensor:
    if rewards.std() < 1e-8:
        return torch.zeros_like(rewards)
    return (rewards - rewards.mean()) / (rewards.std() + 1e-8)


def grpo_step(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    rollouts: List[Dict],
    clip_eps: float = 0.2,
) -> Tuple[float, int]:
    """
    Per-step GRPO loss.

    Advantage assignment by step type:
      query_rewrite / query_refine  →  normalised retrieval advantage
      answer_gen                    →  normalised answer advantage (F1)
      retrieval_decision            →  0.5 × normalised retrieval advantage
      sufficiency_judge             →  raw per-step sufficiency reward
      unknown / other               →  skipped

    .backward() is called immediately after each pair to avoid holding
    the full computation graph in memory.
    """
    retr_rewards = torch.tensor(
        [r["retrieval_reward"] for r in rollouts], dtype=torch.float32
    )
    ans_rewards = torch.tensor(
        [r["answer_reward"] for r in rollouts], dtype=torch.float32
    )

    norm_retr = _normalize_rewards(retr_rewards)
    norm_ans  = _normalize_rewards(ans_rewards)

    total_loss = 0.0
    n_pairs = 0

    for rollout, retr_adv, ans_adv in zip(rollouts, norm_retr, norm_ans):
        retr_adv_val = retr_adv.item()
        ans_adv_val  = ans_adv.item()

        for (step_type, fmt_prompt, response, _ctx), old_lp, step_r in zip(
            rollout["trajectory"],
            rollout["old_log_probs"],
            rollout["step_rewards"],
        ):
            if not response.strip() or old_lp.numel() == 0:
                continue

            # ── Assign advantage ──────────────────────────────────────────────
            if step_type == LoRARecordingAgentLLM.STEP_ANSWER_GEN:
                adv = ans_adv_val
            elif step_type in (
                LoRARecordingAgentLLM.STEP_QUERY_REWRITE,
                LoRARecordingAgentLLM.STEP_QUERY_REFINE,
            ):
                adv = retr_adv_val
            elif step_type == LoRARecordingAgentLLM.STEP_RETRIEVAL_DECISION:
                adv = retr_adv_val * 0.5
            elif step_type == LoRARecordingAgentLLM.STEP_SUFFICIENCY_JUDGE:
                if step_r is None:
                    continue
                adv = step_r   # raw reward — scale is ±0.3, no further normalisation
            else:
                continue   # unknown step, skip

            model.eval()
            new_lp = compute_new_log_probs(model, tokenizer, fmt_prompt, response)
            if new_lp.numel() == 0:
                continue

            n = min(new_lp.numel(), old_lp.numel())
            new_lp      = new_lp[:n]
            old_lp_det  = old_lp[:n].detach().to(new_lp.device)

            ratio  = (new_lp - old_lp_det).exp()
            surr1  = ratio * adv
            surr2  = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
            loss   = -torch.min(surr1, surr2).mean()

            loss.backward()
            total_loss += loss.item()
            n_pairs    += 1

    return total_loss, n_pairs


# ── Retriever factory ──────────────────────────────────────────────────────────

def _load_retriever(config: Config):
    dense = DenseRetriever(config.embedding_model_name, device=config.embedding_device)
    dense.load(config.faiss_index_path, config.corpus_path)
    bm25 = BM25Retriever()
    bm25.load(config.bm25_index_path)
    if config.retrieval_mode == "dense":
        return dense
    if config.retrieval_mode == "bm25":
        return bm25
    return HybridRetriever(dense, bm25, config.dense_weight, config.bm25_weight)


# ── Training loop ──────────────────────────────────────────────────────────────

def train(
    config: Config,
    num_epochs: int = 3,
    num_rollouts: int = 4,
    batch_size: int = 1,
    lr: float = 1e-6,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    clip_eps: float = 0.2,
    max_train_samples: int = 500,
    train_offset: int = 0,
    save_dir: str = "checkpoints",
    lora_path: Optional[str] = None,
    wandb_project: Optional[str] = None,
    wandb_run_name: Optional[str] = None,
) -> None:
    import random

    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # ── Dataset ────────────────────────────────────────────────────────────────
    print("── Loading dataset ─────────────────────────────────────────────────")
    all_samples = load_hotpotqa(
        split=config.hotpotqa_split,
        max_samples=train_offset + max_train_samples,
    )
    samples = all_samples[train_offset:]
    print(f"  {len(samples)} training samples (offset={train_offset})\n")

    # ── Retriever ──────────────────────────────────────────────────────────────
    print("── Loading retriever ───────────────────────────────────────────────")
    retriever = _load_retriever(config)
    reranker = Reranker(config.reranker_model_name) if config.use_reranker else None
    print(f"  mode={config.retrieval_mode}, reranker={'yes' if reranker else 'no'}\n")

    # ── Policy model (LoRA) ────────────────────────────────────────────────────
    print("── Loading policy model (LoRA) ─────────────────────────────────────")
    agent = LoRARecordingAgentLLM(
        config,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_path=lora_path,
    )
    pipeline = AgenticRAGPipeline(agent, retriever, reranker, config)

    optimizer = AdamW(
        [p for p in agent.raw_model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.0,
    )

    log_path = Path(save_dir) / "train_log.jsonl"
    global_step = 0

    # ── WandB ──────────────────────────────────────────────────────────────────
    use_wandb = _WANDB_AVAILABLE and wandb_project is not None
    if use_wandb:
        wandb.init(
            project=wandb_project,
            name=wandb_run_name,
            config={
                "model": config.llm_model_name,
                "retrieval_mode": config.retrieval_mode,
                "num_epochs": num_epochs,
                "num_rollouts": num_rollouts,
                "batch_size": batch_size,
                "lr": lr,
                "lora_rank": lora_rank,
                "lora_alpha": lora_alpha,
                "clip_eps": clip_eps,
                "max_train_samples": max_train_samples,
                "train_offset": train_offset,
                "max_iterations": config.max_iterations,
                "reward": "dense_per_step",
            },
        )
        print(f"  WandB run: {wandb.run.url}\n")
    elif wandb_project is not None:
        print("  [warn] wandb not installed, skipping. Run: pip install wandb\n")

    print("\n── Training ─────────────────────────────────────────────────────────")
    for epoch in range(num_epochs):
        random.shuffle(samples)

        epoch_retr_rewards: List[float] = []
        epoch_ans_rewards:  List[float] = []
        epoch_losses:       List[float] = []

        pbar = tqdm(
            range(0, len(samples), batch_size),
            desc=f"Epoch {epoch + 1}/{num_epochs}",
        )
        for batch_start in pbar:
            batch = samples[batch_start : batch_start + batch_size]
            optimizer.zero_grad()

            batch_loss       = 0.0
            batch_retr_r     = 0.0
            batch_ans_r      = 0.0

            for sample in batch:
                question     = sample["question"]
                gold         = sample["answer"]
                gold_titles  = sample.get("supporting_facts", {}).get("title", [])

                rollouts = [
                    run_rollout(pipeline, agent, question, gold, gold_titles)
                    for _ in range(num_rollouts)
                ]

                mean_retr = sum(r["retrieval_reward"] for r in rollouts) / num_rollouts
                mean_ans  = sum(r["answer_reward"]    for r in rollouts) / num_rollouts
                batch_retr_r += mean_retr
                batch_ans_r  += mean_ans
                epoch_retr_rewards.append(mean_retr)
                epoch_ans_rewards.append(mean_ans)

                loss_val, n_pairs = grpo_step(
                    agent.raw_model, agent.raw_tokenizer, rollouts, clip_eps
                )
                batch_loss += loss_val
                if loss_val:
                    epoch_losses.append(loss_val)

            torch.nn.utils.clip_grad_norm_(
                [p for p in agent.raw_model.parameters() if p.requires_grad],
                max_norm=1.0,
            )
            optimizer.step()
            global_step += 1

            mean_retr_batch = batch_retr_r / len(batch)
            mean_ans_batch  = batch_ans_r  / len(batch)
            mean_loss_batch = batch_loss   / len(batch)

            pbar.set_postfix(
                loss=f"{mean_loss_batch:.4f}",
                retr_r=f"{mean_retr_batch:.3f}",
                ans_r=f"{mean_ans_batch:.3f}",
            )

            log_entry = {
                "epoch": epoch + 1,
                "step": global_step,
                "loss": round(mean_loss_batch, 6),
                "mean_retrieval_reward": round(mean_retr_batch, 4),
                "mean_answer_reward": round(mean_ans_batch, 4),
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(log_entry) + "\n")

            if use_wandb:
                wandb.log({
                    "train/loss":                    log_entry["loss"],
                    "train/rewards/retrieval_reward": log_entry["mean_retrieval_reward"],
                    "train/rewards/answer_reward":   log_entry["mean_answer_reward"],
                    "epoch": epoch + 1,
                }, step=global_step)

        avg_retr = sum(epoch_retr_rewards) / max(len(epoch_retr_rewards), 1)
        avg_ans  = sum(epoch_ans_rewards)  / max(len(epoch_ans_rewards),  1)
        avg_loss = sum(epoch_losses)       / max(len(epoch_losses),       1)
        print(
            f"  Epoch {epoch + 1} complete │ "
            f"avg_retr_r={avg_retr:.4f} │ avg_ans_r={avg_ans:.4f} │ avg_loss={avg_loss:.6f}"
        )

        if use_wandb:
            wandb.log({
                "epoch/avg_retrieval_reward": avg_retr,
                "epoch/avg_answer_reward":    avg_ans,
                "epoch/avg_loss":             avg_loss,
                "epoch": epoch + 1,
            }, step=global_step)

        ckpt_dir = Path(save_dir) / f"epoch_{epoch + 1}"
        agent.raw_model.save_pretrained(str(ckpt_dir))
        agent.raw_tokenizer.save_pretrained(str(ckpt_dir))
        print(f"  Checkpoint saved → {ckpt_dir}\n")

    if use_wandb:
        wandb.finish()
    print("Training complete.")


# ── Eval-only mode ─────────────────────────────────────────────────────────────

def evaluate(
    config: Config,
    lora_path: str,
    max_eval_samples: int = 200,
) -> None:
    Path(config.results_dir).mkdir(parents=True, exist_ok=True)

    print("── Loading dataset ─────────────────────────────────────────────────")
    samples = load_hotpotqa(split=config.hotpotqa_split, max_samples=max_eval_samples)
    print(f"  {len(samples)} samples\n")

    print("── Loading retriever ───────────────────────────────────────────────")
    retriever = _load_retriever(config)
    reranker = Reranker(config.reranker_model_name) if config.use_reranker else None

    print("── Loading LoRA model ───────────────────────────────────────────────")
    agent = LoRARecordingAgentLLM(config, lora_path=lora_path)
    pipeline = AgenticRAGPipeline(agent, retriever, reranker, config)

    print("── Running inference ────────────────────────────────────────────────")
    with (
        open(config.predictions_path, "w") as pred_f,
        open(config.samples_path, "w") as samp_f,
    ):
        for sample in tqdm(samples, desc="Eval"):
            result = pipeline.run(sample["question"])
            result["id"] = sample["id"]
            pred_f.write(json.dumps(result) + "\n")
            pred_f.flush()
            samp_f.write(json.dumps({
                "id": sample["id"],
                "question": sample["question"],
                "answer": sample["answer"],
                "supporting_facts": sample.get("supporting_facts", {}),
            }) + "\n")
            samp_f.flush()

    print(f"\nPredictions saved → {config.predictions_path}")
    print("Run:  python evaluate.py")


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GRPO + LoRA training for Agentic RAG (dense per-step rewards)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Model / retrieval
    parser.add_argument("--llm-model", default=DEFAULT_CONFIG.llm_model_name)
    parser.add_argument(
        "--retrieval-mode", default=DEFAULT_CONFIG.retrieval_mode,
        choices=["dense", "bm25", "hybrid"],
    )
    parser.add_argument("--max-iterations", type=int, default=DEFAULT_CONFIG.max_iterations)

    # Mode
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--lora-path", default=None)

    # Training hyper-parameters
    parser.add_argument("--num-epochs", type=int, default=3)
    parser.add_argument("--num-rollouts", type=int, default=4,
                        help="G: rollouts per question per gradient step")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="Questions per gradient step (default 1 for stability)")
    parser.add_argument("--lr", type=float, default=1e-6,
                        help="Learning rate (default 1e-6; lower than before for stability)")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--max-train-samples", type=int, default=500)
    parser.add_argument(
        "--train-offset", type=int, default=200,
        help="Skip first N samples so training/eval windows do not overlap.",
    )
    parser.add_argument("--max-eval-samples", type=int, default=200)
    parser.add_argument("--save-dir", default="checkpoints")

    # WandB
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-run-name", default=None)

    args = parser.parse_args()

    config = Config(
        llm_model_name=args.llm_model,
        retrieval_mode=args.retrieval_mode,
        max_iterations=args.max_iterations,
        max_samples=args.max_train_samples,
    )

    if args.eval_only:
        if not args.lora_path:
            parser.error("--eval-only requires --lora-path")
        evaluate(config, lora_path=args.lora_path, max_eval_samples=args.max_eval_samples)
    else:
        train(
            config=config,
            num_epochs=args.num_epochs,
            num_rollouts=args.num_rollouts,
            batch_size=args.batch_size,
            lr=args.lr,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            clip_eps=args.clip_eps,
            max_train_samples=args.max_train_samples,
            train_offset=args.train_offset,
            save_dir=args.save_dir,
            lora_path=args.lora_path,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name,
        )
