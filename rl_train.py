"""
GRPO + LoRA training for Agentic RAG on HotpotQA.

Algorithm
---------
GRPO with PPO-clip (no separate frozen reference model).
The "old policy" log-probs are computed right after each rollout
(snapshot of the policy at rollout time), which is equivalent to the
PPO on-policy correction and saves ~14 GB vs keeping a second model.

Reward
------
  reward = F1(pred, gold) - 0.05 * max(0, iterations - 1)

The efficiency penalty gently discourages running extra retrieval
rounds when the first round already had the right documents.

Zero changes to existing files
-------------------------------
LoRARecordingAgentLLM is a subclass of AgentLLM that:
  - overrides _load_model  →  adds LoRA adapters (or loads a saved checkpoint)
  - overrides _call        →  records (formatted_prompt, response) per LLM call

Everything else (pipeline.py, agent.py, run_baseline.py, …) is untouched.

Usage
-----
Training:
    python rl_train.py
    python rl_train.py --num-rollouts 4 --batch-size 2 --num-epochs 3

Evaluate a saved checkpoint:
    python rl_train.py --eval-only --lora-path checkpoints/epoch_2

Memory guidance (A100 40 GB):
    Qwen2.5-7B BF16 ≈ 14 GB → safe with LoRA rank 16, batch_size 2, num_rollouts 4.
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
from retriever import BM25Retriever, DenseRetriever, HybridRetriever, Reranker


# ── Reward helpers ─────────────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def f1_score(pred: str, gold: str) -> float:
    pt = _normalize(pred).split()
    gt = _normalize(gold).split()
    common = Counter(pt) & Counter(gt)
    n = sum(common.values())
    if n == 0:
        return 0.0
    p, r = n / len(pt), n / len(gt)
    return 2 * p * r / (p + r)


def compute_reward(pred: str, gold: str, iterations: int) -> float:
    """F1 answer reward with a small efficiency penalty for extra retrieval rounds."""
    return f1_score(pred, gold) - 0.05 * max(0, iterations - 1)


# ── LoRA + recording subclass ──────────────────────────────────────────────────

class LoRARecordingAgentLLM(AgentLLM):
    """
    Subclass of AgentLLM that adds two capabilities without touching the
    original class:

    1. Wraps the underlying model with LoRA adapters (trainable parameters
       only, base model is frozen).
    2. Records every (formatted_prompt, response) pair produced during a
       pipeline episode so the GRPO loss can be computed over the whole
       trajectory.
    """

    def __init__(
        self,
        config: Config,
        lora_rank: int = 16,
        lora_alpha: int = 32,
        lora_path: Optional[str] = None,
    ):
        # Store LoRA hyper-params before calling super().__init__,
        # which internally calls _load_model.
        self._lora_rank = lora_rank
        self._lora_alpha = lora_alpha
        self._lora_path = lora_path

        # Exposed after _load_model so the trainer can access them directly.
        self.raw_model: Optional[torch.nn.Module] = None
        self.raw_tokenizer: Optional[AutoTokenizer] = None

        # Trajectory buffer: list of (formatted_prompt, response) strings.
        self.trajectory: List[Tuple[str, str]] = []

        super().__init__(config)   # ← triggers _load_model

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
                # Target all linear projections in Qwen2/Llama-style models.
                target_modules=[
                    "q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj",
                ],
                lora_dropout=0.0,   # 0 keeps log-probs deterministic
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

    # ── Override: record every LLM call ───────────────────────────────────────

    def _call(self, prompt: str) -> str:
        response = self.chat_model.invoke([HumanMessage(content=prompt)]).content.strip()

        # Reconstruct the exact formatted text the model saw during generation.
        # ChatHuggingFace applies the same template internally; mirroring it here
        # ensures our log-prob token boundaries are correct.
        fmt_prompt = self.raw_tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        self.trajectory.append((fmt_prompt, response))
        return response

    def clear_trajectory(self) -> None:
        self.trajectory = []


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

    Works in whatever grad/no-grad context the caller sets up.
    """
    device = next(model.parameters()).device

    # Tokenise prompt and full sequence separately (chat template already
    # contains the right special tokens, so add_special_tokens=False).
    prompt_ids = tokenizer(
        fmt_prompt, return_tensors="pt", add_special_tokens=False
    ).input_ids
    full_ids = tokenizer(
        fmt_prompt + response, return_tensors="pt", add_special_tokens=False
    ).input_ids.to(device)

    n_prompt = prompt_ids.shape[1]

    logits = model(full_ids).logits[0]          # (L, vocab)
    resp_logits = logits[n_prompt - 1 : -1]     # predicts tokens [n_prompt:]
    resp_ids = full_ids[0, n_prompt:]

    if resp_ids.numel() == 0:
        return torch.zeros(0, device=device)

    log_probs = F.log_softmax(resp_logits, dim=-1)
    return log_probs.gather(1, resp_ids.unsqueeze(1)).squeeze(1)


@torch.no_grad()
def compute_old_log_probs(model, tokenizer, fmt_prompt, response):
    """Snapshot: no gradient, used right after each rollout."""
    return _token_log_probs(model, tokenizer, fmt_prompt, response)


def compute_new_log_probs(model, tokenizer, fmt_prompt, response):
    """Training forward pass: gradients flow through LoRA parameters."""
    return _token_log_probs(model, tokenizer, fmt_prompt, response)


# ── Rollout ────────────────────────────────────────────────────────────────────

def run_rollout(
    pipeline: AgenticRAGPipeline,
    agent: LoRARecordingAgentLLM,
    question: str,
    gold_answer: str,
) -> Dict:
    """
    Runs one complete pipeline episode and returns the trajectory with
    old log-probs already computed (snapshot of the current policy).
    """
    agent.clear_trajectory()
    agent.raw_model.eval()

    with torch.no_grad():
        result = pipeline.run(question)

    # Compute old log-probs immediately after generation (policy snapshot).
    old_lps = [
        compute_old_log_probs(agent.raw_model, agent.raw_tokenizer, fp, r)
        for fp, r in agent.trajectory
    ]

    return {
        "trajectory": list(agent.trajectory),   # [(fmt_prompt, response), ...]
        "old_log_probs": old_lps,                # [Tensor(n_tokens), ...]
        "reward": compute_reward(result["answer"], gold_answer, result["iterations"]),
        "answer": result["answer"],
        "iterations": result["iterations"],
    }


# ── GRPO loss + backward ────────────────────────────────────────────────────────

def grpo_step(
    model: torch.nn.Module,
    tokenizer: AutoTokenizer,
    rollouts: List[Dict],
    clip_eps: float = 0.2,
) -> Tuple[float, int]:
    """
    Computes the GRPO (PPO-clip) loss for one group of rollouts and calls
    .backward() for each (prompt, response) pair immediately (memory-efficient:
    we never hold the full computation graph of all pairs simultaneously).

    Returns (total_loss_value, number_of_pairs_processed).
    The caller should call optimizer.step() and optimizer.zero_grad() around
    calls to this function.
    """
    rewards = torch.tensor([r["reward"] for r in rollouts], dtype=torch.float32)
    if rewards.std() < 1e-8:
        # All rollouts identical → no gradient signal for this question.
        return 0.0, 0

    norm_r = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

    total_loss = 0.0
    n_pairs = 0

    for rollout, adv in zip(rollouts, norm_r):
        adv_val = adv.item()

        for (fmt_prompt, response), old_lp in zip(
            rollout["trajectory"], rollout["old_log_probs"]
        ):
            if not response.strip() or old_lp.numel() == 0:
                continue

            # Use eval mode so LoRA dropout (=0) is consistent; gradients
            # still flow through LoRA weights in eval mode.
            model.eval()
            new_lp = compute_new_log_probs(model, tokenizer, fmt_prompt, response)

            if new_lp.numel() == 0:
                continue

            n = min(new_lp.numel(), old_lp.numel())
            new_lp = new_lp[:n]
            old_lp_det = old_lp[:n].detach().to(new_lp.device)

            ratio = (new_lp - old_lp_det).exp()
            surr1 = ratio * adv_val
            surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_val
            loss = -torch.min(surr1, surr2).mean()

            loss.backward()    # accumulate gradients; no full-graph retained
            total_loss += loss.item()
            n_pairs += 1

    return total_loss, n_pairs


# ── Retriever factory (mirrors run_baseline.py) ────────────────────────────────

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
    batch_size: int = 4,
    lr: float = 5e-6,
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
    # Load offset + max_train_samples items, then slice from offset.
    # This lets training and evaluation use non-overlapping windows of the
    # same split (e.g. eval uses [0, 200), training uses [200, 500)).
    all_samples = load_hotpotqa(
        split=config.hotpotqa_split,
        max_samples=train_offset + max_train_samples,
    )
    samples = all_samples[train_offset:]
    print(f"  {len(samples)} training samples (offset={train_offset})\n")

    # ── Retriever (shared, frozen throughout training) ─────────────────────────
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

    # Only LoRA parameters are trainable; base model is frozen by PEFT.
    optimizer = AdamW(
        [p for p in agent.raw_model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=0.0,
    )

    log_path = Path(save_dir) / "train_log.jsonl"
    global_step = 0

    # ── WandB (optional) ──────────────────────────────────────────────────────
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
            },
        )
        print(f"  WandB run: {wandb.run.url}\n")
    elif wandb_project is not None:
        print("  [warn] wandb not installed, skipping. Run: pip install wandb\n")

    print("\n── Training ─────────────────────────────────────────────────────────")
    for epoch in range(num_epochs):
        random.shuffle(samples)
        epoch_rewards: List[float] = []
        epoch_losses: List[float] = []

        pbar = tqdm(
            range(0, len(samples), batch_size),
            desc=f"Epoch {epoch + 1}/{num_epochs}",
        )
        for batch_start in pbar:
            batch = samples[batch_start : batch_start + batch_size]
            optimizer.zero_grad()

            batch_loss = 0.0
            batch_mean_reward = 0.0

            for sample in batch:
                question = sample["question"]
                gold = sample["answer"]

                # Sample G rollouts for this question.
                rollouts = [
                    run_rollout(pipeline, agent, question, gold)
                    for _ in range(num_rollouts)
                ]

                mean_r = sum(r["reward"] for r in rollouts) / num_rollouts
                batch_mean_reward += mean_r
                epoch_rewards.append(mean_r)

                # GRPO gradient accumulation (backward called inside grpo_step).
                loss_val, n_pairs = grpo_step(
                    agent.raw_model, agent.raw_tokenizer, rollouts, clip_eps
                )
                batch_loss += loss_val
                if loss_val:
                    epoch_losses.append(loss_val)

            # Gradient clip + optimizer step.
            torch.nn.utils.clip_grad_norm_(
                [p for p in agent.raw_model.parameters() if p.requires_grad],
                max_norm=1.0,
            )
            optimizer.step()
            global_step += 1

            mean_r_batch = batch_mean_reward / len(batch)
            pbar.set_postfix(loss=f"{batch_loss / len(batch):.4f}", reward=f"{mean_r_batch:.4f}")

            log_entry = {
                "epoch": epoch + 1,
                "step": global_step,
                "loss": round(batch_loss / len(batch), 6),
                "mean_reward": round(mean_r_batch, 4),
            }
            with open(log_path, "a") as f:
                f.write(json.dumps(log_entry) + "\n")
            if use_wandb:
                wandb.log({
                    "train/loss": log_entry["loss"],
                    "train/mean_reward": log_entry["mean_reward"],
                    "epoch": epoch + 1,
                }, step=global_step)

        avg_r = sum(epoch_rewards) / max(len(epoch_rewards), 1)
        avg_l = sum(epoch_losses) / max(len(epoch_losses), 1)
        print(
            f"  Epoch {epoch + 1} complete │ "
            f"avg_reward={avg_r:.4f} │ avg_loss={avg_l:.6f}"
        )
        if use_wandb:
            wandb.log({
                "epoch/avg_reward": avg_r,
                "epoch/avg_loss": avg_l,
                "epoch": epoch + 1,
            }, step=global_step)

        # Save LoRA checkpoint after each epoch.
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
    """
    Load a trained LoRA checkpoint and run the full pipeline on the eval set.
    Writes predictions.jsonl + samples.jsonl → then run `python evaluate.py`.
    """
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
        description="GRPO + LoRA training for Agentic RAG",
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
    parser.add_argument(
        "--eval-only", action="store_true",
        help="Skip training; run inference with a saved LoRA checkpoint.",
    )
    parser.add_argument(
        "--lora-path", default=None,
        help="LoRA checkpoint directory (required for --eval-only; "
             "optional to resume training from a checkpoint).",
    )

    # Training hyper-parameters
    parser.add_argument("--num-epochs", type=int, default=3)
    parser.add_argument(
        "--num-rollouts", type=int, default=4,
        help="G: rollouts per question per gradient step",
    )
    parser.add_argument(
        "--batch-size", type=int, default=4,
        help="Questions per gradient step",
    )
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--max-train-samples", type=int, default=500)
    parser.add_argument(
        "--train-offset", type=int, default=200,
        help="Skip the first N samples of the split for training, so training "
             "and evaluation windows do not overlap. Default 200 keeps eval "
             "on [0,200) and trains on [200, 200+max_train_samples).",
    )
    parser.add_argument("--max-eval-samples", type=int, default=200)
    parser.add_argument("--save-dir", default="checkpoints")

    # WandB
    parser.add_argument(
        "--wandb-project", default=None,
        help="WandB project name. Omit to disable WandB logging.",
    )
    parser.add_argument(
        "--wandb-run-name", default=None,
        help="WandB run name (optional, auto-generated if not set).",
    )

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
