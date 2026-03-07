"""
Agent module: wraps the LLM and exposes discrete decision methods used by the pipeline.
"""

import re
from typing import List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline as hf_pipeline
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace
from langchain_core.messages import HumanMessage

from config import Config
from retriever import Document
from prompts import (
    RETRIEVAL_DECISION_PROMPT,
    QUERY_REWRITE_PROMPT,
    QUERY_REFINEMENT_PROMPT,
    EVIDENCE_SUFFICIENCY_PROMPT,
    FINAL_ANSWER_PROMPT,
    NO_RETRIEVAL_ANSWER_PROMPT,
)


class AgentLLM:
    """
    Thin wrapper around a local HuggingFace chat model.
    Exposes four task-specific methods used in the LangGraph pipeline.
    """

    def __init__(self, config: Config):
        self.config = config
        self._load_model()

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_model(self) -> None:
        print(f"Loading LLM: {self.config.llm_model_name}")
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.llm_model_name,
            trust_remote_code=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.config.llm_model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map=self.config.llm_device,
            trust_remote_code=True,
        )

        pipe = hf_pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=self.config.llm_max_new_tokens,
            temperature=self.config.llm_temperature,
            do_sample=self.config.llm_temperature > 0,
            return_full_text=False,
        )

        llm = HuggingFacePipeline(pipeline=pipe)
        # ChatHuggingFace applies the model's chat template automatically
        self.chat_model = ChatHuggingFace(llm=llm)

    # ── Raw call ──────────────────────────────────────────────────────────────

    def _call(self, prompt: str) -> str:
        response = self.chat_model.invoke([HumanMessage(content=prompt)])
        return response.content.strip()

    # ── Decision methods ──────────────────────────────────────────────────────

    def decide_retrieval(self, question: str) -> bool:
        """Returns True if the agent decides retrieval is needed."""
        prompt = RETRIEVAL_DECISION_PROMPT.format(question=question)
        response = self._call(prompt)
        normalized = response.strip().upper()
        if normalized == "NO":
            return False
        if normalized == "YES":
            return True
        # Fall back to retrieval-first behavior if the model does not follow
        # one-word output constraints.
        return True

    def rewrite_query(self, question: str) -> str:
        """Rewrites the question into a better search query."""
        prompt = QUERY_REWRITE_PROMPT.format(question=question)
        return self._call(prompt)

    def refine_query(self, question: str, previous_query: str, documents: List[Document]) -> str:
        """Produces a refined query for the next retrieval iteration."""
        summary = " | ".join(doc.text[:150] for doc in documents[:2]) if documents else "none"
        prompt = QUERY_REFINEMENT_PROMPT.format(
            question=question,
            previous_query=previous_query,
            summary=summary,
        )
        return self._call(prompt)

    def judge_sufficiency(self, question: str, documents: List[Document]) -> bool:
        """Returns True if the retrieved documents contain sufficient evidence."""
        doc_text = "\n\n".join(
            f"[{i + 1}] {doc.text}" for i, doc in enumerate(documents)
        )
        prompt = EVIDENCE_SUFFICIENCY_PROMPT.format(
            question=question,
            documents=doc_text,
        )
        response = self._call(prompt)
        normalized = response.strip().upper()
        if normalized == "YES":
            return True
        if normalized == "NO":
            return False
        # Conservative fallback: keep retrieving on malformed output.
        return False

    def generate_answer(self, question: str, documents: List[Document]) -> str:
        """Generates the final answer, optionally grounded in retrieved documents."""
        if documents:
            context = "\n\n".join(
                f"[{i + 1}] {doc.text}" for i, doc in enumerate(documents)
            )
            prompt = FINAL_ANSWER_PROMPT.format(question=question, context=context)
        else:
            prompt = NO_RETRIEVAL_ANSWER_PROMPT.format(question=question)
        raw_answer = self._call(prompt)
        return self._postprocess_answer(question, raw_answer)

    def _postprocess_answer(self, question: str, answer: str) -> str:
        """
        Cleanup to make outputs evaluation-friendly:
        - canonical yes/no for binary questions
        - strip boilerplate prefixes
        - trim at natural boundaries (sentence / clause), not mid-phrase
        """
        cleaned = " ".join((answer or "").strip().split())
        if not cleaned:
            return ""

        binary_starts = (
            "is ",
            "are ",
            "was ",
            "were ",
            "do ",
            "does ",
            "did ",
            "has ",
            "have ",
            "had ",
            "can ",
            "could ",
            "should ",
            "would ",
            "will ",
        )
        q = question.strip().lower()
        if q.startswith(binary_starts):
            m = re.search(r"\b(yes|no)\b", cleaned, flags=re.IGNORECASE)
            if m:
                return m.group(1).lower()
            return cleaned.split()[0].lower()

        # Remove common boilerplate prefixes produced by the LLM.
        cleaned = re.sub(
            r"^(the answer is|answer\s*:|it is|it's|this is|that is|they are|he is|she is)\s+",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()

        # Take only the first sentence-like chunk.
        first_chunk = re.split(r"(?<=[.!?])\s+[A-Z]", cleaned, maxsplit=1)[0]

        # If still long, trim at the first natural clause boundary
        # (, ;) that comes after at least 4 tokens — preserving short full names.
        tokens = first_chunk.split()
        if len(tokens) > 10:
            # Find a comma or semicolon that is not inside a short span
            m = re.search(r"(?<=\S)[,;]\s", first_chunk)
            if m and len(first_chunk[: m.start()].split()) >= 4:
                first_chunk = first_chunk[: m.start()].strip()
            else:
                # Hard cap at 12 tokens as last resort
                first_chunk = " ".join(tokens[:12])

        return first_chunk.strip()
