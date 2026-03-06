"""
Agent module: wraps the LLM and exposes discrete decision methods used by the pipeline.
"""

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
        return "YES" in response.upper()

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
        return "YES" in response.upper()

    def generate_answer(self, question: str, documents: List[Document]) -> str:
        """Generates the final answer, optionally grounded in retrieved documents."""
        if documents:
            context = "\n\n".join(
                f"[{i + 1}] {doc.text}" for i, doc in enumerate(documents)
            )
            prompt = FINAL_ANSWER_PROMPT.format(question=question, context=context)
        else:
            prompt = NO_RETRIEVAL_ANSWER_PROMPT.format(question=question)
        return self._call(prompt)
