"""
Agentic RAG pipeline implemented with LangGraph.

State machine:
  reason ──(needs retrieval?)──► retrieve ──► judge ──(sufficient?)──► answer
    │                                           │
    └───(no retrieval needed)──────────────────►│
                                                └──(not sufficient, retry)──► retrieve
"""

from typing import List, Optional, TypedDict

from langgraph.graph import END, StateGraph

from agent import AgentLLM
from config import Config
from retriever import Document, Reranker


# ── Graph state ───────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    question: str
    rewritten_query: str
    retrieved_docs: List[Document]
    needs_retrieval: bool
    sufficient: bool
    answer: str
    iteration: int


# ── Pipeline ──────────────────────────────────────────────────────────────────

class AgenticRAGPipeline:
    """
    Compiles and runs the LangGraph reasoning loop.

    Loop:  reason → retrieve → judge → (loop or answer)
    """

    def __init__(
        self,
        agent: AgentLLM,
        retriever,           # DenseRetriever | BM25Retriever | HybridRetriever
        reranker: Optional[Reranker],
        config: Config,
    ):
        self.agent = agent
        self.retriever = retriever
        self.reranker = reranker
        self.config = config
        self.graph = self._build_graph()

    # ── Node definitions ──────────────────────────────────────────────────────

    def _reason(self, state: AgentState) -> AgentState:
        """Decide whether to retrieve and rewrite the query."""
        question = state["question"]
        needs_retrieval = self.agent.decide_retrieval(question)
        rewritten_query = (
            self.agent.rewrite_query(question) if needs_retrieval else question
        )
        return {**state, "needs_retrieval": needs_retrieval, "rewritten_query": rewritten_query}

    def _retrieve(self, state: AgentState) -> AgentState:
        """Fetch documents and accumulate unique results across iterations."""
        query = state["rewritten_query"]
        raw = self.retriever.retrieve(query, top_k=self.config.retrieval_top_k)

        if self.reranker:
            new_docs = self.reranker.rerank(query, raw, top_k=self.config.rerank_top_k)
        else:
            new_docs = [doc for doc, _ in raw[: self.config.rerank_top_k]]

        # Deduplicate by doc_id
        existing_ids = {d.doc_id for d in state.get("retrieved_docs", [])}
        unique_new = [d for d in new_docs if d.doc_id not in existing_ids]
        all_docs = state.get("retrieved_docs", []) + unique_new

        return {
            **state,
            "retrieved_docs": all_docs,
            "iteration": state.get("iteration", 0) + 1,
        }

    def _judge(self, state: AgentState) -> AgentState:
        """
        Check if the evidence is sufficient.
        If not, refine the query for the next retrieval attempt.
        """
        sufficient = self.agent.judge_sufficiency(state["question"], state["retrieved_docs"])

        refined_query = state["rewritten_query"]
        if not sufficient and state.get("iteration", 0) < self.config.max_iterations:
            refined_query = self.agent.refine_query(
                state["question"],
                state["rewritten_query"],
                state["retrieved_docs"],
            )

        return {**state, "sufficient": sufficient, "rewritten_query": refined_query}

    def _answer(self, state: AgentState) -> AgentState:
        """Generate the final answer."""
        answer = self.agent.generate_answer(
            state["question"], state.get("retrieved_docs", [])
        )
        return {**state, "answer": answer}

    # ── Conditional routing ───────────────────────────────────────────────────

    def _route_after_reason(self, state: AgentState) -> str:
        return "retrieve" if state["needs_retrieval"] else "answer"

    def _route_after_judge(self, state: AgentState) -> str:
        if state["sufficient"] or state.get("iteration", 0) >= self.config.max_iterations:
            return "answer"
        return "retrieve"

    # ── Graph construction ────────────────────────────────────────────────────

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        workflow.add_node("reason", self._reason)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("judge", self._judge)
        workflow.add_node("answer", self._answer)

        workflow.set_entry_point("reason")

        workflow.add_conditional_edges(
            "reason",
            self._route_after_reason,
            {"retrieve": "retrieve", "answer": "answer"},
        )
        workflow.add_edge("retrieve", "judge")
        workflow.add_conditional_edges(
            "judge",
            self._route_after_judge,
            {"retrieve": "retrieve", "answer": "answer"},
        )
        workflow.add_edge("answer", END)

        return workflow.compile()

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, question: str) -> dict:
        initial_state: AgentState = {
            "question": question,
            "rewritten_query": question,
            "retrieved_docs": [],
            "needs_retrieval": False,
            "sufficient": False,
            "answer": "",
            "iteration": 0,
        }

        result = self.graph.invoke(initial_state)

        return {
            "question": result["question"],
            "answer": result["answer"],
            "retrieved_doc_ids": [doc.doc_id for doc in result["retrieved_docs"]],
            "retrieved_docs": [doc.text for doc in result["retrieved_docs"]],
            "iterations": result["iteration"],
        }
