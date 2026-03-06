"""All prompt templates used by the Agentic RAG system."""

# ── Retrieval decision ────────────────────────────────────────────────────────

RETRIEVAL_DECISION_PROMPT = """\
You are an AI assistant. Decide whether external document retrieval is needed to answer the following question.

Question: {question}

Retrieval IS needed when the question asks about:
- Specific facts, events, entities, or numbers
- Information that may have changed over time
- Multi-hop reasoning requiring cross-document evidence

Retrieval is NOT needed when:
- The answer is general common knowledge you are fully confident about
- The question requires only pure reasoning or math

Respond with exactly one word: YES or NO"""


# ── Query rewriting ───────────────────────────────────────────────────────────

QUERY_REWRITE_PROMPT = """\
You are a search query optimizer. Rewrite the following question into a concise, keyword-rich search query that will help retrieve the most relevant documents.

Question: {question}

Write only the rewritten search query, nothing else:"""


# ── Query refinement (for subsequent retrieval iterations) ───────────────────

QUERY_REFINEMENT_PROMPT = """\
You are refining a search query to find missing evidence.

Original Question: {question}
Previous Search Query: {previous_query}
Summary of already retrieved information: {summary}

The previous search did not provide sufficient evidence. Write a new, targeted search query that looks for complementary or more specific information.

Write only the refined search query, nothing else:"""


# ── Evidence sufficiency judgment ────────────────────────────────────────────

EVIDENCE_SUFFICIENCY_PROMPT = """\
You are evaluating whether retrieved documents contain sufficient evidence to answer a question.

Question: {question}

Retrieved Documents:
{documents}

Do the documents above contain enough information to answer the question accurately and completely?

Respond with exactly one word: YES or NO"""


# ── Final answer generation (with context) ───────────────────────────────────

FINAL_ANSWER_PROMPT = """\
Answer the question based solely on the provided context. Be concise and factual.

Question: {question}

Context:
{context}

Answer:"""


# ── Final answer generation (no retrieval needed) ────────────────────────────

NO_RETRIEVAL_ANSWER_PROMPT = """\
Answer the following question based on your knowledge. Be concise and factual.

Question: {question}

Answer:"""
