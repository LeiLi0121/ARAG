"""All prompt templates used by the Agentic RAG system."""

# ── Retrieval decision ────────────────────────────────────────────────────────

RETRIEVAL_DECISION_PROMPT = """\
You are deciding whether to use external retrieval before answering a question.

Question: {question}

Be retrieval-first. For fact-seeking QA, prefer retrieval unless the question can be answered purely by reasoning.

Respond YES if the question involves any of the following:
- A named entity such as a person, place, organization, work, event, title, album, film, or book
- A specific fact, attribute, date, number, profession, nationality, location, relationship, or comparison
- Multi-hop reasoning, comparison, bridge reasoning, or the need to connect two entities
- Information that should be verified from documents rather than memory

Respond NO only if the question is clearly:
- Pure math or symbolic reasoning
- A logic puzzle that does not depend on outside facts
- A generic definition or explanation that does not require retrieving specific evidence

If there is any uncertainty, respond YES.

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
You are deciding whether the retrieved documents contain enough information to produce a short factual answer.

Question: {question}

Retrieved Documents:
{documents}

Respond YES if any of the following is true:
- The documents contain the specific entity, name, date, number, or location needed to answer the question.
- The documents provide enough context to determine a yes/no answer.
- The documents contain the key facts for at least one of the reasoning hops needed.

Respond NO only if the documents are clearly missing the core information required (e.g. the key entity is not mentioned at all).

When in doubt, respond YES and let the answer step extract what it can.

Respond with exactly one word: YES or NO"""


# ── Final answer generation (with context) ───────────────────────────────────

FINAL_ANSWER_PROMPT = """\
Answer the question based solely on the provided context.

Question: {question}

Context:
{context}

Output rules (follow strictly):
- Output only the final answer, no explanation.
- If the question is yes/no, output exactly: yes or no (lowercase).
- Prefer the shortest exact span from context (entity/date/number).
- Do not include prefixes like "The answer is".
- Keep the answer to at most 8 words.

Answer:"""


# ── Final answer generation (no retrieval needed) ────────────────────────────

NO_RETRIEVAL_ANSWER_PROMPT = """\
Answer the following question based on your knowledge.

Question: {question}

Output rules (follow strictly):
- Output only the final answer, no explanation.
- If the question is yes/no, output exactly: yes or no (lowercase).
- Prefer the shortest exact answer.
- Keep the answer to at most 8 words.

Answer:"""
