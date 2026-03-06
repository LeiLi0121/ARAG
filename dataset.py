"""
Dataset module: loads HotpotQA and extracts QA pairs + retrieval corpus.
"""

from typing import Dict, List

from datasets import load_dataset
from tqdm import tqdm

from retriever import Document


def load_hotpotqa(split: str = "validation", max_samples: int = 500) -> List[Dict]:
    """
    Returns a list of dicts with keys:
      id, question, answer, type, supporting_facts
    """
    dataset = load_dataset("hotpot_qa", "distractor", split=split, trust_remote_code=True)

    samples = []
    for item in tqdm(dataset, desc=f"Loading HotpotQA ({split})", total=len(dataset)):
        samples.append(
            {
                "id": item["id"],
                "question": item["question"],
                "answer": item["answer"],
                "type": item["type"],
                "supporting_facts": item["supporting_facts"],  # {"title": [...], "sent_id": [...]}
            }
        )
        if len(samples) >= max_samples:
            break

    return samples


def extract_corpus(split: str = "validation", max_samples: int = 500) -> List[Document]:
    """
    Extracts all unique Wikipedia paragraph from the HotpotQA distractor pool
    and returns them as a list of Documents.

    Each item in HotpotQA has ~10 candidate paragraphs (title + sentences).
    We deduplicate by title so a paragraph appears only once in the corpus.
    """
    dataset = load_dataset("hotpot_qa", "distractor", split=split, trust_remote_code=True)

    seen_titles: set = set()
    documents: List[Document] = []

    for item in tqdm(dataset, desc="Extracting corpus", total=len(dataset)):
        for title, sentences in zip(
            item["context"]["title"],
            item["context"]["sentences"],
        ):
            if title not in seen_titles:
                seen_titles.add(title)
                text = " ".join(sentences)
                documents.append(
                    Document(
                        text=text,
                        doc_id=title,
                        metadata={"title": title},
                    )
                )

        # Stop after collecting enough source questions (corpus grows faster)
        if len(seen_titles) >= max_samples * 10:
            break

    return documents
