"""Load and chunk the medical ECG knowledge base for RAG retrieval."""

import json
import os
import logging

logger = logging.getLogger(__name__)

KNOWLEDGE_PATH = os.getenv(
    "KNOWLEDGE_PATH",
    os.path.join(os.path.dirname(__file__), "..", "..", "data", "knowledge", "ecg_medical_knowledge.json"),
)


def load_knowledge_documents() -> list[dict]:
    path = os.path.normpath(KNOWLEDGE_PATH)
    logger.info("Loading knowledge base from %s", path)
    with open(path, "r", encoding="utf-8") as f:
        docs = json.load(f)
    logger.info("Loaded %d knowledge documents", len(docs))
    return docs


def get_documents_as_texts() -> list[tuple[str, dict]]:
    """Returns list of (text, metadata) tuples for embedding."""
    docs = load_knowledge_documents()
    texts = []
    for doc in docs:
        text = f"{doc['title']}\n\n{doc['content']}"
        metadata = {
            "id": doc["id"],
            "title": doc["title"],
            "category": doc["category"],
        }
        texts.append((text, metadata))
    return texts
