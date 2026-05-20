"""FAISS-backed vector store for medical ECG knowledge retrieval."""

import os
import logging
import numpy as np

logger = logging.getLogger(__name__)

_retriever_instance = None


class SimpleEmbedder:
    """TF-IDF-style embedder that works without any external API.
    Used as fallback when Azure OpenAI embeddings are not configured.
    """

    def __init__(self, documents: list[str]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(max_features=512, stop_words="english")
        self.matrix = self.vectorizer.fit_transform(documents)
        self.documents = documents

    def embed_query(self, query: str) -> np.ndarray:
        return self.vectorizer.transform([query]).toarray()[0]

    def similarity_search(self, query: str, k: int = 3) -> list[tuple[int, float]]:
        query_vec = self.embed_query(query)
        scores = (self.matrix @ query_vec.reshape(-1, 1)).flatten()
        top_k = np.argsort(scores)[::-1][:k]
        return [(int(idx), float(scores[idx])) for idx in top_k if scores[idx] > 0]


class ECGRetriever:
    def __init__(self):
        from services.rag.knowledge_base import get_documents_as_texts

        doc_pairs = get_documents_as_texts()
        self.texts = [text for text, _ in doc_pairs]
        self.metadata = [meta for _, meta in doc_pairs]

        azure_key = os.getenv("AZURE_OPENAI_API_KEY", "")
        if azure_key:
            self._init_azure_embeddings()
        else:
            logger.info("No Azure OpenAI key found — using local TF-IDF embeddings (demo mode)")
            self.embedder = SimpleEmbedder(self.texts)
            self.use_azure = False

    def _init_azure_embeddings(self):
        try:
            from langchain_openai import AzureOpenAIEmbeddings
            from langchain_community.vectorstores import FAISS
            from langchain.schema import Document

            embeddings = AzureOpenAIEmbeddings(
                azure_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"),
                azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
                api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"),
            )
            docs = [
                Document(page_content=text, metadata=meta)
                for text, meta in zip(self.texts, self.metadata)
            ]
            self.vector_store = FAISS.from_documents(docs, embeddings)
            self.use_azure = True
            logger.info("Azure OpenAI FAISS vector store initialized")
        except Exception as e:
            logger.warning("Azure embeddings failed (%s), falling back to TF-IDF", e)
            self.embedder = SimpleEmbedder(self.texts)
            self.use_azure = False

    def retrieve(self, query: str, k: int = 3) -> list[dict]:
        if self.use_azure:
            results = self.vector_store.similarity_search_with_score(query, k=k)
            return [
                {
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "relevance_score": round(float(1 / (1 + score)), 3),
                }
                for doc, score in results
            ]
        else:
            results = self.embedder.similarity_search(query, k=k)
            return [
                {
                    "content": self.texts[idx],
                    "metadata": self.metadata[idx],
                    "relevance_score": round(score, 3),
                }
                for idx, score in results
            ]


def get_retriever() -> ECGRetriever:
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = ECGRetriever()
    return _retriever_instance
