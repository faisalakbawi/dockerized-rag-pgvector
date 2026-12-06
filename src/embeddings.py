"""multilingual-e5-small through LangChain, with the prefixes the model expects.

e5 models are trained with "query: " / "passage: " prefixes; without them the
rankings degrade noticeably. HuggingFaceEmbeddings does not add them, so we do.
"""
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import EMBEDDING_MODEL


class E5Embeddings(HuggingFaceEmbeddings):
    def embed_query(self, text: str) -> list[float]:
        return super().embed_query("query: " + text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return super().embed_documents(["passage: " + t for t in texts])


def get_embeddings(model_name: str | None = None) -> E5Embeddings:
    return E5Embeddings(model_name=model_name or EMBEDDING_MODEL,
                        model_kwargs={"device": "cpu"},
                        encode_kwargs={"normalize_embeddings": True, "batch_size": 32})
