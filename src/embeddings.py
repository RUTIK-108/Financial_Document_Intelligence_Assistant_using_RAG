"""Stage 2 - Semantic embeddings with Sentence Transformers (runs locally, no API cost)."""
from __future__ import annotations


def get_embeddings(model_name: str, device: str | None = None):
    """Return a LangChain Embeddings object backed by a Sentence Transformers model.

    normalize_embeddings=True makes every vector unit length, so the inner
    product used by FAISS equals cosine similarity.
    """
    from langchain_huggingface import HuggingFaceEmbeddings

    if device is None:
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )
