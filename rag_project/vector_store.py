from __future__ import annotations

from pathlib import Path
from typing import List


def _import_faiss_vectorstore():
    try:
        from langchain_community.vectorstores import FAISS
    except Exception:  # pragma: no cover
        from langchain.vectorstores import FAISS  # type: ignore
    return FAISS


def build_faiss_index(chunks: List["Document"], embeddings, index_dir: str):
    """
    Build a FAISS vector store from chunked Documents and persist it to disk.
    """
    FAISS = _import_faiss_vectorstore()

    index_path = Path(index_dir).expanduser().resolve()
    index_path.mkdir(parents=True, exist_ok=True)

    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(str(index_path))
    return vector_store


def load_faiss_index(embeddings, index_dir: str):
    """
    Load a persisted FAISS vector store from disk.
    """
    FAISS = _import_faiss_vectorstore()

    index_path = Path(index_dir).expanduser().resolve()
    if not index_path.exists():
        raise FileNotFoundError(f"Index directory not found: {index_path}")

    # Newer LangChain versions require allow_dangerous_deserialization=True
    try:
        return FAISS.load_local(
            str(index_path), embeddings, allow_dangerous_deserialization=True
        )
    except TypeError:  # pragma: no cover
        return FAISS.load_local(str(index_path), embeddings)

