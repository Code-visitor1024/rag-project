from __future__ import annotations


def get_retriever(vector_store, k: int = 4):
    """
    Top-k similarity retriever.
    """
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": int(k)},
    )

