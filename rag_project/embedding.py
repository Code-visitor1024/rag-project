from __future__ import annotations

import os


def get_embeddings(model_name: str = "text-embedding-v2"):
    """
    Return DashScope embeddings for Aliyun DashScope: text-embedding-v2.
    Uses DASHSCOPE_API_KEY from environment by default.
    """
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Missing DASHSCOPE_API_KEY. Set it in environment or a .env file."
        )

    try:
        from langchain_community.embeddings import DashScopeEmbeddings
    except Exception:  # pragma: no cover
        from langchain.embeddings import DashScopeEmbeddings  # type: ignore

    return DashScopeEmbeddings(model=model_name, dashscope_api_key=api_key)

