from __future__ import annotations

from pathlib import Path
from typing import List


def load_documents(data_dir: str) -> List["Document"]:
    """
    Document ingestion pipeline:
    - Recursively load .txt/.md files from data_dir into LangChain Documents.
    """
    try:
        from langchain_community.document_loaders import DirectoryLoader, TextLoader
    except Exception:  # pragma: no cover
        from langchain.document_loaders import DirectoryLoader, TextLoader  # type: ignore

    data_path = Path(data_dir).expanduser().resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"data_dir not found: {data_path}")

    loaders = []
    for pattern in ("**/*.txt", "**/*.md"):
        loaders.append(
            DirectoryLoader(
                str(data_path),
                glob=pattern,
                loader_cls=TextLoader,
                loader_kwargs={"encoding": "utf-8"},
                show_progress=True,
                use_multithreading=True,
            )
        )

    docs = []
    for loader in loaders:
        docs.extend(loader.load())

    if not docs:
        raise ValueError(f"No documents found under: {data_path}")

    return docs

