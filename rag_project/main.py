from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

try:
    from rag_project.embedding import get_embeddings
    from rag_project.loader import load_documents
    from rag_project.rag_chain import build_qa_chain, format_docs, split_documents
    from rag_project.vector_store import build_faiss_index, load_faiss_index
except Exception:  # When executed as `python rag_project/main.py`
    from embedding import get_embeddings
    from loader import load_documents
    from rag_chain import build_qa_chain, format_docs, split_documents
    from vector_store import build_faiss_index, load_faiss_index


def _ensure_example_data(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)

    examples = {
        "intro_rag.txt": "\n".join(
            [
                "RAG（Retrieval-Augmented Generation，检索增强生成）是一种将外部知识检索与大模型生成结合的方法。",
                "典型流程是：把文档切分成 chunk，生成 embedding，写入向量数据库；问答时先检索 top-k 相关片段，再把这些片段作为上下文交给 LLM 生成答案。",
            ]
        ),
        "faiss.txt": "\n".join(
            [
                "FAISS 是一个高性能向量相似度检索库，常用于在本地构建向量索引，实现相似度搜索（例如余弦/内积/L2）。",
                "在本地场景里，FAISS 往往用于做 top-k 向量召回，然后把召回结果作为 RAG 上下文。",
                "在 LangChain 的 FAISS 向量库里，可以用 similarity_search_with_score 查看召回分数。",
            ]
        ),
        "dashscope_embedding.md": "\n".join(
            [
                "# DashScope embedding",
                "DashScope 的 text-embedding-v2 负责把文本转换成向量（embedding）。",
                "这些向量会被写入 FAISS，用于相似度检索。",
            ]
        ),
        "qwen_llm.txt": "\n".join(
            [
                "通义千问 Qwen API 负责根据检索到的上下文生成最终答案。",
                "当上下文不足时，应该明确说明不知道，而不是编造。",
            ]
        ),
    }

    for name, content in examples.items():
        p = data_dir / name
        if not p.exists():
            p.write_text(content, encoding="utf-8")


def _index_looks_present(index_dir: Path) -> bool:
    return (index_dir / "index.faiss").exists() and (index_dir / "index.pkl").exists()


def main() -> None:
    load_dotenv()

    if not os.getenv("DASHSCOPE_API_KEY"):
        raise SystemExit(
            "Missing DASHSCOPE_API_KEY. In PowerShell:\n"
            '  $env:DASHSCOPE_API_KEY="your_key"\n'
            "Or create a .env with DASHSCOPE_API_KEY=your_key"
        )

    here = Path(__file__).resolve().parent
    data_dir = here / "data"

    chunk_size = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "120"))
    top_k = int(os.getenv("TOP_K", "4"))

    index_root = here / "faiss_index"
    index_dir = index_root / f"cs{chunk_size}_co{chunk_overlap}"
    index_dir.mkdir(parents=True, exist_ok=True)

    _ensure_example_data(data_dir)

    print(f"Loading documents from: {data_dir}")
    docs = load_documents(str(data_dir))
    chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"Loaded {len(docs)} docs, split into {len(chunks)} chunks.")

    embeddings = get_embeddings("text-embedding-v2")

    if _index_looks_present(index_dir):
        print(f"Loading FAISS index from: {index_dir}")
        vector_store = load_faiss_index(embeddings, str(index_dir))
    else:
        print(f"Building FAISS index at: {index_dir}")
        vector_store = build_faiss_index(chunks, embeddings, str(index_dir))

    model = os.getenv("QWEN_MODEL", "qwen-plus")
    temperature = float(os.getenv("TEMPERATURE", "0.2"))

    question = "在这个系统里，FAISS 负责什么？RAG 的基本流程是什么？"
    print("\n=== Question ===")
    print(question)

    retrieved = vector_store.similarity_search_with_score(question, k=top_k)
    retrieved_docs = []
    for d, score in retrieved:
        d.metadata = dict(d.metadata or {})
        d.metadata["score"] = score
        retrieved_docs.append(d)

    qa = build_qa_chain(model=model, temperature=temperature)
    context = format_docs(retrieved_docs)
    answer = qa.invoke({"question": question, "context": context})

    print("\n=== Answer ===")
    print(answer)

    print("\n=== Top-k Recall (with score) ===")
    print("Note: score meaning depends on FAISS/vectorstore config; often smaller distance = more similar.")
    for i, d in enumerate(retrieved_docs, start=1):
        src = d.metadata.get("source", "unknown")
        score = d.metadata.get("score")
        snippet = d.page_content.replace("\n", " ").strip()
        if len(snippet) > 220:
            snippet = snippet[:220] + "..."
        print(f"[{i}] score={score} | {src} | {snippet}")


if __name__ == "__main__":
    main()
