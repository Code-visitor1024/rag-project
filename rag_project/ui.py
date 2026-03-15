from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

try:
    from rag_project.embedding import get_embeddings
    from rag_project.loader import load_documents
    from rag_project.rag_chain import build_qa_chain, format_docs, split_documents
    from rag_project.vector_store import build_faiss_index, load_faiss_index
except Exception:  # When executed with `streamlit run rag_project/ui.py`
    from embedding import get_embeddings
    from loader import load_documents
    from rag_chain import build_qa_chain, format_docs, split_documents
    from vector_store import build_faiss_index, load_faiss_index


def _ensure_example_data(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)

    examples = {
        "intro_rag.txt": "\n".join(
            [
                "RAG（Retrieval-Augmented Generation，检索增强生成）将‘向量检索’与‘大模型生成’结合：",
                "- 文档 ingestion：加载/收集文档",
                "- Chunk 切分：把长文切成片段",
                "- Embedding：片段向量化并写入向量库",
                "- 检索：问题向量召回 top-k 片段",
                "- 生成：把片段作为上下文交给 LLM 生成答案",
            ]
        ),
        "faiss.txt": "\n".join(
            [
                "FAISS 是一个高性能向量相似度检索库，常用于在本地构建向量索引与相似度搜索。",
                "通过向量召回（top-k）可以查看哪些 chunk 与问题最相近，并把它们作为 RAG 的上下文。",
            ]
        ),
        "dashscope_embedding.md": "\n".join(
            [
                "# DashScope text-embedding-v2",
                "DashScope 的 text-embedding-v2 用于生成文本 embedding（向量）。",
                "embedding 常用于语义检索、聚类、去重等。",
            ]
        ),
        "qwen_llm.txt": "\n".join(
            [
                "通义千问（Qwen）用于对话/生成。",
                "在 RAG 中，它基于检索到的上下文进行回答，并应在上下文不足时明确说明不知道。",
            ]
        ),
    }

    for name, content in examples.items():
        p = data_dir / name
        if not p.exists():
            p.write_text(content, encoding="utf-8")


def _index_looks_present(index_dir: Path) -> bool:
    return (index_dir / "index.faiss").exists() and (index_dir / "index.pkl").exists()


@st.cache_resource(show_spinner=False)
def _get_vector_store(
    data_dir: str,
    index_dir: str,
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
):
    docs = load_documents(data_dir)
    chunks = split_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    embeddings = get_embeddings(embedding_model)

    index_path = Path(index_dir)
    if _index_looks_present(index_path):
        vs = load_faiss_index(embeddings, index_dir)
    else:
        vs = build_faiss_index(chunks, embeddings, index_dir)
    return vs


def main() -> None:
    load_dotenv()

    st.set_page_config(page_title="RAG Demo", layout="wide")
    st.title("RAG Demo (LangChain + DashScope + FAISS)")

    if not os.getenv("DASHSCOPE_API_KEY"):
        st.error("缺少环境变量 DASHSCOPE_API_KEY。")
        st.code('$env:DASHSCOPE_API_KEY="你的key"', language="powershell")
        st.stop()

    here = Path(__file__).resolve().parent
    data_dir = here / "data"
    _ensure_example_data(data_dir)

    st.sidebar.header("参数")
    embedding_model = st.sidebar.text_input("Embedding 模型", value="text-embedding-v2")
    qwen_model = st.sidebar.text_input("Qwen 模型", value=os.getenv("QWEN_MODEL", "qwen-plus"))
    temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    top_k = st.sidebar.slider("Top-k", 1, 20, 4, 1)
    chunk_size = st.sidebar.slider("Chunk size", 200, 2000, 800, 50)
    chunk_overlap = st.sidebar.slider("Chunk overlap", 0, 500, 120, 10)

    index_root = here / "faiss_index"
    index_dir = index_root / f"cs{chunk_size}_co{chunk_overlap}"
    index_dir.mkdir(parents=True, exist_ok=True)

    if st.sidebar.button("清理缓存并重建/加载", use_container_width=True):
        st.cache_resource.clear()
        st.toast("缓存已清理；将重新构建/加载索引。")

    with st.spinner("加载/构建向量索引..."):
        vector_store = _get_vector_store(
            data_dir=str(data_dir),
            index_dir=str(index_dir),
            chunk_size=int(chunk_size),
            chunk_overlap=int(chunk_overlap),
            embedding_model=embedding_model,
        )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("提问")
        question = st.text_area(
            "请输入问题（会先向量召回，再基于召回上下文回答）",
            value="在这个系统里，FAISS 负责什么？RAG 的基本流程是什么？",
            height=120,
        )
        run = st.button("检索并回答", type="primary", use_container_width=True)

    with col2:
        st.subheader("索引信息")
        st.write(f"文档目录：`{data_dir}`")
        st.write(f"索引目录：`{index_dir}`")
        st.caption("chunk 参数变化会使用不同索引目录，方便对比召回效果。")

    if not run:
        return

    with st.spinner("向量召回中..."):
        retrieved = vector_store.similarity_search_with_score(question, k=int(top_k))
        docs = []
        for d, score in retrieved:
            d.metadata = dict(d.metadata or {})
            d.metadata["score"] = score
            docs.append(d)

    with st.spinner("LLM 生成中..."):
        qa = build_qa_chain(model=qwen_model, temperature=float(temperature))
        context = format_docs(docs)
        answer = qa.invoke({"question": question, "context": context})

    st.subheader("回答")
    st.write(answer)

    st.subheader("向量召回（top-k）")
    st.caption("说明：`score` 的含义取决于向量库配置；通常距离越小表示越相似。")
    for i, d in enumerate(docs, start=1):
        src = d.metadata.get("source", "unknown")
        score = d.metadata.get("score", None)
        with st.expander(f"[{i}] score={score} source={src}", expanded=(i <= 2)):
            st.write(d.page_content)
            st.json(d.metadata)

    st.subheader("发送给 LLM 的上下文（context）")
    st.code(context, language="markdown")


if __name__ == "__main__":
    main()
