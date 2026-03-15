from __future__ import annotations

from operator import itemgetter
from typing import Iterable, List


def split_documents(
    docs: List["Document"], chunk_size: int = 800, chunk_overlap: int = 120
) -> List["Document"]:
    """Chunk splitting."""
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
    except Exception:  # pragma: no cover
        from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(chunk_size),
        chunk_overlap=int(chunk_overlap),
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
    )
    return splitter.split_documents(docs)


def format_docs(docs: Iterable["Document"]) -> str:
    """Format retrieved Documents into a single context string."""
    parts: list[str] = []
    for i, d in enumerate(docs, start=1):
        src = (d.metadata or {}).get("source", "unknown")
        score = (d.metadata or {}).get("score", None)
        score_str = "" if score is None else f" score={score}"
        parts.append(f"[{i}] source={src}{score_str}\n{d.page_content}")
    return "\n\n".join(parts)


def _import_chat_tongyi():
    # LangChain community wrapper naming moved across versions; support a few common locations.
    try:
        from langchain_community.chat_models import ChatTongyi

        return ChatTongyi
    except Exception:
        pass

    try:  # pragma: no cover
        from langchain_community.chat_models.tongyi import ChatTongyi  # type: ignore

        return ChatTongyi
    except Exception:
        pass

    from langchain.chat_models import ChatTongyi  # type: ignore

    return ChatTongyi


def _system_prompt() -> str:
    return (
        "你是一个严谨的中文问答助手。只能基于给定的<context>回答问题；"
        "如果<context>不足以回答，请明确说“我不知道”。"
        "回答要简洁，并在末尾用“引用：[1][2]...”标注你使用了哪些片段编号。"
    )


def build_rag_chain(retriever, model: str = "qwen-plus", temperature: float = 0.2):
    """Build a RAG chain that returns: {"question", "docs", "context", "answer"}."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda, RunnablePassthrough

    ChatTongyi = _import_chat_tongyi()
    llm = ChatTongyi(model=model, temperature=float(temperature))

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _system_prompt()),
            ("human", "<context>\n{context}\n</context>\n\n问题：{question}"),
        ]
    )

    chain = (
        RunnablePassthrough.assign(docs=itemgetter("question") | retriever)
        .assign(context=RunnableLambda(lambda x: format_docs(x["docs"])))
        .assign(answer=(prompt | llm | StrOutputParser()))
    )
    return chain


def build_qa_chain(model: str = "qwen-plus", temperature: float = 0.2):
    """A pure QA chain: given {"question","context"} -> answer."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    ChatTongyi = _import_chat_tongyi()
    llm = ChatTongyi(model=model, temperature=float(temperature))

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", _system_prompt()),
            ("human", "<context>\n{context}\n</context>\n\n问题：{question}"),
        ]
    )

    return prompt | llm | StrOutputParser()
