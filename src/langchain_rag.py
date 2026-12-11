"""LangChain 版检索/问答管线：A/B 对照用，不参与生产路径。

用 LangChain 的组件把同一套切片、同一个哈希向量、同一批题目重新拼一遍：
  Document + InMemoryVectorStore + BM25Retriever + EnsembleRetriever（RRF）
  ChatPromptTemplate | ChatOllama | StrOutputParser（LCEL）

目的不是替换手写实现，而是量化换框架的收益与代价：
检索指标是否一致、延迟差多少、代码行数与依赖数怎么变。
"""
from __future__ import annotations

import os
import time

from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import ChatOllama

from . import llm
from .embedder import Embedder, load_embedder
from .index import RagIndex
from .pipeline import SYSTEM_PROMPT
from .query import expand
from .text import tokenize


class IndexEmbeddings(Embeddings):
    """把项目里的零依赖哈希向量适配成 LangChain 的 Embeddings 接口。"""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or load_embedder()

    def embed_documents(self, texts):
        return [list(map(float, v)) for v in self.embedder.embed(texts)]

    def embed_query(self, text):
        return list(map(float, self.embedder.embed([text])[0]))


class LangChainRag:
    """同一语料、同一批题目，用 LangChain 组件拼出来的对照实现。"""

    def __init__(self, index: RagIndex, k_candidates: int = 30, rrf_c: int = 60) -> None:
        self.index = index
        self.docs = [
            Document(
                page_content=c.text,
                metadata={"doc_id": c.doc_id, "index": c.index, "title": c.title},
            )
            for c in index.chunks
        ]
        self.k_candidates = k_candidates
        self.bm25 = BM25Retriever.from_documents(self.docs, preprocess_func=tokenize, k=k_candidates)
        store = InMemoryVectorStore(embedding=IndexEmbeddings())
        store.add_documents(self.docs)
        self.vector = store.as_retriever(search_kwargs={"k": k_candidates})
        self.ensemble = EnsembleRetriever(
            retrievers=[self.bm25, self.vector], weights=[0.5, 0.5], c=rrf_c
        )
        self._chain = None

    def search(self, query: str, top_k: int = 5) -> list[Document]:
        """两路召回 + RRF 融合，按 (doc_id, 块号) 去重后取前 top_k。"""
        fused = self.ensemble.invoke(expand(query))
        seen: set[tuple[str, int]] = set()
        out: list[Document] = []
        for doc in fused:
            key = (str(doc.metadata.get("doc_id")), int(doc.metadata.get("index", 0)))
            if key in seen:
                continue
            seen.add(key)
            out.append(doc)
            if len(out) >= top_k:
                break
        return out

    def chain(self):
        """LCEL：提示词 -> ChatOllama -> 纯文本解析。首次调用时构建并缓存。"""
        if self._chain is None:
            root = llm._ollama_root()
            # 本机代理（如 7897）会拦 127.0.0.1 的请求：httpx 默认 trust_env=True 会继承系统代理，
            # 访问 /api/chat 直接 502。本地 Ollama 必须绕过代理。
            client_kwargs = {"trust_env": False} if "127.0.0.1" in root or "localhost" in root else {}
            model = ChatOllama(
                model=os.environ.get("LLM_MODEL", "qwen3:14b-q4_K_M"),
                base_url=root,
                temperature=0.2,
                num_predict=500,
                reasoning=False,
                keep_alive=os.environ.get("LLM_KEEP_ALIVE", "30m"),
                client_kwargs=client_kwargs,
            )
            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", SYSTEM_PROMPT),
                    ("human", "【参考资料】\n{context}\n\n问题：{question}"),
                ]
            )
            self._chain = prompt | model | StrOutputParser()
        return self._chain

    def answer(self, question: str, top_k: int = 5) -> dict:
        started = time.perf_counter()
        docs = self.search(question, top_k=top_k)
        retrieval_ms = round((time.perf_counter() - started) * 1000, 2)
        blocks = []
        for i, doc in enumerate(docs, start=1):
            doc_id = doc.metadata.get("doc_id")
            idx = doc.metadata.get("index")
            blocks.append(f"[{i}] {doc_id}（块 {idx}）\n{doc.page_content}")
        context = "\n\n".join(blocks)
        gen_started = time.perf_counter()
        text = self.chain().invoke({"context": context, "question": question})
        gen_ms = round((time.perf_counter() - gen_started) * 1000, 2)
        return {
            "answer": str(text).strip(),
            "docs": docs,
            "retrieval_ms": retrieval_ms,
            "gen_ms": gen_ms,
        }


def build_langchain_rag(index_dir: str = "data/index") -> tuple[LangChainRag, float]:
    """返回 (对照实现, 构造耗时 ms)；构造含一次全量 embed 和两路索引建立。"""
    index = RagIndex.load(index_dir)
    started = time.perf_counter()
    rag = LangChainRag(index)
    return rag, round((time.perf_counter() - started) * 1000, 2)
