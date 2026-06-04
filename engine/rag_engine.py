"""RAGEngine — the single, self-contained entry point to the RAG pipeline.

This replaces the original module-level globals in ``retriever.py`` (which
built the index at import time and made runtime ingestion, streaming and
testing impossible). Everything is now owned by an instance:

    engine = RAGEngine()
    engine.add_documents(load_and_split(paths))      # ingest
    chunks = engine.retrieve("my question")          # hybrid retrieve
    async for token in engine.answer_stream(q, hist): ...   # grounded answer

Retrieval is hybrid: dense (Chroma) + sparse (BM25), fused with Reciprocal
Rank Fusion. Generation is grounded and citation-enforced via prompts.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import AsyncIterator, List, Optional, Sequence, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

import settings
from engine.fusion import reciprocal_rank_fusion
from engine.observability import log_event, timed
from engine.prompts import NO_CONTEXT_REPLY, build_system_prompt
from engine.retrievers import BM25Retriever


@dataclass
class RetrievedChunk:
    doc_id: str
    text: str
    source: str
    source_name: str
    page: object
    score: float


def _normalise_metadata(meta: dict) -> dict:
    """Accept both the new ({source, page, doc_id}) and the legacy
    ({file_path, page_number, document_id}) metadata schemas."""
    source = meta.get("source") or meta.get("file_path") or "unknown"
    return {
        "doc_id": meta.get("doc_id") or meta.get("document_id"),
        "source": source,
        "source_name": meta.get("source_name") or _basename(source),
        "page": meta.get("page", meta.get("page_number", 0)),
    }


def _basename(path: str) -> str:
    return str(path).replace("\\", "/").rstrip("/").split("/")[-1]


class RAGEngine:
    def __init__(
        self,
        embedding=None,
        vector_store: Optional[Chroma] = None,
        llm=None,
    ):
        # Embedding model (loaded once).
        self.embedding = embedding or HuggingFaceEmbeddings(
            model_name=str(settings.EMBEDDING_MODEL),
            model_kwargs={"device": str(settings.EMBEDDING_DEVICE)},
        )

        # Persistent Chroma vector store.
        if vector_store is None:
            client = chromadb.PersistentClient(
                path=str(settings.INDICES),
                settings=ChromaSettings(allow_reset=True),
            )
            client.get_or_create_collection(
                name=str(settings.COLLECTION_NAME),
                metadata={"hnsw:space": "cosine"},
            )
            vector_store = Chroma(
                client=client,
                collection_name=str(settings.COLLECTION_NAME),
                embedding_function=self.embedding,
            )
        self.vector_store = vector_store

        # Local LLM (Ollama). Lazily usable; only needed for generation.
        self.llm = llm or ChatOllama(
            model=str(settings.LLM_MODEL),
            base_url=str(settings.LLM_PROVIDER),
            temperature=float(settings.TEMPERATURE),
        )

        self._docs_by_id: dict[str, Document] = {}
        self._bm25 = BM25Retriever([], [])
        self.reload_index()

    # --- indexing -----------------------------------------------------------
    def reload_index(self) -> None:
        """Pull the full corpus from Chroma and (re)build the BM25 index."""
        raw = self.vector_store.get(include=["documents", "metadatas"])
        documents = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []

        docs_by_id: dict[str, Document] = {}
        ids: List[str] = []
        texts: List[str] = []
        for text, meta in zip(documents, metadatas):
            norm = _normalise_metadata(meta or {})
            doc_id = norm["doc_id"] or _basename(str(norm["source"])) + ":" + str(len(ids))
            doc = Document(page_content=text, metadata={**norm, "doc_id": doc_id})
            docs_by_id[doc_id] = doc
            ids.append(doc_id)
            texts.append(text)

        self._docs_by_id = docs_by_id
        self._bm25 = BM25Retriever(ids, texts)
        log_event("index.loaded", chunks=len(ids))

    def add_documents(self, documents: Sequence[Document]) -> int:
        """Add already-chunked documents to the vector store and refresh BM25."""
        documents = list(documents)
        if not documents:
            return 0
        ids = [d.metadata.get("doc_id") for d in documents]
        if any(i is None for i in ids):
            ids = None  # let Chroma assign ids
        with timed("ingest.embed_store", chunks=len(documents)):
            self.vector_store.add_documents(documents=documents, ids=ids)
        self.reload_index()
        return len(documents)

    @property
    def num_chunks(self) -> int:
        return len(self._docs_by_id)

    # --- retrieval ----------------------------------------------------------
    def retrieve(self, query: str, top_k: int = settings.TOP_K) -> List[RetrievedChunk]:
        """Hybrid retrieval: dense + BM25, fused with RRF."""
        if self.num_chunks == 0:
            return []

        with timed("retrieve.dense"):
            dense_hits = self.vector_store.similarity_search_with_score(
                query, k=int(settings.DENSE_K)
            )
        dense_ranked = [
            (d.metadata.get("doc_id") or _normalise_metadata(d.metadata)["doc_id"])
            for d, _ in dense_hits
        ]
        dense_ranked = [d for d in dense_ranked if d]

        with timed("retrieve.sparse"):
            sparse_hits = self._bm25.search(query, int(settings.SPARSE_K))
        sparse_ranked = [doc_id for doc_id, _ in sparse_hits]

        fused = reciprocal_rank_fusion(
            [dense_ranked, sparse_ranked], k=int(settings.RRF_K), top_n=top_k
        )

        results: List[RetrievedChunk] = []
        for doc_id, score in fused:
            doc = self._docs_by_id.get(doc_id)
            if doc is None:
                continue
            meta = _normalise_metadata(doc.metadata)
            results.append(
                RetrievedChunk(
                    doc_id=doc_id,
                    text=doc.page_content,
                    source=str(meta["source"]),
                    source_name=str(meta["source_name"]),
                    page=meta["page"],
                    score=round(score, 5),
                )
            )
        log_event(
            "retrieve.fused",
            query_chars=len(query),
            dense=len(dense_ranked),
            sparse=len(sparse_ranked),
            returned=len(results),
            doc_ids=[r.doc_id for r in results],
        )
        return results

    # --- generation ---------------------------------------------------------
    @staticmethod
    def build_context(chunks: Sequence[RetrievedChunk]) -> str:
        blocks = []
        for i, c in enumerate(chunks, start=1):
            page = c.page
            page_str = f", p.{page}" if page not in (None, "", "unknown") else ""
            blocks.append(f"[Source {i} — {c.source_name}{page_str}]\n{c.text}")
        return "\n\n".join(blocks)

    def _build_messages(self, query: str, history, context: str):
        messages = [SystemMessage(content=build_system_prompt(context))]
        for turn in self._trim_history(history):
            role, content = turn["role"], turn["content"]
            if role == "user":
                messages.append(HumanMessage(content=content))
            elif role == "assistant":
                messages.append(AIMessage(content=content))
        messages.append(HumanMessage(content=query))
        return messages

    @staticmethod
    def _trim_history(history) -> list:
        if not history:
            return []
        turns = [m for m in history if m.get("role") in ("user", "assistant")]
        max_msgs = int(settings.MAX_HISTORY_TURNS) * 2
        return turns[-max_msgs:]

    @staticmethod
    def validate_query(query: str) -> Tuple[bool, str]:
        """Input guardrail. Returns (ok, message_if_not_ok)."""
        if not query or not query.strip():
            return False, "Please enter a question."
        if len(query) > int(settings.MAX_QUERY_CHARS):
            return False, (
                f"That question is too long (>{settings.MAX_QUERY_CHARS} chars). "
                "Please shorten it."
            )
        return True, ""

    async def generate_stream(
        self, query: str, chunks: Sequence[RetrievedChunk], history=None
    ) -> AsyncIterator[str]:
        """Stream a grounded answer token-by-token from pre-retrieved chunks.

        Kept separate from ``retrieve`` so the UI can render citations from the
        same chunk set it streams the answer for.
        """
        if not chunks:
            yield NO_CONTEXT_REPLY
            return
        context = self.build_context(chunks)
        messages = self._build_messages(query, history, context)
        with timed("generate.stream", context_chars=len(context)):
            async for piece in self.llm.astream(messages):
                token = getattr(piece, "content", "") or ""
                if token:
                    yield token

    async def answer_stream(self, query: str, history=None) -> AsyncIterator[str]:
        """Convenience: retrieve then stream (no citation hand-off)."""
        chunks = self.retrieve(query)
        async for token in self.generate_stream(query, chunks, history):
            yield token

    def answer(self, query: str, history=None) -> Tuple[str, List[RetrievedChunk]]:
        """Non-streaming answer (used by tests and the eval harness)."""
        chunks = self.retrieve(query)
        if not chunks:
            return NO_CONTEXT_REPLY, []
        context = self.build_context(chunks)
        messages = self._build_messages(query, history, context)
        response = self.llm.invoke(messages)
        return getattr(response, "content", str(response)), chunks
