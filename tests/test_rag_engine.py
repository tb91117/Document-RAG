"""Integration test: ingest -> hybrid retrieve -> grounded answer.

Uses a real in-memory Chroma store with fake embeddings + a fake LLM, so it
exercises the actual RAGEngine wiring without Ollama or model downloads.
"""
from uuid import uuid4

import chromadb
import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document

from engine.rag_engine import RAGEngine
from engine.prompts import NO_CONTEXT_REPLY
from tests.fakes import FakeEmbeddings, FakeLLM


def _doc(text, source="fruit.pdf", page=0):
    return Document(
        page_content=text,
        metadata={
            "doc_id": str(uuid4()),
            "source": source,
            "source_name": source,
            "page": page,
            "chunk_index": 0,
        },
    )


def _make_engine():
    # Unique collection per engine: chromadb caches EphemeralClient instances by
    # settings, so a shared collection name would leak docs between tests.
    embedding = FakeEmbeddings()
    name = "test_" + uuid4().hex
    client = chromadb.EphemeralClient()
    client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})
    vs = Chroma(client=client, collection_name=name, embedding_function=embedding)
    return RAGEngine(embedding=embedding, vector_store=vs, llm=FakeLLM())


def test_empty_engine_returns_no_context_guardrail():
    engine = _make_engine()
    assert engine.num_chunks == 0
    assert engine.retrieve("apple") == []
    answer, chunks = engine.answer("apple")
    assert answer == NO_CONTEXT_REPLY
    assert chunks == []


def test_ingest_then_retrieve_surfaces_relevant_chunk():
    engine = _make_engine()
    engine.add_documents([
        _doc("apple pie recipe with apple slices"),
        _doc("banana bread baking guide"),
        _doc("carrot soup preparation"),
    ])
    assert engine.num_chunks == 3
    results = engine.retrieve("how do I make apple pie?", top_k=3)
    assert results
    assert "apple" in results[0].text.lower()


def test_context_blocks_are_labelled_for_citation():
    engine = _make_engine()
    engine.add_documents([_doc("apple content", source="a.pdf", page=2)])
    chunks = engine.retrieve("apple")
    context = engine.build_context(chunks)
    assert "[Source 1 — a.pdf" in context


def test_input_guardrail():
    engine = _make_engine()
    ok, _ = engine.validate_query("")
    assert ok is False
    ok, _ = engine.validate_query("x" * 99999)
    assert ok is False
    ok, _ = engine.validate_query("a real question")
    assert ok is True


@pytest.mark.asyncio
async def test_generate_stream_yields_tokens():
    engine = _make_engine()
    engine.add_documents([_doc("apple content")])
    chunks = engine.retrieve("apple")
    streamed = "".join([tok async for tok in engine.generate_stream("apple", chunks)])
    assert "grounded answer" in streamed
