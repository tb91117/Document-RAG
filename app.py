"""Chainlit chat UI for Document-RAGx.

Features over the original:
  * In-app PDF upload (attach files to a message, or upload on first launch)
    so you can chat with your own docs without touching the CLI.
  * Token streaming for responsive answers.
  * Multi-source citations: every contributing chunk is rendered as an inline
    PDF element at the cited page (not just the single top hit).
  * Input guardrail (empty / over-long query handling) + grounded generation.
"""
import os
from pathlib import Path

import chainlit as cl

from engine.observability import log_event
from engine.rag_engine import RAGEngine, RetrievedChunk

# A single shared engine: the embedding model + vector store are read-mostly
# and expensive to load, so we build them once for the whole process.
_engine: RAGEngine | None = None


def get_engine() -> RAGEngine:
    global _engine
    if _engine is None:
        _engine = RAGEngine()
    return _engine


async def _ingest_files(paths: list[str]) -> int:
    """Load + chunk + store uploaded PDFs. Returns chunks added."""
    from preprocess.loader import load_and_split

    chunks = load_and_split(paths)
    if not chunks:
        return 0
    return get_engine().add_documents(chunks)


def _citation_elements(chunks: list[RetrievedChunk]) -> list[cl.Pdf]:
    """One inline PDF element per distinct (source, page), at the cited page."""
    elements: list[cl.Pdf] = []
    seen: set[tuple[str, object]] = set()
    for i, c in enumerate(chunks, start=1):
        key = (c.source, c.page)
        if key in seen:
            continue
        seen.add(key)
        if not c.source or not os.path.exists(c.source):
            continue
        page = c.page if isinstance(c.page, int) else None
        try:
            elements.append(
                cl.Pdf(
                    name=f"Source {i}: {c.source_name}"
                    + (f" (p.{page + 1})" if page is not None else ""),
                    path=c.source,
                    display="side",
                    page=(page + 1) if page is not None else 1,
                )
            )
        except Exception as exc:  # noqa: BLE001
            log_event("citation.render_failed", source=c.source, error=str(exc))
    return elements


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("messages", [])
    engine = get_engine()
    if engine.num_chunks == 0:
        await cl.Message(
            author="assistant",
            content=(
                "👋 Hi! I'm a private, offline assistant for **your documents**.\n\n"
                "I don't have any documents yet — **attach one or more PDFs** to a "
                "message (or use the upload button) and I'll index them, then ask "
                "me anything about them."
            ),
        ).send()
    else:
        await cl.Message(
            author="assistant",
            content=(
                f"👋 Ready. I have **{engine.num_chunks} chunks** indexed. "
                "Ask me a question, or attach more PDFs to expand the knowledge base."
            ),
        ).send()


@cl.on_message
async def on_message(message: cl.Message):
    engine = get_engine()

    # 1) Ingest any attached PDFs first.
    pdf_paths = [
        el.path
        for el in (message.elements or [])
        if getattr(el, "path", None) and str(el.path).lower().endswith(".pdf")
    ]
    if pdf_paths:
        async with cl.Step(name=f"Indexing {len(pdf_paths)} document(s)"):
            added = await _ingest_files(pdf_paths)
        names = ", ".join(Path(p).name for p in pdf_paths)
        await cl.Message(
            author="assistant",
            content=f"✅ Indexed **{names}** ({added} chunks). Ask away!",
        ).send()

    query = (message.content or "").strip()
    if not query:
        if not pdf_paths:
            await cl.Message(
                author="assistant", content="Please enter a question."
            ).send()
        return

    # 2) Input guardrail.
    ok, reason = engine.validate_query(query)
    if not ok:
        await cl.Message(author="assistant", content=reason).send()
        return

    # 3) Retrieve, then stream a grounded answer with citations.
    history = cl.user_session.get("messages", [])
    chunks = engine.retrieve(query)

    response_msg = cl.Message(content="")
    await response_msg.send()

    full = ""
    async for token in engine.generate_stream(query, chunks, history):
        full += token
        await response_msg.stream_token(token)

    if chunks:
        response_msg.elements = _citation_elements(chunks)
    await response_msg.update()

    # 4) Persist conversation history.
    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": full})
    cl.user_session.set("messages", history)
