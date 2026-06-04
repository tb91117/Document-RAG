"""Document loading + chunking.

Pure functions (no global state, no model loads) so they are trivially
testable and reusable from both the CLI ingester and the in-app upload flow.

Changes vs the original ``sanitize_documents``:
  * Dropped the per-chunk LLM keyword-extraction call (BM25 indexes the raw
    text, so keywords are no longer needed -> much faster ingest).
  * Dropped the synthetic ``"This is the content that belongs to ..."`` prefix
    that was polluting both embeddings and the context shown to the LLM.
  * Standardised metadata keys to ``{source, page, doc_id, chunk_index}``.
"""
import os
from typing import List
from uuid import uuid4

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_pymupdf4llm import PyMuPDF4LLMLoader

import settings


def _split_documents(pages: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "\t", " "],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks: List[Document] = []
    for page in pages:
        source = page.metadata.get("source", "unknown")
        page_number = page.metadata.get("page", 0)
        text = (page.page_content or "").strip()
        if not text:
            continue
        for chunk_index, piece in enumerate(splitter.split_text(text)):
            chunks.append(
                Document(
                    page_content=piece,
                    metadata={
                        "doc_id": str(uuid4()),
                        "source": source,
                        "source_name": os.path.basename(str(source)),
                        "page": page_number,
                        "chunk_index": chunk_index,
                    },
                )
            )
    return chunks


def load_and_split(
    file_paths: List[str],
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> List[Document]:
    """Load PDFs page-by-page and split them into clean, metadata-rich chunks."""
    all_chunks: List[Document] = []
    for file_path in file_paths:
        try:
            loader = PyMuPDF4LLMLoader(file_path, mode="page")
            pages = loader.load()
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller's logs
            print(f"Error reading {file_path}: {exc}")
            continue
        if not pages:
            print(f"No extractable text in {file_path}")
            continue
        all_chunks.extend(_split_documents(pages, chunk_size, chunk_overlap))
    return all_chunks
