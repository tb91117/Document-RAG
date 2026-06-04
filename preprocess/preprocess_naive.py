"""CLI ingestion strategy: load -> chunk -> store, with incremental support.

Orchestrates the snapshot diff (so re-runs only ingest new files) and delegates
the heavy lifting to ``loader.load_and_split`` (pure) and ``RAGEngine``
(stateful). No global state, no LLM calls during ingestion.
"""
from preprocess.loader import load_and_split
from preprocess.snapshot import (
    find_new_files,
    load_snapshot,
    save_snapshot,
    take_snapshot,
)


def _display_file_structure(paths):
    for p in paths:
        print(f"  📄 {p}")


def preprocess(data_dir, mode):
    print(f"Preprocessing '{data_dir}' (mode={mode})...")

    if mode == "new":
        snapshot = take_snapshot(root_dir=data_dir)
        target_files = snapshot
    elif mode == "add":
        new_snapshot = take_snapshot(root_dir=data_dir)
        old_snapshot = load_snapshot()
        target_files = find_new_files(old_snapshot, new_snapshot)
        snapshot = new_snapshot
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if not target_files:
        print("No new documents to ingest.")
        return

    print(f"Files to ingest ({len(target_files)}):")
    _display_file_structure(target_files)

    chunks = load_and_split(target_files)
    if not chunks:
        print("No extractable content found.")
        return
    print(f"Created {len(chunks)} chunks. Embedding + storing...")

    # Imported here so the (heavy) model/vector-store init only happens when we
    # actually have work to do.
    from engine.rag_engine import RAGEngine

    engine = RAGEngine()
    added = engine.add_documents(chunks)

    save_snapshot(snapshot)
    print(f"Done. Ingested {added} chunks. Total in store: {engine.num_chunks}.")
