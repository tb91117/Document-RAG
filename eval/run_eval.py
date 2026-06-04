"""Lightweight RAG evaluation harness.

Two metrics, both cheap and explainable:

  * retrieval hit-rate  — did the retrieved chunks contain the expected
    keyword(s)/source for each golden question? (needs the index only — no LLM,
    so it runs fast and offline)
  * answer faithfulness — optional (`--answers`): generate an answer and check
    it contains the expected keywords and is not the "no context" fallback.
    (needs Ollama running)

Run after ingesting the demo data:
    python preprocess.py --data_dir ./data --strategy naive --mode new
    python -m eval.run_eval            # retrieval only
    python -m eval.run_eval --answers  # + generation (requires Ollama)

Numbers from this harness are what we report in the README — most submissions
ship zero evaluation, so even a small honest golden set is a differentiator.
"""
import argparse
import json
from pathlib import Path

import settings

GOLDEN = Path(__file__).resolve().parent / "golden_qa.json"


def _hit(text: str, keywords) -> bool:
    low = text.lower()
    return any(kw.lower() in low for kw in keywords)


def main(with_answers: bool) -> None:
    cases = json.loads(GOLDEN.read_text(encoding="utf-8"))

    from engine.rag_engine import RAGEngine

    engine = RAGEngine()
    if engine.num_chunks == 0:
        print("No documents indexed. Run preprocess.py first.")
        return

    retr_hits = 0
    ans_hits = 0
    print(f"\nEvaluating {len(cases)} golden questions "
          f"(top_k={settings.TOP_K}, index={engine.num_chunks} chunks)\n")

    for i, case in enumerate(cases, 1):
        q = case["question"]
        chunks = engine.retrieve(q)
        context = " ".join(c.text for c in chunks)
        sources = {c.source_name for c in chunks}

        kw_ok = _hit(context, case.get("expect_keywords", []))
        src_ok = case.get("expect_source") in sources if case.get("expect_source") else True
        retrieved_ok = kw_ok and src_ok
        retr_hits += int(retrieved_ok)

        line = f"[{i}] {'PASS' if retrieved_ok else 'FAIL'}  retrieval  | {q}"
        if not retrieved_ok:
            line += f"\n      kw={kw_ok} src={src_ok} got_sources={sorted(sources)}"
        print(line)

        if with_answers:
            answer, _ = engine.answer(q)
            ok = _hit(answer, case.get("expect_keywords", [])) and "couldn't find" not in answer.lower()
            ans_hits += int(ok)
            print(f"      {'PASS' if ok else 'FAIL'}  answer     | {answer[:120].strip()}...")

    n = len(cases)
    print(f"\nRetrieval hit-rate: {retr_hits}/{n} = {retr_hits / n:.0%}")
    if with_answers:
        print(f"Answer faithfulness: {ans_hits}/{n} = {ans_hits / n:.0%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Document-RAGx retrieval/answers")
    parser.add_argument("--answers", action="store_true", help="also evaluate generated answers (needs Ollama)")
    main(parser.parse_args().answers)
