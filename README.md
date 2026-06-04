# Chat With Your Documents, Privately

A fullstack RAG assistant that answers questions about **your own PDFs** and shows you the **exact page** each answer came from. It runs **entirely on your machine** — the LLM is served locally by Ollama, embeddings run on CPU, and the vector store is a local file. No API keys, no per-token cost, and nothing leaves your laptop.

> **One-line pitch:** private, offline, hybrid-retrieval RAG with inline PDF citations.

![Retrieval & generation pipeline](./assets/images/R&G-pipeline.png)

---

## Table of contents
- [Chat With Your Documents, Privately](#chat-with-your-documents-privately)
  - [Table of contents](#table-of-contents)
  - [Demo](#demo)
  - [Quick start](#quick-start)
    - [Option A — Docker (one command)](#option-a--docker-one-command)
    - [Option B — Local](#option-b--local)
  - [Architecture](#architecture)
  - [The RAG decisions (and why)](#the-rag-decisions-and-why)
    - [The retrieval bug I found and fixed](#the-retrieval-bug-i-found-and-fixed)
    - [Context management](#context-management)
  - [Guardrails \& quality](#guardrails--quality)
    - [Evaluation](#evaluation)
  - [Observability](#observability)
  - [Engineering standards — kept and skipped](#engineering-standards--kept-and-skipped)
  - [How I used AI tools](#how-i-used-ai-tools)
  - [Productionizing \& scaling](#productionizing--scaling)
  - [What I'd do next](#what-id-do-next)
  - [Known limitations](#known-limitations)
  - [Project layout](#project-layout)

---

## Demo

> _Screenshots: `assets/` — replace with your own run._
> 1. Launch → upload a PDF in the chat → ask a question.
> 2. The answer streams in, with a `[Source N]` citation and the **source PDF rendered at the cited page** in the side panel.

_(Add 2–3 screenshots here and, if time permits, a 30-second screen recording.)_

---

## Quick start

You need [Ollama](https://ollama.com) for the local LLM. Everything else is Python.

### Option A — Docker (one command)
```bash
docker compose up --build
# first run only — pull the model into the Ollama container:
docker compose exec ollama ollama pull llama3.2
# open http://localhost:8000
```

### Option B — Local
```bash
# 0. Prereq: Ollama running, with the model pulled
ollama pull llama3.2

# 1. Install
python -m venv .venv && . .venv/Scripts/activate   # (Windows; use bin/activate on *nix)
pip install -r requirements.txt

# 2. (Optional) Ingest the sample PDFs from the CLI…
python preprocess.py --data_dir ./data --strategy naive --mode new
#    …or skip this and just upload PDFs inside the chat UI.

# 3. Run
chainlit run app.py
# open http://localhost:8000
```

Config lives in `settings.py` and is overridable via `.env` (see `.env.example`) — model, embedding model, chunk size, retrieval `k`, etc.

---

## Architecture

Two clean pipelines, one shared store.

**Ingestion** (`preprocess.py` / in-app upload → `preprocess/loader.py` → `RAGEngine.add_documents`)
```
PDF → PyMuPDF4LLM (page-aware) → RecursiveCharacterTextSplitter (1000/200)
    → Chroma (dense vectors) + in-memory BM25 (lexical)
```

**Query** (`app.py` → `engine/rag_engine.py`)
```
question → ┌─ dense:  Chroma cosine top-N ─┐
           ├─ sparse: BM25 top-N         ─┤→ Reciprocal Rank Fusion → top-k
           └──────────────────────────────┘                              │
                                                                          ▼
                          grounded, citation-enforced prompt → llama3.2 → streamed answer
                                                                          │
                                                            inline PDF page citations
```

| Concern                           | Module                               |
| --------------------------------- | ------------------------------------ |
| UI (upload, streaming, citations) | `app.py` (Chainlit)                  |
| Orchestration / state             | `engine/rag_engine.py` (`RAGEngine`) |
| Sparse retrieval                  | `engine/retrievers.py` (BM25)        |
| Rank fusion                       | `engine/fusion.py` (RRF)             |
| Prompts & guardrails              | `engine/prompts.py`                  |
| Logging/timing                    | `engine/observability.py`            |
| Loading + chunking                | `preprocess/loader.py`               |
| Incremental ingest                | `preprocess/snapshot.py`             |
| Tests                             | `tests/`                             |
| Eval                              | `eval/`                              |

The original version built the whole index in module-level globals at import time. I refactored that into a single `RAGEngine` object that owns the embedding model, vector store, BM25 index and LLM. That one change is what makes runtime upload, token streaming, and testing possible.

---

## The RAG decisions (and why)

I'll be explicit about the trade-offs, because for this app the *reasoning* matters more than the stack.

| Decision             | Considered                                     | Chose                        | Why                                                                                  | What it costs                                                                                                    |
| -------------------- | ---------------------------------------------- | ---------------------------- | ------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- |
| **LLM**              | hosted (OpenAI/Anthropic), local               | **llama3.2 (3B) via Ollama** | privacy, $0/token, fully offline, reproducible                                       | a 3B model is weaker at synthesis than frontier models; mitigated by tight grounding. Provider is a config swap. |
| **Embeddings**       | OpenAI `text-embedding-3`, `bge`, `e5`         | **`all-mpnet-base-v2`**      | strong quality/size ratio, runs on CPU, no API                                       | larger/slower than MiniLM; English-centric                                                                       |
| **Vector DB**        | FAISS, pgvector, Qdrant, Pinecone              | **Chroma**                   | local persistence + metadata filtering + trivial setup; right for a single-node tool | not a clustered prod store (see Productionizing)                                                                 |
| **Sparse retriever** | MinHash-over-LLM-keywords (the original), BM25 | **BM25 over text**           | no LLM call at ingest/query (fast, cheap), term-frequency aware, domain-agnostic     | loses the "semantic keyword" angle; BM25 is purely lexical                                                       |
| **Fusion**           | weighted score sum (original), RRF             | **Reciprocal Rank Fusion**   | scale-free, rank-based, fixes a real bug (below)                                     | ignores raw score magnitudes (acceptable)                                                                        |
| **Chunking**         | semantic, parent-doc, fixed                    | **fixed 1000/200 recursive** | simple, predictable baseline                                                         | splits tables/long clauses awkwardly; flagged as future work                                                     |
| **Orchestration**    | raw SDKs, LlamaIndex, LangChain                | **LangChain (thin)**         | loaders + splitters + message types without lock-in                                  | I went around it for retrieval/fusion where it added indirection                                                 |

### The retrieval bug I found and fixed
The original hybrid retriever summed Chroma's cosine **distance** (where *lower* = more similar) with a MinHash **Jaccard similarity** (where *higher* = more similar), weighted them `[0.1, 0.9]`, and sorted **descending**. That mixes two incompatible scales *and* opposite directions — so the dense signal was effectively pulling the *least* relevant chunks to the top.

I replaced it with **Reciprocal Rank Fusion**: each doc scores `Σ 1/(k + rank)` across retrievers (`k=60`). It only looks at *rank order*, so the scale mismatch can't happen by construction. This is the single highest-value change in the project, and it's covered by a unit test (`tests/test_fusion.py`).

### Context management
- Each retrieved chunk is injected as a labelled block `[Source N — file, p.X]` so the model can cite precisely.
- Conversation history is passed to generation (capped to the last few turns). Retrieval currently uses the raw latest question; history-aware query rewriting is a documented next step.
- Context is bounded by `top_k` (default 5), keeping prompt size predictable.

---

## Guardrails & quality

- **Grounding:** the system prompt forbids outside knowledge and instructs the model to answer *only* from the retrieved context.
- **"I don't know" by default:** if retrieval returns nothing usable, the app returns a fixed fallback instead of letting the model improvise (`NO_CONTEXT_REPLY`).
- **Citations required:** answers must reference `[Source N]`, and the UI renders those sources as the actual PDF pages so a human can verify.
- **Input validation:** empty and over-long queries are rejected before hitting the model.
- **Prompt-injection posture:** retrieved text is untrusted; today the only mitigation is the strong system instruction. A dedicated input/output filter is listed under future work.

### Evaluation
`eval/run_eval.py` runs a small **golden Q&A set** (`eval/golden_qa.json`) and reports:
- **Retrieval hit-rate** — did the retrieved chunks contain the expected fact/source? (offline, no LLM)
- **Answer faithfulness** — optional, generates answers and checks they're grounded (needs Ollama).

```bash
python -m eval.run_eval            # retrieval metrics (offline, no LLM)
python -m eval.run_eval --answers  # + generation metrics (needs Ollama)
```
Run it after ingesting your corpus; it prints a per-question PASS/FAIL table and an aggregate hit-rate. Most submissions ship zero evaluation — even a small honest harness tells you when a prompt or chunking change regresses retrieval, and it's the natural place to plug RAGAS later.

---

## Observability
Every pipeline stage emits a structured log line with latency and key signals (retrieved doc ids, candidate counts, context size) via `engine/observability.py` — enough to debug retrieval quality and find slow stages locally. Shipping these traces to a hosted backend (OpenTelemetry → Tempo/Honeycomb) is a deployment concern, noted below.

---

## Engineering standards — kept and skipped

**Kept**
- Single-responsibility modules; no import-time side effects; typed dataclasses for retrieval results.
- **Tests** (`pytest`, 16 cases) covering fusion, BM25, chunking, and a full ingest→retrieve→answer integration test with a fake LLM/embeddings (no Ollama needed) — `pytest`.
- **Containerised** (`Dockerfile` + `docker-compose.yml`: app + Ollama + persistent volumes).
- Config centralised and env-overridable; curated dependency list (replaced a 300-line `pip freeze`).
- Structured logging + a small eval harness.

**Deliberately skipped (and why)**
- **Auth / multi-tenancy** — single-user local tool; out of scope for the assignment, real work for prod.
- **A full eval suite (RAGAS, larger golden set)** — kept it small but honest; scaling it is future work.
- **GPU inference / model quantisation tuning** — fine on CPU for a demo.
- **Exhaustive edge-case handling** (encrypted/scanned PDFs, OCR) — acknowledged below, not built.

---

## How I used AI tools

I used an AI coding assistant throughout, but on a tight leash. My rule of thumb: **AI writes the boilerplate; I own the decisions.**

- **Where it helped most:** scaffolding the `RAGEngine` refactor, writing the test suite and fakes, the Dockerfile/compose, and drafting docstrings. Mechanical, well-specified work where I could review a diff quickly.
- **Where I kept it out:** the architecture, the retrieval math, and the prompt/guardrail design. I found the fusion bug by reading the original code and reasoning about score directions — that's exactly the kind of thing you can't delegate.
- **Do's:** give it a precise spec and the surrounding code; make it produce small, reviewable diffs; require a test for anything non-trivial; treat its output as a draft, not truth.
- **Don'ts:** don't let it choose the architecture, don't accept code you can't explain, don't let it write the README's reasoning for you (this section is mine).
- **Repeatable & maintainable:** tests are the gate — AI-generated or not, code lands only when the suite is green. Config and prompts are isolated so behaviour changes don't require code archaeology.

---

## Productionizing & scaling

What changes moving from laptop to a hyperscaler (AWS/GCP/Azure/Cloudflare):

| Area              | Local (now)             | Production                                                                                                            |
| ----------------- | ----------------------- | --------------------------------------------------------------------------------------------------------------------- |
| **LLM**           | Ollama on CPU           | managed/GPU endpoint (Bedrock / Vertex / Azure OpenAI / self-hosted vLLM). Provider is already abstracted via config. |
| **Vector store**  | local Chroma file       | managed **pgvector** / Qdrant / Pinecone; decouple store lifecycle from the app                                       |
| **Ingestion**     | sync CLI / upload       | async queue (SQS/PubSub) + workers; idempotent re-ingest via the existing snapshot + `doc_id` design                  |
| **Serving**       | single Chainlit process | containerised app behind a load balancer, horizontally scaled; stateless app + externalised store/session             |
| **Doc storage**   | local `data/`           | object storage (S3/GCS/Blob); signed URLs for the citation viewer                                                     |
| **Observability** | stdout logs             | OTel traces/metrics → managed backend; dashboards for latency, retrieval hit-rate, token spend                        |
| **Safety**        | system-prompt grounding | PII handling, I/O content filtering, per-tenant isolation, rate limits, OIDC auth                                     |
| **Quality**       | local golden set        | eval in CI on every prompt/model change; capture 👍/👎 feedback into the golden set                                     |

---

## What I'd do next
1. **Cross-encoder reranker** (`bge-reranker`) over the fused candidates — biggest precision win for the effort.
2. **History-aware retrieval** — rewrite follow-up questions into standalone queries.
3. **Multi-format ingestion** — `.docx`, `.html`, `.md`, `.txt` (the loader is already isolated).
4. **Async ingestion** so large uploads don't block the UI.
5. **Richer eval** (RAGAS faithfulness/answer-relevancy) with a bigger golden set.
6. **Citation highlighting** — jump to the exact span, not just the page.

---

## Known limitations
- PDFs only today; scanned/encrypted PDFs aren't OCR'd.
- BM25 index is in-memory and rebuilt on ingest — fine for thousands of chunks, not millions.
- Answer quality is bounded by the 3B local model; swap in a larger model for harder synthesis.
- Retrieval uses the raw question (no follow-up rewriting yet).

---

## Project layout
```
app.py                  Chainlit UI (upload, streaming, citations)
settings.py             central, env-overridable config
engine/
  rag_engine.py         RAGEngine: ingest / retrieve / answer
  retrievers.py         BM25 sparse retriever
  fusion.py             Reciprocal Rank Fusion
  prompts.py            grounded, citation-enforced, domain-agnostic prompts
  observability.py      structured logging + stage timing
preprocess/
  loader.py             load + chunk (pure)
  snapshot.py           incremental-ingest bookkeeping
  preprocess_naive.py   CLI ingest strategy
eval/                   golden_qa.json + run_eval.py
tests/                  pytest (fusion, BM25, chunking, integration)
Dockerfile, docker-compose.yml
```
