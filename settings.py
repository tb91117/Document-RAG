"""Central configuration for Document-RAGx.

All tunables live here and are overridable via environment variables (.env).
Keeping them in one typed place makes the retrieval/generation behaviour easy
to reason about and to change without touching code.
"""
from pathlib import Path
import environ

BASE_DIR = Path(__file__).resolve().parent

env = environ.Env(DEBUG=(bool, False))

PROJECT_NAME = "Document-RAGx"

# --- LLM (local-first via Ollama) -------------------------------------------
LLM_PROVIDER = env("LLM_PROVIDER", default="http://localhost:11434")
LLM_MODEL = env("LLM_MODEL", default="llama3.2")
TEMPERATURE = env.float("TEMPERATURE", default=0.1)

# --- Embeddings -------------------------------------------------------------
EMBEDDING_MODEL = env("EMBEDDING_MODEL", default="sentence-transformers/all-mpnet-base-v2")
EMBEDDING_DEVICE = env("EMBEDDING_DEVICE", default="cpu")

# --- Vector store -----------------------------------------------------------
INDICES = env("INDICES", default="./indices")
COLLECTION_NAME = env("COLLECTION_NAME", default="document-RAGx")

# --- Ingestion --------------------------------------------------------------
DATA_DIR = env("DATA_DIR", default="./data")
SNAPSHOT_FILE = env("SNAPSHOT_FILE", default="./preprocess/snapshot.json")
chunk_size = env.int("CHUNK_SIZE", default=1000)
chunk_overlap = env.int("CHUNK_OVERLAP", default=200)

# --- Retrieval --------------------------------------------------------------
# Candidate pool pulled from each retriever before fusion.
DENSE_K = env.int("DENSE_K", default=10)
SPARSE_K = env.int("SPARSE_K", default=10)
# Final number of chunks handed to the LLM as context.
TOP_K = env.int("TOP_K", default=5)
# Reciprocal Rank Fusion constant (standard default = 60).
RRF_K = env.int("RRF_K", default=60)

# --- Generation / guardrails ------------------------------------------------
MAX_QUERY_CHARS = env.int("MAX_QUERY_CHARS", default=4000)
MAX_HISTORY_TURNS = env.int("MAX_HISTORY_TURNS", default=6)

# Domain-agnostic by default. Override ASSISTANT_DOMAIN to specialise the
# assistant for a particular corpus (e.g. "aviation government solicitations")
# without touching the grounding/citation rules.
ASSISTANT_DOMAIN = env(
    "ASSISTANT_DOMAIN",
    default="the user's uploaded documents",
)
