"""Lightweight observability: structured logging + a stage timer.

Deliberately dependency-free (stdlib ``logging`` only). The RAG pipeline emits
one structured line per stage with latency and key signals (retrieved doc ids,
scores, context size), which is enough to debug retrieval quality and spot slow
stages locally. Wiring these into OpenTelemetry for a hosted backend is a
documented next step (see README), not needed for a local tool.
"""
import json
import logging
import time
from contextlib import contextmanager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)

logger = logging.getLogger("ragx")


def log_event(event: str, **fields) -> None:
    """Emit a single structured (event + JSON fields) log line."""
    try:
        payload = json.dumps(fields, default=str, ensure_ascii=False)
    except TypeError:
        payload = str(fields)
    logger.info("%s %s", event, payload)


@contextmanager
def timed(stage: str, **fields):
    """Time a pipeline stage and log its duration in milliseconds."""
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)
        log_event(stage, elapsed_ms=elapsed_ms, **fields)
