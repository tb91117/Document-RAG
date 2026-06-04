# Document-RAGx app image (Chainlit UI + RAG engine).
# The LLM (Ollama) runs as a separate service — see docker-compose.yml.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/app/.cache/huggingface \
    ANONYMIZED_TELEMETRY=False

# Minimal system deps (PyMuPDF ships manylinux wheels, so build tools aren't needed).
RUN useradd -m app
WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY . .

# Persisted at runtime via volumes (see compose): indices/ (vector store),
# data/ (source PDFs), and the HF embedding-model cache.
RUN mkdir -p indices data /home/app/.cache && chown -R app:app /app /home/app
USER app

EXPOSE 8000
CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8000", "-h"]
