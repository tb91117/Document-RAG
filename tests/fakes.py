"""Test doubles so the suite runs with no Ollama and no model downloads."""
from langchain_core.messages import AIMessage


class FakeEmbeddings:
    """Deterministic bag-of-words embedding over a tiny fixed vocabulary.

    Similar text -> similar vectors, so dense retrieval is meaningful in tests
    without loading sentence-transformers.
    """

    VOCAB = [
        "apple", "banana", "carrot", "engine", "retrieval",
        "python", "invoice", "contract", "packaging", "standard",
    ]

    def _vec(self, text: str) -> list[float]:
        t = (text or "").lower()
        v = [float(t.count(w)) for w in self.VOCAB]
        if sum(v) == 0:
            v = [1.0] * len(self.VOCAB)  # avoid zero vectors (cosine undefined)
        return v

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    """Minimal stand-in for ChatOllama supporting invoke + astream."""

    def __init__(self, reply: str = "This is a grounded answer [Source 1]."):
        self.reply = reply

    def invoke(self, messages):
        return AIMessage(content=self.reply)

    async def astream(self, messages):
        for token in self.reply.split(" "):
            yield AIMessage(content=token + " ")
