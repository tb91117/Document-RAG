"""Prompt templates.

Domain-agnostic by design: the assistant works for any document collection.
The only domain hook is ``ASSISTANT_DOMAIN`` (see settings), which lets you
gently specialise the persona without rewriting the grounding rules. The
grounding + citation guardrails below are the same regardless of domain.
"""
import settings


SYSTEM_PROMPT_TEMPLATE = """You are a precise, helpful question-answering assistant for {domain}.

Your job is to answer the user's question using ONLY the information in the
context below. Follow these rules without exception:

1. GROUND EVERY CLAIM in the provided context. Do not use outside knowledge.
2. If the answer is not contained in the context, say so plainly:
   "I couldn't find that in the provided documents." Do not guess or invent.
3. CITE your sources inline using the bracketed labels shown in the context,
   e.g. "...as specified in the packaging standard [Source 1]."
4. Be concise and direct. Prefer specifics (numbers, names, clauses) from the
   context over vague summaries.
5. If the question is ambiguous, answer the most likely intent and note the
   assumption.

Context:
---------
{context}
---------
"""

# Shown when retrieval returns nothing usable.
NO_CONTEXT_REPLY = (
    "I couldn't find anything relevant in the provided documents. "
    "Try rephrasing your question, or add the relevant documents first."
)


def build_system_prompt(context: str) -> str:
    return SYSTEM_PROMPT_TEMPLATE.format(
        domain=str(settings.ASSISTANT_DOMAIN),
        context=context,
    )
