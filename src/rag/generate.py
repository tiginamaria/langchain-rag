"""Answer a question from retrieved chunks with a structured output.

The model returns the answer plus a support label for EVERY retrieved chunk:
  full    - the chunk alone backs the answer's key claim(s)
  partial - the chunk backs part of the answer
  none    - the chunk was not used / is irrelevant
Chunks labelled full/partial are the answer's citations.
"""

from typing import Literal

from pydantic import BaseModel, Field

from rag import config, llm
from rag.index import Hit

SYSTEM = """You are a technical assistant answering questions about LangChain.

Answer ONLY from the provided context chunks (documentation and source code). Do not use outside knowledge.
- Cite chunks inline with their id in square brackets, e.g. [langchain/docs/how_to/foo.mdx_0_1200].
- If the context does not contain enough information to answer, set `sufficient_context` to false
  and say clearly what is missing instead of guessing. A partial answer is fine if you state what is not covered.
- Be concise and practical; include short code snippets when the context supports them.
- Finally, label EVERY context chunk by how well it supports your answer: full, partial or none."""


class SourceLabel(BaseModel):
    doc_id: str = Field(description="Exact id of a context chunk")
    support: Literal["full", "partial", "none"] = Field(
        description="full: backs the key claims; partial: backs some claims; none: not used"
    )


class Answer(BaseModel):
    answer: str = Field(description="Answer in Markdown with inline [doc_id] citations")
    sufficient_context: bool = Field(description="False if the context does not contain enough information")
    sources: list[SourceLabel] = Field(description="One label per context chunk")

    @property
    def citations(self) -> list[SourceLabel]:
        return [s for s in self.sources if s.support != "none"]


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f"<chunk id=\"{h.chunk.doc_id}\">\n{h.chunk.text[: config.MAX_CHUNK_CHARS]}\n</chunk>" for h in hits
    )


def clean_sources(answer: Answer, hits: list[Hit]) -> Answer:
    """Drop labels for ids that were not retrieved (hallucinated) and add 'none' for unlabelled chunks."""
    labels = {s.doc_id: s for s in answer.sources}
    answer.sources = [labels.get(h.chunk.doc_id, SourceLabel(doc_id=h.chunk.doc_id, support="none")) for h in hits]
    return answer


def generate_answer(question: str, hits: list[Hit], standalone_question: str = "") -> Answer:
    """`question` is the user's message; `standalone_question` is its rewrite with chat context resolved."""
    user = f"Context chunks:\n{format_context(hits)}\n\nQuestion:\n{question}"
    if standalone_question and standalone_question != question:
        user += f"\n\nStandalone version of the question (resolves references to earlier messages):\n{standalone_question}"
    return clean_sources(llm.structured(SYSTEM, user, Answer), hits)
