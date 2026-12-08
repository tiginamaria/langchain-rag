"""The RAG pipeline: LlamaIndex chat engine (memory + query rewrite) -> hybrid retrieval -> structured answer.

Query rewriting is LlamaIndex's built-in CondenseQuestionChatEngine: it keeps the chat memory and, when
there is history, condenses (history + latest message) into a standalone question with one LLM call.
The first message of a conversation is passed through unchanged.

    user message ──► CondenseQuestionChatEngine (memory, rewrite) ──► standalone question
                                                               │
                     RagQueryEngine: HybridIndex.search ◄──────┘ ──► generate_answer (structured output)
"""

from dataclasses import dataclass

from llama_index.core.base.response.schema import Response as LlamaResponse
from llama_index.core.chat_engine import CondenseQuestionChatEngine
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.query_engine import CustomQueryEngine
from llama_index.llms.openai import OpenAI

from rag import config
from rag.generate import Answer, generate_answer
from rag.index import Hit, HybridIndex


@dataclass
class Response:
    question: str
    search_query: str
    hits: list[Hit]  # chunks shown to the LLM (top TOP_K)
    candidates: list[Hit]  # all fused candidates (top CANDIDATES_K), used by the evaluation
    answer: Answer


class RagQueryEngine(CustomQueryEngine):
    """Hybrid retrieval + structured answer. The Answer object travels in the response metadata.

    The chat engine only passes the rewritten query; `user_message` carries the original message
    (with its code and error details) so the answer is written for what the user actually asked.
    """

    index: HybridIndex
    user_message: str = ""

    def custom_query(self, query_str: str) -> LlamaResponse:
        candidates = self.index.search(query_str, config.CANDIDATES_K)
        hits = candidates[: config.TOP_K]
        answer = generate_answer(self.user_message or query_str, hits, standalone_question=query_str)
        return LlamaResponse(
            response=answer.answer,
            metadata={"search_query": query_str, "hits": hits, "candidates": candidates, "answer": answer},
        )


class Assistant:
    def __init__(self, index: HybridIndex | None = None) -> None:
        self.query_engine = RagQueryEngine(index=index or HybridIndex())
        self.chat_engine = CondenseQuestionChatEngine.from_defaults(
            query_engine=self.query_engine,
            memory=ChatMemoryBuffer.from_defaults(token_limit=config.MEMORY_TOKENS),
            llm=OpenAI(model=config.CHAT_MODEL, temperature=0),
        )

    def ask(self, question: str) -> Response:
        self.query_engine.user_message = question
        chat_response = self.chat_engine.chat(question)
        meta = chat_response.sources[0].raw_output.metadata  # the RagQueryEngine response
        return Response(question, meta["search_query"], meta["hits"], meta["candidates"], meta["answer"])

    def reset(self) -> None:
        self.chat_engine.reset()
