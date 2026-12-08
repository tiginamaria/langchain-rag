"""Thin wrapper around the OpenAI client for structured (Pydantic) outputs.

Embeddings are handled by LlamaIndex's OpenAIEmbedding (see index.py).
"""

from functools import cache
from typing import TypeVar

from openai import OpenAI
from pydantic import BaseModel

from rag import config

T = TypeVar("T", bound=BaseModel)


@cache
def client() -> OpenAI:
    return OpenAI(max_retries=5)


def structured(system: str, user: str, schema: type[T], model: str = config.CHAT_MODEL) -> T:
    """Call the chat model and parse its reply into `schema` (OpenAI structured outputs)."""
    response = client().chat.completions.parse(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format=schema,
    )
    message = response.choices[0].message
    if message.parsed is None:
        raise RuntimeError(f"Model returned no parsed output (refusal: {message.refusal!r})")
    return message.parsed
