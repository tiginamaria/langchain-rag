"""Loading the FreshStack corpus and queries, and the dev/test split."""

import ast
import random
import re
from dataclasses import dataclass

from rag import config  # loads .env (incl. HF_TOKEN) before `datasets` is imported

from datasets import load_dataset  # noqa: E402


@dataclass
class Chunk:
    doc_id: str
    text: str
    url: str


@dataclass
class Nugget:
    text: str
    relevant_ids: set[str]


@dataclass
class Query:
    query_id: str
    title: str
    text: str
    reference_answer: str
    nuggets: list[Nugget]

    @property
    def question(self) -> str:
        return f"{self.title}\n\n{self.text}"

    @property
    def relevant_ids(self) -> set[str]:
        return set().union(*(n.relevant_ids for n in self.nuggets))


_GITHUB_BLOB_URL = re.compile(r"^https://github\.com/([^/]+/[^/]+)/blob/[^/]+/(.*)$")


def source_url(url: str) -> str:
    """Pin a GitHub link to the repo's Oct 2024 snapshot commit (see config.SNAPSHOT_COMMITS)."""
    match = _GITHUB_BLOB_URL.match(url)
    if not match or match.group(1) not in config.SNAPSHOT_COMMITS:
        return url
    repo, path = match.groups()
    return f"https://github.com/{repo}/blob/{config.SNAPSHOT_COMMITS[repo]}/{path}"


def _as_python(value):
    """Some fields are stored as stringified Python literals."""
    return ast.literal_eval(value) if isinstance(value, str) else value


def load_corpus() -> list[Chunk]:
    """Load the corpus; the few duplicated ids (9 in the langchain subset) keep their first occurrence."""
    ds = load_dataset(config.CORPUS_DATASET, config.SUBSET, split="train", token=config.HF_TOKEN)
    chunks: dict[str, Chunk] = {}
    for row in ds:
        if row["_id"] not in chunks:
            url = source_url(_as_python(row["metadata"]).get("url", ""))
            chunks[row["_id"]] = Chunk(doc_id=row["_id"], text=row["text"], url=url)
    return list(chunks.values())


def load_queries() -> list[Query]:
    ds = load_dataset(config.QUERIES_DATASET, config.SUBSET, split="test", token=config.HF_TOKEN)
    return [
        Query(
            query_id=row["query_id"],
            title=row["query_title"],
            text=row["query_text"],
            reference_answer=row["answer_text"],
            nuggets=[
                Nugget(text=n["text"], relevant_ids=set(_as_python(n["relevant_corpus_ids"])))
                for n in _as_python(row["nuggets"])
            ],
        )
        for row in ds
    ]


def split_queries(queries: list[Query]) -> tuple[list[Query], list[Query]]:
    """Deterministic dev/test split. Dev is used for tuning, test only for the final report."""
    shuffled = sorted(queries, key=lambda q: q.query_id)
    random.Random(config.SPLIT_SEED).shuffle(shuffled)
    return shuffled[: config.DEV_SIZE], shuffled[config.DEV_SIZE :]
