"""Hybrid retrieval with LlamaIndex: dense (OpenAI embeddings in Chroma) + BM25, fused with reciprocal rank fusion.

Why hybrid: questions are full of exact identifiers (class names, parameters, error strings) that BM25 matches
well and embeddings blur, while embeddings handle paraphrases BM25 misses.

Each chunk is indexed as "doc_id: <file path>\\n\\n<text>": the file path is a strong topical signal
for both retrievers.

Building:
  - BM25 is built locally in about a minute (no API cost).
  - Dense vectors are inserted into Chroma batch by batch; chunks already in Chroma are skipped,
    so an interrupted build (e.g. rate limits) resumes where it stopped.
"""

from dataclasses import dataclass
from typing import Literal

import chromadb
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import TextNode
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.chroma import ChromaVectorStore
from tqdm import tqdm

from rag import config
from rag.data import Chunk, load_corpus, source_url

Mode = Literal["hybrid", "dense", "bm25"]


@dataclass
class Hit:
    chunk: Chunk
    score: float


def embed_model() -> OpenAIEmbedding:
    return OpenAIEmbedding(model=config.EMBEDDING_MODEL, max_retries=10)


def to_node(chunk: Chunk) -> TextNode:
    return TextNode(
        id_=chunk.doc_id,
        text=chunk.text,
        metadata={"doc_id": chunk.doc_id, "url": chunk.url},
        excluded_embed_metadata_keys=["url"],  # embed/BM25 text = "doc_id: <path>\n\n<text>"
        excluded_llm_metadata_keys=["doc_id", "url"],
    )


def to_hit(node_with_score) -> Hit:
    node = node_with_score.node
    chunk = Chunk(doc_id=node.metadata["doc_id"], text=node.get_content(), url=source_url(node.metadata.get("url", "")))
    return Hit(chunk, float(node_with_score.score or 0.0))


def chroma_collection() -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return client.get_or_create_collection(config.CHROMA_COLLECTION, metadata={"hnsw:space": "cosine"})


def dense_index(collection: chromadb.Collection) -> VectorStoreIndex:
    store = ChromaVectorStore(chroma_collection=collection)
    return VectorStoreIndex.from_vector_store(store, embed_model=embed_model())


# ---------- building ----------


def build_bm25(nodes: list[TextNode]) -> None:
    if config.BM25_DIR.exists():
        print(f"BM25 index exists at {config.BM25_DIR}, skipping")
        return
    retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=config.CANDIDATES_K)
    retriever.persist(str(config.BM25_DIR))
    print(f"BM25 index -> {config.BM25_DIR}")


def build_dense(nodes: list[TextNode]) -> None:
    collection = chroma_collection()
    done = set(collection.get(include=[])["ids"])
    todo = [n for n in nodes if n.node_id not in done]
    print(f"Dense index: {len(done)} chunks already embedded, {len(todo)} to go")
    index = dense_index(collection)
    for start in tqdm(range(0, len(todo), config.INSERT_BATCH), desc="Embedding"):
        index.insert_nodes(todo[start : start + config.INSERT_BATCH])  # persisted to Chroma immediately


def build_index() -> None:
    nodes = [to_node(c) for c in load_corpus()]
    build_bm25(nodes)
    build_dense(nodes)
    print(f"Indexed {len(nodes)} chunks -> {config.INDEX_DIR}")


# ---------- searching ----------


class HybridIndex:
    def __init__(self) -> None:
        if not config.BM25_DIR.exists() or not config.CHROMA_DIR.exists():
            raise FileNotFoundError("Index not found. Build it first with `uv run rag-index`.")
        Settings.llm = MockLLM()  # LlamaIndex never needs an LLM here; avoid resolving a default one
        dense = dense_index(chroma_collection()).as_retriever(similarity_top_k=config.CANDIDATES_K)
        bm25 = BM25Retriever.from_persist_dir(str(config.BM25_DIR))
        bm25.similarity_top_k = config.CANDIDATES_K
        hybrid = QueryFusionRetriever(
            [dense, bm25],
            mode=FUSION_MODES.RECIPROCAL_RANK,
            num_queries=1,  # no extra LLM query variations; the chat engine already condensed the question
            similarity_top_k=config.CANDIDATES_K,
            use_async=False,
            llm=MockLLM(),
        )
        self.retrievers: dict[Mode, BaseRetriever] = {"hybrid": hybrid, "dense": dense, "bm25": bm25}

    def search(self, query: str, k: int = config.TOP_K, mode: Mode = "hybrid") -> list[Hit]:
        return [to_hit(n) for n in self.retrievers[mode].retrieve(query)[:k]]


def main() -> None:
    build_index()


if __name__ == "__main__":
    main()
