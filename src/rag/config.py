"""All tunable settings in one place. Models can be overridden via environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Models
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.getenv("RAG_CHAT_MODEL", "gpt-4.1-mini")
JUDGE_MODEL = os.getenv("RAG_JUDGE_MODEL", "gpt-4.1")

# Data (public datasets; HF_TOKEN is optional but gives higher rate limits)
HF_TOKEN = os.getenv("HF_TOKEN") or None
CORPUS_DATASET = "freshstack/corpus-oct-2024"
QUERIES_DATASET = "freshstack/queries-oct-2024"
SUBSET = "langchain"

# Corpus URLs point at branch heads (master/main), but the corpus is an Oct 2024 snapshot: files that were
# moved or deleted since (e.g. LangChain v1 removed docs/ and cookbook/) 404. Links are pinned to the last
# commit before 2024-10-31 of each repo, so they show exactly the retrieved text and never break.
SNAPSHOT_COMMITS = {
    "run-llama/llama_index": "35a13b96a61bbbbab026e1b8c5465d10dff0a759",
    "huggingface/transformers": "b53e44e847230a39caecc320527776ed80a3ceff",
    "langchain-ai/langchain": "b4cb2089a293de68d418fc886eea27a5250e7dac",
    "langchain-ai/langchainjs": "cef9b9ef7ff4a127d129a18aa5152cb7f710f4a5",
    "chroma-core/chroma": "13cc21329a7157618c70657ac4002f7fb5186c75",
    "openai/openai-cookbook": "8f93e12001631f08746f539ebaa477d5bfba4508",
    "Azure-Samples/openai": "65eaeaf1bfc8e5dbf63a3cedcd525657b4133404",
    "openai/openai-python": "891e1c17b7fecbae34d1915ba90c15ddece807f9",
    "Azure-Samples/azure-search-openai-demo": "38f77720e823f0f88ff98be7c3e7e2763fbe4d24",
    "langchain-ai/langchain-nextjs-template": "384d41434a8f21fe5d77ebb10eac0cb870ecab8a",
}

# Storage
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", "data"))
INDEX_DIR = DATA_DIR / "index"
CHROMA_DIR = INDEX_DIR / "chroma"
CHROMA_COLLECTION = "langchain"
BM25_DIR = INDEX_DIR / "bm25"
RESULTS_DIR = Path("results")

# Indexing
INSERT_BATCH = 1000  # chunks per Chroma insert (= resume granularity); embedded 100 per API request

# Retrieval / generation
CANDIDATES_K = 50  # per-retriever candidates fed into rank fusion
TOP_K = 8  # chunks shown to the LLM
MAX_CHUNK_CHARS = 6000  # truncate very long chunks in the prompt
MEMORY_TOKENS = 3000  # chat history kept by the chat engine for query rewriting

# Evaluation
SPLIT_SEED = 42
DEV_SIZE = 50  # remaining queries form the held-out test split
