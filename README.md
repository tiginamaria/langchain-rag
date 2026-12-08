# LangChain RAG assistant

A small retrieval-augmented assistant that answers LangChain questions from the
[FreshStack](https://huggingface.co/datasets/freshstack/corpus-oct-2024) `langchain` corpus
(docs + source code, 49,505 unique chunks), cites the chunks it used, and says when the corpus is not enough.

## Setup

```bash
uv sync                      # Python >= 3.11
cp .env.example .env         # put your OPENAI_API_KEY (and optionally HF_TOKEN) there
uv run rag-index             # BM25 (local, ~1 min) + embeddings into Chroma (~52M tokens, ≈ $1, resumable)
uv run rag-chat              # interactive CLI  (/reset clears history, /quit exits)
uv run rag-eval --split test # evaluation (see below)
uv run pytest                # offline unit tests (no API calls)
```

## How it works

```
user message ──► CondenseQuestionChatEngine (memory; rewrites follow-ups) ──► search query
                                                                              │
              hybrid search (LlamaIndex): Chroma dense (50) ┐                 │
                                          BM25 (50)         ┴► RRF ◄──────────┘  → top 8
                                                                              │
user message + search query + top 8 chunks ──► answer (gpt-4.1-mini, structured output)
    { answer, sufficient_context, sources: [{doc_id, support: full|partial|none}] }
```

| Module | Responsibility |
|---|---|
| `config.py` | Models, paths, k, split size. Models can be overridden through env vars |
| `data.py` | Loads the corpus and queries, does the deterministic dev/test split |
| `llm.py` | OpenAI wrapper: `structured()` (Pydantic structured outputs) |
| `index.py` | LlamaIndex hybrid index: builds BM25 + Chroma (resumable) and runs `HybridIndex.search()` in hybrid, dense or bm25 mode |
| `generate.py` | Writes the answer and labels support for every retrieved chunk |
| `assistant.py` | LlamaIndex `CondenseQuestionChatEngine` (memory and chat-aware rewrite) wired to a `CustomQueryEngine` (hybrid retrieval and structured answer) |
| `cli.py` | Interactive REPL |
| `evaluate.py` | Retrieval metrics, LLM judge, reports |

### Key decisions

- **Hybrid retrieval with LlamaIndex.** Two retrievers each return 50 candidates:
  - **dense**: OpenAI `text-embedding-3-small` vectors stored in a persistent **Chroma** collection (cosine);
  - **BM25**: `bm25s` with an English stemmer.

  They are merged with reciprocal rank fusion (`QueryFusionRetriever`, `num_queries=1`, so it makes no
  extra LLM calls). Questions are full of exact identifiers (class names, parameters, error strings),
  which BM25 matches and embeddings blur. Embeddings cover paraphrases. The evaluation reports dense,
  BM25 and hybrid side by side (`dense_*`, `bm25_*`, unprefixed = hybrid).
- **File path in the indexed text.** Each chunk is indexed as `doc_id: <path>\n\n<text>`. The path
  (e.g. `langchain/docs/how_to/document_loader_json.mdx`) is a strong topical signal for both retrievers.
- **Resumable indexing.** Chunks are inserted into Chroma 1,000 at a time and chunks already stored are
  skipped. An interrupted build (for example from rate limits, which the embedding client also retries)
  continues where it stopped. The corpus has 9 duplicated ids, and only the first copy is kept.
- **Chat-aware query rewriting with LlamaIndex.** In a chat, follow-ups like "and for JS?" mean nothing on
  their own. LlamaIndex's built-in `CondenseQuestionChatEngine` keeps the chat memory and condenses
  (history + latest message) into a standalone question with one LLM call, using its default prompt.
  The first message has no history, so it is searched as is. The answer model gets both the original
  message (with its code and errors) and the standalone question.
- **Structured output.** The answer model returns a Pydantic object:
  - the answer, with inline `[doc_id]` citations;
  - a `sufficient_context` flag, which drives the "not enough information" warning;
  - a `full` / `partial` / `none` support label for **every** retrieved chunk. Chunks labelled
    full or partial are the citations.

  Labels for ids that were not retrieved are dropped, and missing labels default to `none`, so citations
  can only point to real retrieved chunks.
- **Grounding.** The system prompt restricts the model to the context, and the CLI shows each source's
  label and GitHub URL so users can check it.
- **Stable source links.** The dataset's URLs point at `master`/`main`, but the corpus is an October 2024
  snapshot. Many files have moved or been deleted since; for example, LangChain v1 removed `docs/` and
  `cookbook/`. Links are rewritten to each repo's last commit before 2024-10-31 (`SNAPSHOT_COMMITS` in
  `config.py`), so they show exactly the retrieved text. A random sample of 30 links all resolved.
- **Models.** `gpt-4.1-mini` for rewriting and answering, chosen for speed and cost. `gpt-4.1` is the
  judge, a stronger model than the one being judged.

## Evaluation

The 203 queries are shuffled with a fixed seed. **50 go to dev**, used while developing, and
**153 go to test**, used only for the final numbers. The assistant never sees query annotations.

| Aspect | Metric |
|---|---|
| Retrieval | `recall@k`: share of gold relevant chunks in the top k. `nugget_coverage@k`: share of nuggets with at least one supporting chunk in the top k (similar to FreshStack's coverage). k = 8 (what the LLM sees) and 50 |
| Answer quality | `nugget_recall`: the LLM judge's estimate of the share of reference nuggets the answer states |
| Abstention | `sufficient_context`: share of answers the model marked as backed by enough context |
| Citations | `citation_precision_judge`: share of cited chunks that the judge says support a claim in the answer. `citation_precision_qrels`: share of cited chunks in the gold relevant set. This is a lower bound because the qrels are incomplete |

```bash
uv run rag-eval --split dev            # during development
uv run rag-eval --split test           # final report
uv run rag-eval --split test --limit 50  # cheaper subset
```

Each run writes per-query records to `results/<split>.jsonl`: rewritten query, answer, source labels,
judge verdicts and metrics. The aggregate goes to `results/<split>_summary.json`.

## Results

Final numbers are on the **held-out test split (153 questions)**, all evaluated with no failures, using
the current pipeline. The run takes about 5 minutes with 8 parallel workers. Raw output:
`results/test_summary.json`, per-question records in `results/test.jsonl`.

### Retrieval

| Retriever | recall@8 | nugget coverage@8 | recall@50 | nugget coverage@50 |
|---|---|---|---|---|
| Dense (OpenAI + Chroma) | 0.115 | 0.381 | 0.291 | 0.645 |
| BM25 | 0.161 | 0.396 | 0.313 | 0.604 |
| **Hybrid (RRF)** | **0.175** | **0.463** | **0.349** | **0.683** |

- **Hybrid wins on every metric.** It adds 0.07–0.08 nugget coverage@8 over either retriever alone.
  BM25 is stronger in the top 8, where exact identifiers matter, while dense covers more nuggets at depth 50.
- **Ranking is the bottleneck.** 68% of nuggets have a supporting chunk somewhere in the top 50, but
  only 46% make it into the 8 chunks the LLM sees.
- **Recall is low in absolute terms** because each test question has about 10 gold chunks
  (median 10, mean 11), so even a perfect top 8 cannot reach recall 1. Nugget coverage is the more
  meaningful number.

### Answers and citations

| Metric | Value |
|---|---|
| Nugget recall (LLM judge) | **0.618** (median 0.67; 62 of 153 answers cover every nugget, 29 cover none) |
| Answers marked `sufficient_context` | 0.961 |
| Citations per answer | 2.97 |
| Citation precision (judge: cited chunk supports the answer) | **0.797** |
| Citation precision (cited chunk is in gold qrels, lower bound) | 0.314 |

Answer quality follows retrieval. Questions where every nugget is covered in the top 8 reach
nugget recall 0.78, and questions with none covered reach 0.48. The second number is not zero because
the gold judgments are incomplete (relevant chunks exist outside the qrels), and possibly also because the
model draws on its own knowledge despite the prompt.

### Example answers

**Good:** *"Chroma database embeddings = none when using get()"* (nugget recall 1.0, all 3 citations
supported). The answer says that `get()` excludes embeddings by default for performance and shows
`collection.get(include=["embeddings", ...])`, citing the Chroma usage docs. That is the same fix as the
accepted answer.

**Good:** *"How to tune agent_executor for better understanding of the database"* (nugget recall
1.0, 5 supported citations). It recommends passing a custom prompt/prefix to `create_sql_agent`, which
covers all 4 reference nuggets.

**Poor, the corpus cannot contain the answer:** *"How to do hybrid search on Redis using
Langchain"*. The accepted answer patches a bug in LangChain's `_prepare_range_query()`. The assistant
instead explains the documented `search_kwargs={"filter": ...}` usage, which is reasonable but misses the
actual fix, and still marks the context as sufficient. The same pattern appears in *"ChatOpenAI doesn't
make a sentence"* (accepted fix: temperature 0.7 and the `rlm/rag-prompt` template) and in the Django/FAISS
question (accepted fix: "use Chroma instead").

**Poor, wrong diagnosis:** *"Langchain pandas agent unable to run pandas commands"*. The relevant docs
were retrieved (nugget coverage@8 = 1.0), but the model blamed multi-line action input instead of
the reference fix (append "using tool python_repl_ast" to the query). The judge rejected both citations.

**Partial, honest abstention:** *"Importing ConversationalRetrievalChain isn't working"*. The model
set `sufficient_context = false` and said the import path is not in the context. The accepted answer
("upgrade langchain") is version knowledge that the docs do not state.

### Development notes (dev split, 50 questions)

These were measured during development, with an earlier configuration that also rewrote the *first*
message with a search-oriented prompt:

- Hybrid also beat dense and BM25 on dev, confirming the choice before the test run.
- Rewriting the first message raised nugget coverage@50 from 0.71 to 0.84 compared with the raw question,
  but coverage@8 dropped slightly (0.53 → 0.51). The final pipeline uses LlamaIndex's stock chat engine, which passes
  the first message through unchanged, so test results correspond to the "raw question" setting.
  `results/dev*.json*` come from that earlier configuration.

## Limitations and trade-offs

- **No reranker.** Fusion is rank-based only, and the results show the gap: nugget coverage is 0.68 in
  the top 50 but 0.46 in the top 8. A cross-encoder reranker over the 50 fused candidates is the
  most promising next step.
- **Overconfident abstention.** 96% of answers claim sufficient context, including 27 answers that cover
  no reference nugget. Many of those questions are answered on Stack Overflow by workarounds or bug
  patches that no documentation chunk contains. The model then gives a plausible documented answer
  instead of saying the fix is unknown. A stricter prompt, or a check on how many chunks were labelled
  `full`, would make the flag more useful.
- **First message is not rewritten.** The stock `CondenseQuestionChatEngine` only rewrites follow-ups,
  so long, noisy or misspelled first questions go to search as is (on dev, rewriting them helped
  recall@50).
- **Storage.** Chroma plus BM25 take about 1–2 GB under `data/index/`. The BM25 index is held in memory
  while the CLI runs.
- **Chunking is fixed by the dataset.** Some chunks are long code files cut mid-function. Chunks are
  truncated to 6k characters in the prompt.
- **LLM judge.** Nugget recall and citation support are judged by an LLM. Results are directional,
  not exact. The qrels-based citation precision is a lower bound because FreshStack judgments are incomplete.
- **Self-reported support labels.** The answer model labels its own sources. The judge independently
  re-checks the cited ones.
- **Cost and latency.** A first question makes 1 chat call (the answer) and 1 query embedding. A
  follow-up adds 1 rewrite call. That is a few seconds per question with `gpt-4.1-mini`, at a rough cost of about a cent or less
  (8 chunks of at most about 2k tokens in the prompt; not measured from billing). Indexing is a one-off cost of about
  $1 and roughly 10 minutes. An evaluation run adds 1 `gpt-4.1` judge call per question.
- **Corpus snapshot.** The corpus is from October 2024, so newer LangChain APIs are not covered. The
  assistant should then report `sufficient_context = false`.
