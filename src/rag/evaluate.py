"""Evaluate retrieval, answer quality and citation support on the dev or test split.

Per query:
  retrieval  - recall@k and nugget coverage@k against FreshStack relevance judgments for
               dense / BM25 / hybrid retrieval (shows what hybrid search buys);
  answer     - an LLM judge checks which reference nuggets the answer covers (nugget recall);
  citations  - the judge checks whether each cited chunk really supports the answer (citation precision);
               we also report how many citations are in the gold relevant set (lower bound: qrels are incomplete).

Usage: uv run rag-eval --split dev [--limit 20]
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

from pydantic import BaseModel, Field
from tqdm import tqdm

from rag import config, llm
from rag.data import Query, load_queries, split_queries
from rag.assistant import Assistant
from rag.generate import Answer, format_context
from rag.index import Hit, HybridIndex

RETRIEVAL_KS = (config.TOP_K, config.CANDIDATES_K)

# ---------- retrieval metrics (pure functions) ----------


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    return len(set(retrieved[:k]) & relevant) / len(relevant) if relevant else 0.0


def nugget_coverage_at_k(retrieved: list[str], query: Query, k: int) -> float:
    """Fraction of nuggets for which at least one supporting chunk is in the top k."""
    top = set(retrieved[:k])
    return mean(bool(n.relevant_ids & top) for n in query.nuggets) if query.nuggets else 0.0


def retrieval_metrics(retrieved: list[str], query: Query, prefix: str) -> dict[str, float]:
    metrics = {}
    for k in RETRIEVAL_KS:
        metrics[f"{prefix}recall@{k}"] = recall_at_k(retrieved, query.relevant_ids, k)
        metrics[f"{prefix}nugget_coverage@{k}"] = nugget_coverage_at_k(retrieved, query, k)
    return metrics


# ---------- LLM judge ----------

JUDGE_SYSTEM = """You are a strict evaluator of answers to LangChain questions.

1. For each numbered reference nugget (a key fact a good answer should contain), decide whether the
   answer states it or something equivalent.
2. For each cited chunk, decide whether the chunk actually supports at least one claim made in the answer.
Judge only by meaning; do not reward vague or hedged statements."""


class CitationVerdict(BaseModel):
    doc_id: str
    supports_answer: bool


class Judgement(BaseModel):
    nuggets_covered: list[bool] = Field(description="One entry per nugget, in order")
    citations: list[CitationVerdict] = Field(description="One entry per cited chunk")


def judge(query: Query, answer: Answer, hits: list[Hit]) -> Judgement:
    cited = [h for h in hits if h.chunk.doc_id in {c.doc_id for c in answer.citations}]
    nuggets = "\n".join(f"{i + 1}. {n.text}" for i, n in enumerate(query.nuggets))
    user = (
        f"Question:\n{query.question}\n\nReference nuggets:\n{nuggets}\n\n"
        f"Answer:\n{answer.answer}\n\nCited chunks:\n{format_context(cited) or '(none)'}"
    )
    return llm.structured(JUDGE_SYSTEM, user, Judgement, model=config.JUDGE_MODEL)


# ---------- per-query evaluation ----------


def ids(hits: list[Hit]) -> list[str]:
    return [h.chunk.doc_id for h in hits]


def evaluate_query(query: Query, index: HybridIndex) -> dict:
    k = max(RETRIEVAL_KS)
    response = Assistant(index).ask(query.question)  # fresh chat per query: single-turn evaluation
    search_query, hits, answer = response.search_query, response.candidates, response.answer
    retrieval = {
        **retrieval_metrics(ids(hits), query, ""),
        **retrieval_metrics(ids(index.search(search_query, k, mode="dense")), query, "dense_"),
        **retrieval_metrics(ids(index.search(search_query, k, mode="bm25")), query, "bm25_"),
    }
    verdict = judge(query, answer, hits)

    cited_ids = [c.doc_id for c in answer.citations]
    supported = [c.supports_answer for c in verdict.citations]
    covered = verdict.nuggets_covered[: len(query.nuggets)]
    metrics = {
        **retrieval,
        "nugget_recall": mean(covered) if covered else 0.0,
        "sufficient_context": float(answer.sufficient_context),
        "n_citations": len(cited_ids),
        "citation_precision_judge": mean(supported) if supported else None,
        "citation_precision_qrels": mean(c in query.relevant_ids for c in cited_ids) if cited_ids else None,
    }
    return {
        "query_id": query.query_id,
        "question": query.title,
        "search_query": search_query,
        "answer": answer.answer,
        "sources": [s.model_dump() for s in answer.sources],
        "reference_answer": query.reference_answer,
        "nuggets": [n.text for n in query.nuggets],
        "judgement": verdict.model_dump(),
        "metrics": metrics,
    }


def summarize(records: list[dict]) -> dict[str, float]:
    keys = records[0]["metrics"].keys()
    summary = {}
    for key in keys:
        values = [r["metrics"][key] for r in records if r["metrics"][key] is not None]
        summary[key] = round(mean(values), 3) if values else None
    summary["n_queries"] = len(records)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N queries of the split")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    dev, test = split_queries(load_queries())
    queries = (dev if args.split == "dev" else test)[: args.limit]
    index = HybridIndex()

    def safe_evaluate(query: Query) -> dict | None:
        try:
            return evaluate_query(query, index)
        except Exception as e:  # one failing query should not kill the whole run
            print(f"Query {query.query_id} failed: {e}")
            return None

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(tqdm(pool.map(safe_evaluate, queries), total=len(queries)))
    records = [r for r in results if r is not None]
    print(f"{len(records)}/{len(queries)} queries evaluated")

    summary = summarize(records)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    with (config.RESULTS_DIR / f"{args.split}.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    (config.RESULTS_DIR / f"{args.split}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
