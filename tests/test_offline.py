"""Offline tests (no API calls) for the deterministic parts of the pipeline."""

from rag.data import Chunk, Nugget, Query, source_url, split_queries
from rag.evaluate import nugget_coverage_at_k, recall_at_k
from rag.generate import Answer, SourceLabel, clean_sources
from rag.index import Hit, to_node


def make_query(qid: str = "1") -> Query:
    return Query(qid, "t", "x", "ref", [Nugget("a", {"d1", "d2"}), Nugget("b", {"d3"})])


def test_recall_and_nugget_coverage():
    q = make_query()
    retrieved = ["d1", "x", "d3", "d2"]
    assert recall_at_k(retrieved, q.relevant_ids, 2) == 1 / 3
    assert recall_at_k(retrieved, q.relevant_ids, 4) == 1.0
    assert nugget_coverage_at_k(retrieved, q, 1) == 0.5
    assert nugget_coverage_at_k(retrieved, q, 3) == 1.0


def test_split_is_deterministic_and_disjoint():
    queries = [make_query(str(i)) for i in range(100)]
    dev1, test1 = split_queries(queries)
    dev2, test2 = split_queries(list(reversed(queries)))
    assert [q.query_id for q in dev1] == [q.query_id for q in dev2]
    assert not {q.query_id for q in dev1} & {q.query_id for q in test1}
    assert len(dev1) + len(test1) == 100


def test_clean_sources_drops_hallucinated_and_fills_missing():
    hits = [Hit(Chunk("a", "", ""), 0.9), Hit(Chunk("b", "", ""), 0.8)]
    answer = Answer(
        answer="...",
        sufficient_context=True,
        sources=[SourceLabel(doc_id="a", support="full"), SourceLabel(doc_id="made-up", support="partial")],
    )
    cleaned = clean_sources(answer, hits)
    assert [(s.doc_id, s.support) for s in cleaned.sources] == [("a", "full"), ("b", "none")]
    assert [c.doc_id for c in cleaned.citations] == ["a"]


def test_node_embeds_path_but_not_url():
    from llama_index.core.schema import MetadataMode

    node = to_node(Chunk("langchain/docs/loaders/json.mdx_0_10", "JSONLoader text", "https://github.com/x"))
    embedded = node.get_content(MetadataMode.EMBED)
    assert node.node_id == "langchain/docs/loaders/json.mdx_0_10"
    assert "json.mdx" in embedded and "JSONLoader text" in embedded
    assert "github.com" not in embedded


def test_source_url_pins_snapshot_commit():
    from rag.config import SNAPSHOT_COMMITS

    sha = SNAPSHOT_COMMITS["langchain-ai/langchain"]
    url = "https://github.com/langchain-ai/langchain/blob/master/cookbook/x.ipynb"
    pinned = f"https://github.com/langchain-ai/langchain/blob/{sha}/cookbook/x.ipynb"
    assert source_url(url) == pinned
    assert source_url(pinned) == pinned  # idempotent
    assert source_url("https://example.com/a") == "https://example.com/a"
