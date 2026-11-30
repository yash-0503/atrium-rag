"""
tests/test_rerank_candidate_breadth.py

Turning the reranker ON must not SHRINK the result set.

The pipeline is: wide candidate fetch -> rerank -> parent dedup ->
parent resolution -> final truncation to `top_k`. The truncation is
supposed to happen LAST, so the parent dedup has the breadth to
survive collapsing many children into one parent.

The rerank adapters used to truncate to `top_k` themselves, so the
dedup only ever saw `top_k` candidates. On a `context_rich` corpus
that is a silent regression: the reranker is a documented quality
improvement, and turning it on made `/search` return FEWER results —
a request for 8 chunks came back with 1, and `"count": 1` said
nothing about what had been dropped.

These tests pin the contract: the reranker scores the WHOLE
candidate set, and the final truncation to `top_k` happens after the
parent dedup.

The reranker here is the real `LocalBgeReranker` with an injected
fake model, so the adapter's own truncation semantics are exercised
rather than a stub's idea of them.
"""

from __future__ import annotations

import numpy as np
import pytest

from atrium.rerank_adapter import LocalBgeReranker
from atrium.retrieval import retrieve_and_rerank

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _StubDB:
    """A v1 (parent/child) store.

    30 children over 21 parents: `p0` owns ten of them (c0..c9), the
    remaining twenty each have a parent of their own. That shape is
    the one that exposes the bug — the reranker's best candidates all
    belong to `p0`, so a truncation to `top_k` before the dedup leaves
    the dedup with exactly one distinct parent to return.
    """

    def __init__(self):
        self.children = []
        for i in range(30):
            parent = "p0" if i < 10 else f"p{i}"
            self.children.append({
                "id": f"c{i}",
                "chunk_id": f"c{i}",
                "text": f"c{i}",
                "score": 0.9 - i * 0.01,
                "doc_id": "d",
                "page_number": 1,
                "section_path": [],
                "element_type": "paragraph",
                "is_parent": False,
                "parent_id": parent,
                "chunking_strategy": "context_rich",
            })

    def collection_schema_version(self) -> int:
        return 1

    def search(self, query_vector, top_k=5, score_threshold=None):
        return sorted(self.children, key=lambda h: h["score"], reverse=True)[:top_k]

    def search_children(self, query_vector, top_k=5, score_threshold=None):
        return sorted(self.children, key=lambda h: h["score"], reverse=True)[:top_k]

    def retrieve_parents(self, parent_ids):
        return {}


class _FakeCrossEncoder:
    """Stands in for `sentence_transformers.CrossEncoder`.

    Scores a child by its id: `c0` scores highest, `c29` lowest. So
    the adapter's top-`top_k` window lands entirely inside `p0` — the
    shape that collapses to a single parent when the truncation
    happens before the dedup.
    """

    def predict(self, pairs, **kwargs):
        return np.array([100.0 - int(p[1][1:]) for p in pairs])


def _reranker() -> LocalBgeReranker:
    """A real `LocalBgeReranker` with the model injected, so no
    download and no `sentence_transformers` import."""
    adapter = LocalBgeReranker(model_name="bge-reranker-base")
    adapter._model = _FakeCrossEncoder()
    return adapter


# ---------------------------------------------------------------------------
# The regression
# ---------------------------------------------------------------------------


class TestRerankDoesNotShrinkTheResultSet:
    def test_a_top_k_request_returns_top_k_results(self):
        db = _StubDB()
        hits = retrieve_and_rerank(
            db, [0.0], "q", top_k=8, reranker=_reranker(), candidate_k=30,
        )
        assert len(hits) == 8, (
            f"expected 8 results, got {len(hits)} — the reranker truncated "
            f"to top_k before the parent dedup, so the dedup had only one "
            f"distinct parent to return"
        )

    def test_the_results_span_distinct_parents(self):
        db = _StubDB()
        hits = retrieve_and_rerank(
            db, [0.0], "q", top_k=8, reranker=_reranker(), candidate_k=30,
        )
        parents = {h.get("parent_id") for h in hits}
        assert len(parents) == 8, f"expected 8 distinct parents, got {parents}"

    def test_the_reranker_scores_the_whole_candidate_set(self):
        """The adapter must be handed the full candidate width.

        The adapters truncate to the `top_k` they are given, so
        passing the user's `top_k` here is what starves the dedup.
        """
        seen: list[tuple[int, int]] = []

        class _RecordingReranker:
            def rerank(self, query, candidates, top_k):
                seen.append((len(candidates), top_k))
                return list(candidates)

        db = _StubDB()
        retrieve_and_rerank(
            db, [0.0], "q", top_k=8, reranker=_RecordingReranker(), candidate_k=30,
        )
        assert seen, "the reranker was never called"
        n_cands, k = seen[0]
        assert k >= n_cands, (
            f"the reranker was asked for {k} of {n_cands} candidates — "
            f"it truncates to that number before the parent dedup runs"
        )

    def test_rerank_off_and_rerank_on_return_the_same_count(self):
        """The reranker changes the ORDER and the scores. It must not
        change how many results come back."""
        without = retrieve_and_rerank(_StubDB(), [0.0], "q", top_k=8)
        with_rerank = retrieve_and_rerank(
            _StubDB(), [0.0], "q", top_k=8, reranker=_reranker(), candidate_k=30,
        )
        assert len(with_rerank) == len(without)

    def test_the_scores_are_still_rerank_scores(self):
        """The fix must not quietly change what the scores mean."""
        db = _StubDB()
        hits = retrieve_and_rerank(
            db, [0.0], "q", top_k=8, reranker=_reranker(), candidate_k=30,
        )
        assert all(h["score_type"] == "rerank" for h in hits)


class TestTheFixDoesNotOverrunTopK:
    def test_top_k_is_still_respected(self):
        """More candidates in must not mean more results out."""
        db = _StubDB()
        hits = retrieve_and_rerank(
            db, [0.0], "q", top_k=3, reranker=_reranker(), candidate_k=30,
        )
        assert len(hits) == 3

    def test_a_wide_candidate_set_does_not_leak(self):
        db = _StubDB()
        hits = retrieve_and_rerank(
            db, [0.0], "q", top_k=8, reranker=_reranker(), candidate_k=30,
        )
        assert len(hits) <= 8


# ---------------------------------------------------------------------------
# The v0 path is unaffected: there are no parents to dedup, so the
# truncation may happen anywhere.
# ---------------------------------------------------------------------------


class _FlatDB:
    """A v0 store: flat chunks, no parents."""

    def __init__(self, n: int = 30):
        self.children = [
            {
                "id": f"c{i}", "chunk_id": f"c{i}", "text": f"c{i}",
                "score": 0.9 - i * 0.01, "doc_id": "d", "page_number": 1,
                "section_path": [], "element_type": "paragraph",
                "is_parent": False, "parent_id": None, "chunking_strategy": "",
            }
            for i in range(n)
        ]

    def collection_schema_version(self) -> int:
        return 0

    def search(self, query_vector, top_k=5, score_threshold=None):
        return sorted(self.children, key=lambda h: h["score"], reverse=True)[:top_k]

    def search_children(self, query_vector, top_k=5, score_threshold=None):
        return self.search(query_vector, top_k, score_threshold)

    def retrieve_parents(self, parent_ids):
        return {}


class TestV0PathUnchanged:
    def test_v0_returns_exactly_top_k(self):
        hits = retrieve_and_rerank(
            _FlatDB(), [0.0], "q", top_k=8, reranker=_reranker(), candidate_k=30,
        )
        assert len(hits) == 8

    def test_v0_scores_are_rerank_scores(self):
        hits = retrieve_and_rerank(
            _FlatDB(), [0.0], "q", top_k=8, reranker=_reranker(), candidate_k=30,
        )
        assert all(h["score_type"] == "rerank" for h in hits)


# ---------------------------------------------------------------------------
# The HTTP contract: this is the symptom a caller actually sees.
# ---------------------------------------------------------------------------


class TestSearchEndpointReturnsTopK:
    """`POST /search` must return the number of results it was asked for.

    The failure mode this pins: `/search` answered a `top_k=8` request
    with `"count": 1` and no indication that anything had been dropped.
    """

    @pytest.fixture
    def client(self, monkeypatch):
        from unittest.mock import MagicMock

        from fastapi.testclient import TestClient

        from atrium.job_store import JobStore
        from atrium.main import app

        monkeypatch.setenv("HYBRID_ENABLED", "0")

        embedder = MagicMock()
        embedder.embed.return_value = [[0.0] * 8]
        embedder.dimension = 8
        embedder.health.return_value = True

        db = MagicMock()
        db.health.return_value = True
        db.ensure_collection.return_value = None
        db.count_chunks.return_value = 30
        db.collection_schema_version.return_value = 1
        db.search_children.return_value = _StubDB().children
        db.search.return_value = db.search_children.return_value
        db.retrieve_parents.return_value = {}

        monkeypatch.setattr("atrium.main.embedder", embedder)
        monkeypatch.setattr("atrium.main.db", db)
        monkeypatch.setattr("atrium.main.job_store", JobStore(db_path=":memory:"))

        # The endpoint asks the process-wide cache for a reranker.
        # Seed the cache with a real adapter carrying an injected
        # model, so the adapter's own truncation semantics are what
        # run — not a stub's idea of them.
        from atrium.rerank_adapter import reset_reranker_cache

        reset_reranker_cache()

        def _stub_reranker(force: bool = False):
            return _reranker()

        monkeypatch.setattr("atrium.rerank_adapter.build_reranker", _stub_reranker)
        yield TestClient(app)
        reset_reranker_cache()

    def test_search_returns_the_requested_number_of_results(self, client):
        res = client.post("/search", json={"query": "retention", "top_k": 8, "rerank": True})
        assert res.status_code == 200
        body = res.json()

        assert body["rerank"] is True, "the reranker was configured and should have run"
        assert body["count"] == 8, (
            f"asked for 8 results, got {body['count']} — the reranker "
            f"truncated to top_k before the parent dedup"
        )
        assert len(body["results"]) == 8

    def test_search_reports_distinct_parents(self, client):
        res = client.post("/search", json={"query": "retention", "top_k": 8, "rerank": True})
        body = res.json()
        parents = {r.get("parent_id") for r in body["results"]}
        assert len(parents) == 8, f"expected 8 distinct parents, got {parents}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
