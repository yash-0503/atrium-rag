"""
tests/test_reranker_singleton.py

The reranker must be built ONCE per process, not once per request.

The search handler used to call `build_reranker(force=True)` *inside*
the request, so every request built a fresh adapter whose model was
still unloaded — the cross-encoder was re-instantiated and re-loaded
per request (5-30s, 568M params for `bge-reranker-base`). Under
concurrency, N in-flight requests held N copies of a ~600MB-1.5GB
model: the OOM was caused by the very code that then hid the failure.

The adapter is now a process-wide singleton (`get_cached_reranker`),
and the lazy model load is guarded by a lock so two threads racing
on the first request cannot each build a model.

These tests pin the fix. They fail if the reranker goes back to being
built per request, if the model load races, or if the construction
moves back onto the event loop.

The cache is process-wide state, so `tests/conftest.py` clears it
before and after every test in the suite.
"""

from __future__ import annotations

import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

import pytest

from atrium import rerank_adapter
from atrium.rerank_adapter import (
    LocalBgeReranker,
    RerankCandidate,
    get_cached_reranker,
)

# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class _FakeAdapter:
    """A stand-in for a real adapter: records that it was used."""

    def __init__(self) -> None:
        self.rerank_calls = 0

    def rerank(self, query, candidates, top_k):
        self.rerank_calls += 1
        return list(candidates[:top_k])

    def health(self) -> bool:
        return True


def _install_fake_sentence_transformers(monkeypatch, loads: list) -> None:
    """A `sentence_transformers` module whose CrossEncoder counts its
    own construction. `loads` receives the model name once per
    construction, so the test can assert how many models were built.
    """

    class _FakeCrossEncoder:
        def __init__(self, model_name, max_length=512, device=None):
            loads.append(model_name)
            # A real load takes seconds; the delay is what made the
            # race possible in the first place.
            time.sleep(0.05)

        def predict(self, pairs, **kwargs):
            # The real CrossEncoder returns a numpy array of logits.
            import numpy as np

            return np.array([1.0] * len(pairs))

    module = types.ModuleType("sentence_transformers")
    module.CrossEncoder = _FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


# ---------------------------------------------------------------------------
# 1. One adapter per configuration per process
# ---------------------------------------------------------------------------


class TestTheAdapterIsBuiltOnce:
    def test_repeated_calls_reuse_one_adapter(self, monkeypatch):
        calls: list = []

        def _factory(force: bool = False):
            calls.append(force)
            return _FakeAdapter()

        monkeypatch.setattr(rerank_adapter, "build_reranker", _factory)

        first = get_cached_reranker(force=True)
        second = get_cached_reranker(force=True)
        third = get_cached_reranker(force=True)

        assert first is second is third, (
            "the reranker was rebuilt for a request that could reuse it"
        )
        assert len(calls) == 1, (
            f"the factory ran {len(calls)} times for three requests — "
            "the cross-encoder would be re-loaded per request"
        )

    def test_a_failed_build_is_not_cached(self, monkeypatch):
        """A factory that returns None (no API key, missing optional
        dependency) must not disable reranking for the whole process.
        """
        calls: list = []

        def _factory(force: bool = False):
            calls.append(force)
            if len(calls) == 1:
                return None
            return _FakeAdapter()

        monkeypatch.setattr(rerank_adapter, "build_reranker", _factory)

        assert get_cached_reranker(force=True) is None
        second = get_cached_reranker(force=True)

        assert second is not None, (
            "a failed build was cached, so reranking stayed off forever"
        )
        assert len(calls) == 2

    def test_a_configuration_change_builds_a_new_adapter(self, monkeypatch):
        """A different model is a different adapter — the cache is keyed
        by configuration, not a single global slot.
        """
        calls: list = []

        def _factory(force: bool = False):
            calls.append(force)
            return _FakeAdapter()

        monkeypatch.setattr(rerank_adapter, "build_reranker", _factory)

        first = get_cached_reranker(force=True)
        monkeypatch.setenv("RERANK_MODEL", "BAAI/bge-reranker-large")
        second = get_cached_reranker(force=True)

        assert first is not second
        assert len(calls) == 2

    def test_concurrent_first_use_builds_one_adapter(self, monkeypatch):
        """Eight threads racing on the first request must produce ONE
        adapter, not eight — eight cross-encoders is eight copies of
        the weights in memory.
        """
        calls: list = []

        def _factory(force: bool = False):
            calls.append(force)
            time.sleep(0.05)  # a slow build, like loading a model
            return _FakeAdapter()

        monkeypatch.setattr(rerank_adapter, "build_reranker", _factory)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(get_cached_reranker, True) for _ in range(8)
            ]
            adapters = [f.result() for f in futures]

        assert len(calls) == 1, (
            f"the factory ran {len(calls)} times under concurrency — "
            "every concurrent request built its own model"
        )
        assert all(a is adapters[0] for a in adapters)


# ---------------------------------------------------------------------------
# 2. The model is loaded once, even under a race
# ---------------------------------------------------------------------------


class TestTheModelIsLoadedOnce:
    def test_concurrent_first_rerank_loads_one_model(self, monkeypatch):
        """The adapter is shared by every request thread, so its lazy
        load has to be guarded: without the lock, two threads can each
        construct a CrossEncoder and one of them stays alive.
        """
        loads: list = []
        _install_fake_sentence_transformers(monkeypatch, loads)

        adapter = LocalBgeReranker(model_name="bge-reranker-base")
        candidates = [
            RerankCandidate(id=f"c{i}", text=f"text {i}", score=1.0)
            for i in range(3)
        ]

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [
                pool.submit(adapter.rerank, "q", list(candidates), 3)
                for _ in range(8)
            ]
            results = [f.result() for f in futures]

        assert len(loads) == 1, (
            f"the cross-encoder was constructed {len(loads)} times — "
            "each construction is another copy of the model in memory"
        )
        assert all(len(r) == 3 for r in results)


# ---------------------------------------------------------------------------
# 3. A failed load is remembered, then retried
# ---------------------------------------------------------------------------


class TestAFailedLoadIsRetried:
    """The model download is the one genuinely transient failure — a
    flaky network to the model hub. A remembered failure must not need
    a restart to recover from, but it must not become a request-rate
    model download either.
    """

    def test_a_fresh_failure_is_not_retried(self, monkeypatch):
        attempts: list = []

        def _cross_encoder(model_name, max_length=512, device=None):
            attempts.append(model_name)
            raise OSError("connection reset while downloading the model")

        module = types.ModuleType("sentence_transformers")
        module.CrossEncoder = _cross_encoder
        monkeypatch.setitem(sys.modules, "sentence_transformers", module)

        adapter = LocalBgeReranker(model_name="bge-reranker-base")
        candidates = [RerankCandidate(id="c0", text="text 0", score=1.0)]

        for _ in range(3):
            with pytest.raises(OSError):
                adapter.rerank("q", candidates, 1)

        assert len(attempts) == 1, (
            f"the load was attempted {len(attempts)} times — a failed "
            "download must not be retried on every request"
        )

    def test_a_stale_failure_is_retried(self, monkeypatch):
        attempts: list = []

        def _cross_encoder(model_name, max_length=512, device=None):
            attempts.append(model_name)
            if len(attempts) == 1:
                raise OSError("connection reset while downloading the model")

            class _Loaded:
                def predict(self, pairs, **kwargs):
                    import numpy as np

                    return np.array([1.0] * len(pairs))

            return _Loaded()

        module = types.ModuleType("sentence_transformers")
        module.CrossEncoder = _cross_encoder
        monkeypatch.setitem(sys.modules, "sentence_transformers", module)

        monkeypatch.setenv("RERANK_LOAD_RETRY_SECONDS", "0")
        adapter = LocalBgeReranker(model_name="bge-reranker-base")
        candidates = [RerankCandidate(id="c0", text="text 0", score=1.0)]

        with pytest.raises(OSError):
            adapter.rerank("q", candidates, 1)
        # The cooldown has passed, so the next request tries again —
        # and this time it works.
        result = adapter.rerank("q", candidates, 1)

        assert len(attempts) == 2
        assert result, "the retried load did not produce a ranking"

    def test_a_stale_failure_is_not_retried_before_the_cooldown(self, monkeypatch):
        """The cooldown is the whole point: one attempt per window,
        whatever the request rate.
        """
        attempts: list = []

        def _cross_encoder(model_name, max_length=512, device=None):
            attempts.append(model_name)
            raise OSError("connection reset while downloading the model")

        module = types.ModuleType("sentence_transformers")
        module.CrossEncoder = _cross_encoder
        monkeypatch.setitem(sys.modules, "sentence_transformers", module)

        monkeypatch.setenv("RERANK_LOAD_RETRY_SECONDS", "3600")
        adapter = LocalBgeReranker(model_name="bge-reranker-base")
        candidates = [RerankCandidate(id="c0", text="text 0", score=1.0)]

        for _ in range(5):
            with pytest.raises(OSError):
                adapter.rerank("q", candidates, 1)

        assert len(attempts) == 1


# ---------------------------------------------------------------------------
# 3. The HTTP contract
# ---------------------------------------------------------------------------


@pytest.fixture
def client(monkeypatch):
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
    db.count_chunks.return_value = 3
    db.collection_schema_version.return_value = 0
    db.search.return_value = [
        {
            "id": "c0", "chunk_id": "c0", "text": "text 0", "score": 0.9,
            "doc_id": "d", "page_number": 1, "section_path": [],
            "element_type": "paragraph", "is_parent": False,
            "parent_id": None, "chunking_strategy": "",
        }
    ]
    db.search_children.return_value = db.search.return_value
    db.retrieve_parents.return_value = {}

    monkeypatch.setattr("atrium.main.embedder", embedder)
    monkeypatch.setattr("atrium.main.db", db)
    monkeypatch.setattr("atrium.main.job_store", JobStore(db_path=":memory:"))
    return TestClient(app)


class TestSearchEndpoint:
    def test_two_searches_build_one_reranker(self, client, monkeypatch):
        """The regression this file exists for: two searches, one
        build. Before the fix, the handler built the adapter inside
        the request and each request paid a full model load.
        """
        calls: list = []

        def _factory(force: bool = False):
            calls.append(force)
            return _FakeAdapter()

        monkeypatch.setattr(rerank_adapter, "build_reranker", _factory)

        for _ in range(2):
            res = client.post("/search", json={"query": "retention policy", "rerank": True})
            assert res.status_code == 200

        assert len(calls) == 1, (
            f"the reranker was built {len(calls)} times for two searches"
        )

    def test_the_reranker_is_not_built_on_the_event_loop(self, client, monkeypatch):
        """Building the adapter imports torch and sniffs for CUDA.
        That must not happen on the thread running the request's event
        loop, where it would stall every other request.
        """
        threads: dict = {}

        def _factory(force: bool = False):
            threads["build"] = threading.get_ident()
            return _FakeAdapter()

        monkeypatch.setattr(rerank_adapter, "build_reranker", _factory)

        # `count_chunks` is called by the handler directly — on the
        # event loop thread. The factory runs in `asyncio.to_thread`.
        from atrium.main import _get_db

        def _count_chunks():
            threads["loop"] = threading.get_ident()
            return 3

        _get_db().count_chunks.side_effect = _count_chunks

        res = client.post("/search", json={"query": "retention policy", "rerank": True})
        assert res.status_code == 200

        assert threads["build"] != threads["loop"], (
            "the reranker was constructed on the event loop thread"
        )
