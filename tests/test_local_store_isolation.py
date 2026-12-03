"""
tests/test_local_store_isolation.py

A reader must never see a writer's uncommitted rows.

The local store used to hold **one** `sqlite3.Connection` for the
whole process, with `check_same_thread=False`, and every caller shared
it. The API ingests *in-process* — `/ingest` hands the singleton store
to `asyncio.to_thread(run_ingestion, ...)` — and `/search` hands the
same singleton to `asyncio.to_thread(retrieve_and_rerank, ...)`. On a
thread pool those two land on different threads, and a search landing
inside an ingest's `replace_chunks` transaction joined that
transaction: it read the rows the ingest had written but not committed.

The consequence is that a search can serve corpus state that does not
exist. If the ingest then fails and rolls back, the search already
answered with rows that were never committed.

The fix is one connection **per thread**. Two connections cannot share
a transaction, and in WAL mode a reader sees the last committed state
and nothing else.

These tests are deliberately written against the *public* surface
(`count_chunks`, `search`, `replace_chunks`). The one internal hook —
`_bump_corpus_version` — is used to hold the write transaction open at
a known point, so the reader's observation is not a race.
"""
from __future__ import annotations

import sqlite3
import threading

import pytest

from atrium.local_store import SqliteAdapter
from atrium.models import ChunkRecord, SourceMetadata


def _chunk(chunk_id: str, doc_id: str = "doc-1") -> ChunkRecord:
    return ChunkRecord(
        doc_id=doc_id,
        chunk_id=chunk_id,
        ingest_run_id="run-1",
        text="hello",
        embedding=[0.1] * 8,
        element_type="paragraph",
        source=SourceMetadata(file_name="a.pdf", page_number=1),
        char_span=(0, 4),
        content_hash=f"hash-{chunk_id}",
    )


def _store(tmp_path) -> SqliteAdapter:
    store = SqliteAdapter(path=str(tmp_path / "atrium_local.db"))
    store.ensure_collection("documents", 8)
    return store


class _TransactionHeld:
    """Hold `replace_chunks`' transaction open at a known point.

    `replace_chunks` bumps the corpus version *inside* its transaction,
    after the delete and the insert. Hooking that call is the point
    where the new rows exist but are not committed — exactly the window
    a concurrent search can land in.
    """

    def __init__(self, store: SqliteAdapter, fail: bool = False) -> None:
        self.store = store
        self.fail = fail
        self.opened = threading.Event()
        self.release = threading.Event()
        self._original = store._bump_corpus_version

    def __enter__(self):
        def hooked(conn):
            self.opened.set()
            self.release.wait(10)
            if self.fail:
                raise RuntimeError("the write failed after the rows were written")
            return self._original(conn)

        self.store._bump_corpus_version = hooked
        return self

    def __exit__(self, *exc):
        self.store._bump_corpus_version = self._original
        return False


# ---------------------------------------------------------------------------
# The defect
# ---------------------------------------------------------------------------


def test_a_reader_does_not_see_an_uncommitted_write(tmp_path):
    """The core of it: a concurrent read must not join the writer's
    transaction."""
    store = _store(tmp_path)
    store.replace_chunks("doc-1", [_chunk("c0")], "run-1")
    assert store.count_chunks() == 1

    errors = []

    with _TransactionHeld(store) as held:
        def writer():
            try:
                store.replace_chunks(
                    "doc-1", [_chunk("c0"), _chunk("c1")], "run-2",
                )
            except Exception as exc:  # pragma: no cover - the happy path
                errors.append(exc)

        thread = threading.Thread(target=writer)
        thread.start()
        try:
            assert held.opened.wait(10), "the write never reached the transaction"
            # The writer has inserted a second row and not committed it.
            # A reader must still see the committed corpus.
            seen = store.count_chunks()
        finally:
            held.release.set()
            thread.join(10)

    assert not errors, errors
    assert seen == 1, (
        f"the reader saw {seen} chunks while a write of 2 was uncommitted — "
        "it joined the writer's transaction"
    )
    assert store.count_chunks() == 2, "the write did not commit"


def test_a_reader_never_serves_rows_that_are_rolled_back(tmp_path):
    """The impact: a search answered with rows that then vanished.

    The ingest fails after writing its rows, so the transaction rolls
    back. A reader that saw those rows has served a document that does
    not exist — and, on the old shared connection, the rollback path
    also ran on the connection the reader was using.
    """
    store = _store(tmp_path)
    store.replace_chunks("doc-1", [_chunk("c0")], "run-1")
    assert store.count_chunks() == 1

    seen = {}

    with _TransactionHeld(store, fail=True) as held:
        def writer():
            with pytest.raises(RuntimeError):
                store.replace_chunks(
                    "doc-1", [_chunk("c0"), _chunk("c1")], "run-2",
                )

        thread = threading.Thread(target=writer)
        thread.start()
        try:
            assert held.opened.wait(10), "the write never reached the transaction"
            seen["count"] = store.count_chunks()
            seen["hits"] = store.search([0.1] * 8, top_k=10)
        finally:
            held.release.set()
            thread.join(10)

    # The corpus is back to one row.
    assert store.count_chunks() == 1
    # And the reader saw one row, not two.
    assert seen["count"] == 1, (
        f"the reader saw {seen['count']} chunks in a transaction that was "
        "rolled back — it served rows that do not exist"
    )
    assert len(seen["hits"]) == 1, (
        f"the reader was served {len(seen['hits'])} hits from a transaction "
        "that was rolled back"
    )


# ---------------------------------------------------------------------------
# The mechanism
# ---------------------------------------------------------------------------


def test_two_threads_do_not_share_a_connection(tmp_path):
    """A reader and a writer must be on separate connections, or they
    can share a transaction."""
    store = _store(tmp_path)
    connections = {}
    started = threading.Event()
    done = threading.Event()

    def reader():
        store.count_chunks()
        connections["reader"] = store._conn
        started.set()
        done.wait(10)

    def writer():
        started.wait(10)
        store.replace_chunks("doc-1", [_chunk("c0")], "run-1")
        connections["writer"] = store._conn
        done.set()

    threads = [threading.Thread(target=reader), threading.Thread(target=writer)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)

    assert connections["reader"] is not None
    assert connections["writer"] is not None
    assert connections["reader"] is not connections["writer"], (
        "the reader and the writer share one connection — a read on it "
        "joins whatever transaction is open"
    )


def test_each_thread_gets_a_stable_connection(tmp_path):
    """The same thread reuses its connection rather than opening one
    per query."""
    store = _store(tmp_path)
    first = store._connect()
    assert store._connect() is first


def test_the_schema_exists_for_every_threads_connection(tmp_path):
    """The tables are created once per store; a connection opened later
    still finds them."""
    store = _store(tmp_path)
    store.replace_chunks("doc-1", [_chunk("c0")], "run-1")

    result = {}

    def other_thread():
        result["count"] = store.count_chunks()
        result["names"] = {
            row["name"]
            for row in store._connect().execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }

    thread = threading.Thread(target=other_thread)
    thread.start()
    thread.join(10)

    assert result["count"] == 1
    assert "chunks" in result["names"], result["names"]
    assert "meta" in result["names"], result["names"]


def test_the_store_still_uses_wal(tmp_path):
    """WAL is what lets a reader and a writer work at the same time
    without blocking each other."""
    store = _store(tmp_path)
    mode = store._connect().execute("PRAGMA journal_mode").fetchone()[0]
    assert str(mode).lower() == "wal"


# ---------------------------------------------------------------------------
# Closing
# ---------------------------------------------------------------------------


def test_close_closes_every_connection(tmp_path):
    """One connection per thread means more than one to close."""
    store = _store(tmp_path)
    store.replace_chunks("doc-1", [_chunk("c0")], "run-1")

    connections = {}
    done = threading.Event()

    def other_thread():
        store.count_chunks()
        connections["other"] = store._conn
        done.set()

    thread = threading.Thread(target=other_thread)
    thread.start()
    thread.join(10)
    assert connections["other"] is not None

    store.close()

    assert store._conn is None, "the connection was left open"
    with pytest.raises(sqlite3.ProgrammingError):
        connections["other"].execute("SELECT 1")


def test_the_store_reopens_after_close(tmp_path):
    """Closing is not final: the next call opens a fresh connection."""
    store = _store(tmp_path)
    store.replace_chunks("doc-1", [_chunk("c0")], "run-1")
    store.close()

    assert store.count_chunks() == 1
