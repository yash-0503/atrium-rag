"""
tests/test_schema_version_probe.py

Learning the corpus's schema version must not cost a full-corpus scan.

`retrieve_and_rerank` asks the store which schema version the corpus
is on every query, so it can pick the flat (v0) or the parent-child
(v1) branch. The probe used to read the schema version out of every
chunk's JSON payload, on every query, in all three backends:

  - SQLite: `SELECT MAX(json_extract(payload, ...)) FROM chunks` — a
    JSON parse of every row, 4.0 ms at 1,059 chunks on this host, and
    it grew linearly: 9 ms at 20k, 43 ms at 100k. On the repo's own
    corpus that was 77% of the query time.
  - Qdrant: a filtered `count` — a full collection scan, 264 ms at
    500k points.
  - pgvector: `SELECT COUNT(*) ... WHERE (payload->>'schema_version')
    ::int >= 1` — a sequential scan of every row's JSONB, 6.9 ms at
    20k rows.

Each backend now reads the value through an index on the same
expression: an expression index in SQLite and pgvector, a payload
index in Qdrant.

These tests pin the *behaviour* of the probe (what it reports, for
which corpora) and the *mechanism* (that it goes through an index,
and that the index exists). The timing assertions are deliberately
loose — they are there to catch a regression back to a scan, not to
benchmark the machine.

The probe's answer is also load-bearing in a way that a failure is
silent: `retrieval.collection_schema_version` catches any exception
and returns 0, so a probe that raises reports "this corpus is flat"
and the corpus silently loses its parent resolution. The corrupt-row
tests below pin that a single unreadable row cannot take the probe
down with it.
"""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Any, List

from atrium.local_store import _SCHEMA_VERSION_EXPR, SqliteAdapter

# The number of chunks the corpus has to reach before the old scan
# was measurable at all. 20k is the local store's own recommended
# ceiling (RECOMMENDED_MAX_CHUNKS), so the fix is measured where the
# store says the corpus will live.
CORPUS_SIZE = 20_000

# How long the probe may take. The indexed probe is ~0.007 ms; the
# old scan was ~9 ms at this size. The bound sits between them with
# room for a slow CI machine.
PROBE_BUDGET_MS = 2.0


def _make_store(tmp_path, name: str = "atrium_local.db") -> SqliteAdapter:
    return SqliteAdapter(path=str(tmp_path / name))


def _write_chunks(store: SqliteAdapter, versions: List[int]) -> None:
    """Write one chunk per version, straight into the table.

    `upsert` needs a full `ChunkRecord`, and building twenty thousand
    of them is slower than the thing being measured. The rows are the
    same shape `upsert` writes.
    """
    conn = store._connect()
    import struct

    rows = []
    for i, version in enumerate(versions):
        payload = json.dumps({
            "doc_id": "doc1",
            "chunk_id": f"c{i}",
            "text": "hello",
            "schema_version": version,
            "element_type": "paragraph",
            "is_parent": False,
        })
        rows.append((
            f"c{i}", "doc1", "run1", "hello", 3,
            struct.pack("3f", 1.0, 0.0, 0.0), payload,
            "paragraph", 0, 1, "[]",
        ))
    conn.executemany(
        "INSERT OR REPLACE INTO chunks"
        "(chunk_id, doc_id, ingest_run_id, text, dim, vector, payload,"
        " element_type, is_parent, page_number, section_path)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()


def _probe_ms(store: SqliteAdapter, repeats: int = 50) -> float:
    """The probe's cost, in milliseconds, averaged over `repeats`."""
    store.collection_schema_version()  # warm the connection
    start = time.perf_counter()
    for _ in range(repeats):
        store.collection_schema_version()
    return (time.perf_counter() - start) / repeats * 1000


# ---------------------------------------------------------------------------
# SQLite — the shipped default backend.
# ---------------------------------------------------------------------------


class TestSqliteProbeIsIndexed:
    def test_the_index_exists_after_connect(self, tmp_path):
        store = _make_store(tmp_path)
        store._connect()
        conn = store._connect()
        names = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            )
        }
        assert "idx_chunks_schema_version" in names

    def test_the_probe_uses_the_index(self, tmp_path):
        """The query has to reach the index, not the table.

        `EXPLAIN QUERY PLAN` says which one it took. This is the
        assertion that actually pins the fix: a scan of the table
        would be correct but is the defect.
        """
        store = _make_store(tmp_path)
        store.ensure_collection("documents", 3)
        _write_chunks(store, [1] * 100)
        conn = store._connect()
        plan = " ".join(
            row[3] for row in conn.execute(
                f"EXPLAIN QUERY PLAN SELECT MAX({_SCHEMA_VERSION_EXPR}) FROM chunks"
            )
        )
        assert "idx_chunks_schema_version" in plan
        # A covering index over the expression means the payload is
        # never read and the table is never walked.
        assert "COVERING INDEX idx_chunks_schema_version" in plan

    def test_the_probe_does_not_grow_with_the_corpus(self, tmp_path):
        """The whole point: the cost is a seek, not a scan.

        The old probe parsed every row's JSON on every query, so its
        cost was linear in the corpus. This asserts the indexed probe
        stays flat as the corpus grows — a scan would show up here
        immediately.
        """
        small = _make_store(tmp_path, "small.db")
        small.ensure_collection("documents", 3)
        _write_chunks(small, [1] * 2_000)

        large = _make_store(tmp_path, "large.db")
        large.ensure_collection("documents", 3)
        _write_chunks(large, [1] * CORPUS_SIZE)

        small_ms = _probe_ms(small)
        large_ms = _probe_ms(large)

        # Ten times the corpus, but nowhere near ten times the cost.
        # A scan would be ~10x; a seek is flat.
        assert large_ms < small_ms * 3 + PROBE_BUDGET_MS
        assert large_ms < PROBE_BUDGET_MS


# ---------------------------------------------------------------------------
# SQLite — the answer the probe gives.
# ---------------------------------------------------------------------------


class TestSqliteProbeAnswers:
    def test_empty_corpus_is_v0(self, tmp_path):
        store = _make_store(tmp_path)
        store.ensure_collection("documents", 3)
        assert store.collection_schema_version() == 0

    def test_a_v0_corpus_is_v0(self, tmp_path):
        store = _make_store(tmp_path)
        store.ensure_collection("documents", 3)
        _write_chunks(store, [0] * 10)
        assert store.collection_schema_version() == 0

    def test_a_v1_corpus_is_v1(self, tmp_path):
        store = _make_store(tmp_path)
        store.ensure_collection("documents", 3)
        _write_chunks(store, [0] * 10 + [1])
        assert store.collection_schema_version() == 1

    def test_a_mixed_corpus_reports_the_highest_version(self, tmp_path):
        store = _make_store(tmp_path)
        store.ensure_collection("documents", 3)
        _write_chunks(store, [0] * 10 + [1] * 3)
        assert store.collection_schema_version() == 1

    def test_a_corrupt_payload_does_not_take_the_probe_down(self, tmp_path):
        """One unreadable row must not make the corpus look flat.

        `retrieval.collection_schema_version` catches any exception
        from the probe and returns 0 — the v0 "flat" reading. So a
        single corrupt payload used to make the whole corpus report
        as flat, silently dropping its parent resolution. The guarded
        expression skips the bad row and lets the rest answer.
        """
        store = _make_store(tmp_path)
        store.ensure_collection("documents", 3)
        _write_chunks(store, [1] * 5)
        conn = store._connect()
        conn.execute(
            "INSERT INTO chunks"
            "(chunk_id, doc_id, ingest_run_id, text, dim, vector, payload,"
            " element_type, is_parent, page_number, section_path)"
            " VALUES ('corrupt', 'doc1', 'run1', 'x', 3, ?, '{not json',"
            " 'paragraph', 0, 1, '[]')",
            (sqlite3.Binary(b"\x00" * 12),),
        )
        conn.commit()
        assert store.collection_schema_version() == 1

    def test_a_corrupt_payload_alone_is_still_v0(self, tmp_path):
        store = _make_store(tmp_path)
        store.ensure_collection("documents", 3)
        conn = store._connect()
        conn.execute(
            "INSERT INTO chunks"
            "(chunk_id, doc_id, ingest_run_id, text, dim, vector, payload,"
            " element_type, is_parent, page_number, section_path)"
            " VALUES ('corrupt', 'doc1', 'run1', 'x', 3, ?, '{not json',"
            " 'paragraph', 0, 1, '[]')",
            (sqlite3.Binary(b"\x00" * 12),),
        )
        conn.commit()
        assert store.collection_schema_version() == 0

    def test_the_answer_matches_the_old_full_scan(self, tmp_path):
        """The probe must still report what the scan reported.

        The index changed how the value is read, not what it means.
        This compares the two on a corpus with a mix of versions,
        including a row with no `schema_version` at all.
        """
        store = _make_store(tmp_path)
        store.ensure_collection("documents", 3)
        _write_chunks(store, [0] * 7 + [1] * 3)
        conn = store._connect()
        # A legacy row: written before the field existed.
        conn.execute(
            "INSERT INTO chunks"
            "(chunk_id, doc_id, ingest_run_id, text, dim, vector, payload,"
            " element_type, is_parent, page_number, section_path)"
            " VALUES ('legacy', 'doc1', 'run1', 'x', 3, ?, ?, 'paragraph', 0, 1, '[]')",
            (sqlite3.Binary(b"\x00" * 12), json.dumps({"text": "legacy"})),
        )
        conn.commit()

        old = conn.execute(
            "SELECT MAX(CAST(json_extract(payload, '$.schema_version') AS INTEGER))"
            " FROM chunks"
        ).fetchone()[0]
        assert store.collection_schema_version() == (old or 0)


# ---------------------------------------------------------------------------
# SQLite — the index survives the writes.
# ---------------------------------------------------------------------------


class TestSqliteIndexIsMaintained:
    def test_a_write_after_the_index_exists_is_still_seen(self, tmp_path):
        """The index is maintained by SQLite, not by this code.

        A write after the index was created has to show up in the
        probe. If the index ever went stale, the probe would report
        the corpus as flat and the corpus would silently lose its
        parent resolution.
        """
        store = _make_store(tmp_path)
        store.ensure_collection("documents", 3)
        _write_chunks(store, [0] * 5)
        assert store.collection_schema_version() == 0

        _write_chunks(store, [1])
        assert store.collection_schema_version() == 1

    def test_deleting_the_v1_rows_returns_the_corpus_to_v0(self, tmp_path):
        store = _make_store(tmp_path)
        store.ensure_collection("documents", 3)
        _write_chunks(store, [1] * 3)
        assert store.collection_schema_version() == 1

        conn = store._connect()
        conn.execute("DELETE FROM chunks")
        conn.commit()
        assert store.collection_schema_version() == 0


# ---------------------------------------------------------------------------
# Qdrant.
# ---------------------------------------------------------------------------


class TestQdrantProbe:
    def _adapter(self, client: Any):
        from atrium.adapters import QdrantAdapter

        adapter = QdrantAdapter.__new__(QdrantAdapter)
        adapter.client = client
        return adapter

    def test_a_v1_point_reports_v1(self):
        from unittest.mock import MagicMock

        client = MagicMock()
        client.scroll.return_value = ([MagicMock()], None)
        assert self._adapter(client).collection_schema_version() == 1

    def test_no_v1_point_reports_v0(self):
        from unittest.mock import MagicMock

        client = MagicMock()
        client.scroll.return_value = ([], None)
        assert self._adapter(client).collection_schema_version() == 0

    def test_a_failing_probe_reports_v0(self):
        from unittest.mock import MagicMock

        client = MagicMock()
        client.scroll.side_effect = RuntimeError("collection not found")
        assert self._adapter(client).collection_schema_version() == 0

    def test_the_probe_asks_for_one_match_not_a_count(self):
        """It asks "does any v1 point exist", so it stops at the first.

        A filtered `count` walks every matching point, which is a
        collection scan on every search.
        """
        from unittest.mock import MagicMock

        client = MagicMock()
        client.scroll.return_value = ([], None)
        self._adapter(client).collection_schema_version()
        assert client.scroll.call_args.kwargs["limit"] == 1
        assert not client.count.called


# ---------------------------------------------------------------------------
# pgvector.
# ---------------------------------------------------------------------------


class TestPgVectorProbe:
    def _adapter(self, cursor: Any):
        from unittest.mock import MagicMock

        from atrium.adapters import PgVectorAdapter

        pool = MagicMock()
        conn = MagicMock()
        conn.__enter__.return_value = conn
        conn.__exit__.return_value = False
        cursor.__enter__.return_value = cursor
        cursor.__exit__.return_value = False
        conn.cursor.return_value = cursor
        cm = MagicMock()
        cm.__enter__.return_value = conn
        cm.__exit__.return_value = False
        pool.connection.return_value = cm
        adapter = PgVectorAdapter.__new__(PgVectorAdapter)
        adapter.pool = pool
        return adapter

    def test_a_v1_row_reports_v1(self):
        from unittest.mock import MagicMock

        cursor = MagicMock()
        cursor.fetchone.return_value = (1,)
        assert self._adapter(cursor).collection_schema_version() == 1

    def test_a_v0_corpus_reports_v0(self):
        from unittest.mock import MagicMock

        cursor = MagicMock()
        cursor.fetchone.return_value = (0,)
        assert self._adapter(cursor).collection_schema_version() == 0

    def test_an_empty_corpus_reports_v0(self):
        from unittest.mock import MagicMock

        cursor = MagicMock()
        cursor.fetchone.return_value = (None,)
        assert self._adapter(cursor).collection_schema_version() == 0

    def test_a_failing_probe_reports_v0(self):
        from unittest.mock import MagicMock

        cursor = MagicMock()
        cursor.execute.side_effect = RuntimeError("table missing")
        assert self._adapter(cursor).collection_schema_version() == 0

    def test_the_query_and_the_index_use_the_same_expression(self):
        """The probe reads the value through the index.

        Postgres only uses an expression index when the query's
        expression matches the indexed one exactly. If they drift
        apart the probe silently goes back to scanning the table.
        """
        from unittest.mock import MagicMock

        from atrium.adapters import _PG_SCHEMA_VERSION_EXPR

        cursor = MagicMock()
        cursor.fetchone.return_value = (0,)
        self._adapter(cursor).collection_schema_version()
        sql = cursor.execute.call_args.args[0]
        assert _PG_SCHEMA_VERSION_EXPR in sql

    def test_ensure_collection_creates_the_index(self):
        """The index is what makes the probe a seek.

        The pgvector adapter has no index on this expression without
        it, so the probe scans every row's JSONB on every query.
        """
        from unittest.mock import MagicMock

        adapter = self._adapter(MagicMock())
        conn = adapter.pool.connection.return_value.__enter__.return_value
        conn.execute.return_value.fetchone.return_value = None
        adapter.ensure_collection("documents", 4)
        statements = [
            call.args[0] for call in conn.execute.call_args_list
            if call.args and isinstance(call.args[0], str)
        ]
        assert any("CREATE INDEX IF NOT EXISTS idx_chunks_schema_version" in s
                   for s in statements)

    def test_ensure_collection_continues_when_index_creation_fails(self, caplog):
        from unittest.mock import MagicMock

        adapter = self._adapter(MagicMock())
        conn = adapter.pool.connection.return_value.__enter__.return_value
        conn.execute.return_value.fetchone.return_value = None

        def execute(statement, *args, **kwargs):
            if "CREATE INDEX IF NOT EXISTS idx_chunks_schema_version" in statement:
                raise RuntimeError("permission denied")
            return conn.execute.return_value

        conn.execute.side_effect = execute
        with caplog.at_level("WARNING", logger="ingest.adapters"):
            adapter.ensure_collection("documents", 4)

        assert conn.transaction.called
        assert any("schema_version index" in record.message for record in caplog.records)

    def test_the_index_ddl_is_accepted_by_postgres(self):
        """The expression index needs its own parentheses.

        Postgres reads `ON chunks (expr)` as a *column list*, and a
        `CASE` expression there is a syntax error. The expression has
        to be wrapped again: `ON chunks ((expr))`. This was a real
        failure — the index statement raised on a live server, and
        nothing in the suite exercised the DDL against Postgres.
        """
        from unittest.mock import MagicMock

        adapter = self._adapter(MagicMock())
        conn = adapter.pool.connection.return_value.__enter__.return_value
        conn.execute.return_value.fetchone.return_value = None
        adapter.ensure_collection("documents", 4)
        statements = [
        from unittest.mock import call

        statements = [
            call.args[0] for call in conn.execute.call_args_list
        ]
        index_ddl = next(
            s for s in statements
            if "CREATE INDEX IF NOT EXISTS idx_chunks_schema_version" in s
        )
        # `ON chunks (` followed by a second `(` — the expression's
        # own parentheses, so Postgres does not read it as a column.
        assert "ON chunks ((" in index_ddl
        # And the parentheses balance.
        assert index_ddl.count("(") == index_ddl.count(")")
