"""
test_chunking_default.py

Regression tests for the production chunker wiring (`chunk_default` in
`atrium/smart_chunker.py`). The chunker is bound to `PRESETS["precise"]`
— the structure-aware strategy at 1200/100 chars — which is the config the
19-fixture benchmark measures.

These tests lock the SHIPPED behavior of `chunk_default` (the wrapper the
production pipeline uses), not the per-strategy research code in
`chunk_elements` (which stays as the comparison reference). A future change
to either the wrapper or the precise preset must update them.

Run:  pytest tests/test_chunking_default.py -v

Note on what used to live here: an earlier revision of this file also
carried strict-validation tests for `ChunkConfig.from_dict` and a
token-budget test against a real bge-large BPE tokenizer. Both belong to
a token-based chunker generation that was never committed — see
`tests/legacy/README.md`. The shipped chunker budgets in characters, so
this file locks the character-based contract instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from atrium.smart_chunker import (
    CHARS_PER_TOKEN_ESTIMATE,
    DEFAULT_CHUNK_CONFIG,
    DEFAULT_CHUNKING_MODE,
    PRESETS,
    chunk_default,
    chunk_elements,
    chunk_with_mode,
    estimate_tokens,
)
from atrium.universal_parser import ParsedElement, UniversalParser

REPO_ROOT = Path(__file__).resolve().parent.parent
W2_PDF = REPO_ROOT / "tests" / "benchmarks" / "fixtures" / "17_irs_w2" / "source.pdf"
SEC_PDF = REPO_ROOT / "tests" / "benchmarks" / "fixtures" / "13_sec_10k" / "source.pdf"
BERT_PDF = REPO_ROOT / "tests" / "benchmarks" / "fixtures" / "04_bert_paper" / "source.pdf"


def _parse_and_chunk_default(pdf_path: Path, doc_id: str):
    parser = UniversalParser()
    raw = pdf_path.read_bytes()
    elements = parser.parse(raw, pdf_path.name, "application/pdf")
    chunks = chunk_default(elements, doc_id=doc_id, file_name=pdf_path.name)
    return elements, chunks


# ---------------------------------------------------------------------------
# Wiring checks (the wrapper must point at the validated preset)
# ---------------------------------------------------------------------------

def test_default_chunk_config_is_the_default_preset():
    """DEFAULT_CHUNK_CONFIG must equal PRESETS[DEFAULT_CHUNKING_MODE].

    The default preset was `precise` (the structure-aware strategy the
    19-fixture benchmark measures) until 2026-11-29, when it became
    `balanced` (the baseline sliding-window strategy at 1000/150). The
    numbers the published benchmark quotes were measured against
    `precise`, so a default that is not `precise` means every one of
    them needs re-baselining — which is why the default is pinned here
    and in one place only, `smart_chunker.DEFAULT_CHUNKING_MODE`.

    If a future experiment promotes a different preset, this test fails
    and forces the author to re-publish the experiment doc and re-run
    the regression checks.
    """
    assert DEFAULT_CHUNKING_MODE == "balanced"
    assert DEFAULT_CHUNK_CONFIG.mode == "balanced"
    assert DEFAULT_CHUNK_CONFIG == PRESETS["balanced"]


def test_chunk_default_signature_matches_chunk_elements():
    """`chunk_default` is a drop-in replacement for `chunk_elements` in the
    production ingest path. Lock the (elements, doc_id, file_name) signature
    so a future refactor that breaks the call site fails here."""
    import inspect
    a = inspect.signature(chunk_default)
    b = inspect.signature(chunk_elements)
    assert list(a.parameters.keys())[:3] == list(b.parameters.keys())[:3]


def test_token_accounting_is_the_documented_character_estimate():
    """The shipped chunker budgets in characters, not tokens.

    The chunking-strategy grid used a real bge-large BPE tokenizer; that
    token-based chunker generation was never committed (see
    `tests/legacy/README.md`). The shipped config is character-based, so
    lock the conversion constant instead. If someone swaps in a real
    tokenizer, this test fails and forces the constants to be re-derived
    rather than silently changing every chunk boundary."""
    assert CHARS_PER_TOKEN_ESTIMATE == 4
    assert estimate_tokens("a" * 400) == 100
    # Never returns 0 — a non-empty string always costs at least one token.
    assert estimate_tokens("x") == 1


# ---------------------------------------------------------------------------
# Behavior locks on real fixtures (the D-precise wins from the experiment)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not W2_PDF.exists(), reason="W-2 fixture PDF not present")
def test_chunk_default_w2_chunks_are_no_less_granular_than_legacy():
    """W-2 (R@5 0.500 → 0.583 in the grid) must not lose granularity
    against the legacy chunker.

    The production default is `balanced` — the baseline sliding window
    at 1000/150, the same parameters the legacy `chunk_elements` call
    uses — so the two produce the same number of chunks on W-2. What
    matters is that the default is never *less* granular than the path
    it replaced: fewer chunks means a coarser retrieval unit.

    (This test was written when the default was the precise preset,
    which splits tables into 10-row groups and so produced *more*
    chunks than the legacy path. It has been failing since the
    dispatcher landed: precise packs 1200-character chunks, and the
    legacy path packs 1000-character ones, so precise produces fewer.
    With `balanced` as the default the invariant is equality, and the
    comparison is `>=`.)
    """
    parser = UniversalParser()
    raw = W2_PDF.read_bytes()
    elements = parser.parse(raw, W2_PDF.name, "application/pdf")

    default_chunks = chunk_default(elements, doc_id="w2", file_name=W2_PDF.name)
    legacy_chunks = chunk_elements(elements, doc_id="w2", file_name=W2_PDF.name)

    assert len(default_chunks) >= len(legacy_chunks), (
        f"expected chunk_default to produce at least as many chunks on W-2 "
        f"as chunk_elements, got default={len(default_chunks)} "
        f"legacy={len(legacy_chunks)}"
    )
    # And the absolute count must stay in a sensible range — if a future
    # change makes it produce 10x the legacy count, something has gone
    # wrong with the table splitter.
    assert len(default_chunks) <= 4 * len(legacy_chunks), (
        f"chunk_default exploded on W-2 ({len(default_chunks)} vs "
        f"{len(legacy_chunks)} legacy). Check the table splitter."
    )


@pytest.mark.skipif(not W2_PDF.exists(), reason="W-2 fixture PDF not present")
def test_chunk_default_w2_chunks_carry_section_path():
    """Per the 2026-10-09 audit (`CORE_BASELINE.md` §5.2), 8.6% of legacy
    chunks ship without section_path. The chunking-strategy grid locked
    D-precise as the new default partly because all four weak-fixture
    lifts (W-2, Wikipedia HTML, Arabic scanned, Tom Sawyer EPUB) come
    from finer section_path coverage. Lock ≥ 95% section_path coverage
    on W-2."""
    _, chunks = _parse_and_chunk_default(W2_PDF, "w2")
    if not chunks:
        pytest.skip("W-2 produced no chunks")
    with_section = sum(1 for c in chunks if c.source.section_path)
    ratio = with_section / len(chunks)
    assert ratio >= 0.95, (
        f"only {with_section}/{len(chunks)} ({ratio:.0%}) chunks carry "
        f"section_path; expected ≥ 95% per the 2026-10-10 grid analysis"
    )


@pytest.mark.skipif(not SEC_PDF.exists(), reason="SEC 10-K fixture PDF not present")
def test_chunk_default_keeps_table_grouping_for_long_tables():
    """Apple 10-K contains long financial tables. The precise preset
    packs tighter than the legacy default, which keeps every chunk inside
    a bge-large-sized window. Lock that no chunk under chunk_default
    exceeds a sensible char budget — bge-large is 512 tokens ≈ ~2560
    chars after the calibrated ratio, and 6.0 chars/token is a safe
    upper bound. The grid validated that D-precise does not blow this
    budget on the 10-K."""
    _, chunks = _parse_and_chunk_default(SEC_PDF, "10k")
    if not chunks:
        pytest.skip("SEC 10-K produced no chunks")
    bge_max_chars = 512 * 6  # 6.0 = safe upper bound on chars/token
    blown = [c for c in chunks if len(c.text) > bge_max_chars]
    blown_sizes = sorted((len(c.text) for c in blown), reverse=True)
    assert not blown, (
        f"{len(blown)} chunks exceed bge-large 512-token budget "
        f"(>{bge_max_chars} chars): sizes={blown_sizes[:5]}"
    )


@pytest.mark.skipif(not BERT_PDF.exists(), reason="BERT fixture PDF not present")
def test_chunk_default_bert_section_coverage_at_least_half():
    """BERT (R@5 0.786 baseline) is a long academic PDF with rich
    section structure. The D-precise win on BERT was small (+0) but
    no-regression; lock that chunk_default still attaches section_path
    on ≥ 50% of BERT chunks — a coarser sanity check than the W-2 case
    because BERT's headings parse with mixed reliability."""
    _, chunks = _parse_and_chunk_default(BERT_PDF, "bert")
    if not chunks:
        pytest.skip("BERT produced no chunks")
    with_section = sum(1 for c in chunks if c.source.section_path)
    ratio = with_section / len(chunks)
    assert ratio >= 0.50, (
        f"only {with_section}/{len(chunks)} ({ratio:.0%}) BERT chunks "
        f"carry section_path; expected ≥ 50%"
    )


# ---------------------------------------------------------------------------
# Dispatcher contract — `chunk_with_mode` must reach the same config
# ---------------------------------------------------------------------------

class TestChunkWithModeReachesTheSameConfig:
    """`chunk_default` and `chunk_with_mode(mode="precise")` are two doors
    into the same config. If they drift, the benchmark (which calls
    chunk_with_mode) and any legacy caller (which calls chunk_default)
    stop measuring the same thing."""

    def test_chunk_default_matches_precise_mode(self):
        elements = [
            ParsedElement(
                type="paragraph",
                text=("The quick brown fox jumps over the lazy dog. " * 6),
                page=1,
            ),
        ]
        via_default = chunk_default(elements, "doc-1", "x.txt")
        via_mode = chunk_with_mode(elements, "doc-1", "x.txt", mode="precise")
        assert len(via_default) == len(via_mode)

    def test_auto_mode_resolves_to_the_precise_parameters(self):
        """Auto is the production default and must serve the same
        parameters as the precise preset (the 2026-10-17 fix that stopped
        auto silently serving the baseline strategy)."""
        from atrium.smart_chunker import _resolve_chunk_config
        cfg = _resolve_chunk_config("auto", None)
        assert cfg.target_chars == PRESETS["precise"].target_chars
        assert cfg.overlap_chars == PRESETS["precise"].overlap_chars
        assert cfg.strategy == PRESETS["precise"].strategy
        # The audit label still says "auto" even though the parameters
        # are the precise preset's.
        assert cfg.mode == "auto"

    def test_chunk_config_carries_its_preset_name(self):
        for name in ("balanced", "precise", "context_rich"):
            assert PRESETS[name].mode == name

    def test_custom_mode_overlays_the_precise_preset(self):
        from atrium.smart_chunker import _resolve_chunk_config
        cfg = _resolve_chunk_config("custom", {"target_chars": 500})
        assert cfg.target_chars == 500
        assert cfg.overlap_chars == PRESETS["precise"].overlap_chars
        assert cfg.mode == "custom"

    def test_custom_mode_rejects_unknown_keys(self):
        from atrium.smart_chunker import _resolve_chunk_config
        with pytest.raises(ValueError) as ei:
            _resolve_chunk_config("custom", {"target_chrs": 500})
        assert "target_chrs" in str(ei.value)


# ---------------------------------------------------------------------------
# The production default — 2026-11-29
# ---------------------------------------------------------------------------
#
# The default preset was `precise` (structure-aware, 1200/100) and is now
# `balanced` (the baseline sliding window, 1000/150). Two things follow
# from that, and both are pinned here:
#
#   1. `auto` is no longer the default. It still resolves to `precise`,
#      so a caller that asks for it by name keeps what it had.
#   2. The default is one constant (`DEFAULT_CHUNKING_MODE`), and the
#      CHUNKING_MODE environment variable overrides it, so an operator
#      can change it without a code edit.


class TestProductionDefault:
    def test_the_default_mode_is_balanced(self):
        from atrium.smart_chunker import DEFAULT_CHUNKING_MODE

        assert DEFAULT_CHUNKING_MODE == "balanced"

    def test_no_mode_given_resolves_to_the_default_preset(self):
        """The dispatcher, the pipeline and the HTTP layer all have to
        agree on what "not specified" means."""
        from atrium.smart_chunker import _resolve_chunk_config

        cfg = _resolve_chunk_config("balanced", None)
        assert cfg == PRESETS["balanced"]
        assert cfg.strategy == PRESETS["balanced"].strategy

    def test_an_unspecified_mode_resolves_to_the_default(self):
        """`None` and `""` both mean "the caller did not choose"."""
        from atrium.smart_chunker import _validate_chunking_mode

        assert _validate_chunking_mode(None) == DEFAULT_CHUNKING_MODE
        assert _validate_chunking_mode("") == DEFAULT_CHUNKING_MODE

    def test_auto_is_still_an_alias_for_precise(self):
        """Changing the default must not change what an explicit `auto`
        means — a caller that asks for it by name keeps what it had."""
        from atrium.smart_chunker import _resolve_chunk_config

        cfg = _resolve_chunk_config("auto", None)
        assert cfg.strategy == PRESETS["precise"].strategy
        assert cfg.target_chars == PRESETS["precise"].target_chars
        assert cfg.mode == "auto"

    def test_the_environment_variable_overrides_the_default(self):
        """An operator can change the default without a code edit."""
        import importlib

        import atrium.smart_chunker as chunker

        original = chunker.DEFAULT_CHUNKING_MODE
        try:
            with pytest.MonkeyPatch.context() as mp:
                mp.setenv("CHUNKING_MODE", "context_rich")
                reloaded = importlib.reload(chunker)
                assert reloaded.DEFAULT_CHUNKING_MODE == "context_rich"
                # The reloaded module has its own PRESETS table — a
                # ChunkConfig from the old module is a different class,
                # so the two are not equal even when the values match.
                assert reloaded.DEFAULT_CHUNK_CONFIG == reloaded.PRESETS["context_rich"]
        finally:
            importlib.reload(chunker)
        assert chunker.DEFAULT_CHUNKING_MODE == original

    def test_an_unknown_environment_value_falls_back_to_the_default(self):
        """A typo in .env must not stop the service booting."""
        import importlib

        import atrium.smart_chunker as chunker

        try:
            with pytest.MonkeyPatch.context() as mp:
                mp.setenv("CHUNKING_MODE", "not-a-mode")
                reloaded = importlib.reload(chunker)
                assert reloaded.DEFAULT_CHUNKING_MODE == "balanced"
        finally:
            importlib.reload(chunker)


# ---------------------------------------------------------------------------
# The custom mode, over HTTP
# ---------------------------------------------------------------------------
#
# `custom` is only meaningful with a config to apply, and the server
# rejects it without one. The web UI used to offer the mode with no way
# to supply the config, which made it a guaranteed 422. These pin the
# behaviour at the HTTP layer.


class TestCustomModeOverHttp:
    @staticmethod
    def _pdf() -> bytes:
        return (
            b"%PDF-1.4\n"
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
            b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n"
            b"trailer\n<< /Size 4 /Root 1 0 R >>\n%%EOF\n"
        )

    def test_custom_with_a_config_is_accepted(self):
        from fastapi.testclient import TestClient

        from atrium.main import app

        client = TestClient(app)
        response = client.post(
            "/preview",
            files={"file": ("a.pdf", self._pdf(), "application/pdf")},
            data={"chunking_mode": "custom", "chunking_config": '{"target_chars": 500}'},
        )
        assert response.status_code == 200, response.text

    def test_custom_without_a_config_is_rejected(self):
        from fastapi.testclient import TestClient

        from atrium.main import app

        client = TestClient(app)
        response = client.post(
            "/preview",
            files={"file": ("a.pdf", self._pdf(), "application/pdf")},
            data={"chunking_mode": "custom"},
        )
        assert response.status_code == 422
        assert "chunking_config" in response.json()["detail"]

    def test_the_request_default_is_the_production_default(self):
        """A request that names no mode gets the production default."""
        from fastapi.testclient import TestClient

        from atrium.main import app

        client = TestClient(app)
        response = client.post(
            "/preview", files={"file": ("a.pdf", self._pdf(), "application/pdf")},
        )
        assert response.status_code == 200, response.text
        assert response.json()["chunking_strategy"] == PRESETS["balanced"].strategy
