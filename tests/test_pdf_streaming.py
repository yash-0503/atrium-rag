"""The PDF parser must not hold a whole document in memory at once.

A PDF is the one ingest format where the input size and the memory the
parse needs have almost no relationship: a 300-page text document is
377 KB on disk and two gigabytes in the parser, because the PDF
library keeps a dict for every character of every page and the parser
used to keep all of them at once. A worker that ingests a large PDF
dies, and it dies looking like a bug rather than like a limit.

These tests pin the two halves of the fix: the document is streamed
rather than materialised, and the pages that were built are released
as they are consumed.

The PDF is built here rather than read from a fixture, because the
fixture PDFs are not in the repository and a test that skips is a test
that never runs.
"""

from __future__ import annotations

import tracemalloc

import pytest

from atrium.pdf_backend import get_backend
from atrium.universal_parser import UniversalParser

# ---------------------------------------------------------------------------
# A minimal PDF, built here so the test needs no fixture
# ---------------------------------------------------------------------------


def _page_token(index: int) -> str:
    """A token unique to a page, made of letters alone.

    The parser strips text that repeats across pages as a header or
    footer, and it compares the text with the digits folded away — so
    the pages of this document must differ by letters, not by digits,
    or the whole document reads as one repeated header.
    """
    letters = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(ord("a") + remainder) + letters
    return letters


def _make_pdf(pages: int, lines: int = 1) -> bytes:
    """A PDF with `pages` pages, each carrying `lines` lines of text.

    Written by hand rather than with a PDF library, so the test has no
    dependency beyond the parser's own. The object numbers are fixed up
    front — catalog 1, page tree 2, font 3, then a page and its
    content stream per page — so every reference can be written
    straight out.
    """
    catalog_obj = 1
    page_tree_obj = 2
    font_obj = 3
    first_page_obj = 4

    bodies: dict[int, bytes] = {
        catalog_obj: f"<< /Type /Catalog /Pages {page_tree_obj} 0 R >>".encode(),
        font_obj: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }

    kids: list[str] = []
    for index in range(pages):
        page_obj = first_page_obj + index * 2
        content_obj = page_obj + 1
        kids.append(f"{page_obj} 0 R")
        text = " ".join(
            f"BT /F1 14 Tf 72 {720 - line * 16} Td (Page {index + 1} of the document "
            f"{_page_token(index)}, line {line + 1}, which carries a line of ordinary running "
            "text long enough not to look like a scan.) Tj ET"
            for line in range(lines)
        )
        stream = text.encode()
        bodies[content_obj] = (
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )
        bodies[page_obj] = (
            f"<< /Type /Page /Parent {page_tree_obj} 0 R /MediaBox [0 0 612 792] "
            f"/Contents {content_obj} 0 R /Resources << /Font << /F1 {font_obj} 0 R >> >> >>"
        ).encode()

    bodies[page_tree_obj] = (
        f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {pages} >>"
    ).encode()

    out = bytearray(b"%PDF-1.4\n")
    offsets: dict[int, int] = {}
    for number in sorted(bodies):
        offsets[number] = len(out)
        out += f"{number} 0 obj\n".encode() + bodies[number] + b"\nendobj\n"

    xref_at = len(out)
    total = max(bodies) + 1
    out += f"xref\n0 {total}\n".encode()
    out += b"0000000000 65535 f \n"
    for number in range(1, total):
        out += f"{offsets[number]:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {total} /Root {catalog_obj} 0 R >>\nstartxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(out)


# ---------------------------------------------------------------------------
# The document is streamed, not materialised
# ---------------------------------------------------------------------------


def test_a_pdf_document_is_not_materialised_up_front():
    """Opening a PDF must not build every page.

    The old code walked the whole document inside `open()` and returned
    a list of pages, which is the thing that made a large PDF fatal.
    """
    backend = get_backend()
    document = backend.open(_make_pdf(12))

    assert document.page_count == 12
    assert document.pages == [], "the pages must be built on demand, not up front"
    document.close()


def test_the_pages_are_yielded_one_at_a_time():
    backend = get_backend()
    document = backend.open(_make_pdf(12))

    pages = list(document.iter_pages())

    assert [p.number for p in pages] == list(range(1, 13))
    assert all(p.width > 0 and p.height > 0 for p in pages)
    document.close()


def test_a_font_size_histogram_is_available_without_a_second_pass():
    backend = get_backend()
    document = backend.open(_make_pdf(12))

    counter = document.font_sizes([0, 1])

    assert counter, "the sampled pages must yield a font-size histogram"
    assert all(size > 0 for size in counter)
    document.close()


def test_the_document_releases_its_resources():
    backend = get_backend()
    document = backend.open(_make_pdf(4))

    document.close()

    # Closing twice must not raise: the parse path closes the document
    # in a `finally`, and a caller may close it as well.
    document.close()


# ---------------------------------------------------------------------------
# The pages that were built are released as they are consumed
# ---------------------------------------------------------------------------


def test_a_parsed_document_does_not_hold_every_character():
    """The parse must not retain the library's per-character state.

    The PDF library keeps a dict for every character of every page it
    has read. Those dicts are the memory: on this document they
    measured 105 MB of live Python objects against 4 MB once the pages
    are released as they are consumed.

    `tracemalloc` measures the Python heap rather than the process's
    RSS, so the number is the same on every machine.
    """
    data = _make_pdf(40, lines=12)
    parser = UniversalParser()

    tracemalloc.start()
    try:
        elements = parser.parse(data, "doc.pdf", "application/pdf")
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert elements, "the document must still parse"
    # The old code peaked above 100 MB here. 40 MB is far above the
    # 4 MB this path uses and far below the 100 MB it used to.
    assert peak < 40 * 1024 * 1024, f"the parse held {peak / 1e6:.0f} MB at peak"


@pytest.mark.parametrize("pages", [1, 3, 25])
def test_a_document_of_any_size_parses_to_the_same_text(pages):
    """The size of the document must not change what comes out of it."""
    parser = UniversalParser()

    elements = parser.parse(_make_pdf(pages), "doc.pdf", "application/pdf")

    assert len(elements) == pages
    for index, element in enumerate(elements):
        assert element.page == index + 1
        assert f"Page {index + 1} of the document" in element.text
