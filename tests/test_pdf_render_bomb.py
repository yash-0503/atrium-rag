"""
tests/test_pdf_render_bomb.py

A page's raster must be bounded by its SIZE, not by the file that
carried it.

The PDF render ran at a fixed 150 dpi, so the size of the raster was
set by the page's *physical* size — and a PDF may declare any
MediaBox it likes. A page 3000x3000 pt (41x41 in) rendered to
6250x6250 px: about 39 megapixels, and 524 MB of RSS on this host,
for a file of 792 bytes. Four concurrent uploads at the default
INGEST_CONCURRENCY=4 was ~2 GB.

The upload limit did not help: it bounds bytes, and the bytes
described a page of any size.

These tests pin two halves of the fix:

  - the rendered raster's longest edge is capped, whatever the page
    declares; and
  - a normal page is unaffected — Letter at 150 dpi is under the cap,
    so OCR and vision quality do not change.

The PDFs are built here rather than read from a fixture, because the
fixture PDFs are not in the repository and a test that skips is a
test that never runs.
"""

from __future__ import annotations

import io
import zlib
from typing import Any

import pytest

from atrium.pdf_backend import (
    MAX_RENDER_EDGE_PX,
    MAX_RENDER_PIXELS,
    get_backend,
)

# ---------------------------------------------------------------------------
# A minimal PDF, built by hand so the test needs no fixture
# ---------------------------------------------------------------------------


def _make_pdf(width_pt: float = 612, height_pt: float = 792,
              pages: int = 1, text: bool = True) -> bytes:
    """A PDF whose pages declare the given MediaBox.

    `text=False` gives a page with no extractable text, which is what
    the parser treats as a scan — the page that gets rendered.

    The object numbers are fixed up front — catalog 1, page tree 2,
    font 3, then a page and its content stream per page — so every
    reference can be written straight out.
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
        if text:
            stream = (
                f"BT /F1 14 Tf 72 720 Td (Page {index + 1} of the document, "
                "carrying a line of ordinary running text.) Tj ET"
            ).encode()
        else:
            stream = b""
        bodies[content_obj] = (
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
            + stream + b"\nendstream"
        )
        bodies[page_obj] = (
            f"<< /Type /Page /Parent {page_tree_obj} 0 R "
            f"/MediaBox [0 0 {width_pt:g} {height_pt:g}] "
            f"/Contents {content_obj} 0 R "
            f"/Resources << /Font << /F1 {font_obj} 0 R >> >> >>"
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
        f"trailer\n<< /Size {total} /Root {catalog_obj} 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(out)


# ---------------------------------------------------------------------------
# The bomb
# ---------------------------------------------------------------------------


class TestTheRasterIsBounded:
    """A page's declared size must not decide how much memory it costs."""

    @pytest.mark.parametrize("side_pt", [1200, 3000, 6000, 30000])
    def test_the_rendered_edge_stays_under_the_cap(self, side_pt):
        """A huge page renders small.

        The old code rendered at a fixed 150 dpi, so a 3000x3000 pt
        page became a 6250x6250 px raster — about 39 megapixels, and
        524 MB of RSS for a 792-byte file.
        """
        backend = get_backend()
        document = backend.open(_make_pdf(side_pt, side_pt))
        page = next(iter(document.iter_pages()))

        png = page.render_png(150)

        assert png, "the page must still render"
        width, height = _png_size(png)
        assert max(width, height) <= MAX_RENDER_EDGE_PX, (
            f"a {side_pt}x{side_pt} pt page rendered to {width}x{height} px; "
            f"the longest edge must not exceed {MAX_RENDER_EDGE_PX} px"
        )
        document.close()

    def test_the_total_pixel_count_stays_under_the_cap(self):
        """Both edges are capped, so the AREA is bounded too.

        A single dimension is not enough: a page 60000x100 pt has a
        small area but a 125000 px edge, and PDFium allocates the
        whole raster before it draws anything.
        """
        backend = get_backend()
        document = backend.open(_make_pdf(60000, 100))
        page = next(iter(document.iter_pages()))

        png = page.render_png(150)

        width, height = _png_size(png)
        assert width * height <= MAX_RENDER_PIXELS, (
            f"rendered to {width}x{height} px = "
            f"{width * height / 1e6:.1f} Mpx; the cap is "
            f"{MAX_RENDER_PIXELS / 1e6:.1f} Mpx"
        )
        document.close()

    def test_a_huge_page_does_not_cost_hundreds_of_megabytes(self):
        """The whole point: memory must not scale with the page.

        This is the regression that matters. Before the fix, a
        3000x3000 pt page cost 461 MB of RSS above the baseline; the
        cap brings it to about 69 MB.

        The measurement runs in a subprocess because the figure of
        merit is the process's *peak* RSS, and a peak only ever
        grows: in a process that has already allocated a lot, the
        render's own cost is invisible.
        """
        import os
        import subprocess
        import sys
        import textwrap

        script = textwrap.dedent(f"""
            import resource, sys
            sys.path.insert(0, {os.getcwd()!r})
            from atrium.pdf_backend import get_backend
            from tests.test_pdf_render_bomb import _make_pdf

            backend = get_backend()
            document = backend.open(_make_pdf(3000, 3000))
            page = next(iter(document.iter_pages()))
            base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            png = page.render_png(150)
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            unit = 1024 if peak > 100000 else 1
            print(int((peak - base) / unit / 1024))
        """)
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, check=True,
        )
        grew_mb = int(result.stdout.strip().splitlines()[-1])

        assert grew_mb < 200, (
            f"rendering a 3000x3000 pt page grew RSS by {grew_mb} MB; "
            f"the old code grew it by 461 MB"
        )


class TestNormalPagesAreUnaffected:
    """The cap must not degrade ordinary documents."""

    @pytest.mark.parametrize("size_pt", [(612, 792), (595, 842), (841, 1191)])
    def test_a_standard_page_renders_at_150_dpi(self, size_pt):
        """Letter, A4 and A3 all render at the full 150 dpi.

        A Letter page at 150 dpi is 1651 px on its long edge, under
        the cap. If the cap were set too low, OCR and vision quality
        would silently degrade on every ordinary document — which is
        a worse failure than the bomb, because nothing reports it.
        """
        backend = get_backend()
        document = backend.open(_make_pdf(*size_pt))
        page = next(iter(document.iter_pages()))

        png = page.render_png(150)

        width, height = _png_size(png)
        expected_w = round(size_pt[0] / 72 * 150)
        expected_h = round(size_pt[1] / 72 * 150)
        # PDFium's raster is within a pixel of the exact scale.
        assert abs(width - expected_w) <= 2, (
            f"a {size_pt[0]}x{size_pt[1]} pt page rendered {width} px wide; "
            f"expected about {expected_w} at 150 dpi"
        )
        assert abs(height - expected_h) <= 2, (
            f"a {size_pt[0]}x{size_pt[1]} pt page rendered {height} px tall; "
            f"expected about {expected_h} at 150 dpi"
        )
        document.close()


# ---------------------------------------------------------------------------
# Both backends
# ---------------------------------------------------------------------------


BACKENDS = ["pdfplumber", "pymupdf"]


def _backend(name: str):
    """The named backend, or skip the test if it is not installed.

    PyMuPDF is AGPL-3.0 and is an opt-in extra, so it is not
    necessarily present. The render cap has to hold on both: they
    implement it separately — pdfplumber through a float
    `resolution`, PyMuPDF through a matrix — and one implementation
    can be right while the other is wrong.
    """
    if name == "pymupdf":
        pytest.importorskip(
            "fitz", reason="the optional `pymupdf` extra is not installed"
        )
    from atrium.pdf_backend import get_backend

    return get_backend(name)


class TestBothBackendsObeyTheCap:
    """The cap is not a property of one backend.

    The two backends render through different libraries with
    different APIs — a float resolution and a matrix — so the clamp
    has to be verified on each. A cap that holds on pdfplumber and
    not on PyMuPDF is a cap that a deployment on PyMuPDF does not
    have.
    """

    @pytest.mark.parametrize("backend_name", BACKENDS)
    @pytest.mark.parametrize("side_pt", [1200, 3000, 30000])
    def test_the_rendered_edge_stays_under_the_cap(self, backend_name, side_pt):
        backend = _backend(backend_name)
        document = backend.open(_make_pdf(side_pt, side_pt))
        page = next(iter(document.iter_pages()))

        png = page.render_png(150)

        width, height = _png_size(png)
        assert max(width, height) <= MAX_RENDER_EDGE_PX, (
            f"{backend_name}: a {side_pt}x{side_pt} pt page rendered to "
            f"{width}x{height} px; the longest edge must not exceed "
            f"{MAX_RENDER_EDGE_PX} px"
        )
        document.close()

    @pytest.mark.parametrize("backend_name", BACKENDS)
    def test_an_ordinary_page_still_renders_at_150_dpi(self, backend_name):
        """The cap must not degrade an ordinary document.

        Letter at 150 dpi is 1651 px on the long edge, under the cap.
        If it were not, OCR and vision quality would silently degrade
        on every ordinary PDF — a worse failure than the bomb,
        because nothing reports it.
        """
        backend = _backend(backend_name)
        document = backend.open(_make_pdf(612, 792))
        page = next(iter(document.iter_pages()))

        png = page.render_png(150)

        width, height = _png_size(png)
        assert abs(width - 1275) <= 2, (
            f"{backend_name}: a Letter page rendered {width} px wide; "
            f"expected about 1275 at 150 dpi"
        )
        assert abs(height - 1651) <= 2, (
            f"{backend_name}: a Letter page rendered {height} px tall; "
            f"expected about 1651 at 150 dpi"
        )
        document.close()


# ---------------------------------------------------------------------------
# The embedded-image crop
# ---------------------------------------------------------------------------


def _make_pdf_with_image(mediabox: bytes = b"0 0 612 792",
                          cropbox: bytes = b"0 0 612 792") -> bytes:
    """A page with a 4x4 green square at a known place.

    The square is drawn at PDF coordinates x 200..300, y 300..400
    (bottom-left origin). The MediaBox and CropBox are separate so a
    test can give the page an offset origin.
    """
    raw = b"".join(bytes((0, 255, 0)) * 4 for _ in range(4))  # 4 rows of RGB
    compressed = zlib.compress(raw)
    image_obj = (
        b"<< /Type /XObject /Subtype /Image /Width 4 /Height 4 "
        b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode "
        b"/Length " + str(len(compressed)).encode() + b" >>\nstream\n"
        + compressed + b"\nendstream"
    )

    bodies: dict[int, bytes] = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        3: (b"<< /Type /Page /Parent 2 0 R /MediaBox [" + mediabox +
            b"] /CropBox [" + cropbox +
            b"] /Contents 4 0 R /Resources << /XObject << /Im0 5 0 R >> >> >>"),
    }
    content = b"q 100 0 0 100 200 300 cm /Im0 Do Q"
    bodies[4] = (
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n"
        + content + b"\nendstream"
    )
    bodies[5] = image_obj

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
        f"trailer\n<< /Size {total} /Root 1 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(out)


class TestTheEmbeddedImageIsTheImage:
    """The cropped bytes must be the picture, not the paper next to it.

    The page was rendered into a raster measured in PIXELS, and the
    image's box was given in POINTS. The crop therefore landed
    `scale` times too far up and to the left — on blank paper. Every
    image extracted from a PDF was a blank white rectangle, which the
    parser's junk filter then discarded as "blank".
    """

    def test_the_cropped_bytes_contain_the_image(self):
        from PIL import Image

        backend = get_backend()
        document = backend.open(_make_pdf_with_image())
        page = next(iter(document.iter_pages()))

        assert page.images, "the page must yield an image"
        image = page.images[0]
        assert image.data, "the image must carry bytes"

        decoded = Image.open(io.BytesIO(image.data)).convert("RGB")
        pixels = list(decoded.getdata())

        # The square is solid green. A crop that missed it would be
        # white paper.
        assert pixels, "the decoded image has no pixels"
        green = sum(1 for r, g, b in pixels if g > 200 and r < 60 and b < 60)
        assert green >= 0.95 * len(pixels), (
            f"only {green}/{len(pixels)} pixels are green — the crop is "
            f"reading the wrong region of the page"
        )
        document.close()

    def test_an_offset_cropbox_still_yields_the_image(self):
        """The crop has to account for where the rendered area starts.

        The renderer draws the page's CROPBOX, which need not begin at
        the origin of the page. A page whose CropBox is [100 100 512
        692] is drawn from (100, 100), so an image at x=200 sits 100
        points into the raster, not 200.

        This is the case that a crop scaled by the page's overall size
        gets wrong: the scale is measured against the cropbox, and
        the origin against the same box. The wrong scale does not
        merely shift the crop — it shrinks it, so the picture comes
        back cropped.
        """
        from PIL import Image

        backend = get_backend()
        document = backend.open(
            _make_pdf_with_image(
                mediabox=b"0 0 612 792", cropbox=b"100 100 512 692",
            )
        )
        page = next(iter(document.iter_pages()))

        assert page.images, "the page must yield an image"
        decoded = Image.open(io.BytesIO(page.images[0].data)).convert("RGB")
        pixels = list(decoded.getdata())

        green = sum(1 for r, g, b in pixels if g > 200 and r < 60 and b < 60)
        assert green >= 0.95 * len(pixels), (
            f"only {green}/{len(pixels)} pixels are green — the crop did "
            f"not account for the cropbox origin"
        )
        # The square is 100x100 pt. At the render's scale it is about
        # 208 px across, so a crop that covers it must be about that
        # wide. A crop scaled against the page's overall size comes
        # back noticeably smaller — it caught 141 px of a 208 px
        # square.
        assert decoded.width >= 200, (
            f"the crop is {decoded.width} px wide; the image is 100 pt, "
            f"which is about 208 px at the render's scale — the crop "
            f"does not cover the whole picture"
        )
        document.close()


# ---------------------------------------------------------------------------
# The parser
# ---------------------------------------------------------------------------


class TestTheParserDoesNotRenderWhatItCannotUse:
    """A render with no reader is pure cost.

    The parser rendered a scanned page BEFORE checking whether an OCR
    or vision adapter was configured. With neither configured — the
    default — the bytes were rendered and then thrown away. On a
    large page that was the whole cost of the bomb.
    """

    def test_no_render_without_an_adapter(self):
        import atrium.pdf_backend as pb

        calls: list[int] = []
        original = pb.PdfPage.render_png

        def spy(self, dpi: int = 150):
            calls.append(dpi)
            return original(self, dpi)

        pb.PdfPage.render_png = spy
        try:
            from atrium.universal_parser import UniversalParser

            parser = UniversalParser()
            # No text, so the page is treated as a scan — the page
            # that gets rendered.
            parser.parse(
                _make_pdf(612, 792, text=False), "doc.pdf", "application/pdf",
            )
        finally:
            pb.PdfPage.render_png = original

        assert calls == [], (
            f"the page was rendered {len(calls)} time(s) with no OCR and no "
            f"vision adapter to read the result"
        )

    def test_a_page_too_large_to_render_is_skipped_and_counted(self):
        """A poster-sized page is reported, not rendered into noise."""
        from atrium.universal_parser import UniversalParser

        parser = UniversalParser()
        # No text, so the page is treated as a scan — the page that
        # would be rendered.
        parser.parse(
            _make_pdf(30000, 30000, text=False), "poster.pdf", "application/pdf",
        )

        assert parser.last_parse_skipped.get("page_too_large_to_render") == 1, (
            f"expected one page skipped as too large to render, got "
            f"{parser.last_parse_skipped}"
        )


class TestTheImageRenderIsDeferred:
    """A page's images are rendered only if something reads them.

    Extracting an image means rendering the page and cropping the
    picture out of it — the most expensive thing the PDF path does.
    A scanned page's images are never read: a scan is handled as a
    whole page, and the parser returns before the image loop. So the
    render for those pages is paid for nothing.

    On the 17-PDF reference corpus this was 105 of 209 page renders:
    half of them, for pages whose images were thrown away.
    """

    def test_a_scanned_page_is_not_rendered_for_its_images(self):
        import atrium.pdf_backend as pb

        renders: list[Any] = []
        original = pb.PdfPlumberBackend._images

        def spy(self, *args, **kwargs):
            renders.append(args)
            return original(self, *args, **kwargs)

        pb.PdfPlumberBackend._images = spy
        try:
            from atrium.universal_parser import UniversalParser

            parser = UniversalParser()
            # A scanned page: no text, and an embedded image, so the
            # page WOULD be rendered for its images if the render
            # were not deferred.
            parser.parse(
                _make_pdf_with_image(), "scan.pdf", "application/pdf",
            )
        finally:
            pb.PdfPlumberBackend._images = original

        assert renders == [], (
            f"the page was rendered {len(renders)} time(s) to extract "
            f"images that the scan path never reads"
        )

    def test_a_page_with_text_still_yields_its_images(self):
        """Deferring the render must not lose the images."""
        backend = get_backend()
        document = backend.open(_make_pdf_with_image())
        page = next(iter(document.iter_pages()))

        assert page.images, "the images must still be there when asked for"
        assert page.images[0].data, "the image must still carry bytes"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _png_size(png: bytes) -> tuple[int, int]:
    """The width and height of a PNG, read from its IHDR chunk.

    Read from the bytes rather than by decoding the image: decoding a
    39-megapixel raster is exactly the cost the test exists to avoid.
    """
    assert png[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    # IHDR is the first chunk: 8-byte signature, 4-byte length,
    # 4-byte type, then width and height as big-endian uint32.
    assert png[12:16] == b"IHDR"
    width = int.from_bytes(png[16:20], "big")
    height = int.from_bytes(png[20:24], "big")
    return width, height


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
