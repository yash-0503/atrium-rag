#!/usr/bin/env python3
"""
measure_pdf_memory.py

Measure what a PDF costs to parse, in peak RSS.

    python scripts/measure_pdf_memory.py path/to/document.pdf
    python scripts/measure_pdf_memory.py --corpus ~/atrium-benchmarks/tests/benchmarks/fixtures

The PDF used to be parsed in full before any of it was returned: the
library kept a dict for every character of every page, and the parser
held every page until the document was done. A 300-page document
measured 983 MB of peak RSS that way; it measures 56 MB now.

This script reports three numbers per document:

    parse seconds   how long the parse took
    peak MB         the highest RSS the process reached during it
    resident MB     the RSS it settles at afterwards

It uses the production path — `atrium.universal_parser.UniversalParser`
— because a number measured against a reimplementation of the parser
is a number about the reimplementation.

No embedder, no store and no network: this measures the parse, which is
where the memory went. `scripts/measure_performance.py` measures the
whole ingest, including embedding.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional


def rss_mb() -> float:
    """The process's current resident set size, in MB."""
    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.path_pid())],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return int(out.stdout.strip()) / 1024.0
    except Exception:
        return 0.0


def peak_mb() -> float:
    """The highest RSS the process reached, in MB."""
    divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def detect_mime(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "application/pdf"
    import mimetypes

    return mimetypes.guess_type(str(path))[0] or "application/octet-stream"


def collect_documents(corpus: Path, limit: int) -> list[Path]:
    """Every PDF under a directory, largest first.

    Largest first, because the memory problem only shows on a big
    document: a two-page PDF costs nothing either way.
    """
    found = [p for p in corpus.rglob("*.pdf") if p.is_file()]
    found.sort(key=lambda p: p.stat().st_size, reverse=True)
    return found[:limit] if limit else found


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Measure what a PDF parse costs.")
    parser.add_argument("pdf", nargs="?", default=None, help="a single PDF to measure")
    parser.add_argument("--corpus", default=None, help="a directory of PDFs to measure")
    parser.add_argument("--limit", type=int, default=0, help="how many documents from the corpus")
    parser.add_argument("--backend", default=None, help="pdfplumber (default) or pymupdf")
    parser.add_argument("--out", default=None, help="write the result as JSON")
    args = parser.parse_args(argv)

    if args.backend:
        os.environ["ATRIUM_PDF_BACKEND"] = args.backend

    from atrium.universal_parser import UniversalParser

    if args.corpus:
        documents = collect_documents(Path(args.corpus).expanduser(), args.limit)
    elif args.pdf:
        documents = [Path(args.pdf).expanduser()]
    else:
        parser.error("give a PDF path or --corpus")
        return 2

    if not documents:
        print(f"no PDFs under {args.corpus}", file=sys.stderr)
        return 1

    print(f"measuring {len(documents)} document(s)")
    print()

    rows = []
    for path in documents:
        data = path.read_bytes()
        parser_ = UniversalParser()
        before = rss_mb()
        t0 = time.time()
        elements = parser_.parse(data, path.name, detect_mime(path))
        elapsed = time.time() - t0
        peak = peak_mb()
        resident = rss_mb()
        rows.append({
            "document": path.name,
            "bytes": len(data),
            "elements": len(elements),
            "parse_seconds": round(elapsed, 2),
            "peak_mb": round(peak),
            "resident_mb": round(resident),
        })
        print(
            f"  {path.name:42} {len(data)/1e6:7.1f} MB  {elapsed:6.1f}s  "
            f"peak {peak:6.0f} MB  resident {resident:5.0f} MB"
        )

    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"documents": rows}, fh, indent=2)
        print(f"\nwrote {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
