"""
rerank_adapter.py

Cross-encoder reranking for RAG retrieval. Optional, opt-in — the
rest of the pipeline runs without it.

Why a reranker helps: a bi-encoder embedder (bge-large-en, nomic-embed,
OpenAI text-embedding-3) encodes the query and the document INDEPENDENTLY,
then compares them by cosine similarity. This is fast but loses
fine-grained query-document interaction: a chunk that talks about
"the sparrow's nest" might score lower than a chunk that mentions
"eagle" when the query is "sparrow", because the embedder's pooling
dilutes the signal.

A cross-encoder reranker reads the query AND document together as a
single (query, document) pair and outputs a relevance score. It's
much more accurate (~5-15 point recall@k gain in published benchmarks
on BEIR, TREC, etc.) but ~100x slower because every candidate needs
a forward pass. Standard pattern: vector search top-50, rerank to
top-5.

Adapter shape mirrors `OcrAdapterProtocol` / `VisionCaptionAdapter`:
a Protocol with the methods we need, plus concrete implementations
behind try/except import so a missing optional dep never crashes
the server. `LocalBgeReranker` requires sentence-transformers (in
`atrium-rag[rerank]`); `CohereReranker` requires the `cohere`
SDK + an API key. Auto-attach in main.py tries local first, then
Cohere if the env says so.

The Protocol is intentionally minimal so users can write their own
adapter (e.g. Jina, mixedbread, custom fine-tuned CrossEncoder).

Failure contract: a reranker that fails MUST raise. It must never
return the input order as a fallback, because that list is
indistinguishable from a real ranking. `retrieve_and_rerank` is the
single place that catches the exception, serves the vector ranking
(fail-open) and reports `reranked=False`.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from typing import Any, Optional, Protocol

from atrium.config import env_bool, env_int, env_str

log = logging.getLogger("ingest.rerank")


# Default local model. bge-reranker-base is 568M params / ~280MB on
# disk — small enough to ship as a "just works" opt-in default, large
# enough to materially move recall on real corpora. bge-reranker-large
# is ~1.3GB and noticeably more accurate; users with the disk budget
# can override via RERANK_MODEL=BAAI/bge-reranker-large.
DEFAULT_RERANK_MODEL = "BAAI/bge-reranker-base"

# Default candidate budget: vector search returns top-50, reranker
# filters to top-K. 50 is the sweet spot on BEIR — past that the
# reranker starts getting too many obvious non-matches, and the cost
# grows linearly with N candidates.
DEFAULT_RERANK_INPUT_TOP_N = 50

# How long to wait before retrying a model load that failed. The model
# is downloaded on first use, so the one genuinely transient failure
# (a flaky network to the model hub) should recover on its own rather
# than need a restart. The retry is bounded to one attempt per window
# whatever the request rate, so it cannot become a request-rate model
# download.
DEFAULT_LOAD_RETRY_SECONDS = 300


class RerankCandidate:
    """A single retrieved chunk that the reranker re-scores. Kept as
    a typed dict-friendly container so callers can use either dicts
    (e.g. raw Qdrant points) or the dataclass — adapters accept
    both via duck typing.

    Fields:
      - id: stable per-chunk id (e.g. Qdrant point id, content_hash).
        Preserved through rerank so the caller can resolve results
        back to their source of truth.
      - text: the chunk text. Rerankers consume this; the rest of the
        payload (page_number, section_path, etc.) is opaque to the
        reranker and just gets passed through.
      - score: the ORIGINAL retrieval score (e.g. cosine similarity
        from vector search, or 1 - cosine_distance). Preserved so
        callers can choose to display it instead of the rerank score
        if they want.
      - payload: opaque dict of any other fields the caller wants
        threaded through. Carried untouched.
    """

    __slots__ = ("id", "text", "score", "payload")

    def __init__(self, id: str, text: str, score: float, payload: Optional[dict] = None):
        self.id = id
        self.text = text
        self.score = score
        self.payload = payload or {}


class RerankerAdapter(Protocol):
    """Rerank `candidates` by relevance to `query`, return top `top_k`
    in descending relevance order. Implementations must preserve the
    `id`, `text`, `score`, and `payload` fields on each returned
    candidate; only the order and (optionally) the `score` field
    change.

    **A failure must RAISE, not return the input order.** The caller
    cannot otherwise tell "the cross-encoder ranked these" from "the
    cross-encoder was never asked": the returned candidates carry the
    caller's original scores, so a returned list reads as a successful
    ranking with plausible-looking numbers. `retrieve_and_rerank`
    catches the exception and serves the vector ranking with
    `reranked=False` — so the search still succeeds (fail open), but
    the response tells the truth about what happened.

    `health()` is called at startup and on the `/health` endpoint so
    operators can see "reranker: ok / reranker: down" in the same
    probe that already reports DB and embedder status."""

    def rerank(self, query: str, candidates: list[RerankCandidate],
                top_k: int) -> list[RerankCandidate]: ...
    def health(self) -> bool: ...


class LocalBgeReranker:
    """Local CPU/GPU cross-encoder reranker via sentence-transformers.

    First call to `rerank()` loads the model. Loading time is ~5-30s
    on a typical CPU box (model download + JIT), so we lazy-load and
    cache. The CrossEncoder class from sentence-transformers is
    thread-safe for inference (it batches the inputs internally), so
    this adapter is safe to share across FastAPI request threads.

    The adapter itself is cached for the life of the process — see
    `get_cached_reranker`. One instance, one model, one copy of the
    weights in memory, however many requests are in flight.

    Score normalization: CrossEncoder returns logits (unbounded). We
    squash them to [0, 1] with a sigmoid so the returned `score` is
    always in the same range as the cosine-similarity scores callers
    are used to from vector search. Without this, the JSON response
    shows scores in the [-10, +20] range which looks broken next to
    vector scores in [0, 1].
    """

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL,
                 device: Optional[str] = None,
                 max_length: int = 512):
        self.model_name = model_name
        # Device: "cuda" if a GPU is available, else "cpu". Override
        # with RERANK_DEVICE for ops who want to force CPU (some
        # shared GPU hosts are slower for tiny reranker models than
        # the kernel-launch overhead would suggest).
        if device is None:
            device = env_str("RERANK_DEVICE")
        if not device:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        self.device = device
        # CrossEncoder has a hard max length (token count) the
        # underlying transformer accepts. Truncation is on by default
        # but we surface it as a knob — operators with long legal/
        # medical chunks may want to raise this and accept the
        # memory cost.
        self.max_length = max_length
        self._model = None
        self._load_error: Optional[Exception] = None
        # When the last load failure happened, and how long to wait
        # before trying again. See `_load_error_is_stale`. `None` means
        # "no failure this adapter remembers" — the error was set from
        # outside, so it is raised as-is.
        self._load_error_at: Optional[float] = None
        self._load_retry_seconds = env_int(
            "RERANK_LOAD_RETRY_SECONDS", DEFAULT_LOAD_RETRY_SECONDS,
        )
        # Guards the one-time model construction. The adapter is shared
        # across request threads (there is one per process — see
        # `get_cached_reranker`), and without this lock two concurrent
        # first requests would each build a CrossEncoder and keep one
        # of the two alive: two copies of a ~600MB model.
        self._load_lock = threading.Lock()

    def _load_error_is_stale(self) -> bool:
        """True when the last load failure is old enough to retry.

        Two kinds of failure, and they deserve different treatment:

        * **Deterministic** — the `rerank` extra is not installed, the
          model name is wrong, there is no disk space. Retrying gives
          the same answer, so the failure is remembered and the
          request falls back to the vector ranking immediately.
        * **Transient** — the model download hit a flaky network or a
          proxy blip. This one is worth another attempt, but not on
          every request: that is how one failure becomes a
          request-rate model download.

        So the failure is remembered, and retried once the cooldown
        has passed. At most one attempt per window, whatever the
        request rate: the load runs under `_load_lock`, so concurrent
        requests queue behind it rather than each starting a download.

        An error with no timestamp was not raised by a load this
        adapter remembers, so it is treated as fresh and raised
        as-is — the caller gets the failure, not a download attempt.
        """
        if self._load_error_at is None:
            return False
        return (time.monotonic() - self._load_error_at) >= self._load_retry_seconds

    def _ensure_loaded(self):
        if self._model is not None:
            return
        with self._load_lock:
            # Re-check under the lock: another thread may have loaded
            # the model while this one waited.
            if self._model is not None:
                return
            if self._load_error is not None:
                if not self._load_error_is_stale():
                    raise self._load_error
                log.info("Retrying rerank model load %s (last attempt failed "
                         "%ds ago)", self.model_name,
                         int(time.monotonic() - self._load_error_at))
                self._load_error = None
            try:
                from sentence_transformers import CrossEncoder
                log.info("Loading rerank model %s on %s...", self.model_name, self.device)
                self._model = CrossEncoder(
                    self.model_name,
                    max_length=self.max_length,
                    device=self.device,
                )
                log.info("Rerank model loaded")
            except Exception as exc:
                self._load_error = exc
                self._load_error_at = time.monotonic()
                # The search still succeeds — it falls back to the
                # vector ranking and reports `rerank: false`. The
                # failure is retried after the cooldown, because the
                # one genuinely transient cause (the model download)
                # should not need a restart to recover from.
                log.warning("Rerank model %s failed to load (%s: %s); "
                            "serving the vector ranking until the next "
                            "retry in %ds",
                            self.model_name, type(exc).__name__, exc,
                            self._load_retry_seconds)
                raise

    def rerank(self, query: str, candidates: list[RerankCandidate],
                top_k: int) -> list[RerankCandidate]:
        if not candidates:
            return []
        if top_k <= 0:
            return []
        top_k = min(top_k, len(candidates))

        self._ensure_loaded()
        # CrossEncoder.predict accepts a list of (q, d) pairs and
        # returns a list of floats — one score per pair, in input
        # order. We don't need to do batching ourselves; the
        # CrossEncoder handles it internally.
        pairs = [(query, c.text) for c in candidates]
        try:
            if self._model is None:
                raise RuntimeError("Reranker model is not initialized")
            raw_scores = self._model.predict(
                pairs,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:
            # Inference failed (OOM, truncated model file, etc.).
            #
            # This raises rather than returning the input order. A
            # returned list is indistinguishable from a successful
            # ranking: `retrieve_and_rerank` would report
            # `reranked=True` and label the *original cosine* scores
            # "rerank", so the API would tell the caller the
            # cross-encoder ran when it did not. Raising lets the
            # caller fall back to the vector order AND report
            # `reranked=False` — the fail-open behaviour is kept, the
            # lie is not.
            log.warning("Rerank inference failed (%s: %s); "
                        "falling back to vector order", type(exc).__name__, exc)
            raise

        # Squash logits to [0, 1] so the score field is comparable
        # to vector-search scores. Sigmoid is the standard cross-
        # encoder normalization (Cohere, Jina, bge docs all use it).
        try:
            import numpy as np
            scores = 1.0 / (1.0 + np.exp(-raw_scores))
            score_list = scores.tolist()
        except ImportError:
            # numpy is a hard dep of sentence-transformers so this
            # branch is essentially unreachable. Defensive only.
            score_list = [float(s) for s in raw_scores]

        scored = list(zip(candidates, score_list))
        # Sort desc by rerank score; stable sort preserves input order
        # on ties (important: the input order is the original
        # vector-search ranking, which is itself a useful signal).
        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:top_k]
        return [
            RerankCandidate(
                id=c.id, text=c.text,
                score=float(s), payload=dict(c.payload),
            )
            for c, s in top
        ]

    def health(self) -> bool:
        # No short-circuit on a remembered failure: `_ensure_loaded`
        # raises it while it is fresh and retries the load once the
        # cooldown has passed, so this reports the state as it is
        # now, not as it was when the load first failed.
        try:
            self._ensure_loaded()
            return True
        except Exception:
            return False


class FlashRankReranker:
    """Lightweight ONNX-runtime cross-encoder reranker via flashrank.

    Trade-off vs `LocalBgeReranker`:
      - Tiny model footprint (~30 MB on disk, ~120 MB resident vs the
        ~568 MB / ~1.5 GB of BGE). Attractive in prod where the
        ~300 MB install footprint is a real budget constraint.
      - English-only by default. The default `ms-marco-MiniLM-L-6-v2`
        family loses substantial signal on CJK / Arabic / Cyrillic
        text. Use BGE-v2-m3 or Cohere for multilingual corpora; use
        FlashRank when the corpus is dominantly English.
      - Quality: roughly on par with BM25-style "closer to lexical
        match" reranking — markedly better than no rerank, markedly
        worse than bge-reranker-v2. Useful as a free-tier / OSS-tier
        default.

    Lazy-loaded: model is downloaded and `InferenceSession` compiled
    on the first rerank() call, then cached. First-call cost is
    ~5-15s on a warm cache, ~30s cold (model download); subsequent
    calls are pure CPU inference (~30ms per candidate on M-series).
    """

    DEFAULT_MODEL = "ms-marco-MiniLM-L-12-v2"

    def __init__(self, model_name: Optional[str] = None,
                 cache_dir: Optional[str] = None,
                 max_length: int = 512,
                 log_level: str = "INFO"):
        self.model_name = model_name or self.DEFAULT_MODEL
        self.cache_dir = cache_dir or (
            env_str("FLASHRANK_CACHE_DIR") or "/tmp/flashrank"
        )
        self.max_length = max_length
        self.log_level = log_level
        self._ranker: Optional[Any] = None
        self._load_error: Optional[Exception] = None
        # Same reason as `LocalBgeReranker._load_lock`: one adapter is
        # shared by every request thread, so the one-time session
        # construction must not run twice.
        self._load_lock = threading.Lock()
        # Same cooldown as the BGE adapter: the FlashRank model is
        # downloaded too, so its failure can be transient as well.
        self._load_error_at: Optional[float] = None
        self._load_retry_seconds = env_int(
            "RERANK_LOAD_RETRY_SECONDS", DEFAULT_LOAD_RETRY_SECONDS,
        )

    def _load_error_is_stale(self) -> bool:
        """True when the last load failure is old enough to retry — see
        `LocalBgeReranker._load_error_is_stale`.
        """
        if self._load_error_at is None:
            return False
        return (time.monotonic() - self._load_error_at) >= self._load_retry_seconds

    def _ensure_loaded(self):
        if self._ranker is not None:
            return
        with self._load_lock:
            if self._ranker is not None:
                return
            if self._load_error is not None:
                if not self._load_error_is_stale():
                    raise self._load_error
                log.info("Retrying FlashRank model load %s (last attempt "
                         "failed %ds ago)", self.model_name,
                         int(time.monotonic() - self._load_error_at))
                self._load_error = None
            try:
                from flashrank import Ranker
                log.info("Loading FlashRank reranker %s into %s ...",
                         self.model_name, self.cache_dir)
                self._ranker = Ranker(
                    model_name=self.model_name,
                    cache_dir=self.cache_dir,
                    max_length=self.max_length,
                    log_level=self.log_level,
                )
            except Exception as exc:
                self._load_error = exc
                self._load_error_at = time.monotonic()
                log.warning("FlashRank model load failed (%s: %s); "
                            "serving the vector ranking until the next "
                            "retry in %ds",
                            type(exc).__name__, exc, self._load_retry_seconds)
                raise

    def rerank(self, query: str, candidates: list[RerankCandidate],
                top_k: int) -> list[RerankCandidate]:
        if not candidates:
            return []
        top_k = min(top_k, len(candidates))
        try:
            self._ensure_loaded()
            from flashrank import RerankRequest
        except Exception as exc:
            # The model could not be loaded (or flashrank is not
            # installed). Raise for the same reason the BGE adapter
            # does: a returned list would be reported to the caller
            # as a successful rerank, with the original cosine scores
            # wearing a "rerank" label. `retrieve_and_rerank` catches
            # this and serves the vector ranking with `reranked=False`.
            log.warning("FlashRank unavailable (%s: %s); "
                        "falling back to vector order", type(exc).__name__, exc)
            raise

        # FlashRank mutates passage dicts in-place (assigns 'score'
        # then sorts by it). We pass {'id', 'text'} so we can map the
        # reranker's output back to the original RerankCandidate list.
        passages = [{"id": c.id, "text": c.text or ""} for c in candidates]
        try:
            if self._ranker is None:
                raise RuntimeError("Reranker is not initialized")
            ranked_passages = self._ranker.rerank(
                RerankRequest(query=query, passages=passages),
            )
        except Exception as exc:
            # The rerank call failed. Raise — see the note in
            # `LocalBgeReranker.rerank`: returning the input order
            # would be reported to the caller as a successful rerank.
            log.warning("FlashRank rerank call failed (%s: %s); "
                        "falling back to vector order", type(exc).__name__, exc)
            raise

        # Re-key candidates by id for O(1) lookup, then emit RerankCandidate
        # objects preserving the original payload.
        cand_by_id = {c.id: c for c in candidates}
        out: list[RerankCandidate] = []
        for rp in ranked_passages[:top_k]:
            cid = rp.get("id")
            orig = cand_by_id.get(cid)
            if orig is None:
                # Defensive: passage id present in rerank output but
                # missing from the input. Skip rather than fabricate.
                continue
            out.append(RerankCandidate(
                id=orig.id,
                text=orig.text,
                score=float(rp.get("score", 0.0)),
                payload=dict(orig.payload),
            ))
        return out

    def health(self) -> bool:
        # No short-circuit on a remembered failure: `_ensure_loaded`
        # raises it while it is fresh and retries the load once the
        # cooldown has passed, so this reports the state as it is
        # now, not as it was when the load first failed.
        try:
            self._ensure_loaded()
            return True
        except Exception:
            return False


class CohereReranker:
    """Cohere hosted reranker (rerank-english-v3.0 by default). Used
    when the operator sets `RERANK_PROVIDER=cohere` and provides
    `COHERE_API_KEY`. Latency is typically 100-300ms for 50 candidates
    on the v3 model — well within chat-RAG budgets, no local model
    weights to ship.

    Uses the official `cohere` SDK when available; falls back to a
    raw `httpx` POST if the SDK isn't installed (lighter dep tree).
    SDK is preferred because it handles retries, auth refresh, and
    rate-limit parsing — but the raw path keeps the door open for
    minimal-dep deployments that only want rerank and not the rest
    of the Cohere surface.
    """

    DEFAULT_MODEL = "rerank-english-v3.0"

    def __init__(self, api_key: str, model: Optional[str] = None):
        if not api_key:
            raise ValueError("CohereReranker requires a non-empty api_key")
        self.api_key = api_key
        self.model = model or self.DEFAULT_MODEL
        self._client = None
        self._sdk_load_error: Optional[Exception] = None
        try:
            import cohere
            self._client = cohere.Client(api_key=api_key)
        except Exception as exc:
            self._sdk_load_error = exc
            log.info("Cohere SDK not available (%s); using raw HTTP for rerank",
                     type(exc).__name__)

    def rerank(self, query: str, candidates: list[RerankCandidate],
                top_k: int) -> list[RerankCandidate]:
        if not candidates:
            return []
        top_k = min(top_k, len(candidates))

        if self._client is not None:
            return self._rerank_sdk(query, candidates, top_k)
        return self._rerank_http(query, candidates, top_k)

    def _rerank_sdk(self, query, candidates, top_k) -> list[RerankCandidate]:
        try:
            if self._client is None:
                raise RuntimeError("client is not initialized")
            response = self._client.rerank(
                model=self.model,
                query=query,
                documents=[c.text for c in candidates],
                top_n=top_k,
                return_documents=False,
            )
        except Exception as exc:
            # The Cohere call failed. Raise — see the note in
            # `LocalBgeReranker.rerank`: returning the input order
            # would be reported to the caller as a successful rerank.
            log.warning("Cohere rerank failed (%s: %s); "
                        "falling back to vector order", type(exc).__name__, exc)
            raise
        out = []
        for hit in response.results:
            idx = hit.index
            if 0 <= idx < len(candidates):
                c = candidates[idx]
                out.append(RerankCandidate(
                    id=c.id, text=c.text,
                    score=float(hit.relevance_score),
                    payload=dict(c.payload),
                ))
        return out

    def _rerank_http(self, query, candidates, top_k) -> list[RerankCandidate]:
        """Raw httpx path. The Cohere rerank endpoint is a single POST
        that takes the query, the documents, and the model name; no
        streaming, no auth refresh needed. The endpoint is stable
        across SDK versions, so the raw path is safe to use."""
        import httpx
        try:
            response = httpx.post(
                "https://api.cohere.ai/v1/rerank",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "query": query,
                    "documents": [c.text for c in candidates],
                    "top_n": top_k,
                    "return_documents": False,
                },
                timeout=30.0,
            )
            response.raise_for_status()
        except Exception as exc:
            # The Cohere HTTP call failed. Raise — see the note in
            # `LocalBgeReranker.rerank`: returning the input order
            # would be reported to the caller as a successful rerank.
            log.warning("Cohere HTTP rerank failed (%s: %s); "
                        "falling back to vector order", type(exc).__name__, exc)
            raise

        data = response.json()
        out = []
        for hit in data.get("results", []):
            idx = hit.get("index")
            if isinstance(idx, int) and 0 <= idx < len(candidates):
                c = candidates[idx]
                out.append(RerankCandidate(
                    id=c.id, text=c.text,
                    score=float(hit.get("relevance_score", 0.0)),
                    payload=dict(c.payload),
                ))
        return out

    def health(self) -> bool:
        if not self.api_key:
            return False
        # Lightweight probe — a 1-doc rerank call. The Cohere API
        # accepts an empty doc list (returns empty results) but
        # doesn't reliably validate auth on an empty body, so we
        # send a tiny real one. ~50-200ms on the v3 model.
        try:
            import httpx
            r = httpx.post(
                "https://api.cohere.ai/v1/rerank",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "query": "ping",
                    "documents": ["pong"],
                    "top_n": 1,
                },
                timeout=10.0,
            )
            return r.status_code == 200
        except Exception:
            return False


def build_reranker(force: bool = False) -> Optional[RerankerAdapter]:
    """Factory used by main.py. Dispatches on `RERANK_BACKEND` env var:

      RERANK_BACKEND=cohere    → CohereReranker  (needs COHERE_API_KEY)
      RERANK_BACKEND=flashrank → FlashRankReranker (lightweight ONNX)
      RERANK_BACKEND=bge-local → LocalBgeReranker (default; needs
                                  sentence-transformers and
                                  RERANK_ENABLED=1 to opt in)

    Backward compat: when `RERANK_BACKEND` is unset, the legacy
    `RERANK_PROVIDER=cohere` knob still works. When neither is set,
    the bge-local path runs only if `RERANK_ENABLED=1`.

    Returning None on no-reranker is the opt-in story: the server
    boots and works fine without a reranker; search just returns
    the vector-search ranking.

    `force=True` bypasses the `RERANK_ENABLED` gate. It is how a
    per-request override ("rerank this one query") beats the
    deployment-wide default. The gate still applies to the
    Cohere/FlashRank backends — those need their own credentials
    and models, not a flag.
    """
    backend = env_str("RERANK_BACKEND").lower().strip()
    provider = env_str("RERANK_PROVIDER").lower().strip()

    # Cohere (SaaS) — explicit provider knob or RERANK_BACKEND=cohere.
    if backend == "cohere" or provider == "cohere":
        api_key = env_str("COHERE_API_KEY")
        if not api_key:
            log.warning("Cohere reranker requested but COHERE_API_KEY is "
                        "empty; reranker disabled")
            return None
        try:
            return CohereReranker(api_key=api_key,
                                  model=env_str("RERANK_MODEL") or None)
        except Exception as exc:
            log.warning("CohereReranker failed to initialize (%s: %s); "
                        "reranker disabled", type(exc).__name__, exc)
            return None

    # FlashRank (lightweight local ONNX).
    if backend == "flashrank":
        try:
            return FlashRankReranker(
                model_name=env_str("RERANK_MODEL") or None,
                cache_dir=env_str("FLASHRANK_CACHE_DIR") or None,
                max_length=env_int("RERANK_MAX_LENGTH"),
            )
        except Exception as exc:
            log.warning("FlashRankReranker failed to initialize (%s: %s); "
                        "reranker disabled", type(exc).__name__, exc)
            return None

    # Default path: local bge-reranker, opt-in via RERANK_ENABLED=1.
    # `force` lets a per-request override switch it on for one call
    # without editing the deployment's env.
    if not force and not env_bool("RERANK_ENABLED"):
        return None

    try:
        model = env_str("RERANK_MODEL") or DEFAULT_RERANK_MODEL
        return LocalBgeReranker(model_name=model)
    except Exception as exc:
        # The actual model load is lazy — this only catches the
        # constructor failure. A later `health()` call or first
        # `rerank()` call will surface a model-load error, which
        # we log in `_ensure_loaded`.
        log.info("LocalBgeReranker not available (%s: %s); reranker disabled",
                 type(exc).__name__, exc)
        return None


# ---------------------------------------------------------------------------
# Process-wide singleton
# ---------------------------------------------------------------------------
#
# A cross-encoder is expensive to hold and expensive to build:
# bge-reranker-base is 568M params and takes 5-30s to load cold, and
# the weights stay resident for the life of the process once loaded.
#
# The request path used to call `build_reranker(force=True)` *inside*
# the search handler, so every request built a fresh adapter whose
# model was still `None` — the cross-encoder was re-instantiated and
# re-loaded per request. Under concurrency, N in-flight requests held
# N copies of a ~600MB-1.5GB model: the OOM was caused by the very
# code that then hid the failure (the adapters used to swallow it and
# report a successful rerank).
#
# So: one adapter per configuration per process, built on first use
# under a lock.

_reranker_cache: dict = {}
_reranker_cache_lock = threading.Lock()


def _reranker_config_key() -> tuple:
    """The configuration that decides *which* adapter this process uses.

    Two calls with the same key must share one adapter; changing any of
    these settings must produce a new one (a different model, a
    different device, a different API key). The Cohere API key is
    hashed rather than kept, so the secret does not sit in a dict key.
    """
    api_key = env_str("COHERE_API_KEY")
    return (
        env_str("RERANK_BACKEND").lower().strip(),
        env_str("RERANK_PROVIDER").lower().strip(),
        env_str("RERANK_MODEL"),
        env_str("RERANK_DEVICE"),
        env_str("FLASHRANK_CACHE_DIR"),
        env_int("RERANK_MAX_LENGTH"),
        hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16] if api_key else "",
    )


def get_cached_reranker(force: bool = False) -> Optional[RerankerAdapter]:
    """The process-wide reranker, built on first use.

    Returns the same adapter for every call with the same
    configuration, so the model is constructed and loaded exactly
    once per process instead of once per request. The adapter is
    thread-safe (the cross-encoder batches internally, and the lazy
    load is guarded by a lock), so one instance serves every request
    thread.

    `force` keeps the meaning `build_reranker` gives it: it bypasses
    the `RERANK_ENABLED` gate when deciding whether a *new* adapter
    may be created. It does not select a different adapter — once one
    exists for this configuration it is reused. (The API always asks
    with `force=True` and only when it wants a reranker at all; the
    CLI asks with `force=False` in its own process.)

    A factory failure is NOT cached: `build_reranker` returns None
    when the backend cannot be built (no API key, missing optional
    dependency), and the next request tries again, so a transient
    problem does not disable reranking for the life of the process.

    A *model load* failure is a different thing: it happens inside
    the adapter, which caches it and does not retry. That is
    deliberate — a broken model is a configuration problem, and
    retrying it per request is what turned one failure into a
    request-rate model download. The search still succeeds and reports
    `rerank: false`.
    """
    key = _reranker_config_key()
    with _reranker_cache_lock:
        adapter = _reranker_cache.get(key)
        if adapter is None:
            adapter = build_reranker(force=force)
            if adapter is not None:
                _reranker_cache[key] = adapter
        return adapter


def reset_reranker_cache() -> None:
    """Drop the cached adapters. The next request rebuilds.

    Used by the test suite (the cache is process-wide state that must
    not leak between tests) and available to an operator whose
    configuration changed and who wants the new model without a
    restart.
    """
    with _reranker_cache_lock:
        _reranker_cache.clear()