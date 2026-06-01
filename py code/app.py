"""
app.py
------
Flask backend for the local hairstyle-recommender pipeline.

Wires together:
    face_analysis.FaceAnalyzer      →  geometric face measurements
    llm_bridge.run_moondream        →  vision feature extraction
    recommendations.build_prompt    →  structured Phi-3 prompt
    llm_bridge.run_phi3_stream      →  streamed styling advice

Routes
------
    GET  /          Serves the single-page frontend (templates/index.html)
    POST /analyze   Full analysis pipeline; streams Phi-3 output via SSE
    GET  /health    Returns Ollama + model status for quick readiness check

Image hash cache
----------------
Repeated uploads of the same image skip the MediaPipe + Moondream stages
entirely.  The cache is an in-process dict keyed by MD5 of the raw image
bytes.  It survives across requests within a server session but resets on
restart — intentional, keeps memory bounded without a database.

Streaming
---------
Phi-3 output is delivered as Server-Sent Events (SSE).  The frontend
listens with EventSource and appends each token to the result cards as it
arrives.  SSE was chosen over WebSockets because it is unidirectional,
requires no extra library, and works with Flask's built-in streaming.

SSE event types used
--------------------
    data: token\n\n          →  raw Phi-3 token (may be partial word)
    data: [DONE]\n\n         →  stream finished cleanly
    data: [ERROR] msg\n\n    →  pipeline error; message is user-readable
    data: [CACHED]\n\n       →  analysis came from hash cache (no re-inference)

RAM safety
----------
FaceAnalyzer is instantiated once at startup and reused.  The model_lock
inside llm_bridge ensures Moondream and Phi-3 are never loaded at the same
time.  app.py itself adds no extra threading — Flask is run single-threaded
(threaded=False) so no two /analyze requests can run concurrently.
"""

# ===========================================================================
# SECTION 1 — Imports & module-level constants
# ===========================================================================

import hashlib
import logging
import os
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Generator

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    stream_with_context,
)

from face_analysis import FaceAnalyzer
from llm_bridge import (
    OllamaError,
    check_models,
    check_ollama,
    run_moondream,
    run_phi3_stream,
)
from recommendations import build_prompt

# ---------------------------------------------------------------------------
# Logging — configure once here; all modules use getLogger(__name__)
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Upload validation
# ---------------------------------------------------------------------------
# Extensions accepted from the browser before any further processing.
# face_analysis.py runs its own ALLOWED_EXTENSIONS check after saving,
# but we reject obvious non-images here to avoid touching disk at all.
ALLOWED_UPLOAD_EXTENSIONS: frozenset = frozenset(
    {".jpg", ".jpeg", ".png", ".webp"}
)

# Hard cap on uploaded file size.  Phone photos are typically 2–6 MB;
# llm_bridge re-compresses anything above 1 MB before sending to Moondream,
# so there is no benefit to accepting very large files here.
MAX_UPLOAD_BYTES: int = 15 * 1024 * 1024   # 15 MB

# ---------------------------------------------------------------------------
# Image hash cache
# ---------------------------------------------------------------------------
# Structure: { md5_hex_str : {"face_data": dict, "vision_data": dict} }
# Max entries before the LRU entry is evicted.
# At ~1 KB per entry, 50 entries ≈ 50 KB — negligible on any hardware.
CACHE_MAX_ENTRIES: int = 50

# ---------------------------------------------------------------------------
# Temp file handling
# ---------------------------------------------------------------------------
# All uploaded images are written to the system temp directory and deleted
# after the pipeline completes.  No image is ever kept on disk long-term.
TEMP_DIR: Path = Path(tempfile.gettempdir())


# ===========================================================================
# SECTION 2 — Flask app init + FaceAnalyzer init + image hash cache
# ===========================================================================

# app.py lives in "py code/", while templates/ and static/ live in the project
# root. Make those locations explicit so the app works regardless of the
# current working directory used to launch Python.
BASE_DIR: Path = Path(__file__).resolve().parent.parent

app = Flask(
    __name__,
    template_folder=str(BASE_DIR / "templates"),
    static_folder=str(BASE_DIR / "static"),
)

# Guard against runaway request bodies at the WSGI layer.
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

# ---------------------------------------------------------------------------
# Single shared FaceAnalyzer — MediaPipe loads its graph once at startup.
# Reusing it avoids the ~200 ms initialisation cost on every request.
# ---------------------------------------------------------------------------
_analyzer: FaceAnalyzer = FaceAnalyzer()

# ---------------------------------------------------------------------------
# In-process image hash cache (LRU eviction)
# ---------------------------------------------------------------------------
_image_cache: OrderedDict = OrderedDict()


def _cache_get(md5_hex: str) -> dict | None:
    """
    Return cached {face_data, vision_data} for md5_hex, or None on miss.
    Moves the entry to the end (most-recently-used) on hit.
    """
    if md5_hex in _image_cache:
        _image_cache.move_to_end(md5_hex)
        log.info("Cache HIT  md5=%s", md5_hex[:8])
        return _image_cache[md5_hex]
    log.debug("Cache MISS md5=%s", md5_hex[:8])
    return None


def _cache_put(md5_hex: str, face_data: dict, vision_data: dict) -> None:
    """
    Store {face_data, vision_data} under md5_hex.
    Evicts the least-recently-used entry if the cache is at capacity.
    """
    if md5_hex in _image_cache:
        _image_cache.move_to_end(md5_hex)
    _image_cache[md5_hex] = {"face_data": face_data, "vision_data": vision_data}
    if len(_image_cache) > CACHE_MAX_ENTRIES:
        _image_cache.popitem(last=False)   # evict LRU (oldest / least-used)
        log.debug("Cache evicted LRU entry; entries=%d", len(_image_cache))
    log.info(
        "Cache STORE  md5=%s  entries=%d/%d",
        md5_hex[:8], len(_image_cache), CACHE_MAX_ENTRIES,
    )


# ===========================================================================
# SECTION 3 — Startup health checks
# ===========================================================================

def _run_startup_checks() -> None:
    """
    Verify Ollama is reachable and both models are installed.

    Called once at import time (bottom of this file, inside __name__ guard).
    Logs warnings instead of raising so the server still starts — useful
    when the developer wants to test routes without Ollama running.
    Failures will surface as OllamaError on the first /analyze request.
    """
    log.info("── Startup checks ─────────────────────────────────────")

    if not check_ollama():
        log.warning(
            "Ollama is not reachable at startup. "
            "Start it with: ollama serve"
        )
        return  # Skip model check — it will also fail

    model_status = check_models()
    all_ok = True
    for model_name, installed in model_status.items():
        if installed:
            log.info("  ✓ %-30s installed", model_name)
        else:
            log.warning(
                "  ✗ %-30s NOT FOUND — run: ollama pull %s",
                model_name, model_name,
            )
            all_ok = False

    if all_ok:
        log.info("Startup checks passed — ready to serve requests.")
    else:
        log.warning(
            "One or more models missing. "
            "/analyze will return errors until they are installed."
        )

    log.info("────────────────────────────────────────────────────────")


# ===========================================================================
# SECTION 4 — GET / route
# ===========================================================================

@app.route("/", methods=["GET"])
def index():
    """
    Serve the single-page frontend.

    Flask looks for index.html in the templates/ directory relative to
    this file.  All static assets (CSS, JS) live in static/.
    """
    return render_template("index.html")


# ===========================================================================
# SECTION 4b — GET /health route
# ===========================================================================

@app.route("/health", methods=["GET"])
def health():
    """
    Quick readiness check — verifies Ollama reachability and model status.

    Returns JSON:
        { "ollama": true/false, "models": { "<name>": true/false, ... } }

    HTTP 200 when everything is ready; 503 when Ollama is unreachable or
    a required model is missing.  Useful for verifying setup without
    submitting a full image.
    """
    ollama_ok = check_ollama()
    if not ollama_ok:
        return jsonify({"ollama": False, "models": {}}), 503

    model_status = check_models()
    all_ready = all(model_status.values())
    status_code = 200 if all_ready else 503
    return jsonify({"ollama": True, "models": model_status}), status_code


# ===========================================================================
# SECTION 5 — POST /analyze route
# ===========================================================================

def _run_pipeline(
    image_bytes: bytes,
    suffix: str,
    md5_hex: str,
    user_prompt: str,
) -> Generator[str, None, None]:
    """
    Core analysis pipeline extracted from the route for testability.

    Yields SSE-formatted strings consumed by the /analyze route's
    stream_with_context wrapper.  All errors are caught internally and
    emitted as [ERROR] events so the HTTP stream always closes cleanly.

    Parameters
    ----------
    image_bytes : bytes   Raw uploaded image bytes (already validated).
    suffix      : str     Lowercase file extension, e.g. ".jpg".
    md5_hex     : str     MD5 hex digest of image_bytes (pre-computed).
    user_prompt : str     Sanitised user request string.
    """
    tmp_path: Path | None = None

    try:
        # ------------------------------------------------------------------
        # Cache check — skip MediaPipe + Moondream if image seen before
        # ------------------------------------------------------------------
        cached = _cache_get(md5_hex)
        if cached:
            face_data   = cached["face_data"]
            vision_data = cached["vision_data"]
            yield _sse("[CACHED]")
            log.info("Skipped MediaPipe + Moondream (cache hit).")

        else:
            # ----------------------------------------------------------------
            # Save to temp file — both face_analysis and llm_bridge
            # need a file path, not bytes in memory.
            # ----------------------------------------------------------------
            tmp_path = TEMP_DIR / f"hairstyle_{md5_hex[:12]}{suffix}"
            tmp_path.write_bytes(image_bytes)
            log.debug("Temp file written: %s", tmp_path)

            # ----------------------------------------------------------------
            # Stage 1 — MediaPipe face geometry
            # ----------------------------------------------------------------
            log.info("Stage 1/2 — MediaPipe face analysis")
            stage_start = time.perf_counter()
            face_data = _analyzer.analyze(str(tmp_path))
            log.info(
                "MediaPipe complete — shape=%s conf=%.2f  elapsed=%.1fs",
                face_data["face_shape"],
                face_data["face_shape_confidence"],
                time.perf_counter() - stage_start,
            )

            # ----------------------------------------------------------------
            # Stage 2 — Moondream vision questions
            # ----------------------------------------------------------------
            log.info("Stage 2/2 — Moondream vision analysis")
            stage_start = time.perf_counter()
            vision_data = run_moondream(str(tmp_path))
            log.info(
                "Moondream complete — %d/%d fields answered  elapsed=%.1fs",
                sum(1 for v in vision_data.values() if v),
                len(vision_data),
                time.perf_counter() - stage_start,
            )

            # ----------------------------------------------------------------
            # Store in cache for future requests with the same image
            # ----------------------------------------------------------------
            if any(vision_data.values()):
                _cache_put(md5_hex, face_data, vision_data)
            else:
                log.warning("Skipping cache store because Moondream returned no fields.")

        # ------------------------------------------------------------------
        # Stage 3 — Build Phi-3 prompt
        # ------------------------------------------------------------------
        warning = _quality_warning(face_data, vision_data)
        if warning:
            yield _sse(f"[WARNING] {warning}")

        prompt = build_prompt(face_data, vision_data, user_prompt)

        # ------------------------------------------------------------------
        # Stage 4 — Stream Phi-3 output as SSE tokens
        # ------------------------------------------------------------------
        log.info("Stage 3/3 — Phi-3 stream starting")
        for token in run_phi3_stream(prompt):
            yield _sse(token)

        yield _sse("[DONE]")
        log.info("SSE stream complete.")

    except ValueError as exc:
        # Image quality / validation errors (blur, lighting, no face, etc.)
        log.warning("Pipeline validation error: %s", exc)
        yield _sse(f"[ERROR] {exc}")

    except OllamaError as exc:
        # Ollama unreachable, model missing, timeout, etc.
        log.error("Ollama error: %s", exc)
        yield _sse(f"[ERROR] {exc}")

    except Exception as exc:
        # Unexpected errors — log full traceback, send generic message
        log.exception("Unexpected error in pipeline: %s", exc)
        yield _sse(
            "[ERROR] An unexpected error occurred. "
            "Check the server log for details."
        )

    finally:
        # Always clean up the temp file, even on error
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
            log.debug("Temp file deleted: %s", tmp_path)


def _quality_warning(face_data: dict, vision_data: dict) -> str:
    """Return a user-facing warning when recommendations are low confidence."""
    warnings: list[str] = []
    confidence = face_data.get("face_shape_confidence", 1.0)
    if confidence < 0.35:
        shape = face_data.get("face_shape", "detected")
        runner_up = face_data.get("face_shape_runner_up", "another")
        warnings.append(
            f"Face-shape confidence is low ({confidence:.2f}); advice is "
            f"balanced between {shape} and {runner_up}."
        )

    missing_count = sum(1 for value in vision_data.values() if not value)
    if missing_count:
        warnings.append(
            f"Moondream could not determine {missing_count}/5 visual fields; "
            "hair, grooming, and product advice avoids unsupported assumptions."
        )

    return " ".join(warnings)


@app.route("/analyze", methods=["POST"])
def analyze():
    """
    Main analysis endpoint.  Accepts a multipart/form-data POST with:

        image       : image file  (required)
        user_prompt : str         (optional — falls back to generic advice)

    Returns a streaming SSE response.  The frontend should open this with
    EventSource or fetch + ReadableStream.

    Pipeline
    --------
    1.  Validate uploaded file (extension, size)
    2.  Compute MD5 hash of raw bytes
    3.  Delegate to _run_pipeline() generator → SSE stream

    Error handling
    --------------
    Validation errors return JSON before the stream opens.
    All pipeline errors are caught inside _run_pipeline() and emitted
    as [ERROR] SSE events.
    """
    # ------------------------------------------------------------------
    # Validate uploaded file
    # ------------------------------------------------------------------
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    upload = request.files["image"]

    if not upload.filename:
        return jsonify({"error": "No file selected."}), 400

    suffix = Path(upload.filename).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        return jsonify({
            "error": (
                f"Unsupported file type '{suffix}'. "
                f"Please upload a JPEG, PNG, or WebP image."
            )
        }), 415

    image_bytes: bytes = upload.read()
    if len(image_bytes) == 0:
        return jsonify({"error": "Uploaded file is empty."}), 400
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        return jsonify({
            "error": (
                f"File too large ({len(image_bytes) // (1024*1024)} MB). "
                f"Maximum allowed size is {MAX_UPLOAD_BYTES // (1024*1024)} MB."
            )
        }), 413

    user_prompt: str = request.form.get("user_prompt", "").strip()

    md5_hex: str = hashlib.md5(image_bytes).hexdigest()
    log.info(
        "POST /analyze  file=%s  size=%d bytes  md5=%s  prompt_len=%d",
        upload.filename, len(image_bytes), md5_hex[:8], len(user_prompt),
    )

    return Response(
        stream_with_context(
            _run_pipeline(image_bytes, suffix, md5_hex, user_prompt)
        ),
        mimetype="text/event-stream",
        headers={
            "X-Accel-Buffering": "no",
            "Cache-Control":     "no-cache",
        },
    )


# ===========================================================================
# SECTION 6 — Error handlers
# ===========================================================================

@app.errorhandler(413)
def too_large(exc):
    """Flask raises 413 automatically when MAX_CONTENT_LENGTH is exceeded."""
    return jsonify({
        "error": (
            f"File too large. "
            f"Maximum upload size is {MAX_UPLOAD_BYTES // (1024*1024)} MB."
        )
    }), 413


@app.errorhandler(404)
def not_found(exc):
    return jsonify({"error": "Endpoint not found."}), 404


@app.errorhandler(405)
def method_not_allowed(exc):
    return jsonify({"error": "Method not allowed."}), 405


@app.errorhandler(500)
def internal_error(exc):
    log.exception("Unhandled 500: %s", exc)
    return jsonify({
        "error": "Internal server error. Check the server log for details."
    }), 500


# ===========================================================================
# SECTION 7 — Private helpers
# ===========================================================================

def _sse(data: str) -> str:
    """
    Format a string as a single SSE message.

    SSE wire format:  "data: <payload>\n\n"
    The double newline is the SSE message terminator — the browser's
    EventSource fires an 'onmessage' event on each double-newline boundary.

    Newlines inside data are escaped to keep each SSE event on one line.
    The frontend undoes this with .replace('\\n', '\n') before rendering.
    """
    escaped = data.replace("\n", "\\n")
    return f"data: {escaped}\n\n"


# ===========================================================================
# SECTION 8 — Entry point
# ===========================================================================

if __name__ == "__main__":
    _run_startup_checks()

    log.info(
        "Starting Flask server — http://127.0.0.1:5000  "
        "(single-threaded to enforce RAM safety)"
    )

    # threaded=False is non-negotiable:
    # Two concurrent /analyze requests would attempt to load both models
    # simultaneously, exhausting the 8 GB RAM target.
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=False,
    )
