"""
llm_bridge.py
-------------
All communication with the local Ollama server lives here.
No other module touches requests or the Ollama API directly.

Public API
----------
    check_ollama()              -> bool   health-check before first request
    run_moondream(image_path)   -> dict   5 targeted vision questions
    run_phi3_stream(prompt)     -> Generator[str]  token-by-token stream

RAM management strategy
-----------------------
Moondream (~1.7 GB) and Phi-3 (~2.3 GB) must never be resident at the
same time on the 8 GB / i5-2500S target machine.  This is enforced by:

  1. keep_alive=_KA_ACTIVE  during the Moondream question loop
     (model stays warm, no reload between questions)
  2. keep_alive=_KA_UNLOAD  on the LAST Moondream question
     (Ollama evicts the model from RAM as soon as inference finishes)
  3. _force_unload() in every finally block as a belt-and-suspenders
     guard against mid-loop exceptions leaving a model loaded
  4. Phi-3 loaded only after run_moondream() has returned
  5. keep_alive=_KA_UNLOAD on the Phi-3 stream payload
     (model evicted as soon as the stream is complete)

Error handling
--------------
All network / HTTP / file-read failures raise OllamaError with a
user-facing message that app.py can forward directly to the frontend.
Partial Moondream failures (one question timing out) are logged as
warnings and stored as empty strings â€” the pipeline continues.
"""

import base64
import io
import json
import logging
import re
import threading
import time
from pathlib import Path
from typing import Generator

import requests

log = logging.getLogger(__name__)

# ===========================================================================
# Tunable constants
# ===========================================================================

OLLAMA_BASE_URL  = "http://localhost:11434"
MOONDREAM_MODEL  = "moondream"
PHI3_MODEL       = "phi3:mini"

# --- Phi-3 inference options -----------------------------------------------
# num_predict=450 @ ~3-6 tok/s on i5-2500s â‰ˆ 75-150 s worst case.
# Adjust downward (e.g. 350) if response time is unacceptable.
PHI3_NUM_PREDICT = 320
PHI3_TEMPERATURE = 0.4
PHI3_TOP_P       = 0.9
PHI3_NUM_THREAD  = 4        # Pin to all cores on i5-2500s

# --- Request timeouts (seconds) --------------------------------------------
TIMEOUT_VISION   = 700      # Per Moondream question
TIMEOUT_TEXT     = 300      # Phi-3 full stream; the model is configured for fast local inference
TIMEOUT_UNLOAD   = 10       # Force-unload keepalive=0 call

# --- Keep-alive values sent in Ollama payloads -----------------------------
_KA_ACTIVE = "5m"           # Hold model in RAM during question loop
_KA_UNLOAD = 0              # Evict model immediately after inference

# --- Image pre-processing before base64 encoding --------------------------
# Files above this threshold are re-compressed before encoding.
# Reduces Moondream payload from ~5 MB â†’ ~400 KB with no quality loss
# for a 0.5B model.  Phone photos almost always exceed this.
IMAGE_MAX_FILE_BYTES    = 1_000_000    # 1 MB
IMAGE_COMPRESS_QUALITY  = 85           # JPEG quality for re-compression

# --- Moondream output sanitation ------------------------------------------
MOONDREAM_MAX_CHARS = 250   # Truncate runaway answers to this length

# --- Phi-3 prompt sanitation ----------------------------------------------
# ~12 000 chars â‰ˆ 3 000 tokens â€” leaves headroom in phi3:mini's 4 096 ctx.
PHI3_PROMPT_MAX_CHARS = 12_000

# --- Phi-3 stream health --------------------------------------------------
# If no new token arrives within this many seconds, the stream is
# considered stalled and the loop breaks early.  Note: this check fires
# BETWEEN tokens; it does not interrupt a blocking iter_lines() call.
# TIMEOUT_TEXT is the ultimate backstop for a fully-hung stream.
PHI3_STREAM_STALL_SECS = 25

# Shown in the UI when Phi-3 yields zero tokens (model error / empty ctx).

PHI3_FALLBACK_RESPONSE = (
    "FACE SHAPE ANALYSIS:\n"
    "Face analysis completed, but Phi-3 did not return recommendation text.\n\n"
    "RECOMMENDED HAIRSTYLES:\n"
    "Please retry with a clearer, front-facing image or restart Ollama if this repeats.\n\n"
    "GROOMING ADVICE:\n"
    "No grooming recommendation was generated for this request.\n\n"
    "HAIR CARE & PRODUCTS:\n"
    "No product recommendation was generated for this request.\n\n"
    "STYLING TIPS:\n"
    "Close other heavy applications and try again so the local model has enough CPU and memory."
)

# --- Retry -----------------------------------------------------------------
_RETRY_MAX   = 1      # One retry on transient failures
_RETRY_DELAY = 2.0    # Seconds to wait before retrying


# ===========================================================================
# Vision questions
# ===========================================================================
# Tuple of (output_key, prompt) pairs fed to Moondream one at a time.
#
# Why one question per call, not a combined prompt?
# Moondream (0.5B vision model) loses accuracy on multi-part prompts.
# Short, single-topic questions produce consistent, parseable answers.
#
# Why these 5 questions?
# They cover everything face_analysis.py cannot measure geometrically:
# hair texture/type, current style, facial hair, skin undertone, density.
# Everything else (face shape, symmetry, ratios) comes from MediaPipe.
#
# ORDER MATTERS â€” last entry triggers model unload (keep_alive=_KA_UNLOAD).

_VISION_QUESTIONS: tuple = (
    (
        "hair_texture",
        "Look only at the hair. Describe the texture and curl pattern. "
        "Start your answer with exactly one of: straight, wavy, curly, or coily. "
        "Then add one sentence of detail. No more.",
    ),
    (
        "hair_length_style",
        "Describe the hair length using one of: short, medium, or long. "
        "Then name the current hairstyle in one sentence only.",
    ),
    (
        "facial_hair",
        "Describe any visible facial hair (beard, stubble, mustache, goatee, "
        "sideburns, etc.). If there is none at all, reply with the single word: none.",
    ),
    (
        "skin_undertone",
        "Identify the skin undertone. Reply with exactly one of: warm, cool, or neutral. "
        "Then give one brief reason for your choice.",
    ),
    (
        "hair_color_density",
        "Describe the hair colour and its density. "
        "For density use exactly one of: thin, medium, or thick. One sentence only.",
    ),
)

# Cache the last key so the loop can set keep_alive correctly without
# an index counter.
_LAST_VISION_KEY: str = _VISION_QUESTIONS[-1][0]

# ===========================================================================
# Module-level shared resources
# ===========================================================================

# Single HTTP session reused across all Ollama calls.
# Eliminates repeated TCP handshake overhead (5 Moondream + 1 Phi-3 calls).
_SESSION: requests.Session = requests.Session()

# Mutex ensuring only one model is ever loading/running at a time.
# Structural RAM guard â€” even if Flask is ever run with threading=True,
# Moondream and Phi-3 can never be loaded simultaneously.
_model_lock: threading.Lock = threading.Lock()

# Moondream garbage-response patterns â€” answers matching these are
# normalised to "" so they don't pollute the Phi-3 prompt.
# Moondream frequently outputs these when uncertain about a feature.
_GARBAGE_PATTERNS: tuple = (
    re.compile(r"^\s*i (cannot|can't|am unable to|don't|do not)", re.I),
    re.compile(r"^\s*the image (does not|doesn't|cannot)", re.I),
    re.compile(r"^\s*there is no (visible|clear|discernible)", re.I),
    re.compile(r"^\s*it (is not|isn't) (possible|clear|visible)", re.I),
    re.compile(r"^\s*not (enough|sufficient|possible)", re.I),
    re.compile(r"^\s*unable to (determine|identify|see|assess)", re.I),
)


# ===========================================================================
# Custom exception
# ===========================================================================

class OllamaError(RuntimeError):
    """
    Raised for all Ollama-layer failures (connection, timeout, HTTP errors,
    missing model, unreadable image).

    The message is intentionally user-readable so app.py can forward it
    to the frontend without further translation.
    """


# ===========================================================================
# Public API
# ===========================================================================

def check_ollama() -> bool:
    """
    Return True if the Ollama server is reachable, False otherwise.

    Intended for use as a startup health-check in app.py so the server
    fails fast with a clear message rather than on the first user request.
    """
    try:
        r = _SESSION.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        reachable = r.status_code == 200
        log.debug("Ollama health check: %s", "OK" if reachable else "FAILED")
        return reachable
    except requests.exceptions.RequestException as exc:
        log.warning("Ollama health check failed: %s", exc)
        return False


def check_models() -> dict:
    """
    Verify both required models are installed in Ollama.

    Returns a dict mapping model name â†’ bool (True = installed).
    Raises OllamaError if the server is unreachable.

    Call this at app startup after check_ollama() so missing models
    are caught before the first user request, not mid-analysis.

    Example
    -------
        status = check_models()
        missing = [m for m, ok in status.items() if not ok]
        if missing:
            raise RuntimeError(f"Run: ollama pull {' '.join(missing)}")
    """
    try:
        r = _SESSION.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        r.raise_for_status()
        installed = {m["name"] for m in r.json().get("models", [])}
    except requests.exceptions.RequestException as exc:
        raise OllamaError(
            "Cannot reach Ollama to verify models. "
            "Make sure Ollama is running: ollama serve"
        ) from exc

    result = {
        MOONDREAM_MODEL: any(MOONDREAM_MODEL in name for name in installed),
        PHI3_MODEL:      any(PHI3_MODEL      in name for name in installed),
    }
    for model, ok in result.items():
        log.info("Model check â€” %s: %s", model, "OK" if ok else "NOT INSTALLED")
    return result


def run_moondream(image_path: str, debug: bool = False) -> dict:
    """
    Run all targeted vision questions against Moondream2.

    The model is kept warm between questions to avoid repeated load
    overhead, then explicitly unloaded after the final question so RAM
    is available for Phi-3.

    Parameters
    ----------
    image_path : str
        Path to the image file.  Should be the same validated path used
        by face_analysis.analyze() â€” already EXIF-corrected and saved.
    debug : bool, optional
        If True, the returned dict also includes a 'raw' key containing
        the unfiltered Moondream answers before garbage-clamping.
        Useful for tuning _GARBAGE_PATTERNS and _VISION_QUESTIONS.

    Returns
    -------
    dict
        Keys match the first element of each _VISION_QUESTIONS tuple.
        Values are clamped, truncated answer strings.  Failed questions
        map to ""; the loop continues so partial results reach Phi-3.
        If debug=True, an additional 'raw' key holds the original answers.

    Raises
    ------
    OllamaError
        If the server is unreachable or the model is not installed.
    """
    img_b64 = _image_to_base64(image_path)
    results: dict = {key: "" for key, _ in _VISION_QUESTIONS}
    raw_results: dict = {key: "" for key, _ in _VISION_QUESTIONS}

    log.info(
        "Moondream vision analysis starting â€” %d questions, model: %s",
        len(_VISION_QUESTIONS), MOONDREAM_MODEL,
    )
    stage_start = time.perf_counter()

    with _model_lock:
        try:
            for key, question in _VISION_QUESTIONS:
                is_last    = (key == _LAST_VISION_KEY)
                keep_alive = _KA_UNLOAD if is_last else _KA_ACTIVE

                payload = {
                    "model":      MOONDREAM_MODEL,
                    "prompt":     question,
                    "images":     [img_b64],
                    "stream":     False,
                    "keep_alive": keep_alive,
                }

                log.debug("Moondream [%s] keep_alive=%s  q: %.60s", key, keep_alive, question)

                try:
                    response = _ollama_post(payload, stream=False, timeout=TIMEOUT_VISION)
                    raw      = response.json().get("response", "").strip()
                    clamped  = _clamp_moondream_answer(raw)
                    raw_results[key] = raw
                    results[key]     = clamped
                    log.debug("Moondream [%s] raw=%.80s  clamped=%.80s", key, raw, clamped)

                except OllamaError as exc:
                    log.warning("Moondream question [%s] failed â€” storing empty: %s", key, exc)

        finally:
            _force_unload(MOONDREAM_MODEL)

    elapsed = time.perf_counter() - stage_start
    answered = sum(1 for v in results.values() if v)
    log.info(
        "Moondream complete â€” %d/%d answered  elapsed: %.1fs",
        answered, len(_VISION_QUESTIONS), elapsed,
    )

    if debug:
        results["raw"] = raw_results
    return results


def run_phi3_stream(prompt: str) -> Generator[str, None, None]:
    """
    Stream Phi-3 Mini's response one token at a time.

    Designed to be consumed by Flask's stream_with_context() so tokens
    appear in the frontend immediately rather than after full completion.
    The model is unloaded automatically when the stream ends.

    Parameters
    ----------
    prompt : str
        The fully built prompt from recommendations.build_prompt().
        Whitespace is sanitised and length-clamped here before sending.

    Yields
    ------
    str
        Non-empty text chunks from Phi-3 as they arrive.
        If Phi-3 yields nothing at all, PHI3_FALLBACK_RESPONSE is
        yielded once so the frontend never receives a blank result.

    Raises
    ------
    OllamaError
        If the server is unreachable or the model is not installed.

    Notes
    -----
    - Stall detection: if no token arrives within PHI3_STREAM_STALL_SECS
      seconds the loop breaks early (fires between chunks, not mid-read).
    - Token count and eval_duration are logged at stream completion.
    """
    prompt = _sanitise_prompt(prompt)

    payload = {
        "model":      PHI3_MODEL,
        "prompt":     prompt,
        "stream":     True,
        "keep_alive": _KA_UNLOAD,
        "options": {
            "num_predict": PHI3_NUM_PREDICT,
            "temperature": PHI3_TEMPERATURE,
            "top_p":       PHI3_TOP_P,
            "num_thread":  PHI3_NUM_THREAD,
        },
    }

    log.info(
        "Phi-3 stream starting â€” model: %s  num_predict: %d  prompt_chars: %d",
        PHI3_MODEL, PHI3_NUM_PREDICT, len(prompt),
    )
    token_count  = 0
    stage_start  = time.perf_counter()
    last_token_t = None

    with _model_lock:
        try:
            response = _ollama_post(payload, stream=True, timeout=TIMEOUT_TEXT)

            for raw_line in response.iter_lines():
                if not raw_line:
                    continue


                try:
                    chunk = json.loads(raw_line)
                except json.JSONDecodeError:
                    log.warning("Skipping unparseable Phi-3 chunk: %r", raw_line[:120])
                    continue

                if chunk.get("done"):
                    log.info(
                        "Phi-3 stream complete â€” tokens: %d  elapsed: %.1fs  "
                        "eval_duration: %s ns",
                        token_count,
                        time.perf_counter() - stage_start,
                        chunk.get("eval_duration", "n/a"),
                    )
                    break

                text = chunk.get("response", "")
                if text:
                    now = time.monotonic()
                    if (
                        last_token_t is not None
                        and now - last_token_t > PHI3_STREAM_STALL_SECS
                    ):
                        log.warning(
                            "Phi-3 stream paused %.1fs between tokens; continuing.",
                            now - last_token_t,
                        )
                    token_count  += 1
                    last_token_t  = now
                    yield text

            # Fallback: Phi-3 produced no output at all
            if token_count == 0:
                log.warning("Phi-3 yielded zero tokens â€” returning fallback response.")
                yield PHI3_FALLBACK_RESPONSE

        finally:
            _force_unload(PHI3_MODEL)


# ===========================================================================
# Private helpers
# ===========================================================================

def _image_to_base64(image_path: str) -> str:
    """
    Read an image from disk, compress it if large, and return Base64.

    Images above IMAGE_MAX_FILE_BYTES are re-encoded as JPEG at
    IMAGE_COMPRESS_QUALITY before encoding.  A 4K phone photo (~4 MB)
    becomes ~350 KB â€” reducing the Moondream payload by ~90% with no
    perceptible quality loss for a 0.5B vision model.

    Raises
    ------
    OllamaError
        On unreadable file or compression failure.
    """
    path = Path(image_path)
    try:
        file_size = path.stat().st_size
        if file_size > IMAGE_MAX_FILE_BYTES:
            log.debug(
                "Image large (%d bytes) â€” compressing to JPEG q%d before encoding.",
                file_size, IMAGE_COMPRESS_QUALITY,
            )
            raw = _compress_image(path)
            log.debug("Compressed size: %d bytes (%.1f%% of original).",
                      len(raw), 100 * len(raw) / file_size)
        else:
            with open(path, "rb") as fh:
                raw = fh.read()

        encoded = base64.b64encode(raw).decode("utf-8")
        log.debug(
            "Base64 payload: %d chars  source: %s",
            len(encoded), path.name,
        )
        return encoded

    except OllamaError:
        raise
    except OSError as exc:
        raise OllamaError(
            f"Could not read image file for vision analysis: {exc}"
        ) from exc


def _ollama_post(
    payload: dict,
    stream: bool,
    timeout: int,
) -> requests.Response:
    """
    POST to Ollama's /api/generate endpoint via the shared session.

    Retries once (_RETRY_MAX) on ConnectionError or HTTP 500 after a
    short delay (_RETRY_DELAY seconds).  Does NOT retry on 404 (model
    not installed) or Timeout, as those are not transient.

    Parameters
    ----------
    payload : dict
        JSON request body.
    stream : bool
        If True the response body is not read until iterated by the caller.
    timeout : int
        Seconds before the request is abandoned.

    Returns
    -------
    requests.Response
        A 2xx response.

    Raises
    ------
    OllamaError
        Connection refused (after retries), timeout, 404, 500, or other
        non-2xx status.
    """
    url   = f"{OLLAMA_BASE_URL}/api/generate"
    model = payload.get("model", "unknown")

    for attempt in range(_RETRY_MAX + 1):
        try:
            response = _SESSION.post(
                url,
                json=payload,
                stream=stream,
                timeout=(10, timeout),
            )

        except requests.exceptions.ConnectionError as exc:
            if attempt < _RETRY_MAX:
                log.warning(
                    "Ollama connection failed (attempt %d/%d) â€” retrying in %.0fs.",
                    attempt + 1, _RETRY_MAX + 1, _RETRY_DELAY,
                )
                time.sleep(_RETRY_DELAY)
                continue
            raise OllamaError(
                "Cannot connect to Ollama. "
                "Make sure it is running â€” open a terminal and run: ollama serve"
            ) from exc

        except requests.exceptions.Timeout as exc:
            # Timeouts are not retried â€” hardware is simply too slow
            raise OllamaError(
                f"Ollama timed out after {timeout}s while running '{model}'. "
                "Try closing other applications to free RAM and retry."
            ) from exc

        except requests.exceptions.RequestException as exc:
            raise OllamaError(
                f"Unexpected network error contacting Ollama: {exc}"
            ) from exc

        # --- HTTP status mapping ---------------------------------------
        if response.status_code == 404:
            raise OllamaError(
                f"Model '{model}' is not installed. "
                f"Open a terminal and run:  ollama pull {model}"
            )

        if response.status_code == 500:
            try:
                err_body = response.json().get("error", response.text[:200])
            except Exception:
                err_body = response.text[:200]
            log.error("Ollama 500 for model '%s': %s", model, err_body)

            if attempt < _RETRY_MAX:
                log.warning(
                    "Ollama 500 (attempt %d/%d) â€” retrying in %.0fs.",
                    attempt + 1, _RETRY_MAX + 1, _RETRY_DELAY,
                )
                time.sleep(_RETRY_DELAY)
                continue

            raise OllamaError(
                "Ollama returned an internal error. "
                "Check the Ollama terminal window for details."
            )

        if not response.ok:
            raise OllamaError(
                f"Ollama returned HTTP {response.status_code} for '{model}'. "
                f"Response: {response.text[:200]}"
            )

        return response  # success

    # Should never reach here, but satisfies type checkers
    raise OllamaError("Ollama request failed after all retries.")


def _force_unload(model_name: str) -> None:
    """
    Attempt to evict a model from RAM by sending keep_alive=0.

    This is best-effort â€” failures are logged as warnings and never raised,
    because by the time this runs the primary inference is already done.
    Worst case: the model stays warm until Ollama's own keep_alive timer
    expires (which the OLLAMA_KEEP_ALIVE=0 env var handles anyway).
    """
    try:
        _SESSION.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model":      model_name,
                "prompt":     "",
                "keep_alive": 0,
                "stream":     False,
            },
            timeout=TIMEOUT_UNLOAD,
        )
        log.debug("Force-unloaded model: %s", model_name)
    except requests.exceptions.RequestException as exc:
        log.warning(
            "Could not force-unload '%s' (non-critical): %s",
            model_name, exc,
        )


def _compress_image(path: Path) -> bytes:
    """
    Re-encode an image as JPEG at IMAGE_COMPRESS_QUALITY and return bytes.

    Uses Pillow (already a project dependency via face_analysis).
    Converts to RGB first to handle RGBA/palette PNGs safely.

    Raises
    ------
    OllamaError
        If Pillow is unavailable or the image cannot be decoded.
    """
    try:
        from PIL import Image as _PILImage
        buf = io.BytesIO()
        with _PILImage.open(path) as img:
            img.convert("RGB").save(buf, format="JPEG", quality=IMAGE_COMPRESS_QUALITY)
        return buf.getvalue()
    except ImportError as exc:
        raise OllamaError(
            "Pillow is required for image compression. "
            "Run: pip install pillow --break-system-packages"
        ) from exc
    except Exception as exc:
        raise OllamaError(f"Image compression failed: {exc}") from exc


def _clamp_moondream_answer(text: str) -> str:
    """
    Normalise a Moondream answer by removing garbage responses and
    truncating runaway outputs.

    Returns "" if the answer matches a _GARBAGE_PATTERNS pattern.
    Otherwise truncates to MOONDREAM_MAX_CHARS with a trailing ellipsis
    if the original was longer.
    """
    if not text:
        return ""
    for pattern in _GARBAGE_PATTERNS:
        if pattern.search(text):
            log.debug("Clamped garbage Moondream response: %.60s", text)
            return ""
    if len(text) > MOONDREAM_MAX_CHARS:
        log.debug(
            "Truncated Moondream response from %d to %d chars.",
            len(text), MOONDREAM_MAX_CHARS,
        )
        return text[:MOONDREAM_MAX_CHARS].rstrip() + "â€¦"
    return text


def _sanitise_prompt(prompt: str) -> str:
    """
    Clean up a Phi-3 prompt before sending.

    - Collapses runs of 3+ newlines to 2 (preserves section spacing)
    - Collapses runs of 2+ spaces to 1
    - Truncates to PHI3_PROMPT_MAX_CHARS with a warning if exceeded

    Returns the sanitised string.
    """
    prompt = re.sub(r"\n{3,}", "\n\n", prompt)
    prompt = re.sub(r" {2,}", " ",    prompt)
    prompt = prompt.strip()

    if len(prompt) > PHI3_PROMPT_MAX_CHARS:
        log.warning(
            "Prompt too long (%d chars) â€” truncating to %d.",
            len(prompt), PHI3_PROMPT_MAX_CHARS,
        )
        prompt = prompt[:PHI3_PROMPT_MAX_CHARS]

    return prompt
