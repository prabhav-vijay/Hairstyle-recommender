"""
recommendations.py
------------------
Builds the Phi-3 prompt from face geometry and Moondream vision data.
Pure Python â€” no network calls, no model inference, no side effects.

Single responsibility: take two measurement dicts and a user string,
return one well-structured prompt string ready for llm_bridge.run_phi3_stream().

Design notes
------------
Raw floats (0.921, 1.512 â€¦) are useless to a language model.  Every
measurement from face_analysis is translated to a qualitative label
(e.g. "broad forehead", "elongated face") before entering the prompt.
Phi-3 reasons naturally over words, not ratios.

The five OUTPUT_SECTIONS constants are the canonical section headers
both the prompt template and the frontend JS parser depend on.  If you
rename a header here, rename it in static/js/main.js too.

Public API
----------
    build_prompt(face_data, vision_data, user_prompt) -> str
"""

import logging

log = logging.getLogger(__name__)

# ===========================================================================
# Constants
# ===========================================================================

# Face shape confidence below this â†’ prompt Phi-3 to hedge its advice
CONFIDENCE_LOW_THRESHOLD: float = 0.35

# Frontal confidence below this â†’ add a measurement accuracy caveat
FRONTAL_LOW_THRESHOLD: float = 0.60

# Label used for any Moondream field that came back empty (partial failure
# or garbage-clamped).  Short and neutral â€” Phi-3 skips it gracefully.
_UNKNOWN: str = "not determined"

# Maximum characters accepted from user_prompt before truncation.
_USER_PROMPT_MAX: int = 300

# ---------------------------------------------------------------------------
# Output section headers + per-section instructions
# ---------------------------------------------------------------------------
# OUTPUT_SECTIONS is the single source of truth for section names.
# _SECTION_INSTRUCTIONS maps each header to the instruction Phi-3 receives.
# The format block in the prompt is generated from both at runtime â€”
# no header text is duplicated anywhere in this file.
# ORDER MATTERS â€” matches the order the frontend JS expects when parsing.

OUTPUT_SECTIONS: tuple = (
    "FACE SHAPE ANALYSIS",
    "RECOMMENDED HAIRSTYLES",
    "GROOMING ADVICE",
    "HAIR CARE & PRODUCTS",
    "STYLING TIPS",
)

_SECTION_INSTRUCTIONS: dict[str, str] = {
    "FACE SHAPE ANALYSIS": (
        "One concise sentence describing the face shape and styling goal."
    ),
    "RECOMMENDED HAIRSTYLES": (
        "Name three specific hairstyles with a brief reason for each."
    ),
    "GROOMING ADVICE": (
        "One concise facial-hair or clean-shave recommendation."
    ),
    "HAIR CARE & PRODUCTS": (
        "Name two product types matched to the observed hair."
    ),
    "STYLING TIPS": (
        "Give two practical styling actions."
    ),
}


# ===========================================================================
# Public API
# ===========================================================================

def build_prompt(
    face_data:   dict,
    vision_data: dict,
    user_prompt: str,
) -> str:
    """
    Assemble the complete Phi-3 prompt from all analysis sources.

    Parameters
    ----------
    face_data : dict
        Output of face_analysis.FaceAnalyzer.analyze().
        Must contain at minimum: face_shape, face_shape_confidence.
        All other keys fall back to safe defaults if absent.
    vision_data : dict
        Output of llm_bridge.run_moondream().
        Empty string values are handled gracefully via _UNKNOWN fallback.
    user_prompt : str
        Freeform request typed by the user in the frontend text input.
        Sanitised and capped at _USER_PROMPT_MAX chars before use.
        Falls back to a generic request when blank after sanitisation.

    Returns
    -------
    str
        Complete prompt string.  All measurements are expressed as
        qualitative labels â€” no raw floats reach Phi-3.
        Confidence caveats are embedded automatically when relevant.

    Notes
    -----
    The returned string is passed to llm_bridge._sanitise_prompt()
    before being sent to Ollama, so no whitespace normalisation is needed here.
    """
    shape_block   = _build_shape_block(face_data)
    vision_block  = _build_vision_block(vision_data)
    caveat_block  = _build_caveat_block(face_data)
    guardrail_block = _build_guardrail_block(face_data, vision_data)
    format_block  = _build_format_block()
    request       = _sanitise_user_prompt(user_prompt) or (
        "Provide general hairstyle, grooming, and styling recommendations."
    )

    # -----------------------------------------------------------------------
    # Prompt template
    # -----------------------------------------------------------------------
    # Phi-3 Mini follows instructions well but has a 4096-token context.
    # With num_predict=450 reserved for output, the prompt must stay well
    # under ~3000 tokens (~12 000 chars).  Current template: ~800â€“1100 chars
    # depending on caveat length, comfortably within budget.
    # -----------------------------------------------------------------------

    prompt = (
        "You are a professional hair stylist, grooming expert, and personal "
        "image consultant. A client has submitted a photo for analysis. "
        "Using the facial data below, provide specific, actionable advice.\n\n"

        f"{shape_block}\n\n"
        f"{vision_block}\n"
        f"{caveat_block}"
        f"{guardrail_block}"
        f"CLIENT REQUEST: {request}\n\n"

        "â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€\n"
        "Instructions: respond using EXACTLY the five section headers below,\n"
        "in this order. Keep each section under 45 words.\n"
        "Do not add extra headers or preamble before the first section.\n"
        "Do not repeat or restate the input data in your response.\n"
        "Do not mention makeup, skin tone, eyebrows, or facial hair unless "
        "the observed features explicitly support it.\n"
        "Avoid vague language â€” every recommendation must name a specific "
        "style, product type, or technique.\n"
        "â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€\n\n"

        f"{format_block}"
    )

    caveat_count = caveat_block.count("[NOTE]")
    log.info(
        "Prompt built | chars=%d  shape=%s(conf=%.2f)  frontal=%.2f  caveats=%d",
        len(prompt),
        face_data.get("face_shape", "unknown"),
        face_data.get("face_shape_confidence", 0.0),
        face_data.get("frontal_confidence",    1.0),
        caveat_count,
    )
    log.debug("Full prompt:\n%s", prompt)
    return prompt


# ===========================================================================
# Private section builders
# ===========================================================================

def _sanitise_user_prompt(raw: str) -> str:
    """
    Guard the user prompt before it enters the Phi-3 context.

    Steps
    -----
    1. Strip leading/trailing whitespace.
    2. Remove our own structural dividers so a user cannot spoof a new
       section by pasting "â”€â”€" characters into the input box.
    3. Cap at _USER_PROMPT_MAX characters and append an ellipsis if trimmed,
       so the model knows the request was truncated rather than complete.
    """
    cleaned = raw.strip()
    cleaned = cleaned.replace("â”€", "")          # strip box-drawing dividers
    cleaned = " ".join(cleaned.split())         # collapse internal whitespace
    if len(cleaned) > _USER_PROMPT_MAX:
        cleaned = cleaned[:_USER_PROMPT_MAX - 1].rstrip() + "â€¦"
    return cleaned


def _build_format_block() -> str:
    """
    Generate the output-format instructions from OUTPUT_SECTIONS.

    Derives section headers and their per-section instructions entirely
    from the module-level constants, so adding or renaming a section in
    OUTPUT_SECTIONS and _SECTION_INSTRUCTIONS automatically keeps the
    prompt template in sync with no further edits required here.
    """
    parts = []
    for header in OUTPUT_SECTIONS:
        instruction = _SECTION_INSTRUCTIONS.get(header, "Provide relevant advice.")
        parts.append(f"{header}:\n[{instruction}]")
    return "\n\n".join(parts)


def _build_shape_block(face_data: dict) -> str:
    """
    Convert face geometry measurements into qualitative, readable labels.

    Each raw measurement is classified into a three-way descriptor
    (e.g. narrow / balanced / broad) so Phi-3 reads natural language
    rather than floating-point ratios it cannot meaningfully reason over.
    """
    shape      = face_data.get("face_shape",            "unknown").capitalize()
    confidence = face_data.get("face_shape_confidence", 0.0)
    forehead_r = face_data.get("forehead_ratio",        0.92)
    jaw_r      = face_data.get("jaw_ratio",             0.82)
    length_r   = face_data.get("length_ratio",          1.50)
    symmetry   = face_data.get("symmetry_score",        0.90)
    chin       = face_data.get("chin_type",             "rounded").capitalize()
    jaw_angle  = face_data.get("jaw_angle",             122.0)

    # Qualitative translations â€” keeps Phi-3 grounded in plain English
    conf_label  = (
        "confirmed"
        if confidence >= CONFIDENCE_LOW_THRESHOLD
        else (
            "ambiguous - measurements lean "
            f"{shape} but may also be "
            f"{face_data.get('face_shape_runner_up', 'another shape').capitalize()}"
        )
    )
    forehead_q  = _q3(forehead_r, 0.88, 1.02, "narrow",           "balanced",       "broad")
    jaw_q       = _q3(jaw_r,      0.78, 0.95, "narrow / tapered", "moderate",       "wide / strong")
    length_q    = _q3(length_r,   1.30, 1.70, "compact",          "balanced",       "elongated")
    symmetry_q  = (
        "high"     if symmetry >= 0.88 else
        "moderate" if symmetry >= 0.72 else
        "notable asymmetry"
    )
    jaw_angle_q = (
        "angular / sharp" if jaw_angle < 115 else
        "soft / rounded"  if jaw_angle > 130 else
        "moderate"
    )

    return "\n".join([
        "â”€â”€ FACE GEOMETRY â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€",
        f"  Face shape   : {shape}  ({conf_label})",
        f"  Forehead     : {forehead_q}",
        f"  Jaw width    : {jaw_q}",
        f"  Jaw angle    : {jaw_angle_q}",
        f"  Face length  : {length_q}",
        f"  Chin type    : {chin}",
        f"  Symmetry     : {symmetry_q}",
        "â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€",
    ])


def _build_vision_block(vision_data: dict) -> str:
    """
    Format Moondream vision results with _UNKNOWN fallbacks for empty fields.

    The 'raw' debug key (present when llm_bridge debug=True) is explicitly
    excluded â€” it must not appear in the Phi-3 prompt.
    """
    def v(key: str) -> str:
        val = vision_data.get(key, "").strip()
        return val if val else _UNKNOWN

    return "\n".join([
        "â”€â”€ OBSERVED FEATURES â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€",
        f"  Hair texture        : {v('hair_texture')}",
        f"  Hair length / style : {v('hair_length_style')}",
        f"  Facial hair         : {v('facial_hair')}",
        f"  Skin undertone      : {v('skin_undertone')}",
        f"  Hair colour/density : {v('hair_color_density')}",
        "â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€",
    ])


def _build_caveat_block(face_data: dict) -> str:
    """
    Return an optional paragraph of measurement caveats for Phi-3.

    Three conditions trigger a caveat:
      1. Low face-shape confidence  â†’ hedge advice across two shapes
      2. Low frontal confidence     â†’ warn that width measurements may be off
      3. Multiple faces detected    â†’ clarify which face was analysed

    Each caveat is prefixed with [NOTE] (no emoji) for consistent parsing
    and clean log counting.  Returns an empty string when everything is
    clean so no unnecessary text is added to the prompt.
    """
    caveats = []

    confidence = face_data.get("face_shape_confidence", 1.0)
    frontal    = face_data.get("frontal_confidence",    1.0)
    multiple   = face_data.get("multiple_faces",        False)

    if confidence < CONFIDENCE_LOW_THRESHOLD:
        shape = face_data.get("face_shape", "the detected shape").capitalize()
        runner_up = face_data.get("face_shape_runner_up", "another shape").capitalize()
        caveats.append(
            f"[NOTE] Face shape confidence is low - measurements are ambiguous. "
            f"Provide advice suited to both {shape} and {runner_up} faces. "
            f"Do not present {shape} as certain."
        )

    if frontal < FRONTAL_LOW_THRESHOLD:
        caveats.append(
            "[NOTE] Photo appears slightly angled rather than fully frontal. "
            "Forehead and jaw width measurements may be mildly compressed â€” "
            "treat proportions as approximate, not precise."
        )

    if multiple:
        caveats.append(
            "[NOTE] Multiple faces were detected. "
            "All measurements apply to the primary (first) face only."
        )

    if not caveats:
        return ""

    return "\n".join(caveats) + "\n\n"


def _build_guardrail_block(face_data: dict, vision_data: dict) -> str:
    """
    Add strict recommendation limits when the visual data is incomplete.

    Phi-3 will otherwise infer unsupported traits from generic styling
    patterns. These guardrails keep advice tied to observed evidence.
    """
    missing = [
        key for key in (
            "hair_texture",
            "hair_length_style",
            "facial_hair",
            "skin_undertone",
            "hair_color_density",
        )
        if not vision_data.get(key, "").strip()
    ]
    notes = []

    if missing:
        notes.append(
            "[LIMIT] Some visual fields were not determined. Do not infer "
            "hair texture, hair length, facial hair, skin undertone, hair "
            "colour, or density unless listed above."
        )

    if face_data.get("face_shape_confidence", 1.0) < CONFIDENCE_LOW_THRESHOLD:
        notes.append(
            "[LIMIT] Face-shape advice must be tentative and compatible with "
            "the runner-up shape."
        )

    return ("\n".join(notes) + "\n\n") if notes else ""


# ===========================================================================
# Private helpers
# ===========================================================================

def _q3(
    value:       float,
    low_thresh:  float,
    high_thresh: float,
    low_label:   str,
    mid_label:   str,
    high_label:  str,
) -> str:
    """
    Translate a continuous ratio value into a qualitative three-way label.

    Returns low_label  if value <  low_thresh
            mid_label  if low_thresh <= value <= high_thresh
            high_label if value >  high_thresh
    """
    if value < low_thresh:
        return low_label
    if value > high_thresh:
        return high_label
    return mid_label
