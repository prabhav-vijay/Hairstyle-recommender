"""
face_analysis.py
----------------
Extracts geometric facial measurements from a single image using
MediaPipe Face Mesh.  Runs entirely on CPU; no Ollama dependency.

Improvements over v1
--------------------
- EXIF orientation correction  (Pillow)
- Resize to MEDIAPIPE_MAX_WIDTH before inference  (speed)
- Laplacian-variance blur gate  (early rejection)
- try/except around MediaPipe call  (handles internal C++ exceptions)
- Full landmark coordinate cache  (no repeated .x/.y lookups)
- Face tilt correction via eye landmarks  (rotates coords, no re-inference)
- Multiple-face warning  (logs, processes first face)
- Gaussian-scored shape confidence  (passed to Phi-3 for nuanced advice)
- All thresholds as named module-level constants  (easy to tune)
- Python logging throughout  (replaces bare print / ValueError)
- All output values are plain Python floats/bool/str  (safe for jsonify)
- Context-manager support  (__enter__ / __exit__)
- Optional debug mode returning all 468 landmark coordinates

Improvements over v2
--------------------
- EPSILON named constant replaces all bare 1e-9 literals
- Explicit file-extension validation with clear error message
- Input resolution logged before resize for easier debugging
- Lighting gate: rejects very dark or overexposed images
- Face bounding-box size check: rejects far-away / tiny faces
- Yaw detection: frontal_confidence score added to output
- Eye midpoints precomputed once and reused by tilt + yaw
- analyzer_version field in output for tuning traceability
- Complete return-type hints on all helper functions
- _REQUIRED_INDICES changed to tuple (immutable, correct semantics)

Output example
--------------
{
    "face_shape":             "oval",
    "face_shape_confidence":  0.74,    # 0.0 - 1.0; low = ambiguous
    "frontal_confidence":     0.91,    # 0.0 - 1.0; low = profile/turned face
    "forehead_ratio":         0.921,
    "jaw_ratio":              0.783,
    "length_ratio":           1.512,
    "jaw_angle":              127.4,
    "symmetry_score":         0.944,
    "chin_type":              "rounded",
    "cheekbone_width_px":     312.5,
    "tilt_corrected":         True,
    "multiple_faces":         False,
    "analyzer_version":       "3",
}
"""

import logging
import math

import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

try:
    from PIL import Image, ExifTags
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False

log = logging.getLogger(__name__)

# ===========================================================================
# Tunable constants
# ===========================================================================

# --- Numeric stability -----------------------------------------------------
EPSILON = 1e-9              # Small denominator guard; replaces all bare 1e-9

# --- Accepted file extensions ----------------------------------------------
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# --- Image pre-processing --------------------------------------------------
BLUR_THRESHOLD        = 80.0    # Laplacian variance; below = too blurry
MEDIAPIPE_MAX_WIDTH   = 640     # Resize cap before MediaPipe (px)

# --- Lighting gate ---------------------------------------------------------
LIGHTING_MIN_MEAN   = 40.0  # Mean pixel brightness; below = too dark
LIGHTING_MAX_MEAN   = 220.0 # Mean pixel brightness; above = overexposed
LIGHTING_MIN_SPREAD = 30.0  # Histogram std-dev; below = flat/no contrast

# --- Face size gate --------------------------------------------------------
# Face height must be at least this fraction of the (resized) image height.
# Rejects far-away or partially cropped faces before measurement.
FACE_MIN_HEIGHT_RATIO = 0.20

# --- Tilt correction -------------------------------------------------------
TILT_CORRECTION_MIN_DEG = 3.0   # Only correct if tilt exceeds this

# --- Yaw (left/right rotation) warning -------------------------------------
# frontal_confidence below this triggers a log warning passed to Phi-3.
YAW_WARN_CONFIDENCE = 0.60

# --- Chin type thresholds (jaw angle in degrees) ---------------------------
CHIN_POINTED_MAX  = 105.0
CHIN_ROUNDED_MAX  = 130.0

# ===========================================================================
# Landmark index constants  (MediaPipe 468-point Face Mesh)
# ===========================================================================

# Structural
IDX_FOREHEAD_TOP    = 10
IDX_CHIN_BOTTOM     = 152
IDX_CHEEK_LEFT      = 234
IDX_CHEEK_RIGHT     = 454
IDX_FOREHEAD_LEFT   = 103
IDX_FOREHEAD_RIGHT  = 332
IDX_JAW_LEFT        = 172
IDX_JAW_RIGHT       = 397
IDX_CHIN_LEFT       = 136
IDX_CHIN_RIGHT      = 365
IDX_NOSE_TIP        = 1

# Eyes (used for tilt correction and yaw detection)
IDX_EYE_L_OUTER  = 33
IDX_EYE_L_INNER  = 133
IDX_EYE_R_INNER  = 362
IDX_EYE_R_OUTER  = 263

# Consolidated tuple of every index we ever access (immutable, correct semantics)
_REQUIRED_INDICES: tuple = (
    IDX_FOREHEAD_TOP, IDX_CHIN_BOTTOM,
    IDX_CHEEK_LEFT,   IDX_CHEEK_RIGHT,
    IDX_FOREHEAD_LEFT, IDX_FOREHEAD_RIGHT,
    IDX_JAW_LEFT,     IDX_JAW_RIGHT,
    IDX_CHIN_LEFT,    IDX_CHIN_RIGHT,
    IDX_NOSE_TIP,
    IDX_EYE_L_OUTER,  IDX_EYE_L_INNER,
    IDX_EYE_R_INNER,  IDX_EYE_R_OUTER,
)

# ===========================================================================
# Shape profiles
# ===========================================================================
# Per shape: (length_min, length_max,
#             forehead_min, forehead_max,
#             jaw_min, jaw_max,
#             jaw_angle_min, jaw_angle_max)
#
# All ratio values are relative to cheekbone_width = 1.0
# length_ratio = face_height / cheekbone_width

SHAPE_PROFILES: dict = {
    "oval":    (1.30, 1.75,  0.85, 1.05,  0.70, 0.92,  110, 145),
    "round":   (1.00, 1.35,  0.85, 1.05,  0.80, 1.05,  120, 160),
    "square":  (1.20, 1.55,  0.88, 1.05,  0.85, 1.05,   90, 128),
    "heart":   (1.25, 1.70,  0.95, 1.20,  0.55, 0.82,   95, 140),
    "diamond": (1.35, 1.75,  0.65, 0.85,  0.65, 0.85,   95, 135),
    "oblong":  (1.70, 2.20,  0.80, 1.05,  0.75, 1.00,  100, 145),
}


# ===========================================================================
# Main class
# ===========================================================================

class FaceAnalyzer:
    """
    Loads MediaPipe Face Mesh once; call analyze() for each image.
    Use as a context manager or call close() explicitly when done.
    """

    def __init__(self, model_path: str = "face_landmarker.task") -> None:
        from mediapipe.tasks import python as _mp_tasks
        from mediapipe.tasks.python import vision as _mp_vision
        options = _mp_vision.FaceLandmarkerOptions(
            base_options=_mp_tasks.BaseOptions(model_asset_path=model_path),
            num_faces=2,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
    )
        self._face_mesh = _mp_vision.FaceLandmarker.create_from_options(options)
        log.debug("FaceAnalyzer initialised.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, image_path: str, debug: bool = False) -> dict:
        """
        Analyse the face in image_path and return a measurement dict.

        Parameters
        ----------
        image_path : str
            Path to a JPEG, PNG, or WEBP image file.
        debug : bool, optional
            If True, adds a 'landmarks' key with all 468 pixel-space
            [x, y] coordinates. Off by default.

        Returns
        -------
        dict
            All values are plain Python floats/ints/bools/strings —
            safe for Flask's jsonify with no extra conversion needed.

        Raises
        ------
        ValueError
            Unreadable file, no face detected, or image too blurry.
        RuntimeError
            Unexpected MediaPipe internal error.
        """
        path = Path(image_path)
        if not path.exists():
            raise ValueError(f"Image file not found: {image_path}")

        # 0. Validate file extension before doing any work
        if path.suffix.lower() not in ALLOWED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: '{path.suffix}'. "
                f"Please upload a {', '.join(sorted(ALLOWED_EXTENSIONS))} image."
            )

        # 1. Load with EXIF orientation correction
        image_bgr = _load_with_exif_correction(str(path))
        orig_h, orig_w = image_bgr.shape[:2]
        log.debug("Input image resolution: %dx%d  file: %s", orig_w, orig_h, path.name)

        # 2. Blur gate — run on full-res image for accuracy
        _check_blur(image_bgr)

        # 2b. Lighting gate — run on full-res image
        _check_lighting(image_bgr)

        # 3. Resize copy for MediaPipe; original BGR kept for Moondream
        mp_image = _resize_for_mediapipe(image_bgr)
        h, w = mp_image.shape[:2]
        rgb = cv2.cvtColor(mp_image, cv2.COLOR_BGR2RGB)

        # 4. Run MediaPipe inside try/except
        try:
            mp_img  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = self._face_mesh.detect(mp_img)
        except Exception as exc:
            log.error("MediaPipe internal error: %s", exc)
            raise RuntimeError(f"Face mesh processing failed: {exc}") from exc

        if not results.face_landmarks:
            raise ValueError(
                "No face detected. Please upload a clear, front-facing "
                "photo with good lighting."
            )


        # 5. Multiple-face warning
        multiple_faces = len(results.face_landmarks) > 1
        if multiple_faces:
            log.warning(
                "%d faces detected — using the first face only.",
                len(results.face_landmarks),
            )

        raw_lms = results.face_landmarks[0]   # list of NormalizedLandmark

        # 6. Cache all landmark coordinates we need in one pass
        pts: dict = {
            i: np.array([raw_lms[i].x * w, raw_lms[i].y * h], dtype=float)
            for i in _REQUIRED_INDICES
        }

        # 6b. Face size gate — reject tiny/far-away faces
        _check_face_size(pts, h)

        # 7. Precompute eye midpoints once — reused by tilt and yaw
        eye_left  = (pts[IDX_EYE_L_OUTER] + pts[IDX_EYE_L_INNER]) / 2.0
        eye_right = (pts[IDX_EYE_R_INNER] + pts[IDX_EYE_R_OUTER]) / 2.0

        # 7a. Tilt correction — rotate cached coords if needed (no re-inference)
        tilt_deg, tilt_corrected = _compute_tilt(eye_left, eye_right)
        if tilt_corrected:
            face_centre = (pts[IDX_CHEEK_LEFT] + pts[IDX_CHEEK_RIGHT]) / 2.0
            pts = _rotate_landmarks(pts, face_centre, -math.radians(tilt_deg))
            # Re-derive eye midpoints after rotation for accurate yaw
            eye_left  = (pts[IDX_EYE_L_OUTER] + pts[IDX_EYE_L_INNER]) / 2.0
            eye_right = (pts[IDX_EYE_R_INNER] + pts[IDX_EYE_R_OUTER]) / 2.0
            log.debug("Tilt correction applied: %.2f deg", tilt_deg)

        # 7b. Yaw detection — uses corrected eye midpoints and nose tip
        frontal_confidence = _compute_yaw(eye_left, eye_right, pts[IDX_NOSE_TIP])
        if frontal_confidence < YAW_WARN_CONFIDENCE:
            log.warning(
                "Low frontal confidence (%.2f) — face may be turned. "
                "Measurements may be less accurate.",
                frontal_confidence,
            )

        # 8. Compute raw measurements from (corrected) landmark coords
        cheekbone_width = _dist(pts[IDX_CHEEK_RIGHT],    pts[IDX_CHEEK_LEFT])
        forehead_width  = _dist(pts[IDX_FOREHEAD_RIGHT], pts[IDX_FOREHEAD_LEFT])
        jaw_width       = _dist(pts[IDX_JAW_RIGHT],      pts[IDX_JAW_LEFT])
        face_height     = _dist(pts[IDX_CHIN_BOTTOM],    pts[IDX_FOREHEAD_TOP])

        jaw_angle = _jaw_angle(
            pts[IDX_CHIN_LEFT], pts[IDX_CHIN_BOTTOM], pts[IDX_CHIN_RIGHT]
        )

        face_cx        = (pts[IDX_CHEEK_LEFT][0] + pts[IDX_CHEEK_RIGHT][0]) / 2.0
        nose_offset    = abs(pts[IDX_NOSE_TIP][0] - face_cx)
        symmetry_score = float(
            1.0 - min(nose_offset / (cheekbone_width / 2.0 + EPSILON), 1.0)
        )

        # 9. Normalised ratios (all relative to cheekbone_width)
        cw             = cheekbone_width + EPSILON
        forehead_ratio = float(forehead_width / cw)
        jaw_ratio      = float(jaw_width      / cw)
        length_ratio   = float(face_height    / cw)

        # 10. Face shape classification + confidence score
        face_shape, confidence, runner_up = _classify_with_confidence(
            forehead_ratio, jaw_ratio, length_ratio, jaw_angle
        )
        chin_type = _classify_chin(jaw_angle)

        log.info(
            "Shape: %s  runner_up: %s  conf: %.2f  frontal: %.2f  tilt: %.1f deg  symmetry: %.3f",
            face_shape, runner_up, confidence, frontal_confidence, tilt_deg, symmetry_score,
        )

        # 11. Build output — all plain Python types for safe jsonify
        output: dict = {
            "face_shape":             face_shape,
            "face_shape_runner_up":   runner_up,
            "face_shape_confidence":  round(confidence, 3),
            "frontal_confidence":     round(frontal_confidence, 3),
            "forehead_ratio":         round(forehead_ratio, 3),
            "jaw_ratio":              round(jaw_ratio, 3),
            "length_ratio":           round(length_ratio, 3),
            "jaw_angle":              round(jaw_angle, 1),
            "symmetry_score":         round(symmetry_score, 3),
            "chin_type":              chin_type,
            "cheekbone_width_px":     round(cheekbone_width, 1),
            "tilt_corrected":         bool(tilt_corrected),
            "multiple_faces":         bool(multiple_faces),
            "analyzer_version":       "3",
        }

        if debug:
            output["landmarks"] = {
                str(i): [
                    round(float(raw_lms[i].x * w), 1),
                    round(float(raw_lms[i].y * h), 1),
                ]
                for i in range(len(raw_lms))
            }

        return output

    def close(self) -> None:
        """Release MediaPipe resources."""
        if hasattr(self._face_mesh, "close"):
            self._face_mesh.close()
        log.debug("FaceAnalyzer closed.")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ===========================================================================
# Module-level helper functions
# Pure functions with no class state — independently unit-testable.
# ===========================================================================

def _load_with_exif_correction(image_path: str) -> np.ndarray:
    """
    Load image and apply EXIF orientation correction via Pillow.
    Falls back to raw cv2.imread if Pillow is unavailable or EXIF is absent.
    """
    if _PIL_AVAILABLE:
        try:
            pil_img = Image.open(image_path)
            exif = pil_img._getexif()
            if exif:
                orientation_key = next(
                    (k for k, v in ExifTags.TAGS.items() if v == "Orientation"),
                    None,
                )
                if orientation_key and orientation_key in exif:
                    rotation_map = {3: 180, 6: 270, 8: 90}
                    degrees = rotation_map.get(exif[orientation_key])
                    if degrees:
                        pil_img = pil_img.rotate(degrees, expand=True)
                        log.debug("EXIF orientation corrected by %d deg.", degrees)

            arr = np.array(pil_img.convert("RGB"))
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

        except Exception as exc:
            log.warning("EXIF correction skipped (%s); falling back to cv2.", exc)

    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image file: {image_path}")
    return image


def _check_blur(image: np.ndarray) -> None:
    """
    Compute Laplacian variance as a sharpness proxy.
    Raises ValueError below BLUR_THRESHOLD so blurry images are rejected
    before wasting time on MediaPipe + Moondream inference.
    """
    gray     = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    log.debug(
        "Sharpness (Laplacian var): %.1f  threshold: %.1f",
        variance, BLUR_THRESHOLD,
    )
    if variance < BLUR_THRESHOLD:
        raise ValueError(
            f"Image is too blurry (score: {variance:.0f}). "
            f"Please upload a sharper photo (minimum score: {BLUR_THRESHOLD:.0f})."
        )


def _check_lighting(image: np.ndarray) -> None:
    """
    Reject images that are too dark, overexposed, or have no contrast.

    Uses mean pixel brightness and histogram standard deviation on the
    grayscale image.  Both checks run in a single cv2.meanStdDev call.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean, std = cv2.meanStdDev(gray)
    mean_val = float(mean[0][0])
    std_val  = float(std[0][0])
    log.debug(
        "Lighting — mean brightness: %.1f  contrast (std): %.1f",
        mean_val, std_val,
    )
    if mean_val < LIGHTING_MIN_MEAN:
        raise ValueError(
            f"Image is too dark (brightness: {mean_val:.0f}). "
            "Please upload a well-lit photo."
        )
    if mean_val > LIGHTING_MAX_MEAN:
        raise ValueError(
            f"Image is overexposed (brightness: {mean_val:.0f}). "
            "Please upload a photo without harsh direct lighting."
        )
    if std_val < LIGHTING_MIN_SPREAD:
        raise ValueError(
            f"Image has insufficient contrast (spread: {std_val:.0f}). "
            "Please upload a photo with clearer lighting."
        )


def _check_face_size(pts: dict, image_height: int) -> None:
    """
    Reject faces that are too small relative to the image.

    A face whose height is less than FACE_MIN_HEIGHT_RATIO of the image
    height is too far away for reliable landmark positioning.

    Parameters
    ----------
    pts : dict
        Cached landmark coordinate dict (pixel space, post-resize).
    image_height : int
        Height of the (resized) image passed to MediaPipe.
    """
    face_height_px    = float(np.linalg.norm(
        pts[IDX_CHIN_BOTTOM] - pts[IDX_FOREHEAD_TOP]
    ))
    face_height_ratio = face_height_px / (image_height + EPSILON)
    log.debug(
        "Face height: %.1fpx  image height: %dpx  ratio: %.2f  min: %.2f",
        face_height_px, image_height, face_height_ratio, FACE_MIN_HEIGHT_RATIO,
    )
    if face_height_ratio < FACE_MIN_HEIGHT_RATIO:
        raise ValueError(
            f"Face is too small in the image (occupies {face_height_ratio*100:.0f}% "
            f"of image height; minimum {FACE_MIN_HEIGHT_RATIO*100:.0f}%). "
            "Please upload a closer photo."
        )


def _resize_for_mediapipe(image: np.ndarray) -> np.ndarray:
    """
    Downscale to MEDIAPIPE_MAX_WIDTH if wider; preserve aspect ratio.
    The original image is NOT modified — caller keeps it for Moondream.
    """
    h, w = image.shape[:2]
    if w <= MEDIAPIPE_MAX_WIDTH:
        return image
    scale   = MEDIAPIPE_MAX_WIDTH / w
    new_wh  = (MEDIAPIPE_MAX_WIDTH, int(h * scale))
    resized = cv2.resize(image, new_wh, interpolation=cv2.INTER_AREA)
    log.debug("Resized %dx%d to %dx%d for MediaPipe.", w, h, *new_wh)
    return resized


def _compute_tilt(eye_left: np.ndarray, eye_right: np.ndarray) -> tuple[float, bool]:
    """
    Derive face tilt angle from precomputed eye midpoints.

    Parameters
    ----------
    eye_left, eye_right : np.ndarray
        2-D pixel coordinates of the left and right eye centres.

    Returns
    -------
    (angle_degrees, correction_needed)
        Positive angle = right eye lower than left (image y-axis is down).
    """
    dx = float(eye_right[0] - eye_left[0])
    dy = float(eye_right[1] - eye_left[1])
    angle_deg = math.degrees(math.atan2(dy, dx))
    return angle_deg, abs(angle_deg) > TILT_CORRECTION_MIN_DEG


def _compute_yaw(
    eye_left: np.ndarray,
    eye_right: np.ndarray,
    nose_tip: np.ndarray,
) -> float:
    """
    Estimate how frontally the face is oriented (yaw / left-right rotation).

    Method: when looking straight ahead, the nose tip x-coordinate sits
    near the midpoint between the two eye centres.  As the face turns,
    the nose shifts laterally relative to that midpoint.  The offset is
    normalised by half the interpupillary distance so it is scale-invariant.

    Returns
    -------
    float
        frontal_confidence in [0.0, 1.0].
        1.0 = perfectly frontal.  Below ~0.6 = noticeably turned face.
    """
    eye_mid_x          = (eye_left[0] + eye_right[0]) / 2.0
    interpupillary     = _dist(eye_left, eye_right)
    half_ipd           = interpupillary / 2.0 + EPSILON
    normalised_offset  = abs(float(nose_tip[0]) - eye_mid_x) / half_ipd
    return float(max(0.0, 1.0 - normalised_offset))


def _rotate_landmarks(pts: dict, centre: np.ndarray, angle_rad: float) -> dict:
    """
    Rotate every cached landmark coordinate around centre by angle_rad.
    Returns a new dict; the original is not mutated.
    """
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    rotated = {}
    for idx, p in pts.items():
        d = p - centre
        rotated[idx] = np.array([
            d[0] * cos_a - d[1] * sin_a,
            d[0] * sin_a + d[1] * cos_a,
        ]) + centre
    return rotated


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between two 2-D points."""
    return float(np.linalg.norm(a - b))


def _jaw_angle(
    chin_left: np.ndarray,
    chin_bottom: np.ndarray,
    chin_right: np.ndarray,
) -> float:
    """Angle in degrees at chin_bottom between the two chin-side vectors."""
    v_l   = chin_left  - chin_bottom
    v_r   = chin_right - chin_bottom
    denom = np.linalg.norm(v_l) * np.linalg.norm(v_r) + EPSILON
    cos_a = float(np.dot(v_l, v_r) / denom)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))


def _score_shape(
    profile: tuple,
    length: float,
    forehead: float,
    jaw: float,
    angle: float,
) -> float:
    """
    Gaussian fit score [0.0, 1.0] for one shape profile.

    Measurements inside the expected range score 1.0.
    Outside the range the score falls off smoothly as:
        exp( -(overshoot / halfspan)^2 )
    This gives smooth gradients between adjacent shapes rather than
    hard cutoffs, which makes the confidence score meaningful.
    """
    l_min, l_max, f_min, f_max, j_min, j_max, a_min, a_max = profile
    total = 0.0
    for val, lo, hi in (
        (length,   l_min, l_max),
        (forehead, f_min, f_max),
        (jaw,      j_min, j_max),
        (angle,    a_min, a_max),
    ):
        mid       = (lo + hi) / 2.0
        halfspan  = (hi - lo) / 2.0 + EPSILON
        overshoot = max(0.0, abs(val - mid) - halfspan)
        total    += math.exp(-(overshoot / halfspan) ** 2)
    return total / 4.0


def _classify_with_confidence(
    forehead_ratio: float,
    jaw_ratio: float,
    length_ratio: float,
    jaw_angle: float,
) -> tuple[str, float, str]:
    """
    Score all shape profiles and return (best_label, confidence, runner_up_label).

    Confidence = (best_score - second_score) / best_score

    A confidence near 0 means two shapes score almost equally.
    runner_up_label is the actual second-best shape — never hardcoded —
    forwarded to recommendations.py so Phi-3 hedges toward the right shape.
    """
    scores = {
        shape: _score_shape(
            profile, length_ratio, forehead_ratio, jaw_ratio, jaw_angle
        )
        for shape, profile in SHAPE_PROFILES.items()
    }

    ranked      = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_shape,  best_score   = ranked[0]
    runner_up,   second_score = ranked[1]

    confidence = (
        (best_score - second_score) / best_score
        if best_score > EPSILON
        else 0.0
    )

    log.debug("Shape scores: %s", {k: round(v, 3) for k, v in scores.items()})
    return best_shape, float(confidence), runner_up


def _classify_chin(jaw_angle: float) -> str:
    if jaw_angle < CHIN_POINTED_MAX:
        return "pointed"
    if jaw_angle < CHIN_ROUNDED_MAX:
        return "rounded"
    return "square"
