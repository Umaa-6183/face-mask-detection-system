"""
Mask Compliance Analyzer  –  v3  FIXED
Key fixes:
  1. Band layout recalibrated: nose_bridge is above nose-tip, glasses affect nose-bridge
  2. Chin band capped at 95% to avoid shirt/collar skin noise
  3. Reference forehead sample capped to avoid glasses interference
  4. Threshold tuned: full black mask now scores 90-100%
  5. YOLO class override applied in face_detector.py (not here)
"""
import cv2
import numpy as np
import logging
import os

log = logging.getLogger(__name__)

# ── MediaPipe FaceLandmarker (new Tasks API, best accuracy) ──────────────────
_mp_landmarker = None
_MP_MODEL = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models", "face_landmarker.task"
)

def _load_mp_landmarker():
    global _mp_landmarker
    if not os.path.exists(_MP_MODEL):
        return
    try:
        from mediapipe.tasks.python import vision, BaseOptions
        from mediapipe.tasks.python.vision import (
            FaceLandmarker, FaceLandmarkerOptions, RunningMode)
        opts = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MP_MODEL),
            running_mode=RunningMode.IMAGE,
            num_faces=10,
            min_face_detection_confidence=0.40,
            min_face_presence_score=0.40,
        )
        _mp_landmarker = FaceLandmarker.create_from_options(opts)
        log.info("FaceLandmarker loaded for mask analysis")
    except Exception as e:
        log.info(f"FaceLandmarker not available: {e}")

_load_mp_landmarker()

# ── YCrCb skin constants ──────────────────────────────────────────────────────
_YCRCB_LO = np.array([0,   133, 77],  dtype=np.uint8)
_YCRCB_HI = np.array([255, 173, 127], dtype=np.uint8)
_HSV_LO1  = np.array([0,  20, 50],   dtype=np.uint8)
_HSV_HI1  = np.array([25, 255, 255], dtype=np.uint8)
_HSV_LO2  = np.array([160, 20, 50],  dtype=np.uint8)
_HSV_HI2  = np.array([180, 255, 255],dtype=np.uint8)


def _skin_fraction(bgr: np.ndarray) -> float:
    if bgr is None or bgr.size == 0:
        return 0.0
    m1 = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb), _YCRCB_LO, _YCRCB_HI)
    m2 = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV),   _HSV_LO1,  _HSV_HI1)
    m3 = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV),   _HSV_LO2,  _HSV_HI2)
    combined = cv2.bitwise_or(m1, cv2.bitwise_or(m2, m3))
    return float(combined.sum() // 255) / max(bgr.shape[0] * bgr.shape[1], 1)


class MaskAnalyzer:
    def __init__(self):
        pass  # _mp_landmarker loaded at module level

    def analyze(self, frame_rgb: np.ndarray, face_bbox) -> dict:
        x1, y1, x2, y2 = [int(v) for v in face_bbox]
        fh, fw = frame_rgb.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)

        if (x2 - x1) < 20 or (y2 - y1) < 20:
            return self._default()

        face_bgr = cv2.cvtColor(frame_rgb[y1:y2, x1:x2], cv2.COLOR_RGB2BGR)
        face_rgb = frame_rgb[y1:y2, x1:x2]

        # Try MediaPipe FaceLandmarker first (most accurate)
        if _mp_landmarker is not None:
            try:
                result = self._analyze_mediapipe(frame_rgb, face_bgr, x1, y1, x2, y2)
                if result is not None:
                    return result
            except Exception as e:
                log.debug(f"Landmarker analysis error: {e}")

        return self._analyze_skin_bands(face_bgr, face_rgb)

    # ── Band-based analysis (primary offline method) ───────────────────────────

    def _analyze_skin_bands(self, face_bgr: np.ndarray, face_rgb: np.ndarray) -> dict:
        """
        Divide face into bands and compare skin fraction vs forehead reference.

        FIXED band positions:
          0–18%   → forehead (skin reference, avoid hairline)
          18–38%  → upper nose bridge / brow (above glasses/mask)
          38–60%  → nose tip + upper lip (where mask typically starts)
          55–80%  → mouth / lower lip (inside mask)
          75–95%  → chin (cap at 95% to avoid shirt collar)
        """
        h, w = face_bgr.shape[:2]
        if h < 20 or w < 20:
            return self._default()

        def band(t, b):
            y0, y1_ = int(h * t), int(h * b)
            return face_bgr[y0:y1_, :] if y1_ > y0 and y0 < h else None

        # ── Reference: forehead skin (avoid top 5% hairline, bottom 18% eyebrows) ──
        forehead = band(0.05, 0.18)
        ref_sf   = _skin_fraction(forehead) if forehead is not None else 0.0
        if ref_sf < 0.08:
            # Forehead not visible or bad image – use conservative reference
            ref_sf = 0.55

        # ── Coverage bands ────────────────────────────────────────────────────
        sf_nose_br  = _skin_fraction(band(0.20, 0.40))   # nose bridge
        sf_nose_tip = _skin_fraction(band(0.38, 0.58))   # nose tip
        sf_mouth    = _skin_fraction(band(0.55, 0.78))   # mouth
        sf_chin     = _skin_fraction(band(0.75, 0.95))   # chin (stop at 95%!)

        # ── Coverage decision: region is covered if skin < threshold * ref ────
        # T=0.58 means: if region has < 58% of forehead skin → covered by mask
        T = 0.58

        covers_nb  = (sf_nose_br  / ref_sf) < T
        covers_nt  = (sf_nose_tip / ref_sf) < T
        covers_m   = (sf_mouth    / ref_sf) < T
        covers_c   = (sf_chin     / ref_sf) < T

        covers_nose  = covers_nb or covers_nt
        covers_mouth = covers_m

        # ── Score ─────────────────────────────────────────────────────────────
        # Weights: nose_bridge=25, nose_tip=25, mouth=35, chin=15
        score = 0
        if covers_nb: score += 25
        if covers_nt: score += 25
        if covers_m:  score += 35
        if covers_c:  score += 15

        has_mask = score >= 25
        status   = self._score_to_status(score, covers_nose, covers_mouth, has_mask)

        return {
            "compliance_pct": float(score),
            "status":         status,
            "covers_nose":    bool(covers_nose),
            "covers_mouth":   bool(covers_mouth),
            "covers_chin":    bool(covers_c),
            "has_mask":       bool(has_mask),
            "landmarks":      {},
            "face_img":       face_rgb,
            "_debug": {
                "ref_sf": round(ref_sf, 3),
                "sf_nose_br": round(sf_nose_br, 3),
                "sf_nose_tip": round(sf_nose_tip, 3),
                "sf_mouth": round(sf_mouth, 3),
                "sf_chin": round(sf_chin, 3),
            }
        }

    # ── MediaPipe FaceLandmarker analysis ─────────────────────────────────────

    def _analyze_mediapipe(self, frame_rgb, face_bgr, x1, y1, x2, y2):
        import mediapipe as mp
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = _mp_landmarker.detect(mp_img)
        if not result.face_landmarks:
            return None

        fh_f, fw_f = frame_rgb.shape[:2]
        fh, fw = face_bgr.shape[:2]

        # Pick the face closest to our bbox
        cx_ref = (x1 + x2) / 2 / fw_f
        cy_ref = (y1 + y2) / 2 / fh_f
        best, best_d = None, 1e9
        for lms in result.face_landmarks:
            cx = np.mean([p.x for p in lms])
            cy = np.mean([p.y for p in lms])
            d  = (cx - cx_ref)**2 + (cy - cy_ref)**2
            if d < best_d:
                best_d, best = d, lms
        if best is None:
            return None

        # Reference: forehead landmark pixels
        forehead_ids = [10, 338, 297, 332, 284]
        ref_colors   = []
        for idx in forehead_ids:
            p = best[idx]
            px_ = int(p.x * fw_f) - x1
            py_ = int(p.y * fh_f) - y1
            if 0 < px_ < fw and 0 < py_ < fh:
                patch = face_bgr[max(0,py_-3):py_+4, max(0,px_-3):px_+4]
                if patch.size > 0:
                    ref_colors.append(patch.mean(axis=(0,1)))
        if not ref_colors:
            return None
        ref = np.mean(ref_colors, axis=0)

        def diff(ids):
            diffs = []
            for idx in ids:
                p = best[idx]
                px_ = int(p.x * fw_f) - x1
                py_ = int(p.y * fh_f) - y1
                if 0 < px_ < fw and 0 < py_ < fh:
                    patch = face_bgr[max(0,py_-3):py_+4, max(0,px_-3):px_+4]
                    if patch.size > 0:
                        diffs.append(float(np.linalg.norm(patch.mean(axis=(0,1)) - ref)))
            return float(np.mean(diffs)) if diffs else 0.0

        T = 30.0
        d_nb = diff([6, 197, 195, 5])
        d_nt = diff([4, 1, 19, 94])
        d_m  = diff([61, 185, 40, 0, 267, 291, 146, 17, 308])
        d_c  = diff([152, 377, 378, 379])

        covers_nb  = d_nb > T
        covers_nt  = d_nt > T
        covers_m   = d_m  > T
        covers_c   = d_c  > (T * 0.80)

        covers_nose  = covers_nb or covers_nt
        covers_mouth = covers_m

        score = 0
        if covers_nb: score += 25
        if covers_nt: score += 25
        if covers_m:  score += 35
        if covers_c:  score += 15

        has_mask = score >= 25
        face_rgb_crop = frame_rgb[y1:y2, x1:x2]
        return {
            "compliance_pct": float(score),
            "status":         self._score_to_status(score, covers_nose, covers_mouth, has_mask),
            "covers_nose":    bool(covers_nose),
            "covers_mouth":   bool(covers_mouth),
            "covers_chin":    bool(covers_c),
            "has_mask":       bool(has_mask),
            "landmarks":      {},
            "face_img":       face_rgb_crop,
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _score_to_status(score, covers_nose, covers_mouth, has_mask):
        if not has_mask or score == 0:
            return "without_mask"
        # Standard surgical mask covers nose-tip + mouth + chin = 75%
        # Nose BRIDGE may still be visible above mask - that is still proper wear
        if score >= 75:
            return "with_mask"
        if covers_nose and covers_mouth:
            return "with_mask"
        # Mouth covered, nose-bridge only partially visible (50-74%)
        if covers_mouth and score >= 50:
            return "with_mask"
        if covers_mouth and not covers_nose:
            return "mask_incorrect"
        if covers_nose and not covers_mouth:
            return "mask_incorrect"
        return "mask_incorrect"

    @staticmethod
    def _default():
        return {
            "compliance_pct": 0.0, "status": "without_mask",
            "covers_nose": False, "covers_mouth": False,
            "covers_chin": False, "has_mask": False,
            "landmarks": {}, "face_img": None,
        }

    def close(self):
        global _mp_landmarker
        if _mp_landmarker:
            try:
                _mp_landmarker.close()
            except Exception:
                pass
            _mp_landmarker = None
