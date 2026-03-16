"""
Face Revealer  –  v6 FINAL  (clean, no artifacts)

Fixes:
  1. Removed _add_face_structure entirely – it drew blobs into glasses/wrong areas
  2. Mask detection now explicitly EXCLUDES glasses zone (top 35% of face)
  3. Simple, clean skin fill + NS inpainting only
  4. No blending artifacts – sharp boundary at edge only
"""
import cv2, numpy as np, logging, base64, os
import config

log = logging.getLogger(__name__)
MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
_ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")


class FaceRevealer:
    def __init__(self, recognizer=None):
        self.recognizer = recognizer

    def reveal(self, face_img_bgr, track_id, person_id=None, compliance_pct=0):
        if face_img_bgr is None or face_img_bgr.size == 0:
            return {"success": False, "error": "Invalid face image"}

        face = cv2.resize(face_img_bgr, (320, 400))
        original_b64 = self._to_b64(face)
        revealed = None; name = "Unknown"; confidence = 0.0; method = "unknown"

        # Step 1: Database match → show stored clear photo
        if self.recognizer and self.recognizer.count > 0:
            res = self.recognizer.identify(face, use_upper_face=True)
            if res["name"] != "Unknown" and res["confidence"] > 25:
                name, confidence = res["name"], res["confidence"]
                method = "database"
                stored = self.recognizer.get_clear_face_image(res["person_id"])
                if stored is not None:
                    revealed = cv2.resize(stored, (320, 400))

        # Step 2: Reconstruct lower face
        if revealed is None:
            if _ANTHROPIC_API_KEY:
                try:
                    revealed = self._ai_reconstruct(face)
                    method = "ai_reconstruction"
                except Exception as e:
                    log.debug(f"AI failed: {e}")
            if revealed is None:
                revealed = self._reconstruct(face)
                method = "reconstruction"

        if revealed is None:
            revealed = face.copy(); method = "no_reveal"

        sbs = self._side_by_side(face, revealed, name, confidence, method)
        return {
            "success":          True,
            "original_b64":     original_b64,
            "revealed_b64":     self._to_b64(revealed),
            "side_by_side_b64": self._to_b64(sbs),
            "name":             name,
            "confidence":       float(confidence),
            "method":           method,
            "track_id":         int(track_id) if track_id is not None else -1,
        }

    # ── AI reconstruction ────────────────────────────────────────────────────

    def _ai_reconstruct(self, face_bgr):
        import urllib.request, json
        _, buf = cv2.imencode(".jpg", face_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        payload = json.dumps({
            "model": "claude-opus-4-5", "max_tokens": 150,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64",
                 "media_type": "image/jpeg",
                 "data": base64.b64encode(buf).decode()}},
                {"type": "text", "text":
                 'Face with mask. Reply ONLY valid JSON (no markdown): '
                 '{"skin_tone":"light/medium/tan/dark/very_dark"}'}
            ]}]
        }).encode()
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages", data=payload,
            headers={"Content-Type": "application/json",
                     "x-api-key": _ANTHROPIC_API_KEY,
                     "anthropic-version": "2023-06-01"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read())
        text = data["content"][0]["text"].strip()
        # Strip markdown fences if present
        text = text.strip('`').replace('json', '').strip()
        hint = json.loads(text)
        return self._reconstruct(face_bgr, ai_hint=hint)

    # ── Core reconstruction (clean, no blobs) ────────────────────────────────

    def _reconstruct(self, face_bgr, ai_hint=None):
        h, w = face_bgr.shape[:2]

        # A. Get skin colour from forehead (top 5–18% of face only)
        forehead = face_bgr[int(h*0.05):int(h*0.18), int(w*0.18):int(w*0.82)]
        skin_color, skin_std = self._sample_forehead(forehead, ai_hint)

        # B. Detect the mask region (strictly lower face only)
        mask_bin = self._detect_mask(face_bgr, h, w, skin_color)
        if mask_bin is None or mask_bin.sum() < 300:
            return face_bgr.copy()

        # C. Fill mask region with clean skin tone
        filled = self._skin_fill(face_bgr, mask_bin, skin_color, skin_std)

        # D. NS inpainting for structural coherence at boundary
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_dilated = cv2.dilate(mask_bin, k, iterations=2)
        inpainted = cv2.inpaint(filled, mask_dilated, 15, cv2.INPAINT_NS)

        # E. Blend: original outside mask, inpainted inside, smooth 10px edge
        result = self._blend(face_bgr, inpainted, mask_bin, feather=10)

        # F. Gentle sharpening on reconstructed area only
        return self._sharpen(result, mask_bin)

    def _sample_forehead(self, forehead_bgr, ai_hint=None):
        """Sample skin colour from forehead pixels only."""
        if forehead_bgr is None or forehead_bgr.size == 0:
            return np.array([130., 155., 185.]), np.array([12., 10., 10.])

        flat = forehead_bgr.reshape(-1, 3).astype(np.float32)
        b    = flat.mean(axis=1)  # per-pixel brightness

        # Adaptive: keep middle 60% brightness range (skip shadows & highlights)
        low  = np.percentile(b, 20)
        high = np.percentile(b, 80)
        valid = flat[(b >= low) & (b <= high)]
        if len(valid) < 5:
            valid = flat

        mean_c = valid.mean(axis=0)
        std_c  = valid.std(axis=0).clip(5, 30)

        # Optional AI colour adjustment
        if ai_hint:
            tone = str(ai_hint.get("skin_tone", "")).lower()
            deltas = {"light":[+14,+11,+9], "fair":[+14,+11,+9],
                      "medium":[0,0,0], "tan":[-7,-5,-4],
                      "dark":[-18,-15,-12], "very_dark":[-32,-27,-22]}
            for key, d in deltas.items():
                if key in tone:
                    mean_c = np.clip(mean_c + np.array(d), 10, 245)
                    break

        return mean_c, std_c

    def _detect_mask(self, face_bgr, h, w, skin_color):
        """
        Detect mask region.
        KEY FIX: only considers pixels below 35% of face height.
        This excludes glasses (which are at ~20-38%) from the mask region.
        """
        MASK_START_PCT = 0.38  # mask starts below 38% of face
        MASK_END_PCT   = 0.92  # stops before shirt/collar

        # Method 1: non-skin pixels
        ycrcb    = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2YCrCb)
        skin     = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        non_skin = cv2.bitwise_not(skin)

        m1 = np.zeros((h, w), dtype=np.uint8)
        m1[int(h * MASK_START_PCT):, :] = non_skin[int(h * MASK_START_PCT):, :]

        # Method 2: colour deviation from forehead skin
        diff = np.abs(face_bgr.astype(np.float32) - skin_color).mean(axis=2)
        m2_full = (diff > 32).astype(np.uint8) * 255
        m2 = np.zeros((h, w), dtype=np.uint8)
        m2[int(h * MASK_START_PCT):, :] = m2_full[int(h * MASK_START_PCT):, :]

        combined = cv2.bitwise_or(m1, m2)

        # Cleanup
        kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kc)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  ko)

        # Hard cap: never touch top 38% (forehead+eyes+glasses) or bottom 8% (shirt)
        combined[:int(h * MASK_START_PCT), :] = 0
        combined[int(h * MASK_END_PCT):, :]   = 0

        # Fallback if detection failed
        if combined.sum() < h * w * 0.03 * 255:
            combined = np.zeros((h, w), dtype=np.uint8)
            combined[int(h*0.40):int(h*0.90), int(w*0.10):int(w*0.90)] = 255

        return combined

    def _skin_fill(self, face_bgr, mask_bin, skin_color, skin_std):
        """Fill the mask region with natural skin tone (no blobs, no ovals)."""
        filled = face_bgr.copy().astype(np.float32)
        ys, xs = np.where(mask_bin > 0)
        if len(ys) == 0:
            return face_bgr.copy()

        n      = len(ys)
        y_min  = float(ys.min())
        y_max  = float(ys.max())
        y_norm = (ys - y_min) / max(y_max - y_min, 1.0)  # 0=top, 1=bottom

        # Small random variation so fill looks natural, not plastic
        noise = np.random.normal(0, 1, (n, 3)) * skin_std * 0.30

        for c in range(3):
            # Very subtle gradient: slightly lighter at top, slightly darker at bottom
            gradient = 1.0 - y_norm * 0.06
            filled[ys, xs, c] = np.clip(skin_color[c] * gradient + noise[:, c], 10, 245)

        return filled.astype(np.uint8)

    def _blend(self, original, inpainted, mask, feather=10):
        """
        Outside mask  → original pixel exactly (no change)
        Inside mask   → inpainted pixel
        Edge (feather px) → smooth transition
        """
        k        = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (feather*2+1, feather*2+1))
        interior = cv2.erode(mask, k, iterations=1)
        edge     = cv2.bitwise_and(mask, cv2.bitwise_not(interior))

        edge_alpha = cv2.GaussianBlur(edge.astype(float)/255, (feather*2+1, feather*2+1), 0)
        alpha      = np.clip(interior.astype(float)/255 + edge_alpha, 0, 1)
        a3         = np.stack([alpha]*3, axis=2)

        result = original.astype(float)*(1-a3) + inpainted.astype(float)*a3
        return np.clip(result, 0, 255).astype(np.uint8)

    def _sharpen(self, img, mask):
        """Gentle unsharp mask on reconstructed area only."""
        blur  = cv2.GaussianBlur(img, (0, 0), 1.0)
        sharp = np.clip(cv2.addWeighted(img, 1.5, blur, -0.5, 0), 0, 255).astype(np.uint8)
        m3    = np.stack([mask.astype(float)/255]*3, axis=2)
        return np.clip(img.astype(float)*(1-m3) + sharp.astype(float)*m3, 0, 255).astype(np.uint8)

    # ── Side-by-side ──────────────────────────────────────────────────────────

    def _side_by_side(self, masked, revealed, name, confidence, method):
        TH, TW = 400, 320
        m = cv2.resize(masked,  (TW, TH))
        r = cv2.resize(revealed,(TW, TH))
        hdr, ftr, gap, mg = 58, 72, 22, 18
        cw = TW*2 + gap + mg*2
        ch = hdr + TH + ftr
        canvas = np.ones((ch, cw, 3), dtype=np.uint8) * 14

        cv2.putText(canvas, "FACE  REVEAL  ANALYSIS",
                    (cw//2-120, 36), cv2.FONT_HERSHEY_DUPLEX, 0.70, (0,210,255), 1, cv2.LINE_AA)

        lx, ly = mg, hdr
        canvas[ly:ly+TH, lx:lx+TW] = m
        cv2.rectangle(canvas, (lx-2,ly-2), (lx+TW+1,ly+TH+1), (80,80,80), 2)
        cv2.putText(canvas, "MASKED FACE", (lx+TW//2-52, ly+TH+22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150,150,150), 1)

        mid_y = hdr + TH//2
        cv2.arrowedLine(canvas, (lx+TW+2, mid_y), (lx+TW+gap-2, mid_y),
                        (0,210,255), 2, tipLength=0.4)

        rx = lx + TW + gap
        canvas[ly:ly+TH, rx:rx+TW] = r
        bc = (0,210,0) if name != "Unknown" else (0,140,255)
        cv2.rectangle(canvas, (rx-2,ly-2), (rx+TW+1,ly+TH+1), bc, 2)

        lbl = f"IDENTIFIED: {name.upper()}" if name != "Unknown" else "UNKNOWN PERSON"
        (lw,_),_ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        cv2.putText(canvas, lbl, (rx+TW//2-lw//2, ly+TH+22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, bc, 1, cv2.LINE_AA)
        if name != "Unknown":
            cv2.putText(canvas, f"Conf: {confidence:.1f}%",
                        (rx+TW//2-40, ly+TH+42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (170,170,170), 1)

        meth = f"Method: {method.replace('_',' ').title()}"
        (mw,_),_ = cv2.getTextSize(meth, cv2.FONT_HERSHEY_SIMPLEX, 0.37, 1)
        cv2.putText(canvas, meth, (cw//2-mw//2, ch-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.37, (80,80,80), 1)
        return canvas

    @staticmethod
    def _to_b64(img):
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return base64.b64encode(buf).decode()
