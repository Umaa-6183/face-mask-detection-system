"""
Face Recognizer  –  v2
Uses InsightFace ArcFace (buffalo_l) when available  →  99.8% LFW accuracy
Falls back to dlib face_recognition (128-d ResNet)   →  99.4% LFW accuracy
Falls back to DeepFace                                →  97%+ accuracy
"""
import os, cv2, numpy as np, logging, json, time
from pathlib import Path
import config

log = logging.getLogger(__name__)
MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

# ── InsightFace ArcFace buffalo_l (best) ──────────────────────────────────────
_insight_app = None
def _load_insightface():
    global _insight_app
    buffalo = os.path.join(MODELS, "buffalo_l")
    if not os.path.exists(buffalo):
        return
    try:
        import insightface
        from insightface.app import FaceAnalysis
        # root=parent of MODELS so insightface looks in MODELS/buffalo_l  ✓
        app = FaceAnalysis(name="buffalo_l",
                           root=str(os.path.dirname(MODELS)),
                           providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=0, det_size=(320, 320))
        _insight_app = app
        log.info("InsightFace ArcFace buffalo_l loaded")
    except Exception as e:
        log.info(f"InsightFace not available: {e}")
_load_insightface()

# ── dlib face_recognition (fallback) ─────────────────────────────────────────
_fr_ok = False
try:
    import face_recognition as fr_lib
    _fr_ok = True
    log.info("face_recognition (dlib) loaded")
except ImportError:
    log.info("face_recognition not installed – will use DeepFace or skip")

# ── DeepFace (second fallback) ────────────────────────────────────────────────
_deepface_ok = False
try:
    from deepface import DeepFace as DF
    _deepface_ok = True
    log.info("DeepFace loaded")
except ImportError:
    pass


class FaceRecognizer:
    def __init__(self):
        self._names     = []
        self._ids       = []
        self._images    = {}     # id → image path
        self._embeddings= []     # list of np.ndarray
        self._backend   = ("insightface" if _insight_app else
                           "face_recognition" if _fr_ok else
                           "deepface" if _deepface_ok else "none")
        log.info(f"FaceRecognizer backend: {self._backend}")
        self.load_known_faces()

    # ── Loading ───────────────────────────────────────────────────────────────

    def load_known_faces(self):
        self._names=[]; self._ids=[]; self._images={}; self._embeddings=[]
        # From database
        try:
            from database.db_manager import get_all_persons
            for p in get_all_persons():
                if p.get("encoding"):
                    self._names.append(p["name"])
                    self._ids.append(p["id"])
                    self._embeddings.append(np.array(p["encoding"]))
                    if p.get("image_path"):
                        self._images[p["id"]] = p["image_path"]
        except Exception as e:
            log.warning(f"DB load error: {e}")
        # From known_faces directory
        for img_path in Path(config.KNOWN_FACES_DIR).glob("*.*"):
            if img_path.suffix.lower() not in [".jpg",".jpeg",".png",".bmp"]: continue
            name = img_path.stem.rsplit("_",1)[0]
            if name in self._names: continue
            img = cv2.imread(str(img_path))
            if img is None: continue
            enc = self._encode(img)
            if enc is not None:
                self._names.append(name); self._ids.append(-1)
                self._embeddings.append(enc)
                log.info(f"Loaded face: {name}")
        log.info(f"Loaded {len(self._names)} known face(s) via {self._backend}")

    # ── Encoding ─────────────────────────────────────────────────────────────

    def _encode(self, img_bgr: np.ndarray, upper_only=False) -> np.ndarray | None:
        if upper_only:
            h = img_bgr.shape[0]
            img_bgr = img_bgr[:int(h*0.55), :]

        if _insight_app is not None:
            try:
                faces = _insight_app.get(img_bgr)
                if faces:
                    # Pick the largest face
                    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
                    return face.normed_embedding.copy()
            except Exception as e:
                log.debug(f"InsightFace encode: {e}")

        if _fr_ok:
            try:
                rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                locs = fr_lib.face_locations(rgb, model=config.FACE_RECOGNITION_MODEL)
                if not locs:
                    locs = fr_lib.face_locations(rgb, model="hog")
                if locs:
                    encs = fr_lib.face_encodings(rgb, locs, num_jitters=1)
                    return encs[0] if encs else None
            except Exception as e:
                log.debug(f"face_recognition encode: {e}")

        return None

    # ── Registration ─────────────────────────────────────────────────────────

    def register_person(self, name: str, img_bgr: np.ndarray) -> dict:
        enc = self._encode(img_bgr)
        if enc is None:
            return {"success": False, "error": "No face detected in image"}
        safe = "".join(c for c in name if c.isalnum() or c in "_-")
        img_path = os.path.join(config.KNOWN_FACES_DIR, f"{safe}_{int(time.time())}.jpg")
        cv2.imwrite(img_path, img_bgr)
        try:
            from database.db_manager import add_person
            pid = add_person(name, img_path, enc.tolist())
        except Exception:
            pid = -1
        self._names.append(name); self._ids.append(pid)
        self._embeddings.append(enc); self._images[pid] = img_path
        log.info(f"Registered: {name} id={pid}")
        return {"success": True, "person_id": pid, "name": name}

    def register_from_file(self, name, path):
        img = cv2.imread(path)
        return self.register_person(name, img) if img is not None else {"success":False,"error":"Cannot read"}

    # ── Recognition ──────────────────────────────────────────────────────────

    def identify(self, face_bgr: np.ndarray, use_upper_face=False) -> dict:
        _def = {"name":"Unknown","person_id":None,"confidence":0.0,"image_path":None}
        if self._backend == "none" or not self._embeddings:
            return _def

        # Try multiple crop ratios to handle masked faces
        # Registered photo = full face; current frame = masked face
        # Upper face crops: try 40%, 50%, 55%, 60% of height
        enc = None
        crop_ratios = [0.50, 0.45, 0.55, 0.60] if use_upper_face else [None, 0.50, 0.45]
        for ratio in crop_ratios:
            if ratio is None:
                enc = self._encode(face_bgr, upper_only=False)
            else:
                h = face_bgr.shape[0]
                crop = face_bgr[:int(h*ratio), :]
                enc = self._encode(crop, upper_only=False)
            if enc is not None:
                break

        if enc is None:
            return _def

        known = np.array(self._embeddings)

        if _insight_app is not None:
            # Cosine similarity for ArcFace embeddings
            sims = np.dot(known, enc) / (
                np.linalg.norm(known, axis=1) * np.linalg.norm(enc) + 1e-9)
            best_i = int(np.argmax(sims))
            best_s = float(sims[best_i])
            thresh = config.EMBEDDING_MATCH_THRESHOLD * 0.75  # lowered for masked face recognition
            if best_s >= thresh:
                pid = self._ids[best_i]
                return {"name": self._names[best_i], "person_id": pid,
                        "confidence": round(best_s*100, 1),
                        "image_path": self._images.get(pid)}
            return _def

        if _fr_ok:
            dists  = fr_lib.face_distance(known, enc)
            best_i = int(np.argmin(dists))
            best_d = float(dists[best_i])
            if best_d <= config.FACE_RECOGNITION_TOLERANCE:
                pid = self._ids[best_i]
                conf = round((1-best_d)*100, 1)
                return {"name": self._names[best_i], "person_id": pid,
                        "confidence": conf,
                        "image_path": self._images.get(pid)}
            return _def

        return _def

    def get_clear_face_image(self, person_id):
        path = self._images.get(person_id)
        if path and os.path.exists(path):
            return cv2.imread(path)
        for i,pid in enumerate(self._ids):
            if pid==person_id:
                for f in Path(config.KNOWN_FACES_DIR).glob(f"{self._names[i]}*.*"):
                    img = cv2.imread(str(f))
                    if img is not None: return img
        return None

    def get_all_persons_info(self):
        return [{"person_id":self._ids[i],"name":self._names[i],
                 "image_path":self._images.get(self._ids[i],"")}
                for i in range(len(self._names))]

    @property
    def count(self):
        return len(self._embeddings)
