"""
Face Detector  –  v6 FINAL
Two-pass strategy:
  Pass 1: YOLO face-mask (location + class)
  Pass 2: BlazeFace for faces YOLO missed
  Fallback: SkinBlob → Haar → Eye-based

Compliance formula (fixed):
  with_mask + skin>=75% → 100% 
  with_mask + skin>=50% → max(skin, 75)
  with_mask + skin<50%  → skin score (don't over-boost poorly worn masks)
"""
import cv2, numpy as np, logging, os
from .tracker import Sort
from .mask_analyzer import MaskAnalyzer
import config

log = logging.getLogger(__name__)
MODELS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

# ── BlazeFace ─────────────────────────────────────────────────────────────────
_mp_det = None
def _load_mp():
    global _mp_det
    model = os.path.join(MODELS, "blaze_face_short_range.tflite")
    if not os.path.exists(model): return
    try:
        from mediapipe.tasks.python import vision, BaseOptions
        from mediapipe.tasks.python.vision import FaceDetector as MpFD, FaceDetectorOptions, RunningMode
        _mp_det = MpFD.create_from_options(FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=model),
            running_mode=RunningMode.IMAGE, min_detection_confidence=0.50))
        log.info("BlazeFace loaded")
    except Exception as e:
        log.info(f"BlazeFace unavailable: {e}")
_load_mp()

# ── YOLO face-mask ────────────────────────────────────────────────────────────
_yolo = None
_YOLO_CLASSES = {0: "with_mask", 1: "without_mask", 2: "mask_weared_incorrect"}
_is_face_mask_model = False

def _build_class_map(model):
    try:
        mapping = {}
        for idx, name in model.names.items():
            n = str(name).lower().replace(" ","_").replace("-","_")
            if any(k in n for k in ["with_mask","mask_on","wearing","masked","has_mask"]):
                mapping[int(idx)] = "with_mask"
            elif any(k in n for k in ["without","no_mask","not_wearing","unmasked"]):
                mapping[int(idx)] = "without_mask"
            elif any(k in n for k in ["incorrect","improper","weared_incorrect","partial"]):
                mapping[int(idx)] = "mask_weared_incorrect"
            elif "mask" in n:
                mapping[int(idx)] = "with_mask"
            else:
                mapping[int(idx)] = "without_mask"
        log.info(f"YOLO class map: {model.names} → {mapping}")
        return mapping
    except Exception:
        return _YOLO_CLASSES

def _load_yolo():
    global _yolo, _YOLO_CLASSES, _is_face_mask_model
    path = os.path.join(MODELS, "yolov8n_face_mask.pt")
    if not os.path.exists(path):
        try:
            from ultralytics import YOLO
            _yolo = YOLO("yolov8n.pt")
            log.info("YOLOv8n generic loaded")
        except Exception:
            log.info("YOLOv8 not available")
        return
    try:
        from ultralytics import YOLO
        _yolo = YOLO(path)
        _YOLO_CLASSES = _build_class_map(_yolo)
        _is_face_mask_model = True
        log.info(f"YOLOv8n-face-mask loaded: {path}")
    except Exception as e:
        log.info(f"YOLOv8 load error: {e}")
_load_yolo()

# ── Haar ──────────────────────────────────────────────────────────────────────
_h_default = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
_h_alt2    = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml")
_h_eye     = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml")

# ── Skin helpers ──────────────────────────────────────────────────────────────
_YCRCB_LO = np.array([0,133,77],  dtype=np.uint8)
_YCRCB_HI = np.array([255,173,127],dtype=np.uint8)
_HSV_LO1  = np.array([0, 20,50],  dtype=np.uint8)
_HSV_HI1  = np.array([25,255,255],dtype=np.uint8)
_HSV_LO2  = np.array([160,20,50], dtype=np.uint8)
_HSV_HI2  = np.array([180,255,255],dtype=np.uint8)

def _skin_mask(bgr):
    m1 = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb), _YCRCB_LO, _YCRCB_HI)
    m2 = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV),   _HSV_LO1,  _HSV_HI1)
    m3 = cv2.inRange(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV),   _HSV_LO2,  _HSV_HI2)
    return cv2.bitwise_or(m1, cv2.bitwise_or(m2, m3))

def _skin_frac(bgr, x1,y1,x2,y2):
    roi = bgr[y1:y2, x1:x2]
    if roi.size == 0: return 0.0
    return float(_skin_mask(roi).sum()//255) / max(roi.shape[0]*roi.shape[1], 1)

def _iou(a,b):
    ix1,iy1=max(a[0],b[0]),max(a[1],b[1])
    ix2,iy2=min(a[2],b[2]),min(a[3],b[3])
    inter=max(0,ix2-ix1)*max(0,iy2-iy1)
    return inter / max((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter, 1)

def _nms(boxes, thresh=0.45):
    if not boxes: return []
    boxes = sorted(boxes, key=lambda b: b[4], reverse=True)
    keep=[]; used=[False]*len(boxes)
    for i in range(len(boxes)):
        if used[i]: continue
        keep.append(boxes[i])
        for j in range(i+1,len(boxes)):
            if not used[j] and _iou(boxes[i][:4], boxes[j][:4]) > thresh:
                used[j] = True
    return keep

def _pad(x1,y1,x2,y2,fw,fh,px=0.10,py=0.15):
    pw=int((x2-x1)*px); ph=int((y2-y1)*py)
    return max(0,x1-pw),max(0,y1-ph),min(fw,x2+pw),min(fh,y2+ph)


class FaceDetector:
    def __init__(self):
        self.mask_analyzer = MaskAnalyzer()
        self.tracker = Sort(max_age=config.MAX_DISAPPEARED, min_hits=2,
                            iou_threshold=config.IOU_THRESHOLD)
        self._frame_count = 0
        log.info(f"FaceDetector | BlazeFace={'YES' if _mp_det else 'NO'} "
                 f"| YOLO={'YES' if _yolo else 'NO'} "
                 f"| FaceMaskModel={_is_face_mask_model} | Haar=YES")

    def detect(self, frame_bgr: np.ndarray, run_tracking=True) -> list:
        self._frame_count += 1
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w = frame_bgr.shape[:2]

        raw = self._detect_faces(frame_bgr, frame_rgb, h, w)
        if not raw:
            if run_tracking:
                self.tracker.update(np.empty((0,5)))
            return []

        detections, trk_in = [], []
        for (x1,y1,x2,y2,conf,yolo_cls) in raw:
            analysis = self.mask_analyzer.analyze(frame_rgb, (x1,y1,x2,y2))
            skin_score = float(analysis.get("compliance_pct", 0))

            # ── YOLO class override (smarter formula) ─────────────────────────
            if yolo_cls is not None and yolo_cls in _YOLO_CLASSES:
                yolo_status = _YOLO_CLASSES[yolo_cls]

                if yolo_status == "with_mask":
                    # NEW FORMULA: skin score drives result, YOLO validates
                    # Full coverage (nose+mouth+chin) = skin score ≥ 75
                    # Proper but partial nose visible = skin score 50-74
                    # Half-worn/chin-only = skin score < 50 → don't over-boost
                    if skin_score >= 75:
                        final_score = 100.0          # full mask confirmed by YOLO
                    elif skin_score >= 50:
                        final_score = max(skin_score, 75.0)  # proper mask, partial coverage
                    else:
                        # Skin says <50% → mask worn incorrectly despite YOLO "with_mask"
                        # Give mild boost but keep below "full compliance" threshold
                        final_score = min(skin_score * 1.2, 65.0)
                    analysis["compliance_pct"] = final_score
                    analysis["has_mask"]     = True
                    analysis["status"]       = "with_mask" if final_score >= 50 else "mask_incorrect"
                    analysis["covers_nose"]  = skin_score >= 50
                    analysis["covers_mouth"] = True

                elif yolo_status == "without_mask":
                    analysis["compliance_pct"] = 0.0
                    analysis["has_mask"]     = False
                    analysis["status"]       = "without_mask"
                    analysis["covers_nose"]  = False
                    analysis["covers_mouth"] = False

                elif yolo_status == "mask_weared_incorrect":
                    # Cap at 49 to ensure alarm triggers
                    capped = min(max(skin_score, 25.0), 49.0)
                    analysis["compliance_pct"] = capped
                    analysis["has_mask"]     = True
                    analysis["status"]       = "mask_incorrect"

            det = {
                "bbox":          (x1,y1,x2,y2),
                "face_bbox":     (x1,y1,x2,y2),
                "confidence":    float(conf),
                "compliance_pct": float(analysis["compliance_pct"]),
                "status":        str(analysis["status"]),
                "has_mask":      bool(analysis["has_mask"]),
                "covers_nose":   bool(analysis["covers_nose"]),
                "covers_mouth":  bool(analysis["covers_mouth"]),
                "covers_chin":   bool(analysis.get("covers_chin", False)),
                "landmarks":     analysis.get("landmarks", {}),
                "face_img":      analysis.get("face_img"),
                "track_id":      -1,
                "person_label":  "Unknown",
                "person_id":     None,
                "yolo_class":    yolo_cls,
            }
            detections.append(det)
            trk_in.append([float(x1),float(y1),float(x2),float(y2),float(conf)])

        if run_tracking and trk_in:
            tracked = self.tracker.update(np.array(trk_in, dtype=float))
            for trk in tracked:
                tx1,ty1,tx2,ty2,tid = trk
                best_iou, best_i = 0.0, -1
                for i, det in enumerate(detections):
                    v = _iou(det["bbox"], (tx1,ty1,tx2,ty2))
                    if v > best_iou: best_iou,best_i = v,i
                if best_i >= 0 and best_iou > 0.15:
                    detections[best_i]["track_id"] = int(tid)

        fb = 1000
        for det in detections:
            if det["track_id"] == -1:
                det["track_id"] = fb; fb += 1
        return detections

    # ── Two-pass detection ────────────────────────────────────────────────────

    def _detect_faces(self, bgr, rgb, h, w):
        yolo_boxes = []
        mp_boxes   = []

        # Pass 1a: YOLO face-mask (best for mask classification)
        if _yolo is not None and _is_face_mask_model:
            try:
                res = _yolo(bgr, conf=0.38, iou=0.45, verbose=False)[0]
                for r in res.boxes:
                    cls = int(r.cls[0])
                    bx  = r.xyxy[0].cpu().numpy().astype(int)
                    x1,y1,x2,y2 = bx
                    bx2 = _pad(x1,y1,x2,y2,w,h)
                    if (bx2[2]-bx2[0]) >= config.FACE_MIN_SIZE:
                        yolo_boxes.append([*bx2, float(r.conf[0]), cls])
            except Exception as e:
                log.debug(f"YOLO: {e}")

        # Pass 1b: BlazeFace (better face localisation)
        if _mp_det is not None:
            try:
                import mediapipe as mp
                res = _mp_det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                for det in (res.detections or []):
                    bb   = det.bounding_box
                    x1,y1 = bb.origin_x, bb.origin_y
                    x2,y2 = x1+bb.width, y1+bb.height
                    conf  = det.categories[0].score if det.categories else 0.9
                    bx    = _pad(x1,y1,x2,y2,w,h)
                    if (bx[2]-bx[0]) >= config.FACE_MIN_SIZE:
                        mp_boxes.append([*bx, float(conf)])
            except Exception as e:
                log.debug(f"BlazeFace: {e}")

        # Pass 2: Merge - match BlazeFace faces to YOLO classifications
        final = list(yolo_boxes)
        for mpb in mp_boxes:
            covered = any(_iou(mpb[:4], yb[:4]) > 0.30 for yb in yolo_boxes)
            if covered:
                continue
            # BlazeFace found a face YOLO missed → classify with YOLO crop
            if _yolo is not None and _is_face_mask_model:
                try:
                    x1,y1,x2,y2 = [int(v) for v in mpb[:4]]
                    x1,y1 = max(0,x1),max(0,y1); x2,y2 = min(w,x2),min(h,y2)
                    if x2>x1 and y2>y1:
                        cr = _yolo(bgr[y1:y2,x1:x2], conf=0.25, verbose=False)[0]
                        if len(cr.boxes):
                            best = max(cr.boxes, key=lambda r: float(r.conf[0]))
                            final.append([*mpb[:4], float(best.conf[0])*mpb[4], int(best.cls[0])])
                            continue
                except Exception:
                    pass
            final.append([*mpb[:4], mpb[4], None])

        # Fallbacks
        if not final:
            for b in self._skin_blob(bgr,h,w): final.append([*b[:4],b[4],None])
        if not final:
            for b in self._haar(bgr,h,w):      final.append([*b[:4],b[4],None])
        if not final:
            for b in self._eye_detect(bgr,h,w): final.append([*b[:4],b[4],None])

        return _nms(final, 0.45)

    def _skin_blob(self, bgr, h, w):
        mask = _skin_mask(bgr)
        k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k2)
        cnts,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fa = h * w
        boxes = []
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            if area < fa*0.012 or area > fa*0.80: continue
            x,y,bw,bh = cv2.boundingRect(cnt)
            if bw/max(bh,1) < 0.35 or bw/max(bh,1) > 2.2: continue
            if y > h*0.90: continue
            if _skin_frac(bgr,x,y,x+bw,y+bh) < 0.12: continue
            px=int(bw*0.18); pyt=int(bh*0.30); pyb=int(bh*0.20)
            x1=max(0,x-px); y1=max(0,y-pyt); x2=min(w,x+bw+px); y2=min(h,y+bh+pyb)
            if (x2-x1)<60 or (y2-y1)<60: continue
            boxes.append([x1,y1,x2,y2,min(0.88,0.50+_skin_frac(bgr,x,y,x+bw,y+bh))])
        boxes.sort(key=lambda b:(b[2]-b[0])*(b[3]-b[1]),reverse=True)
        return boxes[:8]

    def _haar(self, bgr, h, w):
        gray   = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        min_sz = max(config.FACE_MIN_SIZE, int(min(h,w)*0.08))
        boxes  = []
        for cas,sc,nb in [(_h_default,1.05,6),(_h_alt2,1.05,5)]:
            if cas.empty(): continue
            try:
                faces = cas.detectMultiScale(gray,sc,nb,minSize=(min_sz,min_sz))
                for (x,y,fw,fh) in (faces if len(faces) else []):
                    if fw/max(fh,1)<0.5 or fw/max(fh,1)>1.8: continue
                    if _skin_frac(bgr,x,y,x+fw,y+fh)<0.10: continue
                    bx=_pad(x,y,x+fw,y+fh,w,h)
                    if (bx[2]-bx[0])>=config.FACE_MIN_SIZE:
                        boxes.append([*bx,0.70])
            except Exception: pass
            if boxes: break
        return boxes

    def _eye_detect(self, bgr, h, w):
        if _h_eye.empty(): return []
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        try: eyes = _h_eye.detectMultiScale(gray,1.05,5,minSize=(20,20))
        except Exception: return []
        if len(eyes)==0: return []
        boxes=[]; used=[False]*len(eyes)
        for i,(ex1,ey1,ew1,eh1) in enumerate(eyes):
            if used[i]: continue
            pair=[(ex1,ey1,ew1,eh1)]
            for j,(ex2,ey2,ew2,eh2) in enumerate(eyes):
                if i==j or used[j]: continue
                if abs(ey1-ey2)<eh1*1.5: pair.append((ex2,ey2,ew2,eh2)); used[j]=True; break
            used[i]=True
            ax1=min(e[0] for e in pair); ay1=min(e[1] for e in pair)
            ax2=max(e[0]+e[2] for e in pair)
            ew=ax2-ax1; face_w=max(ew*2.2,60); face_h=face_w*1.35
            cx=(ax1+ax2)//2; cy=ay1+eh1//2
            x1=int(max(0,cx-face_w/2)); y1=int(max(0,cy-face_h*0.35))
            x2=int(min(w,cx+face_w/2)); y2=int(min(h,y1+face_h))
            if (x2-x1)>=60 and _skin_frac(bgr,x1,y1,x2,y2)>0.05:
                boxes.append([x1,y1,x2,y2,0.65])
        return boxes

    def reset_tracker(self): self.tracker.reset()
    def close(self):
        self.mask_analyzer.close()
        if _mp_det:
            try: _mp_det.close()
            except: pass
