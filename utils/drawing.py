"""
Frame Annotator – draws detection boxes, labels, compliance meters on frames
BUG FIX: cv2.getTextSize()[0:2] returns ((w,h), baseline) not (w, baseline)
         pct_tw must be result[0][0] not unpacked from [0:2]
"""
import cv2
import numpy as np
import math
import config


def get_box_color(compliance_pct):
    """Return (B,G,R) color tuple based on compliance %."""
    pct = float(compliance_pct)
    if pct >= 50:
        g = int(min(255, 160 + pct * 0.9))
        return (0, g, 0)
    else:
        r = 220
        g = int(min(120, pct * 2.5))
        return (0, g, r)


def draw_rounded_rect(img, pt1, pt2, color, thickness, radius=10):
    """Draw a rounded rectangle."""
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    r = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    c = (int(color[0]), int(color[1]), int(color[2]))
    t = int(thickness)
    cv2.line(img,  (x1 + r, y1),     (x2 - r, y1),     c, t)
    cv2.line(img,  (x1 + r, y2),     (x2 - r, y2),     c, t)
    cv2.line(img,  (x1,     y1 + r), (x1,     y2 - r), c, t)
    cv2.line(img,  (x2,     y1 + r), (x2,     y2 - r), c, t)
    cv2.ellipse(img, (x1+r, y1+r), (r,r), 180, 0, 90, c, t)
    cv2.ellipse(img, (x2-r, y1+r), (r,r), 270, 0, 90, c, t)
    cv2.ellipse(img, (x1+r, y2-r), (r,r),  90, 0, 90, c, t)
    cv2.ellipse(img, (x2-r, y2-r), (r,r),   0, 0, 90, c, t)


def draw_compliance_bar(img, x, y, width, compliance_pct, color, height=6):
    """Draw horizontal compliance bar."""
    x, y, width, height = int(x), int(y), int(width), int(height)
    pct = float(compliance_pct)
    cv2.rectangle(img, (x, y), (x + width, y + height), (50, 50, 50), -1)
    fill_w = int(width * pct / 100)
    if fill_w > 0:
        c = (int(color[0]), int(color[1]), int(color[2]))
        cv2.rectangle(img, (x, y), (x + fill_w, y + height), c, -1)
    cv2.rectangle(img, (x, y), (x + width, y + height), (90, 90, 90), 1)


def draw_detection(img: np.ndarray, det: dict, show_bar: bool = True) -> np.ndarray:
    """Draw one detection: rounded box + labels + compliance bar."""
    # ── Unpack & normalise to Python ints ────────────────────────────────────
    x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
    pct        = float(det.get("compliance_pct", 0))
    status     = det.get("status", "unknown")
    tid        = int(det.get("track_id", -1))
    name       = str(det.get("person_label", "Unknown"))
    has_mask   = bool(det.get("has_mask", False))
    covers_n   = bool(det.get("covers_nose", False))
    covers_m   = bool(det.get("covers_mouth", False))

    color = get_box_color(pct)
    bw    = int(config.BOX_THICKNESS)

    # ── Bounding box ─────────────────────────────────────────────────────────
    draw_rounded_rect(img, (x1, y1), (x2, y2), color, bw, radius=8)

    # ── Header background ────────────────────────────────────────────────────
    label_h = 24
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, max(0, y1 - label_h)), (x2, y1), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)

    # ── Person label (left side of header) ──────────────────────────────────
    label = f"#{tid} {name}"
    cv2.putText(img, label, (x1 + 4, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)

    # ── Percentage (right side of header) ────────────────────────────────────
    pct_str = f"{pct:.0f}%"
    # FIX: getTextSize returns ((w,h), baseline) – use [0][0] for width only
    pct_text_w = cv2.getTextSize(pct_str, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0][0]
    cv2.putText(img, pct_str,
                (x2 - pct_text_w - 4, y1 - 7),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                (int(color[0]), int(color[1]), int(color[2])), 1, cv2.LINE_AA)

    # ── Status badge ─────────────────────────────────────────────────────────
    if status == "without_mask":
        badge_txt = "NO MASK"
        badge_bg  = (0, 0, 160)
    elif status == "with_mask":
        badge_txt = "MASKED"
        badge_bg  = (0, 130, 0)
    else:
        badge_txt = "PARTIAL"
        badge_bg  = (0, 100, 180)

    (bw2, bh2), _ = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    bx = x1 + 4
    by = y2 - 6
    cv2.rectangle(img, (bx - 2, by - bh2 - 2), (bx + bw2 + 2, by + 2), badge_bg, -1)
    cv2.putText(img, badge_txt, (bx, by),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)

    # ── N / M coverage indicators ─────────────────────────────────────────────
    icon_x = x2 - 36
    icon_y = y2 - 6
    cv2.putText(img, "N", (icon_x, icon_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (0, 200, 0) if covers_n else (0, 0, 200), 1)
    cv2.putText(img, "M", (icon_x + 16, icon_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (0, 200, 0) if covers_m else (0, 0, 200), 1)

    # ── Compliance bar ────────────────────────────────────────────────────────
    bar_w = x2 - x1
    if show_bar and bar_w > 50:
        draw_compliance_bar(img, x1, y2 + 2, bar_w, pct, color, height=5)

    # ── Click hint ────────────────────────────────────────────────────────────
    if has_mask and pct >= 50:
        cv2.putText(img, "click to reveal",
                    (x1 + 4, y2 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 200, 200), 1, cv2.LINE_AA)

    return img


def draw_hud(img: np.ndarray, detections: list, alarm_active: bool,
             fps: float = 0.0) -> np.ndarray:
    """Draws stats bar at the top + alarm border."""
    h, w = img.shape[:2]

    total    = len(detections)
    masked   = sum(1 for d in detections if float(d.get("compliance_pct", 0)) >= 50)
    unmasked = total - masked
    avg_pct  = float(np.mean([d.get("compliance_pct", 0) for d in detections])) if detections else 0.0

    # ── Top stats bar ────────────────────────────────────────────────────────
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 40), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)
    stats = (f"  Persons:{total}  Masked:{masked}  Unmasked:{unmasked}"
             f"  Avg:{avg_pct:.0f}%  FPS:{fps:.1f}")
    cv2.putText(img, stats, (6, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1, cv2.LINE_AA)

    # ── Alarm border + text ───────────────────────────────────────────────────
    if alarm_active:
        pulse = int(150 + 100 * math.sin(
            cv2.getTickCount() / cv2.getTickFrequency() * 4))
        pulse = max(0, min(255, pulse))
        cv2.rectangle(img, (0, 0), (int(w) - 1, int(h) - 1),
                      (0, 0, pulse), 4)
        warn = "⚠ ALERT: MASK VIOLATION"
        (ww, _), _ = cv2.getTextSize(warn, cv2.FONT_HERSHEY_DUPLEX, 0.62, 1)
        cv2.putText(img, warn,
                    (int(w) // 2 - ww // 2, int(h) - 14),
                    cv2.FONT_HERSHEY_DUPLEX, 0.62, (0, 50, 255), 1, cv2.LINE_AA)
    return img


def annotate_frame(img: np.ndarray, detections: list,
                   alarm_active: bool, fps: float = 0.0) -> np.ndarray:
    """Full annotation: boxes + HUD."""
    out = img.copy()
    for det in detections:
        try:
            out = draw_detection(out, det)
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"draw_detection error: {e}", exc_info=True)
    out = draw_hud(out, detections, alarm_active, fps)
    return out
