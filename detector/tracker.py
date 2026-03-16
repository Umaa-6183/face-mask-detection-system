"""
SORT (Simple Online and Realtime Tracking) – Kalman + Hungarian
Tracks persons across frames giving stable IDs.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


class KalmanBoxTracker:
    """Tracks a single bounding box using Kalman Filter."""
    count = 0

    def __init__(self, bbox):
        # state: [x, y, s, r, vx, vy, vs]  (center_x, center_y, area, ratio, velocities)
        self.state = np.zeros((7, 1))
        s = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        r = (bbox[2] - bbox[0]) / float(bbox[3] - bbox[1] + 1e-6)
        self.state[:4] = np.array([[
            (bbox[0] + bbox[2]) / 2,
            (bbox[1] + bbox[3]) / 2,
            s, r
        ]]).T

        # Transition matrix
        self.F = np.eye(7)
        for i in range(4):
            self.F[i, i + 3] = 1

        # Measurement matrix
        self.H = np.eye(4, 7)

        # Noise
        self.R = np.eye(4) * 10
        self.R[2:, 2:] *= 10
        self.Q = np.eye(7)
        self.Q[4:, 4:] *= 0.01
        self.Q[2, 2] *= 0.01

        self.P = np.eye(7) * 10
        self.P[4:, 4:] *= 1000

        KalmanBoxTracker.count += 1
        self.id = KalmanBoxTracker.count
        self.time_since_update = 0
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def predict(self):
        if self.state[6] + self.state[2] <= 0:
            self.state[6] *= 0
        self.state = self.F @ self.state
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(self._state_to_bbox())
        return self.history[-1]

    def update(self, bbox):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        z = np.array([[
            (bbox[0] + bbox[2]) / 2,
            (bbox[1] + bbox[3]) / 2,
            (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]),
            (bbox[2] - bbox[0]) / float(bbox[3] - bbox[1] + 1e-6)
        ]]).T
        y = z - self.H @ self.state
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    def _state_to_bbox(self):
        cx, cy, s, r = self.state[:4].flatten()
        w = np.sqrt(abs(s * r))
        h = abs(s) / (w + 1e-6)
        return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]

    def get_state(self):
        return self._state_to_bbox()


def iou(bb_det, bb_trk):
    xx1 = max(bb_det[0], bb_trk[0])
    yy1 = max(bb_det[1], bb_trk[1])
    xx2 = min(bb_det[2], bb_trk[2])
    yy2 = min(bb_det[3], bb_trk[3])
    w = max(0, xx2 - xx1)
    h = max(0, yy2 - yy1)
    inter = w * h
    a1 = (bb_det[2] - bb_det[0]) * (bb_det[3] - bb_det[1])
    a2 = (bb_trk[2] - bb_trk[0]) * (bb_trk[3] - bb_trk[1])
    return inter / (a1 + a2 - inter + 1e-6)


def associate_detections(detections, trackers, iou_thresh=0.3):
    if len(trackers) == 0:
        return (np.empty((0, 2), dtype=int),
                np.arange(len(detections)),
                np.empty((0,), dtype=int))
    iou_matrix = np.zeros((len(detections), len(trackers)))
    for d, det in enumerate(detections):
        for t, trk in enumerate(trackers):
            iou_matrix[d, t] = iou(det, trk)

    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_thresh).astype(int)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_idx = np.stack(np.where(a), axis=1)
        else:
            row_ind, col_ind = linear_sum_assignment(-iou_matrix)
            matched_idx = np.stack([row_ind, col_ind], axis=1)
    else:
        matched_idx = np.empty((0, 2), dtype=int)

    unmatched_det = [d for d in range(len(detections))
                     if d not in matched_idx[:, 0]]
    unmatched_trk = [t for t in range(len(trackers))
                     if t not in matched_idx[:, 1]]

    matches = []
    for m in matched_idx:
        if iou_matrix[m[0], m[1]] < iou_thresh:
            unmatched_det.append(m[0])
            unmatched_trk.append(m[1])
        else:
            matches.append(m.reshape(1, 2))

    if len(matches):
        matches = np.concatenate(matches, axis=0)
    else:
        matches = np.empty((0, 2), dtype=int)

    return matches, np.array(unmatched_det), np.array(unmatched_trk)


class Sort:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, dets=np.empty((0, 5))):
        """
        dets: np.array shape (N,5) → [x1,y1,x2,y2,score]
        Returns: np.array shape (M,5) → [x1,y1,x2,y2,track_id]
        """
        self.frame_count += 1
        trk_boxes = []
        for t in self.trackers:
            p = t.predict()
            trk_boxes.append(p)

        matched, unmatched_dets, unmatched_trks = associate_detections(
            dets[:, :4], trk_boxes, self.iou_threshold)

        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :4])

        for i in unmatched_dets:
            self.trackers.append(KalmanBoxTracker(dets[i, :4]))

        ret = []
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()
            if (trk.time_since_update < 1 and
                    (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits)):
                ret.append(np.concatenate([d, [trk.id]]).reshape(1, -1))
            i -= 1
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 5))

    def reset(self):
        self.trackers = []
        self.frame_count = 0
        KalmanBoxTracker.count = 0
