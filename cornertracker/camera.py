"""Step 5a: follow the camera as it pans and zooms.

A main broadcast camera turns and zooms but stays put, so one homography
explains how the whole picture moves. Background points from a key frame are
followed into each new frame, which keeps error from building up the way it
would when chaining every frame to the one before.
"""
from __future__ import annotations

import cv2
import numpy as np

from .pitch import PitchMap

_LK = dict(winSize=(21, 21), maxLevel=4,
           criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, .01))


class CameraLost(RuntimeError):
    """The picture changed too much to follow, usually a cut to another camera."""


class CameraTracker:
    def __init__(self, frame, pitch: PitchMap, boxes=(), work_width=1280):
        self.s = min(1.0, work_width / frame.shape[1])
        self.S = np.diag([self.s, self.s, 1.0])
        self.pitch = pitch
        self._rekey(self._small(frame), boxes)

    def _small(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA) if self.s < 1 else g

    def _rekey(self, gray, boxes):
        mask = np.full(gray.shape, 255, np.uint8)
        for b in boxes:  # moving players are not background
            x1, y1, x2, y2 = (np.array(b) * self.s).astype(int)
            mask[max(0, y1 - 4):y2 + 4, max(0, x1 - 4):x2 + 4] = 0
        # Spread points over the picture instead of letting the crowd take all.
        pts, (h, w) = [], gray.shape
        for y in range(0, h, h // 4 + 1):
            for x in range(0, w, w // 6 + 1):
                sl = np.s_[y:y + h // 4 + 1, x:x + w // 6 + 1]
                p = cv2.goodFeaturesToTrack(gray[sl], 40, .01, 6, mask=mask[sl])
                if p is not None:
                    pts.append(p.reshape(-1, 2) + [x, y])
        if not pts or sum(map(len, pts)) < 20:
            raise CameraLost("Not enough detail in the picture to follow the camera.")
        self.key, self.key_pts = gray, np.vstack(pts).astype(np.float32)
        self.key_pitch, self.A = self.pitch, np.eye(3)

    def update(self, frame, boxes=()) -> PitchMap:
        gray = self._small(frame)
        guess = cv2.perspectiveTransform(self.key_pts[:, None], self.A).astype(np.float32)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(
            self.key, gray, self.key_pts[:, None], guess.copy(),
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **_LK)
        h, w = gray.shape
        n = nxt.reshape(-1, 2)
        ok = (st.ravel() == 1) & (n >= 0).all(1) & (n[:, 0] < w) & (n[:, 1] < h)
        if ok.sum() < 20:
            raise CameraLost("The camera could not be followed. Did the shot change?")
        A, inl = cv2.findHomography(self.key_pts[ok], n[ok], cv2.RANSAC, 2.0)
        if A is None or inl.sum() < 20 or inl.mean() < .35:
            raise CameraLost("The camera could not be followed. Did the shot change?")
        self.A = A
        self.pitch = self.key_pitch.moved(np.linalg.inv(self.S) @ A @ self.S)
        if ok.mean() < .6 or inl.mean() < .6:
            self._rekey(gray, boxes)
        return self.pitch
