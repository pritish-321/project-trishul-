"""Shi-Tomasi feature detection and Pyramidal Lucas-Kanade optical flow tracking."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from trishul.visual_odometry.types import TrackedFeatures


class FeatureTracker:
    """Detects and tracks visual features across consecutive grayscale frames."""

    def __init__(
        self,
        max_features: int = 180,
        min_features: int = 45,
        quality_level: float = 0.01,
        min_distance_px: int = 10,
        lk_win_size: int = 21,
        lk_max_level: int = 3,
        fb_max_error_px: float = 1.5,
    ) -> None:
        self._max_features = max_features
        self._min_features = min_features
        self._quality_level = quality_level
        self._min_distance_px = min_distance_px
        self._lk_params = dict(
            winSize=(lk_win_size, lk_win_size),
            maxLevel=lk_max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        self._fb_max_error_px = fb_max_error_px

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None  # shape (N, 1, 2) float32

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_pts = None

    def detect(self, gray: np.ndarray, existing_pts: Optional[np.ndarray] = None) -> np.ndarray:
        """Detect Shi-Tomasi corners, optionally masking around existing tracked points."""
        h, w = gray.shape[:2]
        mask = np.full((h, w), 255, dtype=np.uint8)
        need = self._max_features

        if existing_pts is not None and len(existing_pts) > 0:
            pts_2d = existing_pts.reshape(-1, 2)
            need = max(0, self._max_features - len(pts_2d))
            if need == 0:
                return existing_pts.reshape(-1, 1, 2).astype(np.float32)
            for x, y in pts_2d:
                cv2.circle(mask, (int(round(x)), int(round(y))), self._min_distance_px, 0, -1)

        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=need,
            qualityLevel=self._quality_level,
            minDistance=self._min_distance_px,
            mask=mask,
            blockSize=5,
        )
        if corners is None:
            if existing_pts is not None and len(existing_pts) > 0:
                return existing_pts.reshape(-1, 1, 2).astype(np.float32)
            return np.empty((0, 1, 2), dtype=np.float32)

        corners = corners.astype(np.float32)
        if existing_pts is not None and len(existing_pts) > 0:
            return np.vstack([existing_pts.reshape(-1, 1, 2).astype(np.float32), corners])
        return corners

    def update(self, gray: np.ndarray) -> TrackedFeatures:
        """Track features from the previous frame into `gray` with forward-backward filtering."""
        if gray is None or gray.ndim != 2 or gray.size == 0:
            raise ValueError("FeatureTracker.update expects a non-empty 2D grayscale image")

        h, w = gray.shape[:2]
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            pts = self.detect(gray)
            self._prev_gray = gray.copy()
            self._prev_pts = pts
            empty = np.empty((0, 2), dtype=np.float32)
            return TrackedFeatures(
                prev_pts=empty,
                curr_pts=empty,
                num_detected=len(pts),
                num_tracked=0,
                reinitialized=True,
            )

        reinit = False
        if self._prev_pts is None or len(self._prev_pts) < self._min_features:
            self._prev_pts = self.detect(self._prev_gray, self._prev_pts)
            reinit = len(self._prev_pts) > 0

        if self._prev_pts is None or len(self._prev_pts) == 0:
            self._prev_gray = gray.copy()
            empty = np.empty((0, 2), dtype=np.float32)
            return TrackedFeatures(
                prev_pts=empty,
                curr_pts=empty,
                num_detected=0,
                num_tracked=0,
                reinitialized=True,
            )

        # Forward optical flow: prev -> curr
        curr_pts, st_fwd, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, self._prev_pts, None, **self._lk_params
        )
        # Backward optical flow: curr -> prev for cycle consistency check
        back_pts, st_bwd, _ = cv2.calcOpticalFlowPyrLK(
            gray, self._prev_gray, curr_pts, None, **self._lk_params
        )

        prev_2d = self._prev_pts.reshape(-1, 2)
        curr_2d = curr_pts.reshape(-1, 2)
        back_2d = back_pts.reshape(-1, 2)

        fb_err = np.linalg.norm(prev_2d - back_2d, axis=1)
        in_bounds = (
            (curr_2d[:, 0] >= 2.0)
            & (curr_2d[:, 0] < w - 2.0)
            & (curr_2d[:, 1] >= 2.0)
            & (curr_2d[:, 1] < h - 2.0)
        )
        valid_mask = (
            (st_fwd.reshape(-1) == 1)
            & (st_bwd.reshape(-1) == 1)
            & (fb_err <= self._fb_max_error_px)
            & in_bounds
        )

        good_prev = prev_2d[valid_mask]
        good_curr = curr_2d[valid_mask]

        # Replenish features in `gray` for the next step
        next_pts = good_curr.reshape(-1, 1, 2) if len(good_curr) > 0 else None
        if next_pts is None or len(next_pts) < self._min_features:
            next_pts = self.detect(gray, next_pts)

        self._prev_gray = gray.copy()
        self._prev_pts = next_pts

        return TrackedFeatures(
            prev_pts=good_prev.astype(np.float32),
            curr_pts=good_curr.astype(np.float32),
            num_detected=len(next_pts) if next_pts is not None else 0,
            num_tracked=len(good_curr),
            reinitialized=reinit,
        )
