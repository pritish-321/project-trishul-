"""Planar homography RANSAC motion estimator for downward-facing monocular VO."""

from __future__ import annotations

import math

import cv2
import numpy as np

from trishul.visual_odometry.calibration import CameraCalibration
from trishul.visual_odometry.types import RelativeMotion


class MotionEstimator:
    """Estimates body-frame (dx, dy, dyaw) between consecutive frames from 2D correspondences.

    Method:
    1. Reject outliers via `cv2.findHomography(..., cv2.RANSAC)` using pixel reprojection error.
    2. Decompose homography `H` with camera intrinsics `K` via `cv2.decomposeHomographyMat`
       and pick the physical solution whose plane normal aligns with the downward optical axis
       `+Z_cv` (i.e., ground facing back at the camera along `-Z_cv`).
    3. Convert camera-frame relative translation `t / d` and rotation `R` into drone body FLU
       coordinates using the configured monocular height scale `assumed_altitude_m`.
    """

    # Rotation mapping OpenCV camera coordinates (+X right, +Y down, +Z optical down)
    # to Drone Body FLU (+X forward, +Y left, +Z up):
    #   x_body = -y_cv,  y_body = -x_cv,  z_body = -z_cv
    R_BODY_FROM_CV = np.array(
        [
            [0.0, -1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )

    def __init__(
        self,
        calibration: CameraCalibration,
        assumed_altitude_m: float = 8.0,
        ransac_reproj_thresh_px: float = 2.0,
        min_inliers: int = 12,
        min_inlier_ratio: float = 0.35,
        max_step_translation_m: float = 1.5,
        max_step_yaw_rad: float = 0.45,
    ) -> None:
        self._calib = calibration
        self._K = calibration.K
        self._assumed_alt = float(assumed_altitude_m)
        self._ransac_thresh = float(ransac_reproj_thresh_px)
        self._min_inliers = int(min_inliers)
        self._min_inlier_ratio = float(min_inlier_ratio)
        self._max_step_t = float(max_step_translation_m)
        self._max_step_yaw = float(max_step_yaw_rad)

    def estimate(self, prev_pts: np.ndarray, curr_pts: np.ndarray) -> RelativeMotion:
        total = len(prev_pts)
        empty_mask = np.zeros(total, dtype=bool)
        if total < max(4, self._min_inliers):
            return RelativeMotion(
                dx_body_m=0.0,
                dy_body_m=0.0,
                dz_body_m=0.0,
                dyaw_rad=0.0,
                inlier_count=0,
                total_correspondences=total,
                inlier_mask=empty_mask,
                confidence=0.0,
                valid=False,
            )

        H, mask = cv2.findHomography(
            prev_pts,
            curr_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=self._ransac_thresh,
            maxIters=1000,
            confidence=0.995,
        )
        if H is None or mask is None:
            return RelativeMotion(0.0, 0.0, 0.0, 0.0, 0, total, empty_mask, 0.0, False)

        inlier_mask = mask.ravel().astype(bool)
        inliers = int(np.sum(inlier_mask))
        inlier_ratio = inliers / max(total, 1)

        if inliers < self._min_inliers or inlier_ratio < self._min_inlier_ratio:
            return RelativeMotion(
                0.0, 0.0, 0.0, 0.0, inliers, total, inlier_mask, inlier_ratio * 0.5, False
            )

        # Normalize H scale and decompose into candidate (R, t/d, n)
        try:
            num_sol, rotations, translations, normals = cv2.decomposeHomographyMat(H, self._K)
        except cv2.error:
            return RelativeMotion(0.0, 0.0, 0.0, 0.0, inliers, total, inlier_mask, 0.0, False)

        if num_sol == 0:
            return RelativeMotion(0.0, 0.0, 0.0, 0.0, inliers, total, inlier_mask, 0.0, False)

        # Pick solution whose normal has largest magnitude along optical Z and positive/consistent orientation
        best_idx = 0
        best_score = -1.0
        for i in range(num_sol):
            n = np.asarray(normals[i], dtype=np.float64).ravel()
            r = np.asarray(rotations[i], dtype=np.float64)
            # In OpenCV homography convention, the observed ground plane in front of the camera
            # has normal aligned with -Z_cv (facing camera) or +Z_cv; prefer highest |n_z|
            # and smallest out-of-plane tilt in R.
            z_align = abs(float(n[2]))
            rot_yaw_consistency = float(r[2, 2])
            score = z_align + 0.5 * rot_yaw_consistency
            if n[2] < 0:
                score += 0.25
            if score > best_score:
                best_score = score
                best_idx = i

        R_21 = np.asarray(rotations[best_idx], dtype=np.float64)
        t_21 = np.asarray(translations[best_idx], dtype=np.float64).ravel()
        n_1 = np.asarray(normals[best_idx], dtype=np.float64).ravel()

        # Ensure sign convention matches n pointing from plane toward camera (-Z_cv):
        # H maps X1 -> X2 via (R_21 + t_21 * n_1^T / d); flipping both t and n preserves H.
        if n_1[2] > 0:
            t_21 = -t_21
            n_1 = -n_1

        # In OpenCV: X2 = R_21 * X1 + t_21 (with t_21 in units of d).
        # Camera-2 origin in Camera-1 frame is t_cam = -R_21^T * t_21,
        # and Camera-2 orientation in Camera-1 frame is R_cam = R_21^T.
        # Note: verify sign of t_21 from decomposeHomographyMat:
        # OpenCV decomposes H = R - t * n^T / d (with minus sign!), so t_opencv = -t_21!
        # Let's handle that explicitly:
        # Check pixel displacement of image center (cx, cy) to guarantee exact translation sign:
        center_h = np.array([self._calib.cx, self._calib.cy, 1.0], dtype=np.float64)
        warped_center = H @ center_h
        if abs(warped_center[2]) < 1e-8:
            return RelativeMotion(0.0, 0.0, 0.0, 0.0, inliers, total, inlier_mask, 0.0, False)
        warped_center /= warped_center[2]
        du_center = warped_center[0] - self._calib.cx
        dv_center = warped_center[1] - self._calib.cy

        # Rotate R_cam into drone body FLU frame: R_body = R_bc * R_21^T * R_bc^T
        R_cam_step = R_21.T
        R_body_step = self.R_BODY_FROM_CV @ R_cam_step @ self.R_BODY_FROM_CV.T
        dyaw = math.atan2(R_body_step[1, 0], R_body_step[0, 0])

        # Compute body translation from decomposed t_21 and enforce optical-center sign consistency
        t_cam_cv = -R_21.T @ t_21
        t_body_unit = self.R_BODY_FROM_CV @ t_cam_cv

        # Optical-flow sanity check:
        # Moving forward (+dx_body) shifts ground downward (+dv_center > 0).
        # Moving left (+dy_body) shifts ground right (+du_center > 0).
        dx_flow = (dv_center / self._calib.fy) * self._assumed_alt
        dy_flow = (du_center / self._calib.fx) * self._assumed_alt
        dx_decomp = float(t_body_unit[0]) * self._assumed_alt
        dy_decomp = float(t_body_unit[1]) * self._assumed_alt

        # If decomposeHomographyMat returned negated translation sign (OpenCV convention H = R - t*n^T/d),
        # align sign with physical optical flow at image center when flow is non-trivial.
        dot_flow = dx_decomp * dx_flow + dy_decomp * dy_flow
        if dot_flow < 0.0:
            dx_decomp = -dx_decomp
            dy_decomp = -dy_decomp

        # Blend/use decomp magnitude when planar tilt is small; reject wild RANSAC outliers
        dx_body = dx_decomp
        dy_body = dy_decomp
        dz_body = float(t_body_unit[2]) * self._assumed_alt

        step_dist = math.hypot(dx_body, dy_body)
        if step_dist > self._max_step_t or abs(dyaw) > self._max_step_yaw:
            return RelativeMotion(0.0, 0.0, 0.0, 0.0, inliers, total, inlier_mask, 0.0, False)

        # Confidence combines inlier ratio and inlier count saturation
        count_score = min(inliers / 60.0, 1.0)
        confidence = float(np.clip(0.55 * inlier_ratio + 0.45 * count_score, 0.0, 1.0))

        return RelativeMotion(
            dx_body_m=float(dx_body),
            dy_body_m=float(dy_body),
            dz_body_m=float(dz_body),
            dyaw_rad=float(dyaw),
            inlier_count=inliers,
            total_correspondences=total,
            inlier_mask=inlier_mask,
            confidence=confidence,
            valid=True,
        )
