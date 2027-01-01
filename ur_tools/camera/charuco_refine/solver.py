"""Hand-eye calibration on ChArUco corners: PARK initial value, then refinement on the pixel error of every corner.

The older calibrate_eye_*.py refine on the 3D position of the board origin, which comes from a PnP solution of each
image. Here the camera pose and the full board mounting pose are refined together so that the corners predicted in the
images meet the detected ones:

    eye-to-hand:  T_cam_board = inv(cam2base) * ee2base * board2ee
    eye-in-hand:  T_cam_board = inv(cam2ee) * inv(ee2base) * board2base

Both have the form X * B_i * Z, with B_i known from the robot. a2b is the pose of frame a in frame b, as in the older
scripts (cam2base maps camera points to the robot base).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from .config import MIN_AXIS_RMS_DEG


def make_T(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(t).reshape(3)
    return T


def inv_T(T):
    return make_T(T[:3, :3].T, -T[:3, :3].T @ T[:3, 3])


def vec_to_T(v):
    """[x, y, z, rx, ry, rz] (UR pose, rotation vector) -> 4x4."""
    v = np.asarray(v, dtype=float)
    return make_T(cv2.Rodrigues(v[3:6])[0], v[:3])


def T_to_vec(T):
    return np.r_[T[:3, 3], cv2.Rodrigues(T[:3, :3])[0].ravel()]


def mean_T(Ts):
    Ts = np.asarray(Ts)
    U, _, Vt = np.linalg.svd(Ts[:, :3, :3].mean(0))
    return make_T(U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt, Ts[:, :3, 3].mean(0))


def project(T_cam_obj, pts, K, dist):
    return cv2.projectPoints(pts.reshape(-1, 1, 3), cv2.Rodrigues(T_cam_obj[:3, :3])[0], T_cam_obj[:3, 3],
                             K, dist)[0].reshape(-1, 2)


class Board:
    """ChArUco board from a config.BOARDS entry."""

    def __init__(self, squares, square, marker, dictionary, first_id=0, legacy=False):
        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
        ids = np.arange(squares[0] * squares[1] // 2, dtype=np.int32) + first_id
        self.board = cv2.aruco.CharucoBoard(tuple(squares), square, marker, d, ids)
        if legacy:
            self.board.setLegacyPattern(True)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.CharucoDetector(self.board, cv2.aruco.CharucoParameters(), params)
        self.points = np.asarray(self.board.getChessboardCorners(), dtype=float).reshape(-1, 3)

    def detect(self, img):
        """-> corner ids (n,), corner pixels (n, 2)"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        corners, ids, _, _ = self.detector.detectBoard(gray)
        if ids is None or len(ids) == 0:
            return np.zeros(0, dtype=int), np.zeros((0, 2))
        return ids.ravel().astype(int), corners.reshape(-1, 2).astype(float)


@dataclass
class Observation:
    name: str
    ee2base: np.ndarray       # 4x4, from the robot
    points: np.ndarray        # (n, 3) corners on the board [m]
    pixels: np.ndarray        # (n, 2) detected corners
    T_cam_board: np.ndarray = None


def board_pose(points, pixels, K, dist):
    """Board pose in the camera from one image (planar PnP, the better of the two solutions, refined) or None."""
    if len(points) < 4 or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
        return None
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(
        points.reshape(-1, 1, 3), pixels.reshape(-1, 1, 2), K, dist, flags=cv2.SOLVEPNP_IPPE)
    best, best_err = None, np.inf
    for rvec, tvec in zip(rvecs, tvecs):
        rvec, tvec = cv2.solvePnPRefineLM(points.reshape(-1, 1, 3), pixels.reshape(-1, 1, 2), K, dist, rvec, tvec)
        T = make_T(cv2.Rodrigues(rvec)[0], tvec)
        err = np.linalg.norm(project(T, points, K, dist) - pixels, axis=1).mean()
        if np.isfinite(err) and err < best_err:
            best, best_err = T, err
    return best


def axis_excitation_deg(obs: list[Observation]) -> float:
    """Measure how much even the least-varying tool direction moves across poses.

    For any fixed unit tool direction u, the centred rotations applied to u give
    its deviations from the mean direction. The smallest singular value minimizes
    their RMS length over u. A common rotation axis has exactly zero variation.
    """
    rotations = np.stack([o.ee2base[:3, :3] for o in obs])
    centred = (rotations - rotations.mean(axis=0)).reshape(-1, 3)
    rms = np.linalg.svd(centred, compute_uv=False)[-1] / np.sqrt(len(obs))
    return float(np.degrees(np.arcsin(min(rms, 1.0))))


def fit_diagnostics(jac: np.ndarray, residual: np.ndarray) -> dict:
    """Return local translation standard errors and the column-scaled condition number.

    Translations are optimized in the output frames. Scale columns before the SVD
    to remove unit dependence, then undo that scaling for covariance diagonals.
    """
    scale = np.linalg.norm(jac, axis=0)
    if np.any(scale == 0) or jac.shape[0] <= jac.shape[1]:
        raise ValueError("Insufficient independent observations for camera and board poses")
    _, singular, vt = np.linalg.svd(jac / scale, full_matrices=False)
    if singular[-1] <= np.finfo(float).eps * max(jac.shape) * singular[0]:
        raise ValueError("Rank-deficient calibration Jacobian; collect more varied poses")
    sigma_px = np.linalg.norm(residual) / np.sqrt(jac.shape[0] - jac.shape[1])
    std = sigma_px * np.linalg.norm(vt.T / singular, axis=1) / scale
    return {
        "scaled_jacobian_condition": float(singular[0] / singular[-1]),
        "camera_translation_std_mm": (1000 * std[:3]).tolist(),
        "board_translation_std_mm": (1000 * std[6:9]).tolist(),
    }


def solve(obs: list[Observation], K: np.ndarray, dist: np.ndarray,
          eye_to_hand: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return camera and board poses for a fixed or wrist-mounted camera."""
    camera, board, _ = solve_with_diagnostics(obs, K, dist, eye_to_hand)
    return camera, board


def solve_with_diagnostics(obs: list[Observation], K: np.ndarray, dist: np.ndarray,
                           eye_to_hand: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit cam2base and board2ee, or cam2ee and board2base, and assess observability."""
    if len(obs) < 3:
        raise ValueError(f"{len(obs)} usable images: at least 3 are needed")
    excitation = axis_excitation_deg(obs)
    if excitation < MIN_AXIS_RMS_DEG:
        raise ValueError(
            f"Insufficient rotation about independent axes ({excitation:.3f} deg, "
            f"minimum {MIN_AXIS_RMS_DEG:g} deg); tilt the TCP about a second axis")
    Bs = [o.ee2base if eye_to_hand else inv_T(o.ee2base) for o in obs]
    # initial value: PARK. OpenCV wants ee2base for eye-in-hand and base2ee for eye-to-hand, i.e. inv(B)
    Bi = [inv_T(B) for B in Bs]
    R, t = cv2.calibrateHandEye([B[:3, :3] for B in Bi], [B[:3, 3] for B in Bi],
                                [o.T_cam_board[:3, :3] for o in obs], [o.T_cam_board[:3, 3] for o in obs],
                                method=cv2.CALIB_HAND_EYE_PARK)
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
        raise RuntimeError("PARK gave no initial value: the robot orientations are too similar")
    camera0 = make_T(R, t)
    X0 = inv_T(camera0)
    Z0 = mean_T([inv_T(X0 @ B) @ o.T_cam_board for B, o in zip(Bs, obs)])

    def residuals(p: np.ndarray) -> np.ndarray:
        """Project all corners using the camera pose in its reported frame."""
        X, Z = inv_T(vec_to_T(p[:6])), vec_to_T(p[6:])
        return np.concatenate([(project(X @ B @ Z, o.points, K, dist) - o.pixels).ravel() for B, o in zip(Bs, obs)])

    sol = least_squares(residuals, np.r_[T_to_vec(camera0), T_to_vec(Z0)], loss="soft_l1", x_scale="jac", max_nfev=400)
    if not sol.success:
        raise RuntimeError(f"refinement did not converge: {sol.message}")
    diagnostics = fit_diagnostics(sol.jac, sol.fun)
    diagnostics["axis_excitation_deg"] = excitation
    return vec_to_T(sol.x[:6]), vec_to_T(sol.x[6:]), diagnostics


def errors(cam_pose, board_pose_, obs, K, dist, eye_to_hand=True):
    """Mean corner error of every image -> (px, mm). mm = px * depth / focal length."""
    px, mm = [], []
    for o in obs:
        T = inv_T(cam_pose) @ (o.ee2base if eye_to_hand else inv_T(o.ee2base)) @ board_pose_
        e = np.linalg.norm(project(T, o.points, K, dist) - o.pixels, axis=1)
        depth = (T[:3, :3] @ o.points.T)[2] + T[2, 3]
        px.append(e.mean())
        mm.append((e * depth / K[0, 0]).mean() * 1000)
    return np.array(px), np.array(mm)


def held_out_errors(obs, K, dist, eye_to_hand=True, folds=5, seed=0):
    """Cross-validation: every image is scored by a calibration that did not use it -> (px, mm) per image."""
    px, mm = np.full(len(obs), np.nan), np.full(len(obs), np.nan)
    for idx in np.array_split(np.random.default_rng(seed).permutation(len(obs)), folds):
        train = [o for i, o in enumerate(obs) if i not in set(idx.tolist())]
        cam, brd = solve(train, K, dist, eye_to_hand)
        px[idx], mm[idx] = errors(cam, brd, [obs[i] for i in idx], K, dist, eye_to_hand)
    return px, mm


def orientation_spread_deg(obs):
    """Largest rotation between any two robot poses."""
    R = [o.ee2base[:3, :3] for o in obs]
    return max(np.degrees(np.linalg.norm(cv2.Rodrigues(a.T @ b)[0])) for a in R for b in R)
