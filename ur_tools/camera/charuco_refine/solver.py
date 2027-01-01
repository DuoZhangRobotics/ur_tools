"""Hand-eye calibration on ChArUco corners: PARK initial value, then refinement on the pixel error of every corner.

The older calibrate_eye_*.py refine on the 3D position of the board origin, which comes from a PnP solution of each
image. Here the camera pose and the full board mounting pose are refined together so that the corners predicted in the
images meet the detected ones:

    eye-to-hand:  T_cam_board = inv(cam2base) * ee2base * board2ee
    eye-in-hand:  T_cam_board = inv(cam2ee) * inv(ee2base) * board2base

Both have the form X * B_i * Z, with B_i known from the robot. a2b is the pose of frame a in frame b, as in the older
scripts (cam2base maps camera points to the robot base).
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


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
    try:
        n, rvecs, tvecs, _ = cv2.solvePnPGeneric(points.reshape(-1, 1, 3), pixels.reshape(-1, 1, 2), K, dist,
                                                 flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:            # e.g. all corners on one line
        return None
    best, best_err = None, np.inf
    for rvec, tvec in zip(rvecs, tvecs):
        rvec, tvec = cv2.solvePnPRefineLM(points.reshape(-1, 1, 3), pixels.reshape(-1, 1, 2), K, dist, rvec, tvec)
        T = make_T(cv2.Rodrigues(rvec)[0], tvec)
        err = np.linalg.norm(project(T, points, K, dist) - pixels, axis=1).mean()
        if np.isfinite(err) and err < best_err:
            best, best_err = T, err
    return best


def solve(obs, K, dist, eye_to_hand=True):
    """-> (camera pose, board pose). eye-to-hand: cam2base, board2ee; eye-in-hand: cam2ee, board2base."""
    if len(obs) < 3:
        raise ValueError(f"{len(obs)} usable images: at least 3 are needed")
    Bs = [o.ee2base if eye_to_hand else inv_T(o.ee2base) for o in obs]
    # initial value: PARK. OpenCV wants ee2base for eye-in-hand and base2ee for eye-to-hand, i.e. inv(B)
    Bi = [inv_T(B) for B in Bs]
    R, t = cv2.calibrateHandEye([B[:3, :3] for B in Bi], [B[:3, 3] for B in Bi],
                                [o.T_cam_board[:3, :3] for o in obs], [o.T_cam_board[:3, 3] for o in obs],
                                method=cv2.CALIB_HAND_EYE_PARK)
    if not (np.all(np.isfinite(R)) and np.all(np.isfinite(t))):
        raise RuntimeError("PARK gave no initial value: the robot orientations are too similar")
    X0 = inv_T(make_T(R, t))
    Z0 = mean_T([inv_T(X0 @ B) @ o.T_cam_board for B, o in zip(Bs, obs)])

    def residuals(p):
        X, Z = vec_to_T(p[:6]), vec_to_T(p[6:])
        return np.concatenate([(project(X @ B @ Z, o.points, K, dist) - o.pixels).ravel() for B, o in zip(Bs, obs)])

    sol = least_squares(residuals, np.r_[T_to_vec(X0), T_to_vec(Z0)], loss="soft_l1", x_scale="jac", max_nfev=400)
    if not sol.success:
        raise RuntimeError(f"refinement did not converge: {sol.message}")
    return inv_T(vec_to_T(sol.x[:6])), vec_to_T(sol.x[6:])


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
