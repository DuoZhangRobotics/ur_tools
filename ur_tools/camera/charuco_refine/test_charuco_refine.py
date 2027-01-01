"""Synthetic tests, no hardware: python -m pytest ur_tools/camera/charuco_refine"""
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ur_tools.camera.charuco_refine import config as C
from ur_tools.camera.charuco_refine.calibrate import make_targets
from ur_tools.camera.charuco_refine.cameras import realsense_intrinsics
from ur_tools.camera.charuco_refine.solver import (Board, Observation, board_pose, errors, held_out_errors, inv_T,
                                                   make_T, project, solve, vec_to_T)

K = np.array([[1400.0, 0, 960], [0, 1400.0, 540], [0, 0, 1]])


def simulate(eye_to_hand, dist, noise, seed=0):
    rng, board = np.random.default_rng(seed), Board(**C.BOARDS[C.DEFAULT_BOARD])
    ee0 = vec_to_T([0.1, -0.6, 0.4, 0.3, 2.2, -1.5])
    fixed = vec_to_T([0.02, -0.05, 0.08, 0.2, -0.4, 0.7])
    cam_board0 = vec_to_T([-0.12, -0.08, 1.0, 0.2, 0.3, 0.1])      # board about 1 m in front of the camera
    if eye_to_hand:                                                # fixed = board2ee
        cam, brd = ee0 @ fixed @ inv_T(cam_board0), fixed          # cam2base
    else:                                                          # fixed = cam2ee
        cam, brd = fixed, ee0 @ fixed @ cam_board0                 # board2base
    obs = []
    for t in make_targets(np.r_[ee0[:3, 3], cv2.Rodrigues(ee0[:3, :3])[0].ravel()], 12.0, seed):
        ee = vec_to_T(t)
        T = inv_T(cam) @ (ee if eye_to_hand else inv_T(ee)) @ brd
        px = project(T, board.points, K, dist) + rng.normal(0, noise, (len(board.points), 2))
        obs.append(Observation(str(len(obs)), ee, board.points, px, board_pose(board.points, px, K, dist)))
    return cam, brd, obs


@pytest.mark.parametrize("eye_to_hand", [True, False])
@pytest.mark.parametrize("dist", [np.zeros(5), np.array([0.1, -0.2, 0.001, -0.001, 0.05])])
def test_recovers_known_pose(eye_to_hand, dist):
    cam, brd, obs = simulate(eye_to_hand, dist, noise=0.0)
    cam_est, brd_est = solve(obs, K, dist, eye_to_hand)
    assert np.allclose(cam_est, cam, atol=1e-5) and np.allclose(brd_est, brd, atol=1e-5)


@pytest.mark.parametrize("eye_to_hand", [True, False])
def test_noise(eye_to_hand):
    cam, _, obs = simulate(eye_to_hand, np.zeros(5), noise=0.2)
    cam_est, brd_est = solve(obs, K, np.zeros(5), eye_to_hand)
    assert np.linalg.norm(cam_est[:3, 3] - cam[:3, 3]) < 1e-3
    assert errors(cam_est, brd_est, obs, K, np.zeros(5), eye_to_hand)[0].mean() < 0.4
    assert held_out_errors(obs, K, np.zeros(5), eye_to_hand)[0].mean() < 0.4


@pytest.mark.parametrize("name", list(C.BOARDS))
def test_boards_are_detected(name):
    board = Board(**C.BOARDS[name])
    img = board.board.generateImage((1400, 1400), marginSize=60)
    assert len(board.detect(img)[0]) == len(board.points)


def test_realsense_distortion_models():
    rs = SimpleNamespace(distortion=SimpleNamespace(brown_conrady=1, inverse_brown_conrady=2))
    intr = SimpleNamespace(fx=900, fy=901, ppx=640, ppy=360, coeffs=[0.0] * 5, model=2)
    assert realsense_intrinsics(intr, rs)[0][1, 1] == 901
    intr.coeffs = [0.1, 0, 0, 0, 0]
    with pytest.raises(RuntimeError):
        realsense_intrinsics(intr, rs)
    intr.model = 1
    assert realsense_intrinsics(intr, rs)[1][0] == 0.1


def test_targets_surround_the_start():
    start = [0.1, -0.6, 0.4, 0.0, 3.1, 0.0]
    t = np.array(make_targets(start, 20.0, 0))
    assert len(t) == np.prod(C.GRID)
    assert np.allclose(t[:, :3].mean(0), start[:3])
    assert np.linalg.norm(np.diff(t[:, :3], axis=0), axis=1).max() < 0.13      # neighbours only, no long jumps
