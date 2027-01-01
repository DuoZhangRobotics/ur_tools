"""Synthetic hand-eye calibration and mock camera/controller regression tests."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import Mock
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ur_tools.camera.charuco_refine import calibrate, config as C
from ur_tools.camera.charuco_refine.calibrate import make_targets
from ur_tools.camera.charuco_refine.cameras import realsense_intrinsics
from ur_tools.camera.charuco_refine.solver import (Board, Observation, board_pose, errors, held_out_errors, inv_T,
                                                   fit_diagnostics, project, solve, solve_with_diagnostics, vec_to_T)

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


def test_large_single_axis_sweep_is_underconstrained() -> None:
    """A 57 degree sweep with 0.001 rad tilt noise used to miss the camera by 5.6 mm."""
    dist = np.zeros(5)
    cam, brd, obs = simulate(True, dist, 0)
    initial = obs[0].ee2base[:3, :3].copy()
    rng = np.random.default_rng(9)
    for i, observation in enumerate(obs):
        rotvec = np.r_[rng.normal(0, 0.001, 2), -.5 + i / 26]
        observation.ee2base[:3, :3] = initial @ cv2.Rodrigues(rotvec)[0]
        transform = inv_T(cam) @ observation.ee2base @ brd
        pixels = project(transform, observation.points, K, dist)
        observation.pixels = pixels + rng.normal(0, .2, pixels.shape)
        observation.T_cam_board = board_pose(observation.points, observation.pixels, K, dist)
    assert calibrate.orientation_spread_deg(obs) > 57
    for eye_to_hand in (True, False):
        with pytest.raises(ValueError, match="second axis"):
            solve(obs, K, dist, eye_to_hand)


def test_rank_deficiency_and_translation_units() -> None:
    """SVD rejects dependent columns and converts translation error to output-frame mm."""
    jac = np.vstack((np.diag(np.arange(1, 13)), np.zeros((12, 12))))
    diagnostics = fit_diagnostics(jac, np.r_[np.zeros(12), np.ones(12)])
    assert diagnostics['scaled_jacobian_condition'] == pytest.approx(1)
    assert diagnostics['camera_translation_std_mm'] == pytest.approx(1000 / np.arange(1, 4))
    assert diagnostics['board_translation_std_mm'] == pytest.approx(1000 / np.arange(7, 10))
    jac[:, 0] = jac[:, 1]
    with pytest.raises(ValueError, match="Rank-deficient"):
        fit_diagnostics(jac, np.ones(24))


@pytest.mark.parametrize("eye_to_hand", [True, False])
def test_pose_uncertainty_tracks_pixel_noise(eye_to_hand: bool) -> None:
    """Greater corner noise raises the fitted camera and board standard errors."""
    results = []
    for noise in (.05, .2):
        _, _, obs = simulate(eye_to_hand, np.zeros(5), noise)
        _, _, diagnostics = solve_with_diagnostics(obs, K, np.zeros(5), eye_to_hand)
        assert diagnostics['axis_excitation_deg'] > 1
        assert np.isfinite(diagnostics['scaled_jacobian_condition'])
        results.append(diagnostics)
    for key in ('camera_translation_std_mm', 'board_translation_std_mm'):
        low, high = (np.asarray(result[key]) for result in results)
        assert low.shape == (3,)
        assert np.all((high > low) & (low > 0))


def test_check_uses_measured_square(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                    capsys: pytest.CaptureFixture) -> None:
    """The camera-only command uses the same physical scale as the offline solver."""
    board = Board(**C.BOARDS[C.DEFAULT_BOARD])
    gray = board.board.generateImage((1400, 1000), marginSize=70)
    camera = SimpleNamespace(info=dict(model="fake", serial="0"), K=K, dist=np.zeros(5),
                             grab=lambda: cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), close=Mock())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(calibrate, "open_camera", lambda *args: camera)
    distances = []
    for square in (0.04, 0.036):
        monkeypatch.setattr(sys, "argv", ["calibrate", "--camera", "realsense",
                                         "--check", "--square", str(square)])
        calibrate.main()
        output = capsys.readouterr().out
        distances.append(float(output.split('distance to the board: ')[1].split()[0]))
    assert distances[1] == pytest.approx(.9 * distances[0], abs=.001)
    assert (tmp_path / "charuco_check.jpg").is_file()
    assert camera.close.call_count == 2


@pytest.mark.parametrize("square", [0., -0.01, np.nan, np.inf])
def test_invalid_square(square: float) -> None:
    """A scale error is explicit before opening the camera."""
    with pytest.raises(ValueError, match="Square length"):
        calibrate.board_spec(C.DEFAULT_BOARD, square)


@pytest.mark.parametrize("failure", ["return", "protective", "emergency", "image"])
def test_capture_failure_preserves_completed_images(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                     failure: str) -> None:
    """A failed return or second write aborts collection and keeps earlier captures usable."""
    args = SimpleNamespace(ip="mock", manual=False, seed=0, rot_deg=10, settle=0,
                           eye_in_hand=False, board=C.DEFAULT_BOARD, square=None)
    camera = SimpleNamespace(info={}, K=K, dist=np.zeros(5),
                             grab=lambda: np.zeros((100, 100, 3), np.uint8))
    receive, control = Mock(), Mock()
    receive.getActualTCPPose.return_value = [0.] * 6
    receive.getActualQ.return_value = [0.] * 6
    receive.isProtectiveStopped.side_effect = lambda: failure == "protective" and control.moveL.call_count == 3
    receive.isEmergencyStopped.side_effect = lambda: failure == "emergency" and control.moveL.call_count == 3
    control.moveL.side_effect = [True, True, failure != "return"]
    monkeypatch.setitem(sys.modules, 'rtde_control', SimpleNamespace(RTDEControlInterface=lambda ip: control))
    monkeypatch.setitem(sys.modules, 'rtde_receive', SimpleNamespace(RTDEReceiveInterface=lambda ip: receive))
    monkeypatch.setattr(calibrate, 'make_targets', lambda *args: [[.1] * 6, [.2] * 6])
    if failure == "image":
        imwrite = cv2.imwrite
        monkeypatch.setattr(cv2, 'imwrite', lambda path, img: path.endswith('000.png') and imwrite(path, img))
    error = OSError if failure == "image" else RuntimeError
    message = "001.png" if failure == "image" else "(?i)return to start"
    with pytest.raises(error, match=message):
        calibrate.collect(args, camera, Board(**C.BOARDS[C.DEFAULT_BOARD]), tmp_path)
    control.stopScript.assert_called_once()
    saved = json.loads((tmp_path / "session.json").read_text())["captures"]
    assert len(saved) == (1 if failure == "image" else 2)
    assert all((tmp_path / item["image"]).is_file() for item in saved)


def test_offline_session_with_measured_scale(tmp_path: Path) -> None:
    """Replay rendered captures all the way from image files to the published diagnostics."""
    cam, brd, obs = simulate(True, np.zeros(5), 0)
    spec = calibrate.board_spec(C.DEFAULT_BOARD, 0.036)
    board = Board(**spec)
    artwork = board.board.generateImage((1400, 1000))
    source = np.float32([[0, 0], [1400, 0], [1400, 1000], [0, 1000]])
    corners = np.column_stack([source * (spec['square'] / 200), np.zeros(4)])
    captures = []
    for i, observation in enumerate(obs[:12]):
        pose = inv_T(cam) @ observation.ee2base @ brd
        dst = project(pose, corners, K, np.zeros(5))
        warp = cv2.getPerspectiveTransform(source, dst.astype(np.float32))
        frame = cv2.warpPerspective(artwork, warp, (1920, 1080), borderValue=255)
        name = f"{i}.png"
        assert cv2.imwrite(str(tmp_path / name), frame)
        captures.append(dict(image=name, tcp_pose=calibrate.T_to_vec(observation.ee2base).tolist()))
    session = dict(K=K.tolist(), dist=[0.] * 5, board=C.DEFAULT_BOARD, square=0.036,
                   eye_in_hand=False, captures=captures)
    (tmp_path / 'session.json').write_text(json.dumps(session))
    estimate = calibrate.solve_session(tmp_path)
    result = json.loads((tmp_path / 'result.json').read_text())
    assert result['square_m'] == .036
    assert len(result['per_image_px']) == 12
    assert result['held_out_px'] < 1
    assert len(result['camera_translation_std_mm']) == 3
    assert np.linalg.norm(estimate[:3, 3] - cam[:3, 3]) < .005
    np.testing.assert_allclose(np.loadtxt(tmp_path / 'cam2base_pose.txt'), estimate)
    (tmp_path / "0.png").unlink()
    with pytest.raises(OSError, match="0.png"):
        calibrate.solve_session(tmp_path)
