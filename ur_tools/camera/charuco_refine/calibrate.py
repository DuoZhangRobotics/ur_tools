"""Hand-eye calibration with a ChArUco board, for ZED and RealSense cameras. See README.md.

    python -m ur_tools.camera.charuco_refine.calibrate --camera zed --check
    python -m ur_tools.camera.charuco_refine.calibrate --camera zed --ip ROBOT_IP              # starts moving at once
    python -m ur_tools.camera.charuco_refine.calibrate --from_session calibration_results/...  # solve again, offline
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from ur_tools.camera.charuco_refine import config as C
from ur_tools.camera.charuco_refine.cameras import open_camera
from ur_tools.camera.charuco_refine.solver import (Board, Observation, T_to_vec, board_pose, errors, held_out_errors,
                                                   make_T, orientation_spread_deg, solve_with_diagnostics, vec_to_T)


def make_targets(start, rot_deg, seed):
    """Grid of TCP poses around `start` (serpentine order), each with a random rotation about the TCP."""
    rng, T0, out = np.random.default_rng(seed), vec_to_T(start), []
    xs, ys, zs = (np.linspace(-C.OFFSETS[a], C.OFFSETS[a], n) for a, n in zip("xyz", C.GRID))
    row = 0
    for iz, z in enumerate(zs):
        for y in ys if iz % 2 == 0 else ys[::-1]:
            for x in xs if row % 2 == 0 else xs[::-1]:
                R = T0[:3, :3] @ cv2.Rodrigues(np.radians(rng.uniform(-rot_deg, rot_deg, 3)))[0]
                out.append(T_to_vec(make_T(R, T0[:3, 3] + [x, y, z])).tolist())
            row += 1
    return out


def board_spec(name: str, square: float | None) -> dict:
    """Apply a measured print scale to both square and marker lengths."""
    spec = dict(C.BOARDS[name])
    if square is not None:
        if not np.isfinite(square) or square <= 0:
            raise ValueError("Square length must be positive and finite in metres")
        spec.update(square=square, marker=spec["marker"] * square / spec["square"])
    return spec


def save_image(path: str | Path, image: np.ndarray) -> None:
    """Require a successful write before reporting or recording an image."""
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Failed to save calibration image {path}")


def check(cam, board, out="charuco_check.jpg"):
    img = cam.grab()
    ids, px = board.detect(img)
    print(f"{cam.info['model']} {cam.info['serial']}: {len(ids)} of {len(board.points)} corners found")
    if len(ids):
        cv2.aruco.drawDetectedCornersCharuco(img, px.astype(np.float32).reshape(-1, 1, 2), ids.reshape(-1, 1))
    T = board_pose(board.points[ids], px, cam.K, cam.dist) if len(ids) >= C.MIN_CORNERS else None
    if T is not None:
        print(f"distance to the board: {np.linalg.norm(T[:3, 3]):.3f} m")
    save_image(out, img)
    print(f"saved {out}")


def collect(args, cam, board, out):
    """Move (or let the user move) the robot, save an image and the robot pose at every stop."""
    from rtde_control import RTDEControlInterface
    from rtde_receive import RTDEReceiveInterface
    rtde_r = RTDEReceiveInterface(args.ip)
    start = list(rtde_r.getActualTCPPose())
    targets = [] if args.manual else make_targets(start, args.rot_deg, args.seed)
    for i, t in enumerate(targets):
        print(f"  target {i:2d}: {np.round(t, 3).tolist()}")
    # The targets are only checked for safety limits and reachability, NOT for collisions.
    print("Starting. Collisions are NOT checked: keep the e-stop within reach.")

    (out / "images").mkdir(parents=True)
    session = dict(camera=cam.info, K=cam.K.tolist(), dist=cam.dist.tolist(), board=args.board, square=args.square,
                   eye_in_hand=args.eye_in_hand, captures=[])

    def capture():
        time.sleep(args.settle)
        for _ in range(3):
            q0 = np.array(rtde_r.getActualQ())
            img, tcp = cam.grab(), list(rtde_r.getActualTCPPose())
            if np.abs(np.array(rtde_r.getActualQ()) - q0).max() < 1e-4:
                break
            print("  robot still moving, taking the image again")
        else:
            print("  robot did not stand still: image skipped")
            return
        name = f"images/{len(session['captures']):03d}.png"
        save_image(out / name, img)
        session["captures"].append(dict(image=name, tcp_pose=tcp, joints=q0.tolist()))
        pending = out / "session.json.tmp"
        pending.write_text(json.dumps(session, indent=1))
        pending.replace(out / "session.json")
        print(f"  {name}: {len(board.detect(img)[0])} corners")

    def require_running(stage: str) -> None:
        """Report a controller stop even if the blocking move returned success."""
        if rtde_r.isProtectiveStopped() or rtde_r.isEmergencyStopped():
            raise RuntimeError(f"{stage}: robot in protective or emergency stop")

    def move(target: list[float], stage: str) -> bool:
        """Check controller feedback on both sides of every automatic move."""
        require_running(stage)
        reached = rtde_c.moveL(target, C.TOOL_VEL, C.TOOL_ACC)
        require_running(stage)
        return reached

    rtde_c = RTDEControlInterface(args.ip)
    try:
        if args.manual:
            while True:
                rtde_c.teachMode()
                done = input("Move the arm by hand, then Enter = capture, q = finish: ").strip().lower() == "q"
                rtde_c.endTeachMode()
                if done:
                    break
                capture()
        else:
            for i, t in enumerate(targets):
                print(f"({i + 1}/{len(targets)})")
                if not (rtde_c.isPoseWithinSafetyLimits(t) and rtde_c.getInverseKinematicsHasSolution(t)):
                    print("  not reachable, skipped")
                    continue
                if move(t, f"target {i + 1}"):
                    capture()
                else:
                    print("  target not reached, skipped")
            print("back to the start pose")
            if not move(start, "return to start"):
                raise RuntimeError("Return to start failed; calibration images saved so far are available for replay")
    finally:
        if args.manual:
            rtde_c.endTeachMode()
        rtde_c.stopScript()


def solve_session(out, board_name=None, square=None):
    """Detect the board in the saved images, calibrate, report and save the result next to the images."""
    s = json.loads((out / "session.json").read_text())
    K, dist, e2h = np.array(s["K"]), np.array(s["dist"]), not s["eye_in_hand"]
    name = board_name or s["board"]
    if square is None and name == s["board"]:
        square = s.get("square")
    spec = board_spec(name, square)
    board, obs = Board(**spec), []
    for c in s["captures"]:
        image_path = out / c["image"]
        image = cv2.imread(str(image_path))
        if image is None:
            raise OSError(f"Cannot read calibration image {image_path}")
        ids, px = board.detect(image)
        T = board_pose(board.points[ids], px, K, dist) if len(ids) >= C.MIN_CORNERS else None
        if T is None:
            print(f"{c['image']}: {len(ids)} corners, not used")
            continue
        obs.append(Observation(c["image"], vec_to_T(c["tcp_pose"]), board.points[ids], px, T))
    print(f"{len(obs)} of {len(s['captures'])} images usable")
    if len(obs) < C.MIN_FRAMES:
        print(f"WARNING: fewer than {C.MIN_FRAMES} usable images")

    cam_pose, brd_pose, diagnostics = solve_with_diagnostics(obs, K, dist, e2h)
    print(f"axis excitation: {diagnostics['axis_excitation_deg']:.2f} deg, "
          f"scaled Jacobian condition: {diagnostics['scaled_jacobian_condition']:.1f}")
    print("camera translation standard errors [mm, XYZ]:",
          np.round(diagnostics["camera_translation_std_mm"], 3))
    px, mm = errors(cam_pose, brd_pose, obs, K, dist, e2h)
    spread = orientation_spread_deg(obs)
    print(f"fit error:      {px.mean():.2f} px / {mm.mean():.2f} mm (worst image {obs[px.argmax()].name}: {px.max():.2f} px)")
    hpx = hmm = None
    if len(obs) >= 10:
        hpx, hmm = (float(v.mean()) for v in held_out_errors(obs, K, dist, e2h))
        print(f"held-out error: {hpx:.2f} px / {hmm:.2f} mm (5-fold, images not used for the calibration)")
    if spread < 30:
        print(f"WARNING: the robot orientation varies by only {spread:.0f} deg; use larger rotations")
    if px.mean() > 1:
        print("WARNING: fit error above 1 px. Is the board flat and rigidly mounted, and the square size right?")

    label = "cam2base" if e2h else "cam2ee"
    np.savetxt(out / f"{label}_pose.txt", cam_pose, delimiter=" ")
    (out / "result.json").write_text(json.dumps({
        label: cam_pose.tolist(), "board2ee" if e2h else "board2base": brd_pose.tolist(), "board": name,
        "square_m": spec["square"], "fit_px": float(px.mean()), "fit_mm": float(mm.mean()), "held_out_px": hpx,
        "held_out_mm": hmm, "orientation_spread_deg": float(spread),
        **diagnostics, "per_image_px": {o.name: float(e) for o, e in zip(obs, px)}},
        indent=1, allow_nan=False))
    print(f"{label}:\n{np.array2string(cam_pose, precision=5, suppress_small=True)}\nsaved to {out}")
    return cam_pose


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", choices=["zed", "realsense"])
    ap.add_argument("--serial", help="camera serial number, when several are connected")
    ap.add_argument("--resolution", help="ZED: HD2K (default), HD1080, HD720; RealSense: 1280x720 (default), 1920x1080")
    ap.add_argument("--fps", type=int)
    ap.add_argument("--board", choices=list(C.BOARDS), help=f"board in config.py (default {C.DEFAULT_BOARD})")
    ap.add_argument("--square", type=float, help="measured square length [m], if it differs from config.py")
    ap.add_argument("--eye_in_hand", action="store_true", help="camera on the arm, board fixed (default: eye-to-hand)")
    ap.add_argument("--ip", help="robot IP address")
    ap.add_argument("--manual", action="store_true", help="move the arm by hand (freedrive) instead of automatic targets")
    ap.add_argument("--rot_deg", type=float, default=C.ROT_DEG, help="random rotation per axis [deg]")
    ap.add_argument("--settle", type=float, default=C.SETTLE_S, help="wait after each move [s]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="calibration_results", help="folder for the results")
    ap.add_argument("--check", action="store_true", help="only take one image and show whether the board is found")
    ap.add_argument("--from_session", type=Path, help="solve a saved session again, no camera or robot needed")
    args = ap.parse_args()

    if args.from_session:
        solve_session(args.from_session, args.board, args.square)
        return
    if not args.camera or not (args.check or args.ip):
        ap.error("--camera is required, and --ip unless --check is used")
    args.board = args.board or C.DEFAULT_BOARD
    board = Board(**board_spec(args.board, args.square))
    cam = open_camera(args.camera, args.serial, args.resolution, args.fps)
    out = Path(args.out) / f"charuco_{args.camera}_{time.strftime('%Y%m%d_%H%M%S')}"
    try:
        if args.check:
            check(cam, board)
            return
        collect(args, cam, board, out)
    finally:
        cam.close()
    solve_session(out)


if __name__ == "__main__":
    main()
