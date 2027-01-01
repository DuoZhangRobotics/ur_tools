# ChArUco hand-eye calibration with pixel refinement (ZED and RealSense)

Separate from the older `calibrate_eye_to_hand.py` / `calibrate_eye_in_hand.py`, which are unchanged.

| | older scripts | this package |
|---|---|---|
| Initial value | PARK | PARK |
| Refined | camera pose + board origin position | camera pose + full board mounting pose |
| Error | 3D position of the board origin | pixel error of every detected corner, robust to outliers |
| Cameras | RealSense | ZED and RealSense |

## Use

Run from the repository root (`pip install -e .`; the ZED also needs the ZED SDK with `pyzed`).

```bash
M="python -m ur_tools.camera.charuco_refine.calibrate"

# 1. is the board found? (camera only, saves charuco_check.jpg)
$M --camera zed --board 7x5_40mm --check

# 2. move the robot so that the board faces the camera, then run. The robot STARTS MOVING AT ONCE:
#    27 poses around the start pose (up to 10 cm away per axis), back to the start, then the calibration
$M --camera zed --board 7x5_40mm --ip ROBOT_IP

# solve a saved session again, e.g. with the square length measured with calipers
$M --from_session calibration_results/charuco_zed_... --square 0.0399
```

- RealSense: `--camera realsense` (`--serial`, `--resolution 1920x1080` if needed).
- Camera on the arm, board fixed: add `--eye_in_hand`.
- Move the arm by hand in freedrive instead: add `--manual`.
- Boards, motion range and speed are in `config.py`.

**Safety:** there is no confirmation before the robot moves. Targets are checked for the robot's safety limits and reachability, not for collisions with the table, the
board, cables or the camera. Keep the e-stop within reach, or use `--manual`.

## Output

`calibration_results/charuco_<camera>_<time>/`:

- `cam2base_pose.txt` (or `cam2ee_pose.txt`): 4x4 matrix, same format as the older scripts. It maps camera points to the
  robot base (or end-effector). The files used by other code are not overwritten: copy it yourself.
- `result.json`: errors, board mounting pose, per-image error.
- `session.json`, `images/`: raw data for solving again.

The held-out error (each image scored by a calibration that did not use it) is the number to trust. A fit error above
about 1 px usually means that the board is bent, loosely mounted, still shaking, or that the square length is wrong.

The end-effector pose is the TCP pose reported by the controller: do not change the TCP setting between calibration and
use when the camera is on the arm.

## Tests

`python -m pytest ur_tools/camera/charuco_refine` (synthetic data, no hardware).
