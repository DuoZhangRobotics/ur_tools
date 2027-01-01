# ChArUco hand-eye calibration with pixel refinement (ZED and RealSense)

Separate from the older `calibrate_eye_to_hand.py` / `calibrate_eye_in_hand.py`, which are unchanged.

| | older scripts | this package |
|---|---|---|
| Initial value | PARK | PARK |
| Refined | camera pose + board origin position | camera pose + full board mounting pose |
| Error | 3D position of the board origin | pixel error of every detected corner, robust to outliers |
| Cameras | RealSense | ZED and RealSense |

## Use

Run `pip install -e .` from the repository root. ZED capture also needs the ZED SDK with `pyzed`.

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
- Use `--square` in metres for a scaled print. The preview, capture, and replay commands all
  apply the same scale to the markers. Replay uses the saved measurement unless you override
  it or select another board.
- Tilt the TCP about at least two independent axes. A large sweep about a single axis leaves
  the camera and board offsets along that axis indistinguishable.

**Safety:** there is no confirmation before the robot moves. Targets are checked for the robot's safety limits and reachability, not for collisions with the table, the
board, cables or the camera. Keep the e-stop within reach, or use `--manual`.

## Output

`calibration_results/charuco_<camera>_<time>/`:

- `cam2base_pose.txt` (or `cam2ee_pose.txt`): 4x4 matrix, same format as the older scripts. It maps camera points to the
  robot base (or end-effector). The files used by other code are not overwritten: copy it yourself.
- `result.json`: errors, board mounting pose, per-image error.
- `session.json`, `images/`: raw data for solving again.

If an image write or the return to the starting pose fails, collection reports the failure
and stops before solving. The session file retains the successfully saved captures for replay.

## Reading the result

With at least ten usable images, five-fold validation scores each image on a fit trained
on other images. The millimetre values approximate the lateral size of the pixel residual
at the board depth. Even a small residual can accompany a large camera position error.

- `axis_excitation_deg` measures how much the least-varying tool direction moves. The solver
  uses the arcsine of its RMS deviation from the mean direction. Fits below 1 degree,
  including individual validation folds, need more tilt about an independent axis.
- `scaled_jacobian_condition` is the ratio of largest to smallest singular value of the
  column-normalized refinement Jacobian. Larger values indicate weaker observability.
  The solver rejects rank-deficient fits.
- `camera_translation_std_mm` and `board_translation_std_mm` estimate local XYZ standard
  errors in each output frame from the residuals and robust fit Jacobian. They assume
  independent corner noise and fixed intrinsics, board dimensions, and TCP readings.
  Systematic errors in those inputs require separate checks.

The end-effector pose is the TCP pose reported by the controller: do not change the TCP setting between calibration and
use when the camera is on the arm.

## Tests

Run `python -m pytest tests/test_charuco_refine.py` for the offline calibration tests.
The default `python -m pytest` command includes them.
