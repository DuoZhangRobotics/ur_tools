"""ZED and RealSense colour cameras with one interface: .K, .dist, .info, .grab() -> BGR image, .close()."""
import numpy as np


class ZedCamera:
    """Rectified left image of a ZED camera (so the distortion is zero)."""

    def __init__(self, resolution="HD2K", fps=15, serial=None):
        import pyzed.sl as sl
        self.sl, self.cam = sl, sl.Camera()
        init = sl.InitParameters()
        init.camera_resolution = getattr(sl.RESOLUTION, resolution)
        init.camera_fps = fps
        init.depth_mode = sl.DEPTH_MODE.NONE
        if serial:
            init.set_from_serial_number(int(serial))
        err = self.cam.open(init)
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"cannot open the ZED camera: {err}")
        self.runtime, self.mat = sl.RuntimeParameters(), sl.Mat()
        info = self.cam.get_camera_information()
        left = info.camera_configuration.calibration_parameters.left_cam
        self.K = np.array([[left.fx, 0, left.cx], [0, left.fy, left.cy], [0, 0, 1]], dtype=float)
        self.dist = np.zeros(5)
        self.info = {"type": "zed", "model": str(info.camera_model), "serial": str(info.serial_number),
                     "resolution": resolution}

    def grab(self, warmup=10):
        """Newest image; the first `warmup` frames are thrown away (old frames, exposure still settling)."""
        good = failed = 0
        while good < warmup + 1:
            if self.cam.grab(self.runtime) == self.sl.ERROR_CODE.SUCCESS:
                good += 1
            else:
                failed += 1
                if failed > 100:
                    raise RuntimeError("the ZED camera stopped delivering images")
        self.cam.retrieve_image(self.mat, self.sl.VIEW.LEFT)
        return np.ascontiguousarray(self.mat.get_data()[..., :3])

    def close(self):
        self.cam.close()


class RealSenseCamera:
    """Colour image of a RealSense camera, with the factory intrinsics of that stream."""

    def __init__(self, width=1280, height=720, fps=30, serial=None):
        import pyrealsense2 as rs
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        if serial:
            cfg.enable_device(str(serial))
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        profile = self.pipeline.start(cfg)
        try:
            intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.K, self.dist = realsense_intrinsics(intr, rs)
        except Exception:
            self.pipeline.stop()
            raise
        dev = profile.get_device()
        self.info = {"type": "realsense", "model": dev.get_info(rs.camera_info.name),
                     "serial": dev.get_info(rs.camera_info.serial_number), "resolution": f"{width}x{height}"}

    def grab(self, warmup=30):
        """Newest image; the first `warmup` frames are thrown away (old frames, exposure still settling)."""
        for _ in range(warmup + 1):
            frames = self.pipeline.wait_for_frames()
        return np.array(frames.get_color_frame().get_data())

    def close(self):
        self.pipeline.stop()


def realsense_intrinsics(intr, rs):
    """librealsense intrinsics -> (K, dist) for OpenCV. Only models that OpenCV can represent are accepted."""
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=float)
    dist = np.array(intr.coeffs, dtype=float)
    if np.any(np.abs(dist) > 1e-9) and intr.model != rs.distortion.brown_conrady:
        raise RuntimeError(f"distortion model {intr.model} with non-zero coefficients cannot be used with OpenCV")
    return K, dist


def open_camera(kind, serial=None, resolution=None, fps=None):
    """kind: zed or realsense. resolution: HD2K / HD1080 / HD720 for the ZED, WIDTHxHEIGHT for the RealSense."""
    opts = {k: v for k, v in (("serial", serial), ("fps", fps)) if v}
    if kind == "zed":
        return ZedCamera(resolution=resolution or "HD2K", **opts)
    if kind == "realsense":
        w, h = (int(v) for v in (resolution or "1280x720").lower().split("x"))
        return RealSenseCamera(width=w, height=h, **opts)
    raise ValueError(f"unknown camera type {kind!r}")
