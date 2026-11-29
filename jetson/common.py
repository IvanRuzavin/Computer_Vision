"""Building blocks shared by the numbered scripts: cameras, rectification, depth."""

import time

import cv2
import numpy as np

import config


# --- Cameras -----------------------------------------------------------------

def gst_pipeline(device):
    """GStreamer pipeline that delivers BGR frames to OpenCV.

    drop=true max-buffers=1 keeps only the newest frame, so the image is never
    behind reality when processing is slower than the camera.
    """
    return (
        f"v4l2src device=/dev/video{device} ! "
        f"video/x-raw, width={config.WIDTH}, height={config.HEIGHT}, "
        f"framerate={config.FPS}/1, format={config.GST_FORMAT} ! "
        "videoconvert ! video/x-raw, format=BGR ! "
        "appsink drop=true max-buffers=1 sync=false"
    )


def open_camera(device):
    if config.CAPTURE_BACKEND == "gstreamer":
        cap = cv2.VideoCapture(gst_pipeline(device), cv2.CAP_GSTREAMER)
    else:
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, config.FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open /dev/video{device} with backend '{config.CAPTURE_BACKEND}'.\n"
            "  - Does the device exist?            ls /dev/video*\n"
            "  - Does OpenCV have GStreamer?       python3 -c \"import cv2; print(cv2.getBuildInformation())\" | grep GStreamer\n"
            "  - Does the pipeline work by itself? see README, Phase 0"
        )
    return cap


class StereoCamera:
    """Two cameras read as one pair."""

    def __init__(self):
        self.left = open_camera(config.LEFT_DEVICE)
        self.right = open_camera(config.RIGHT_DEVICE)

    def read(self):
        # grab() both first, then retrieve(): the two exposures are as close in time
        # as possible, because the decoding happens after both are grabbed.
        ok_l = self.left.grab()
        ok_r = self.right.grab()
        if not (ok_l and ok_r):
            raise RuntimeError("A camera stopped delivering frames.")
        _, left = self.left.retrieve()
        _, right = self.right.retrieve()
        return left, right

    def release(self):
        self.left.release()
        self.right.release()


# --- Rectification -----------------------------------------------------------

class Rectifier:
    """Loads the calibration and warps image pairs so that rows line up."""

    def __init__(self, path=config.CALIB_FILE):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run 02_calibrate.py first.")
        c = np.load(path)
        self.image_size = tuple(int(v) for v in c["image_size"])  # (width, height)
        self.map_l = cv2.initUndistortRectifyMap(
            c["K1"], c["D1"], c["R1"], c["P1"], self.image_size, cv2.CV_16SC2)
        self.map_r = cv2.initUndistortRectifyMap(
            c["K2"], c["D2"], c["R2"], c["P2"], self.image_size, cv2.CV_16SC2)
        # After rectification both cameras share focal length f, and P2[0,3] = -f * B.
        self.focal_px = float(c["P1"][0, 0])
        self.baseline_m = float(abs(c["P2"][0, 3] / c["P2"][0, 0]))

    def rectify(self, left, right):
        h, w = left.shape[:2]
        if (w, h) != self.image_size:
            raise ValueError(f"Frame is {w}x{h}, but the calibration was made at "
                             f"{self.image_size[0]}x{self.image_size[1]}.")
        left = cv2.remap(left, *self.map_l, cv2.INTER_LINEAR)
        right = cv2.remap(right, *self.map_r, cv2.INTER_LINEAR)
        return left, right


# --- Depth -------------------------------------------------------------------

class DepthEstimator:
    """Semi-global block matching on a downscaled, rectified pair.

    Depth from disparity:  Z = f * B / d
      f  focal length in pixels (at the processing scale)
      B  baseline, distance between the cameras in metres
      d  disparity, horizontal shift of a point between the two images, in pixels
    """

    def __init__(self, focal_px, baseline_m, scale=config.PROCESS_SCALE):
        self.scale = scale
        self.focal_px = focal_px * scale   # f shrinks together with the image
        self.baseline_m = baseline_m
        self.matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=16, blockSize=5,
                                             mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.set_params(config.NUM_DISPARITIES, config.BLOCK_SIZE, config.UNIQUENESS_RATIO,
                        config.SPECKLE_WINDOW, config.SPECKLE_RANGE)

    def set_params(self, num_disparities, block_size, uniqueness, speckle_window, speckle_range):
        num_disparities = max(16, int(num_disparities) // 16 * 16)
        block_size = max(3, int(block_size) | 1)  # odd
        self.num_disparities = num_disparities
        m = self.matcher
        m.setNumDisparities(num_disparities)
        m.setBlockSize(block_size)
        # Smoothness penalties, the values recommended in the OpenCV documentation.
        m.setP1(8 * 3 * block_size ** 2)
        m.setP2(32 * 3 * block_size ** 2)
        m.setUniquenessRatio(int(uniqueness))
        m.setSpeckleWindowSize(int(speckle_window))
        m.setSpeckleRange(int(speckle_range))
        m.setDisp12MaxDiff(1)

    def params(self):
        m = self.matcher
        return dict(NUM_DISPARITIES=m.getNumDisparities(), BLOCK_SIZE=m.getBlockSize(),
                    UNIQUENESS_RATIO=m.getUniquenessRatio(),
                    SPECKLE_WINDOW=m.getSpeckleWindowSize(), SPECKLE_RANGE=m.getSpeckleRange())

    def downscale(self, image):
        if self.scale == 1.0:
            return image
        return cv2.resize(image, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def compute(self, rect_left, rect_right):
        """Returns (disparity, depth), both at the processing scale. 0 marks invalid pixels."""
        gray_l = cv2.cvtColor(self.downscale(rect_left), cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(self.downscale(rect_right), cv2.COLOR_BGR2GRAY)
        # SGBM returns fixed-point disparity with 4 fractional bits, hence / 16.
        disparity = self.matcher.compute(gray_l, gray_r).astype(np.float32) / 16.0
        depth = np.zeros_like(disparity)
        valid = disparity > 0.5
        depth[valid] = self.focal_px * self.baseline_m / disparity[valid]
        depth[(depth < config.MIN_DEPTH_M) | (depth > config.MAX_DEPTH_M)] = 0
        disparity[depth == 0] = 0
        return disparity, depth


def region_depth(depth, x1, y1, x2, y2, shrink=0.5, min_valid=0.05):
    """Median depth inside a box given in depth-map coordinates.

    Only the central part of the box is used (shrink=0.5 keeps the middle half),
    because box corners usually contain background. Returns None when too few
    pixels have a valid depth.
    """
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) * shrink / 2, (y2 - y1) * shrink / 2
    h, w = depth.shape
    xa, xb = int(max(0, cx - hw)), int(min(w, cx + hw))
    ya, yb = int(max(0, cy - hh)), int(min(h, cy + hh))
    patch = depth[ya:yb, xa:xb]
    if patch.size == 0:
        return None
    values = patch[patch > 0]
    if values.size < max(5, min_valid * patch.size):
        return None
    return float(np.median(values))


def colorize_disparity(disparity, num_disparities):
    scaled = np.clip(disparity / num_disparities * 255, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    color[disparity <= 0] = 0  # invalid = black
    return color


# --- Small helpers -----------------------------------------------------------

class FPSCounter:
    def __init__(self, smoothing=0.9):
        self.smoothing, self.fps, self.last = smoothing, 0.0, time.perf_counter()

    def tick(self):
        now = time.perf_counter()
        current = 1.0 / max(now - self.last, 1e-6)
        self.last = now
        self.fps = current if self.fps == 0 else self.smoothing * self.fps + (1 - self.smoothing) * current
        return self.fps


def put_text(image, text, org, scale=0.6, color=(255, 255, 255)):
    """Text with a dark outline, readable on any background."""
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
