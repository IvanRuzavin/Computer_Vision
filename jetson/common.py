"""Building blocks shared by the numbered scripts: camera, undistortion, depth, helpers."""

import sys
import time

import cv2
import numpy as np

import config


# --- Camera ------------------------------------------------------------------

def open_camera(index=config.CAMERA_INDEX):
    """Opens a USB webcam. Uses V4L2 on Linux (Jetson), the default backend elsewhere."""
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if config.USE_MJPG:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, config.FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always the newest frame, no lag
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera {index}.\n"
            "  - Is it plugged in?           ls /dev/video*\n"
            "  - Is CAMERA_INDEX in config.py right? (/dev/video0 -> 0)")
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Camera {index} opened but delivers no image.")
    h, w = frame.shape[:2]
    if (w, h) != (config.WIDTH, config.HEIGHT):
        print(f"Note: camera gives {w}x{h} instead of {config.WIDTH}x{config.HEIGHT}. "
              "Set WIDTH/HEIGHT in config.py to what it gives, then recalibrate.")
    return cap


def read_frame(cap):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("The camera stopped delivering frames.")
    return frame


# --- Calibration / undistortion ----------------------------------------------

class Undistorter:
    """Loads the calibration, removes lens distortion and knows the focal length."""

    def __init__(self, path=config.CALIB_FILE):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run 02_calibrate.py first.")
        c = np.load(path)
        self.image_size = tuple(int(v) for v in c["image_size"])  # (width, height)
        K, D = c["K"], c["D"]
        # alpha=0: crop to the area that is valid after undistortion (no black borders).
        self.K_new, _ = cv2.getOptimalNewCameraMatrix(K, D, self.image_size, 0)
        self.maps = cv2.initUndistortRectifyMap(K, D, None, self.K_new, self.image_size, cv2.CV_16SC2)
        # Vertical focal length: the pinhole method uses box HEIGHTS.
        self.focal_px = float(self.K_new[1, 1])

    def __call__(self, frame):
        h, w = frame.shape[:2]
        if (w, h) != self.image_size:
            raise ValueError(f"Frame is {w}x{h}, but the calibration was made at "
                             f"{self.image_size[0]}x{self.image_size[1]}.")
        return cv2.remap(frame, *self.maps, cv2.INTER_LINEAR)


# --- Method 1: depth network -------------------------------------------------

class DepthNet:
    """Depth Anything V2 (metric): one image in, distance in metres for every pixel out.

    The model is a Vision Transformer (DINOv2 encoder) with a DPT decoder. The metric
    version was fine-tuned on synthetic indoor scenes (Hypersim) to output metres directly.
    """

    MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet statistics
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, model_name=config.DEPTH_MODEL, input_height=config.DEPTH_INPUT_HEIGHT):
        import torch
        from transformers import AutoModelForDepthEstimation

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        print(f"Loading {model_name} on {self.device} ...")
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name)
        self.model = self.model.to(self.device, self.dtype).eval()
        self.input_height = int(input_height) // 14 * 14  # the ViT works on 14x14 patches

    def preprocess(self, bgr):
        h, w = bgr.shape[:2]
        in_h = self.input_height
        in_w = max(14, round(w * in_h / h / 14) * 14)  # keep aspect ratio, multiple of 14
        rgb = cv2.cvtColor(cv2.resize(bgr, (in_w, in_h), interpolation=cv2.INTER_CUBIC),
                           cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0 - self.MEAN) / self.STD
        x = self.torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)
        return x.to(self.device, self.dtype)

    def __call__(self, bgr):
        """Returns depth in metres with the same size as the input image. 0 = invalid."""
        h, w = bgr.shape[:2]
        with self.torch.inference_mode():
            out = self.model(pixel_values=self.preprocess(bgr)).predicted_depth
        depth = out[0].float().cpu().numpy()
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        depth[(depth < config.MIN_DEPTH_M) | (depth > config.MAX_DEPTH_M)] = 0
        return depth


def region_depth(depth, x1, y1, x2, y2, shrink=0.5, min_valid=0.05):
    """Median depth inside a box.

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


def colorize_depth(depth):
    """Near = warm (red/yellow), far = cold (blue), invalid = black."""
    near, far = config.MIN_DEPTH_M, 5.0
    scaled = np.clip((far - depth) / (far - near), 0, 1)
    color = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    color[depth <= 0] = 0
    return color


# --- Method 2: pinhole geometry ----------------------------------------------

def pinhole_distance(class_name, y1, y2, focal_px, image_height, margin_frac=0.02):
    """Z = f * H / h for classes with a known real height.

    Returns (distance, reason). distance is None when the method cannot be used:
    unknown class, or the box (almost) touches the top/bottom image border (object
    probably cut off, so the box height is not the object height).
    """
    real_h = config.KNOWN_HEIGHTS_M.get(class_name)
    if real_h is None:
        return None, "unknown size"
    margin = margin_frac * image_height  # 2 % of the height, ~10 px at 480
    if y1 <= margin or y2 >= image_height - margin:
        return None, "cut off"
    box_h = y2 - y1
    if box_h < 2:
        return None, "too small"
    return focal_px * real_h / box_h, ""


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
