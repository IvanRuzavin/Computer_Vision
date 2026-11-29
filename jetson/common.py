"""Building blocks shared by the numbered scripts: camera, undistortion, depth, helpers.

Every script (01_... to 05_...) imports from here, so the camera, the calibration and the
two distance methods work exactly the same way in all of them.
"""

import sys
import time

import cv2
import numpy as np

import config


# --- Camera ------------------------------------------------------------------

def open_camera(index=config.CAMERA_INDEX):
    """Opens a USB webcam. Uses V4L2 on Linux (Jetson), the default backend elsewhere."""
    # V4L2 ("Video for Linux 2") is the Linux camera interface; on Windows/macOS
    # (e.g. testing on a laptop) OpenCV picks a suitable backend by itself.
    backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)

    # MJPG = the camera sends compressed JPEG frames. Raw (YUYV) frames are much bigger,
    # and over USB many webcams then drop to a low frame rate.
    if config.USE_MJPG:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, config.FPS)
    # Keep only one frame in the buffer. Otherwise, when processing is slower than the
    # camera, old frames pile up and the picture lags behind reality.
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always the newest frame, no lag

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera {index}.\n"
            "  - Is it plugged in?           ls /dev/video*\n"
            "  - Is CAMERA_INDEX in config.py right? (/dev/video0 -> 0)")

    # Read one test frame: some cameras "open" fine but never deliver an image.
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Camera {index} opened but delivers no image.")

    # A camera may ignore the requested size. The calibration is only valid for the
    # resolution it was made at, so warn loudly if they differ.
    h, w = frame.shape[:2]
    if (w, h) != (config.WIDTH, config.HEIGHT):
        print(f"Note: camera gives {w}x{h} instead of {config.WIDTH}x{config.HEIGHT}. "
              "Set WIDTH/HEIGHT in config.py to what it gives, then recalibrate.")
    return cap


def read_frame(cap):
    """Reads one frame (a BGR image as a numpy array) or stops with a clear error."""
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

        # K = camera matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]:
        #     fx, fy = focal length in pixels, (cx, cy) = optical centre.
        # D = distortion coefficients (k1, k2, p1, p2, k3) that describe how the lens bends lines.
        K, D = c["K"], c["D"]

        # Undistorting stretches the image, which leaves black curved borders.
        # alpha=0: crop to the area that is valid after undistortion (no black borders).
        # This gives a NEW camera matrix for the corrected image (slightly "zoomed in").
        self.K_new, _ = cv2.getOptimalNewCameraMatrix(K, D, self.image_size, 0)

        # Pre-compute, for every output pixel, where to fetch it from in the distorted
        # image. Done once here; each frame then only needs a fast lookup (remap).
        self.maps = cv2.initUndistortRectifyMap(K, D, None, self.K_new, self.image_size, cv2.CV_16SC2)

        # Vertical focal length: the pinhole method uses box HEIGHTS.
        # It comes from K_new because the distances are computed on the corrected image.
        self.focal_px = float(self.K_new[1, 1])

    def __call__(self, frame):
        """Returns the frame with lens distortion removed."""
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

    # The network was trained on images normalised with the ImageNet mean and standard
    # deviation (per colour channel, R G B). Our input must be normalised the same way.
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet statistics
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, model_name=config.DEPTH_MODEL, input_height=config.DEPTH_INPUT_HEIGHT):
        # Imported here (not at the top) so scripts that don't use the network,
        # like the calibration, start without loading PyTorch.
        import torch
        from transformers import AutoModelForDepthEstimation

        self.torch = torch
        # Run on the GPU if there is one. On the GPU use 16-bit floats (half precision):
        # about twice as fast and half the memory, with no visible loss in depth quality.
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        print(f"Loading {model_name} on {self.device} ...")
        # Downloads the weights from Hugging Face on the first run, then uses the cached copy.
        self.model = AutoModelForDepthEstimation.from_pretrained(model_name)
        # .eval() switches off training-only behaviour (e.g. dropout).
        self.model = self.model.to(self.device, self.dtype).eval()
        self.input_height = int(input_height) // 14 * 14  # the ViT works on 14x14 patches

    def preprocess(self, bgr):
        """OpenCV image (H x W x 3, BGR, 0-255) -> network input tensor (1 x 3 x h x w, normalised)."""
        h, w = bgr.shape[:2]
        in_h = self.input_height
        # The Vision Transformer cuts the image into 14x14 pixel patches,
        # so both sides must be multiples of 14.
        in_w = max(14, round(w * in_h / h / 14) * 14)  # keep aspect ratio, multiple of 14
        # OpenCV stores colours as BGR, the network expects RGB.
        rgb = cv2.cvtColor(cv2.resize(bgr, (in_w, in_h), interpolation=cv2.INTER_CUBIC),
                           cv2.COLOR_BGR2RGB)
        # Scale to 0..1, then normalise each channel with the ImageNet statistics.
        x = (rgb.astype(np.float32) / 255.0 - self.MEAN) / self.STD
        # PyTorch wants channels first (3 x h x w) plus a batch dimension (1 x 3 x h x w).
        x = self.torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)
        return x.to(self.device, self.dtype)

    def __call__(self, bgr):
        """Returns depth in metres with the same size as the input image. 0 = invalid."""
        h, w = bgr.shape[:2]
        # inference_mode: no gradients are needed (we only predict, never train),
        # which saves memory and time.
        with self.torch.inference_mode():
            out = self.model(pixel_values=self.preprocess(bgr)).predicted_depth
        # Back to a normal float32 numpy array on the CPU.
        depth = out[0].float().cpu().numpy()
        # The prediction has the network's input size; stretch it back to the camera image
        # so that YOLO's box coordinates line up with the depth map.
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        # Values outside the plausible range are marked invalid (0).
        depth[(depth < config.MIN_DEPTH_M) | (depth > config.MAX_DEPTH_M)] = 0
        return depth


def region_depth(depth, x1, y1, x2, y2, shrink=0.5, min_valid=0.05):
    """Median depth inside a box.

    Only the central part of the box is used (shrink=0.5 keeps the middle half),
    because box corners usually contain background. Returns None when too few
    pixels have a valid depth.
    """
    # Centre of the box and half of the shrunken width/height.
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    hw, hh = (x2 - x1) * shrink / 2, (y2 - y1) * shrink / 2
    # Clip the inner box to the image so we never index outside it.
    h, w = depth.shape
    xa, xb = int(max(0, cx - hw)), int(min(w, cx + hw))
    ya, yb = int(max(0, cy - hh)), int(min(h, cy + hh))
    patch = depth[ya:yb, xa:xb]
    if patch.size == 0:
        return None
    values = patch[patch > 0]  # ignore invalid pixels (0)
    # Need at least 5 valid pixels and at least 5 % of the patch, otherwise the answer
    # would be based on too little data.
    if values.size < max(5, min_valid * patch.size):
        return None
    # Median instead of mean: a few background pixels inside the box (much further away)
    # would pull a mean up, but barely move the median.
    return float(np.median(values))


def colorize_depth(depth):
    """Near = warm (red/yellow), far = cold (blue), invalid = black."""
    near, far = config.MIN_DEPTH_M, 5.0  # colour scale covers 0.1 .. 5 m
    # Map near -> 1 and far -> 0, so the TURBO colour map shows near as red, far as blue.
    scaled = np.clip((far - depth) / (far - near), 0, 1)
    color = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    color[depth <= 0] = 0  # invalid pixels black
    return color


# --- Method 2: pinhole geometry ----------------------------------------------

def pinhole_distance(class_name, y1, y2, focal_px, image_height, margin_frac=0.02):
    """Z = f * H / h for classes with a known real height.

    Returns (distance, reason). distance is None when the method cannot be used:
    unknown class, or the box (almost) touches the top/bottom image border (object
    probably cut off, so the box height is not the object height).

    Where the formula comes from (pinhole camera model): an object of real height H at
    distance Z appears h = f * H / Z pixels tall. Solving for Z gives Z = f * H / h.
    """
    real_h = config.KNOWN_HEIGHTS_M.get(class_name)
    if real_h is None:
        return None, "unknown size"
    # If the box reaches the top or bottom edge, part of the object is probably outside
    # the image. The box is then shorter than the object and Z would come out too large.
    margin = margin_frac * image_height  # 2 % of the height, ~10 px at 480
    if y1 <= margin or y2 >= image_height - margin:
        return None, "cut off"
    box_h = y2 - y1
    if box_h < 2:
        return None, "too small"  # avoids dividing by (almost) zero
    return focal_px * real_h / box_h, ""


# --- Small helpers -----------------------------------------------------------

class FPSCounter:
    """Frames per second, smoothed so the number on screen doesn't jump around."""

    def __init__(self, smoothing=0.9):
        self.smoothing, self.fps, self.last = smoothing, 0.0, time.perf_counter()

    def tick(self):
        """Call once per frame; returns the smoothed FPS."""
        now = time.perf_counter()
        current = 1.0 / max(now - self.last, 1e-6)  # FPS of this single frame
        self.last = now
        # Exponential moving average: 90 % old value + 10 % new value.
        self.fps = current if self.fps == 0 else self.smoothing * self.fps + (1 - self.smoothing) * current
        return self.fps


def put_text(image, text, org, scale=0.6, color=(255, 255, 255)):
    """Text with a dark outline, readable on any background."""
    # Draw the text twice: first thick and black (the outline), then thin in colour on top.
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
