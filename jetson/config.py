"""Project settings. Edit this file instead of changing values inside the scripts."""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CALIB_IMAGES_DIR = DATA_DIR / "calib_images"      # checkerboard images from 01_camera_test.py
CALIB_FILE = DATA_DIR / "camera_calib.npz"        # result of 02_calibrate.py
SNAPSHOT_DIR = DATA_DIR / "snapshots"             # images saved for the report
MEASUREMENTS_FILE = DATA_DIR / "measurements.csv" # tape-measure test, 05_measure_distance.py

# --- Camera ------------------------------------------------------------------
# USB webcam number: /dev/video0 -> 0. Check with:  ls /dev/video*
CAMERA_INDEX = 0
WIDTH, HEIGHT, FPS = 640, 480, 30
# Most USB webcams only reach 30 FPS at 640x480 and above when they send MJPG.
USE_MJPG = True

# --- Checkerboard (camera calibration) ---------------------------------------
# INNER corners (where four squares meet), not squares. A board of 10 x 7 squares has 9 x 6.
BOARD_INNER_CORNERS = (9, 6)
# Measure ONE square of your printout with a ruler, in metres.
SQUARE_SIZE_M = 0.020   # checkerboard shown on the laptop screen, one square measured = 2.0 cm

# --- Depth network (method 1) ------------------------------------------------
# Depth Anything V2, "metric indoor" version: predicts distance in metres from ONE image.
# Small = fast enough for the Jetson. Base/Large are more accurate but much slower.
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
# Height of the image fed to the network, must be a multiple of 14.
# 518 = the model's training size (best accuracy). 308 or 364 = faster.
DEPTH_INPUT_HEIGHT = 364
MIN_DEPTH_M = 0.1        # depths outside this range are treated as invalid
MAX_DEPTH_M = 10.0

# --- Pinhole geometry (method 2) ---------------------------------------------
# Distance from the size in the image:  Z = f * H / h
#   f  focal length in pixels (from calibration)
#   H  real height of the object in metres (below)
#   h  height of its bounding box in pixels
# Only classes listed here get a geometric distance. Measure YOUR objects with a ruler.
KNOWN_HEIGHTS_M = {
    "person": 1.75,
    "bottle": 0.27,
    "cup": 0.10,
    "chair": 0.85,
}
