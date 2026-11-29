"""Project settings. Edit this file instead of changing values inside the scripts."""

from pathlib import Path

# --- Paths -------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CALIB_IMAGES_DIR = DATA_DIR / "calib_images"      # checkerboard pairs from 01_camera_test.py
CALIB_FILE = DATA_DIR / "stereo_calib.npz"        # result of 02_calibrate.py
SNAPSHOT_DIR = DATA_DIR / "snapshots"             # images saved for the report
MEASUREMENTS_FILE = DATA_DIR / "measurements.csv" # tape-measure test, 05_measure_distance.py

# --- Cameras -----------------------------------------------------------------
# "Left" means left as seen from BEHIND the cameras, looking the same way they look.
# If the depth map is garbage, the first thing to try is swapping these two numbers.
LEFT_DEVICE = 0
RIGHT_DEVICE = 1

WIDTH, HEIGHT, FPS = 1280, 720, 30

# "gstreamer": cv2.VideoCapture with a GStreamer pipeline (needs JetPack's OpenCV).
# "v4l2":      cv2.VideoCapture(device, cv2.CAP_V4L2), a fallback without GStreamer.
CAPTURE_BACKEND = "gstreamer"
# Pixel format the e-con driver delivers. Check with: v4l2-ctl -d /dev/video0 --list-formats-ext
GST_FORMAT = "UYVY"

# --- Checkerboard ------------------------------------------------------------
# INNER corners (where four squares meet), not squares. A board of 10 x 7 squares has 9 x 6.
BOARD_INNER_CORNERS = (9, 6)
# Measure ONE square of your printout with a ruler. All distances come out in this unit (metres).
SQUARE_SIZE_M = 0.025

# --- Stereo matching ---------------------------------------------------------
# Disparity is computed on a smaller image: much faster, slightly less precise.
PROCESS_SCALE = 0.5
NUM_DISPARITIES = 96     # at PROCESS_SCALE, must be a multiple of 16; larger = closer objects allowed
BLOCK_SIZE = 5           # odd number 3..11; larger = smoother but less detail
UNIQUENESS_RATIO = 10
SPECKLE_WINDOW = 100
SPECKLE_RANGE = 2

MIN_DEPTH_M = 0.2        # depths outside this range are treated as invalid
MAX_DEPTH_M = 10.0
