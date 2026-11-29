"""Phase 3: live disparity / depth map, with sliders to tune StereoSGBM.

Left half: rectified left image. Right half: disparity (warm = near, cold = far, black = no match).
Click anywhere on the image to read the distance at that point.

Keys:
  p      print the current slider values (copy them into config.py)
  s      save a snapshot for the report (left image, colour disparity, raw depth .npy)
  q/Esc  quit
"""

import time

import cv2
import numpy as np

import config
from common import (DepthEstimator, FPSCounter, Rectifier, StereoCamera, colorize_disparity,
                    put_text, region_depth)

WINDOW = "depth"
clicked = None  # (x, y) in depth-map coordinates


def on_mouse(event, x, y, flags, param):
    global clicked
    if event == cv2.EVENT_LBUTTONDOWN:
        width = param  # width of one half of the view
        clicked = (x % width, y)


def add_sliders():
    nothing = lambda _: None
    cv2.createTrackbar("numDisp/16", WINDOW, config.NUM_DISPARITIES // 16, 16, nothing)
    cv2.createTrackbar("blockSize", WINDOW, config.BLOCK_SIZE, 15, nothing)
    cv2.createTrackbar("uniqueness", WINDOW, config.UNIQUENESS_RATIO, 30, nothing)
    cv2.createTrackbar("speckleWin", WINDOW, config.SPECKLE_WINDOW, 200, nothing)
    cv2.createTrackbar("speckleRange", WINDOW, config.SPECKLE_RANGE, 8, nothing)


def read_sliders():
    get = lambda name: cv2.getTrackbarPos(name, WINDOW)
    return (max(1, get("numDisp/16")) * 16, max(3, get("blockSize")), get("uniqueness"),
            get("speckleWin"), max(1, get("speckleRange")))


def main():
    rectifier = Rectifier()
    depth_est = DepthEstimator(rectifier.focal_px, rectifier.baseline_m)
    print(f"Calibration: f = {rectifier.focal_px:.1f} px, baseline = {rectifier.baseline_m * 100:.2f} cm")
    camera = StereoCamera()
    fps = FPSCounter()

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    add_sliders()

    try:
        while True:
            depth_est.set_params(*read_sliders())
            left, right = camera.read()
            rect_l, rect_r = rectifier.rectify(left, right)
            t0 = time.perf_counter()
            disparity, depth = depth_est.compute(rect_l, rect_r)
            match_ms = (time.perf_counter() - t0) * 1000

            small_l = depth_est.downscale(rect_l)
            color = colorize_disparity(disparity, depth_est.num_disparities)
            # The first numDisparities columns can never be matched (no partner pixel exists).
            cv2.line(color, (depth_est.num_disparities, 0),
                     (depth_est.num_disparities, color.shape[0]), (128, 128, 128), 1)

            if clicked:
                x, y = clicked
                d = region_depth(depth, x - 6, y - 6, x + 6, y + 6, shrink=1.0)
                text = f"{d:.2f} m" if d else "no depth"
                for img in (small_l, color):
                    cv2.drawMarker(img, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
                    put_text(img, text, (x + 10, y - 10), 0.7)

            view = cv2.hconcat([small_l, color])
            put_text(view, f"{fps.tick():4.1f} FPS   SGBM {match_ms:.0f} ms   "
                           f"valid {np.count_nonzero(depth) / depth.size:.0%}",
                     (10, view.shape[0] - 12))
            cv2.setMouseCallback(WINDOW, on_mouse, small_l.shape[1])
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("p"):
                print("\n# paste into config.py")
                for name, value in depth_est.params().items():
                    print(f"{name} = {value}")
            if key == ord("s"):
                config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                stem = config.SNAPSHOT_DIR / time.strftime("depth_%Y%m%d_%H%M%S")
                cv2.imwrite(f"{stem}_left.png", small_l)
                cv2.imwrite(f"{stem}_disparity.png", color)
                np.save(f"{stem}_depth.npy", depth)
                print(f"Saved {stem}_*")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
