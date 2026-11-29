"""Phase 4: live depth map from the depth network.

Left: camera image. Right: depth (warm = near, cold = far, black = invalid).
Click anywhere on the image to read the distance at that point.

Keys:
  s      save a snapshot for the report (image, colour depth, raw depth .npy)
  q/Esc  quit

Run:  python3 03_depth_live.py
"""

import time

import cv2
import numpy as np

import config
from common import (DepthNet, FPSCounter, Undistorter, colorize_depth, open_camera, put_text,
                    read_frame, region_depth)

WINDOW = "depth"
clicked = None  # (x, y) in image coordinates


def on_mouse(event, x, y, flags, width):
    global clicked
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked = (x % width, y)  # a click on either half means the same point


def main():
    undistort = Undistorter()
    depth_net = DepthNet()
    cap = open_camera()
    fps = FPSCounter()
    cv2.namedWindow(WINDOW)

    try:
        while True:
            frame = undistort(read_frame(cap))
            t0 = time.perf_counter()
            depth = depth_net(frame)
            net_ms = (time.perf_counter() - t0) * 1000

            view, color = frame.copy(), colorize_depth(depth)
            if clicked:
                x, y = clicked
                d = region_depth(depth, x - 6, y - 6, x + 6, y + 6, shrink=1.0)
                text = f"{d:.2f} m" if d else "no depth"
                for img in (view, color):
                    cv2.drawMarker(img, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
                    put_text(img, text, (x + 10, y - 10), 0.7)

            both = cv2.hconcat([view, color])
            put_text(both, f"{fps.tick():4.1f} FPS   depth net {net_ms:.0f} ms", (10, both.shape[0] - 12))
            cv2.setMouseCallback(WINDOW, on_mouse, view.shape[1])
            cv2.imshow(WINDOW, both)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                stem = config.SNAPSHOT_DIR / time.strftime("depth_%Y%m%d_%H%M%S")
                cv2.imwrite(f"{stem}_image.png", frame)
                cv2.imwrite(f"{stem}_depth.png", color)
                np.save(f"{stem}_depth.npy", depth)
                print(f"Saved {stem}_*")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
