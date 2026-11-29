"""Phase 1: show both cameras side by side and save checkerboard pairs for calibration.

Keys:
  s      save the current pair (only when the board is found in BOTH images)
  f      save the current pair even without a board (e.g. pictures for the report)
  q/Esc  quit

Run on the Jetson:  python3 01_camera_test.py
"""

import cv2

import config
from common import FPSCounter, StereoCamera, put_text

DISPLAY_SCALE = 0.5  # the window shows half resolution; saved images are full resolution


def find_board(image):
    """Fast check whether the whole board is visible. Runs on a small image for speed."""
    small = cv2.resize(image, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, config.BOARD_INNER_CORNERS,
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    return small, found, corners


def main():
    config.CALIB_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    count = len(list(config.CALIB_IMAGES_DIR.glob("*_left.png")))
    camera = StereoCamera()
    fps = FPSCounter()
    print(f"Saving to {config.CALIB_IMAGES_DIR} ({count} pairs already there).")

    try:
        while True:
            left, right = camera.read()
            small_l, found_l, corners_l = find_board(left)
            small_r, found_r, corners_r = find_board(right)
            cv2.drawChessboardCorners(small_l, config.BOARD_INNER_CORNERS, corners_l, found_l)
            cv2.drawChessboardCorners(small_r, config.BOARD_INNER_CORNERS, corners_r, found_r)

            view = cv2.hconcat([small_l, small_r])
            put_text(view, "LEFT", (10, 25))
            put_text(view, "RIGHT", (small_l.shape[1] + 10, 25))
            status = "board: BOTH" if found_l and found_r else "board: -"
            put_text(view, f"{fps.tick():4.1f} FPS   {status}   saved: {count}", (10, view.shape[0] - 12),
                     color=(0, 255, 0) if found_l and found_r else (255, 255, 255))
            cv2.imshow("stereo camera test", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s") and not (found_l and found_r):
                print("Board not visible in both images, not saved (press f to force).")
            elif key in (ord("s"), ord("f")):
                stem = config.CALIB_IMAGES_DIR / f"pair_{count:03d}"
                cv2.imwrite(f"{stem}_left.png", left)
                cv2.imwrite(f"{stem}_right.png", right)
                count += 1
                print(f"Saved {stem}_left.png / _right.png")
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
