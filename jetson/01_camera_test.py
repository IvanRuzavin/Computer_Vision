"""Phase 2: show the webcam and save checkerboard images for calibration.

Keys:
  s      save the current image (only when the whole board is found)
  f      save the current image even without a board (e.g. pictures for the report)
  q/Esc  quit

Run:  python3 01_camera_test.py
"""

import cv2

import config
from common import FPSCounter, open_camera, put_text, read_frame


SEARCH_SCALE = 0.5  # the live board check runs on a half-size image: ~4x faster on the Jetson CPU


def find_board(image):
    """Fast check whether the whole board is visible. Corners are returned in full-size coordinates.
    (02_calibrate.py searches again at full resolution with sub-pixel accuracy.)"""
    # Half the width and half the height = a quarter of the pixels to search.
    small = cv2.resize(image, None, fx=SEARCH_SCALE, fy=SEARCH_SCALE, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    # ADAPTIVE_THRESH + NORMALIZE_IMAGE: cope with uneven lighting.
    # FAST_CHECK: give up quickly when there is clearly no board (keeps the preview smooth).
    found, corners = cv2.findChessboardCorners(
        gray, config.BOARD_INNER_CORNERS,
        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    if found:
        corners = corners / SEARCH_SCALE  # scale the corners back to the full-size image
    return found, corners


def main():
    config.CALIB_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    # Continue numbering after images that are already there (img_000, img_001, ...).
    count = len(list(config.CALIB_IMAGES_DIR.glob("img_*.png")))
    cap = open_camera()
    fps = FPSCounter()
    print(f"Saving to {config.CALIB_IMAGES_DIR} ({count} images already there).")

    try:
        while True:
            frame = read_frame(cap)
            found, corners = find_board(frame)
            # Draw on a copy: the saved image must stay clean (no coloured corner marks).
            view = frame.copy()
            cv2.drawChessboardCorners(view, config.BOARD_INNER_CORNERS, corners, found)
            status = "board: FOUND" if found else "board: -"
            # Status line turns green when the board is found = ready to press "s".
            put_text(view, f"{fps.tick():4.1f} FPS   {status}   saved: {count}", (10, view.shape[0] - 12),
                     color=(0, 255, 0) if found else (255, 255, 255))
            cv2.imshow("camera test", view)

            key = cv2.waitKey(1) & 0xFF  # also lets OpenCV redraw the window
            if key in (ord("q"), 27):  # 27 = Esc
                break
            if key == ord("s") and not found:
                print("Board not found, not saved (press f to force).")
            elif key in (ord("s"), ord("f")):
                path = config.CALIB_IMAGES_DIR / f"img_{count:03d}.png"
                cv2.imwrite(str(path), frame)  # the clean frame, without drawings
                count += 1
                print(f"Saved {path}")
    finally:
        # Always free the camera and close the windows, even after an error.
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
