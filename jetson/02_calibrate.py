"""Phase 2: stereo calibration from the checkerboard pairs saved by 01_camera_test.py.

Steps:
  1. find the board corners in every pair (sub-pixel accuracy)
  2. calibrate each camera alone       -> K (focal length, optical centre), D (lens distortion)
  3. calibrate the pair                -> R, T (rotation and translation from left to right camera)
  4. compute the rectification         -> R1, R2, P1, P2: warps that make the image rows line up
  5. check: after rectification a corner must be on the same row in both images

Run:  python3 02_calibrate.py           (add --show to see the rectified preview)
Works on the Jetson and on a laptop (only needs the saved images).
"""

import argparse
import sys

import cv2
import numpy as np

import config

SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)


def board_points():
    """3-D corner positions on the flat board (z = 0), in metres."""
    cols, rows = config.BOARD_INNER_CORNERS
    grid = np.zeros((cols * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * config.SQUARE_SIZE_M
    return grid


def find_corners(gray):
    found, corners = cv2.findChessboardCorners(
        gray, config.BOARD_INNER_CORNERS, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not found:
        return None
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="show the rectified preview in a window")
    args = parser.parse_args()

    lefts = sorted(config.CALIB_IMAGES_DIR.glob("*_left.png"))
    if not lefts:
        sys.exit(f"No pairs in {config.CALIB_IMAGES_DIR}. Capture some with 01_camera_test.py.")

    obj_points, img_l, img_r, used = [], [], [], []
    image_size = None
    for path_l in lefts:
        path_r = path_l.with_name(path_l.name.replace("_left", "_right"))
        gray_l = cv2.imread(str(path_l), cv2.IMREAD_GRAYSCALE)
        gray_r = cv2.imread(str(path_r), cv2.IMREAD_GRAYSCALE)
        if gray_l is None or gray_r is None:
            print(f"  skip {path_l.name}: missing partner image")
            continue
        image_size = gray_l.shape[::-1]  # (width, height)
        corners_l, corners_r = find_corners(gray_l), find_corners(gray_r)
        if corners_l is None or corners_r is None:
            print(f"  skip {path_l.name}: board not found in both images")
            continue
        obj_points.append(board_points())
        img_l.append(corners_l)
        img_r.append(corners_r)
        used.append(path_l.name)

    print(f"Board found in {len(used)} of {len(lefts)} pairs.")
    if len(used) < 10:
        sys.exit("Fewer than 10 usable pairs. Capture more (aim for 25-40) and try again.")

    # Each camera alone. A good result has an RMS reprojection error below ~0.5 px.
    rms_l, K1, D1, _, _ = cv2.calibrateCamera(obj_points, img_l, image_size, None, None)
    rms_r, K2, D2, _, _ = cv2.calibrateCamera(obj_points, img_r, image_size, None, None)
    print(f"Left  camera RMS: {rms_l:.3f} px   fx={K1[0, 0]:.1f} fy={K1[1, 1]:.1f}")
    print(f"Right camera RMS: {rms_r:.3f} px   fx={K2[0, 0]:.1f} fy={K2[1, 1]:.1f}")

    # The pair. Intrinsics are kept fixed; only the relative pose R, T is estimated.
    rms_stereo, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        obj_points, img_l, img_r, K1, D1, K2, D2, image_size,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6),
        flags=cv2.CALIB_FIX_INTRINSIC)
    baseline = float(np.linalg.norm(T))
    print(f"Stereo RMS:       {rms_stereo:.3f} px")
    print(f"Baseline:         {baseline * 100:.2f} cm   (compare with a ruler!)")
    if T[0, 0] > 0:
        print("WARNING: the right camera is LEFT of the left one. Swap LEFT_DEVICE and "
              "RIGHT_DEVICE in config.py, recapture, and calibrate again.")

    # alpha=0: crop to the area valid in both images (no black borders).
    R1, R2, P1, P2, Q, roi_l, roi_r = cv2.stereoRectify(
        K1, D1, K2, D2, image_size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)

    # Check: after rectification, matching corners should differ in y by ~0 px.
    y_errors = []
    for corners_l, corners_r in zip(img_l, img_r):
        rect_l = cv2.undistortPoints(corners_l, K1, D1, R=R1, P=P1)
        rect_r = cv2.undistortPoints(corners_r, K2, D2, R=R2, P=P2)
        y_errors.append(np.abs(rect_l[:, 0, 1] - rect_r[:, 0, 1]))
    y_errors = np.concatenate(y_errors)
    print(f"Rectification:    mean row difference {y_errors.mean():.3f} px, "
          f"max {y_errors.max():.3f} px  (good: mean < 0.5)")

    config.CALIB_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(config.CALIB_FILE, K1=K1, D1=D1, K2=K2, D2=D2, R=R, T=T, R1=R1, R2=R2, P1=P1, P2=P2,
             Q=Q, image_size=np.array(image_size), rms_stereo=rms_stereo, baseline_m=baseline)
    print(f"Saved {config.CALIB_FILE}")

    # Preview: rectified first pair with horizontal lines. A feature must sit on the
    # same line in both halves. Good for the report too.
    first_l = cv2.imread(str(config.CALIB_IMAGES_DIR / used[0]))
    first_r = cv2.imread(str(config.CALIB_IMAGES_DIR / used[0].replace("_left", "_right")))
    map_l = cv2.initUndistortRectifyMap(K1, D1, R1, P1, image_size, cv2.CV_16SC2)
    map_r = cv2.initUndistortRectifyMap(K2, D2, R2, P2, image_size, cv2.CV_16SC2)
    preview = cv2.hconcat([cv2.remap(first_l, *map_l, cv2.INTER_LINEAR),
                           cv2.remap(first_r, *map_r, cv2.INTER_LINEAR)])
    for y in range(0, preview.shape[0], 40):
        cv2.line(preview, (0, y), (preview.shape[1], y), (0, 255, 0), 1)
    out = config.DATA_DIR / "rectified_preview.png"
    cv2.imwrite(str(out), preview)
    print(f"Saved {out}")
    if args.show:
        cv2.imshow("rectified (rows must line up)", cv2.resize(preview, None, fx=0.5, fy=0.5))
        cv2.waitKey(0)


if __name__ == "__main__":
    main()
