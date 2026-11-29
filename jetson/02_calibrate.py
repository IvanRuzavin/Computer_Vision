"""Phase 3: camera calibration from the checkerboard images saved by 01_camera_test.py.

Steps:
  1. find the board corners in every image (sub-pixel accuracy)
  2. calibrate              -> K (focal length fx, fy and optical centre cx, cy), D (lens distortion)
  3. check                  -> reprojection error per image (bad images can be deleted)
  4. save + preview         -> data/camera_calib.npz, data/undistort_preview.png

Run:  python3 02_calibrate.py           (add --show to see the preview in a window)
Works on the Jetson and on a laptop (only needs the saved images).

The idea: we know the exact 3-D shape of the board (a flat grid of squares of known size).
From many photos of it, OpenCV finds the camera parameters that best explain where the
corners appear in the images.
"""

import argparse
import sys

import cv2
import numpy as np

import config

# Stop criteria for the sub-pixel corner refinement: at most 50 iterations, or stop
# when a step moves the corner by less than 0.0001 px.
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)


def board_points():
    """3-D corner positions on the flat board (z = 0), in metres."""
    # The board defines its own coordinate system: corner (0,0) at the origin, the board
    # lying in the plane z = 0. A 9 x 6 board gives 54 points like (0,0,0), (0.02,0,0), ...
    cols, rows = config.BOARD_INNER_CORNERS
    grid = np.zeros((cols * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * config.SQUARE_SIZE_M
    return grid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", action="store_true", help="show the undistorted preview in a window")
    args = parser.parse_args()

    paths = sorted(config.CALIB_IMAGES_DIR.glob("img_*.png"))
    if not paths:
        sys.exit(f"No images in {config.CALIB_IMAGES_DIR}. Capture some with 01_camera_test.py.")

    # --- Step 1: find the corners in every image ---
    # obj_points = where the corners are in 3-D (same for every image),
    # img_points = where they appear in each image (2-D pixels).
    obj_points, img_points, used = [], [], []
    image_size = None
    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        image_size = gray.shape[::-1]  # (width, height)
        found, corners = cv2.findChessboardCorners(
            gray, config.BOARD_INNER_CORNERS, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not found:
            print(f"  skip {path.name}: board not found")
            continue
        # The first detection is only accurate to about 1 px. cornerSubPix refines each
        # corner inside an 11 x 11 window to a fraction of a pixel.
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), SUBPIX_CRITERIA)
        obj_points.append(board_points())
        img_points.append(corners)
        used.append(path)

    print(f"Board found in {len(used)} of {len(paths)} images.")
    if len(used) < 10:
        sys.exit("Fewer than 10 usable images. Capture more (aim for 20-30) and try again.")

    # --- Step 2: calibrate ---
    # Finds K (camera matrix), D (distortion) and, for every image, the board's pose
    # (rvecs = rotation, tvecs = translation). rms = the average reprojection error.
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(obj_points, img_points, image_size, None, None)
    print(f"\nRMS reprojection error: {rms:.3f} px   (good: < 0.5, usable: < 1.0)")
    print(f"fx = {K[0, 0]:.1f} px   fy = {K[1, 1]:.1f} px   cx = {K[0, 2]:.1f}   cy = {K[1, 2]:.1f}")
    print(f"distortion k1 k2 p1 p2 k3 = {np.round(D.ravel(), 4)}")
    # Field of view from the focal length: half the image width seen under half the angle,
    # tan(angle / 2) = (width / 2) / f.
    fov_h = 2 * np.degrees(np.arctan(image_size[0] / (2 * K[0, 0])))
    fov_v = 2 * np.degrees(np.arctan(image_size[1] / (2 * K[1, 1])))
    print(f"field of view: {fov_h:.1f} deg horizontal, {fov_v:.1f} deg vertical")

    # --- Step 3: check each image ---
    # Reprojection error: project the known 3-D corners back into the image with the
    # found parameters and measure how far they land from the detected corners.
    # Error per image: images with a much larger error than the rest are usually blurry.
    print("\nPer-image error (delete the worst images if they stand out, then run again):")
    errors = []
    for path, obj, img, rvec, tvec in zip(used, obj_points, img_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
        errors.append(float(np.sqrt(np.mean(np.sum((projected - img) ** 2, axis=2)))))  # RMS in px
    for i in np.argsort(errors)[::-1][:5]:  # the 5 worst images
        print(f"  {used[i].name}: {errors[i]:.3f} px")

    # --- Step 4: save + preview ---
    config.CALIB_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(config.CALIB_FILE, K=K, D=D, image_size=np.array(image_size), rms=rms)
    print(f"\nSaved {config.CALIB_FILE}")

    # Preview: original and undistorted side by side. Straight lines must look straight.
    image = cv2.imread(str(used[0]))
    K_new, _ = cv2.getOptimalNewCameraMatrix(K, D, image_size, 0)  # same as in common.Undistorter
    undistorted = cv2.undistort(image, K, D, None, K_new)
    preview = cv2.hconcat([image, undistorted])
    out = config.DATA_DIR / "undistort_preview.png"
    cv2.imwrite(str(out), preview)
    print(f"Saved {out}  (left: original, right: undistorted)")
    if args.show:
        cv2.imshow("original | undistorted", preview)
        cv2.waitKey(0)


if __name__ == "__main__":
    main()
