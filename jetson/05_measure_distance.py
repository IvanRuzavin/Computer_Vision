"""Phase 5: accuracy test with a tape measure, the main numerical result of the project.

Put an object (a box with a printed texture works best) at a known distance in front of the
LEFT camera, aim the centre square at it, and press r. 30 frames are recorded into
data/measurements.csv. Repeat for e.g. 0.5, 0.75, 1, 1.5, 2, 3, 4, 5 m.

  python3 05_measure_distance.py --true 1.50 --label box

Keys: r = record 30 frames,  q/Esc = quit
Analyse afterwards (on any computer): python analysis/analyze_measurements.py
"""

import argparse
import csv
import time

import cv2

import config
from common import DepthEstimator, Rectifier, StereoCamera, put_text, region_depth

SAMPLES = 30
ROI = 20  # half size of the centre square, in depth-map pixels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--true", type=float, required=True, help="tape-measured distance in metres")
    parser.add_argument("--label", default="object", help="what is measured, e.g. box, person, wall")
    args = parser.parse_args()

    rectifier = Rectifier()
    depth_est = DepthEstimator(rectifier.focal_px, rectifier.baseline_m)
    camera = StereoCamera()
    remaining, rows = 0, []
    new_file = not config.MEASUREMENTS_FILE.exists()

    try:
        while True:
            left, right = camera.read()
            rect_l, rect_r = rectifier.rectify(left, right)
            _, depth = depth_est.compute(rect_l, rect_r)
            view = depth_est.downscale(rect_l)
            h, w = depth.shape
            x1, y1, x2, y2 = w // 2 - ROI, h // 2 - ROI, w // 2 + ROI, h // 2 + ROI
            measured = region_depth(depth, x1, y1, x2, y2, shrink=1.0)

            if remaining and measured is not None:
                rows.append(dict(true_m=args.true, measured_m=round(measured, 4), label=args.label,
                                 baseline_m=round(rectifier.baseline_m, 4),
                                 focal_px=round(depth_est.focal_px, 2), time=time.strftime("%H:%M:%S")))
                remaining -= 1
                if remaining == 0:
                    with open(config.MEASUREMENTS_FILE, "a", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                        if new_file:
                            writer.writeheader()
                            new_file = False
                        writer.writerows(rows)
                    values = [r["measured_m"] for r in rows]
                    print(f"true {args.true:.2f} m -> mean {sum(values) / len(values):.3f} m "
                          f"({len(values)} samples) saved to {config.MEASUREMENTS_FILE}")
                    rows = []

            cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
            put_text(view, f"true {args.true:.2f} m   measured " +
                     (f"{measured:.3f} m" if measured else "-"), (10, 25), 0.7)
            if remaining:
                put_text(view, f"recording... {remaining}", (10, 55), 0.7, (0, 0, 255))
            cv2.imshow("measure", view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r") and not remaining:
                remaining = SAMPLES
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
