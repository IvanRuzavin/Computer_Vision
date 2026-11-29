"""Phase 6: accuracy test with a tape measure, the main numerical result of the project.

Put an object at a known distance (measured from the camera lens) and press r.
30 frames are recorded into data/measurements.csv, with BOTH methods on the same object:
  net_m  depth network, median depth in the centre of the target's YOLO box
         (same as the application; with --target none: in the centre square of the image)
  geo_m  pinhole geometry Z = f*H/h from the same box (if the class has a known height)
With a target, only frames where YOLO finds it are recorded. The target closest to the
image centre is used. Repeat for several distances, e.g. bottle 0.5-2 m, person 3.5-5 m.

  python3 05_measure_distance.py --true 4.00 --target person --model yolo11n.engine
  python3 05_measure_distance.py --true 1.00 --target bottle --model yolo11n.engine
  python3 05_measure_distance.py --true 2.00 --target none --label wall    # depth network only

Keys: r = record 30 frames,  q/Esc = quit
Analyse afterwards (on any computer): python analysis/analyze_measurements.py
"""

import argparse
import csv
import time

import cv2
from ultralytics import YOLO

import config
from common import (DepthNet, Undistorter, open_camera, pinhole_distance, put_text, read_frame,
                    region_depth)

SAMPLES = 30  # frames recorded per press of "r": averaging 30 frames shows the noise too
ROI = 20  # half size of the centre square, in pixels
# Columns of measurements.csv. focal_px and known_height_m are stored so the analysis
# can draw the theoretical error curve without needing the calibration file.
FIELDS = ["true_m", "net_m", "geo_m", "target", "label", "focal_px", "known_height_m", "time"]


def main():
    # --- Command-line options ---
    parser = argparse.ArgumentParser()
    parser.add_argument("--true", type=float, required=True, help="tape-measured distance in metres")
    parser.add_argument("--target", default="person",
                        help="YOLO class for the pinhole method, or 'none' (depth network only)")
    parser.add_argument("--label", help="what is measured, e.g. box, wall (default: the target)")
    parser.add_argument("--model", default="yolo11n.pt")
    args = parser.parse_args()
    label = args.label or args.target
    use_geo = args.target != "none"  # "none" = measure a plain surface (no YOLO, no geometry)

    # --- Load calibration and models ---
    undistort = Undistorter()
    depth_net = DepthNet()
    model = YOLO(args.model, task="detect") if use_geo else None
    target_id = None
    if use_geo:
        # YOLO works with class numbers (person = 0, bottle = 39, ...): find ours by name.
        lookup = {name: i for i, name in model.names.items()}
        if args.target not in lookup:
            raise SystemExit(f"'{args.target}' is not a YOLO class.")
        target_id = lookup[args.target]
        if args.target not in config.KNOWN_HEIGHTS_M:
            print(f"Note: no known height for '{args.target}' in config.py, so no pinhole distance.")

    cap = open_camera()
    remaining, rows = 0, []  # remaining = frames still to record (0 = not recording)
    new_file = not config.MEASUREMENTS_FILE.exists()  # write the CSV header only once

    try:
        while True:
            frame = undistort(read_frame(cap))
            h, w = frame.shape[:2]
            depth = depth_net(frame)
            view = frame.copy()  # copy for drawing; the clean frame stays untouched

            net_m = geo_m = None
            if not use_geo:
                # Depth network only: centre square of the image
                x1, y1, x2, y2 = w // 2 - ROI, h // 2 - ROI, w // 2 + ROI, h // 2 + ROI
                net_m = region_depth(depth, x1, y1, x2, y2, shrink=1.0)  # use the whole square
                cv2.rectangle(view, (x1, y1), (x2, y2), (0, 255, 0), 2)
            else:
                # Both methods on the target box closest to the image centre
                boxes = model.predict(frame, conf=0.4, classes=[target_id], verbose=False)[0].boxes
                best = None
                for bx1, by1, bx2, by2 in boxes.xyxy.tolist():
                    # Distance of the box centre from the image centre ("Manhattan" distance).
                    dist = abs((bx1 + bx2) / 2 - w / 2) + abs((by1 + by2) / 2 - h / 2)
                    if best is None or dist < best[0]:
                        best = (dist, bx1, by1, bx2, by2)
                if best:
                    _, bx1, by1, bx2, by2 = best
                    # Method 1 and method 2 on exactly the same box, so they are comparable.
                    net_m = region_depth(depth, bx1, by1, bx2, by2)
                    geo_m, why = pinhole_distance(args.target, by1, by2, undistort.focal_px, h)
                    cv2.rectangle(view, (int(bx1), int(by1)), (int(bx2), int(by2)), (255, 200, 0), 2)
                    if geo_m is None:
                        put_text(view, why, (int(bx1) + 3, int(by1) + 18), 0.5, (255, 200, 0))

            # --- Recording: only frames with a valid depth-network value count ---
            if remaining and net_m is not None:
                rows.append(dict(true_m=args.true, net_m=round(net_m, 4),
                                 geo_m=round(geo_m, 4) if geo_m else "", target=args.target, label=label,
                                 focal_px=round(undistort.focal_px, 2),
                                 known_height_m=config.KNOWN_HEIGHTS_M.get(args.target, ""),
                                 time=time.strftime("%H:%M:%S")))
                remaining -= 1
                if remaining == 0:
                    # All 30 frames collected: append them to the CSV ("a" = append, so
                    # several runs at different distances end up in one file).
                    with open(config.MEASUREMENTS_FILE, "a", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=FIELDS)
                        if new_file:
                            writer.writeheader()
                            new_file = False
                        writer.writerows(rows)
                    # Short summary in the terminal, so you see the result immediately.
                    nets = [r["net_m"] for r in rows]
                    geos = [r["geo_m"] for r in rows if r["geo_m"] != ""]
                    msg = f"true {args.true:.2f} m -> net mean {sum(nets) / len(nets):.3f} m"
                    if geos:
                        msg += f", geo mean {sum(geos) / len(geos):.3f} m ({len(geos)} frames)"
                    print(msg + f"  saved to {config.MEASUREMENTS_FILE}")
                    rows = []

            # --- On-screen information ---
            put_text(view, f"true {args.true:.2f} m", (10, 25), 0.7)
            put_text(view, "net " + (f"{net_m:.3f} m" if net_m else "-") +
                     ("   geo " + (f"{geo_m:.3f} m" if geo_m else "-") if use_geo else ""), (10, 55), 0.7)
            if remaining:
                put_text(view, f"recording... {remaining}", (10, 85), 0.7, (0, 0, 255))
            cv2.imshow("measure", view)

            # --- Keyboard ---
            key = cv2.waitKey(1) & 0xFF  # also lets OpenCV redraw the window
            if key in (ord("q"), 27):  # 27 = Esc
                break
            if key == ord("r") and not remaining:
                remaining = SAMPLES
    finally:
        # Always free the camera and close the windows, even after an error.
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
