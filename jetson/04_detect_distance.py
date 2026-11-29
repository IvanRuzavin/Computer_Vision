"""Phase 4: object detection + stereo distance, the final application.

For every frame:
  1. rectify the pair (02_calibrate.py result)
  2. disparity -> depth map with StereoSGBM
  3. YOLO finds objects in the rectified LEFT image
  4. distance of each object = median depth in the centre of its box

Examples:
  python3 04_detect_distance.py
  python3 04_detect_distance.py --model yolo11n.engine          # TensorRT, much faster
  python3 04_detect_distance.py --classes person bottle --record demo.mp4

Keys: d = toggle depth view,  s = snapshot,  q/Esc = quit
"""

import argparse
import time

import cv2
from ultralytics import YOLO

import config
from common import (DepthEstimator, FPSCounter, Rectifier, StereoCamera, colorize_disparity,
                    put_text, region_depth)


def distance_color(meters):
    """Red when close, yellow in the middle, green when far."""
    if meters is None:
        return (200, 200, 200)
    if meters < 1.0:
        return (0, 0, 255)
    if meters < 2.5:
        return (0, 220, 255)
    return (0, 220, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11n.pt", help=".pt (PyTorch) or .engine (TensorRT)")
    parser.add_argument("--conf", type=float, default=0.4, help="minimum detection confidence")
    parser.add_argument("--classes", nargs="*", help="only these class names, e.g. person cup")
    parser.add_argument("--record", help="also write the shown video to this .mp4 file")
    args = parser.parse_args()

    rectifier = Rectifier()
    depth_est = DepthEstimator(rectifier.focal_px, rectifier.baseline_m)
    model = YOLO(args.model, task="detect")
    names = model.names
    class_ids = None
    if args.classes:
        lookup = {name: i for i, name in names.items()}
        class_ids = [lookup[c] for c in args.classes]

    camera = StereoCamera()
    fps = FPSCounter()
    show_depth, writer = True, None
    s = depth_est.scale

    try:
        while True:
            left, right = camera.read()
            rect_l, rect_r = rectifier.rectify(left, right)

            t0 = time.perf_counter()
            disparity, depth = depth_est.compute(rect_l, rect_r)
            t1 = time.perf_counter()
            result = model.predict(rect_l, conf=args.conf, classes=class_ids, verbose=False)[0]
            t2 = time.perf_counter()

            view = depth_est.downscale(rect_l)
            for box, cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                      result.boxes.conf.tolist()):
                # Boxes are in full-resolution coordinates; the depth map is scaled by s.
                x1, y1, x2, y2 = (v * s for v in box)
                meters = region_depth(depth, x1, y1, x2, y2)
                color = distance_color(meters)
                label = f"{names[int(cls)]} {conf:.2f}  " + (f"{meters:.2f} m" if meters else "? m")
                cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                put_text(view, label, (int(x1) + 3, max(15, int(y1) - 6)), 0.5, color)

            put_text(view, f"{fps.tick():4.1f} FPS  depth {1000 * (t1 - t0):.0f} ms  "
                           f"detect {1000 * (t2 - t1):.0f} ms", (10, view.shape[0] - 12))
            both = cv2.hconcat([view, colorize_disparity(disparity, depth_est.num_disparities)])

            if args.record:  # the recording always contains both panels
                if writer is None:
                    h, w = both.shape[:2]
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
                writer.write(both)

            cv2.imshow("stereo detection", both if show_depth else view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("d"):
                show_depth = not show_depth
            if key == ord("s"):
                config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                path = config.SNAPSHOT_DIR / time.strftime("detect_%Y%m%d_%H%M%S.png")
                cv2.imwrite(str(path), view)
                print(f"Saved {path}")
    finally:
        camera.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
