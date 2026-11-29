"""Phase 5: object detection + distance, the final application.

For every frame:
  1. remove lens distortion (02_calibrate.py result)
  2. YOLO finds objects
  3. method 1: the depth network gives a depth map -> median depth in the centre of each box
  4. method 2: pinhole geometry Z = f * H / h for objects with a known real height
Both distances are shown, so you can compare them live.

Examples:
  python3 04_detect_distance.py
  python3 04_detect_distance.py --model yolo11n.engine          # TensorRT, much faster
  python3 04_detect_distance.py --classes person bottle --record ../data/demo.mp4

Keys: d = toggle depth view,  s = snapshot,  q/Esc = quit
"""

import argparse
import time

import cv2
from ultralytics import YOLO

import config
from common import (DepthNet, FPSCounter, Undistorter, colorize_depth, open_camera, pinhole_distance,
                    put_text, read_frame, region_depth)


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

    undistort = Undistorter()
    depth_net = DepthNet()
    model = YOLO(args.model, task="detect")
    names = model.names
    class_ids = None
    if args.classes:
        lookup = {name: i for i, name in names.items()}
        class_ids = [lookup[c] for c in args.classes]

    cap = open_camera()
    fps = FPSCounter()
    show_depth, writer = True, None

    try:
        while True:
            frame = undistort(read_frame(cap))
            h = frame.shape[0]

            t0 = time.perf_counter()
            depth = depth_net(frame)
            t1 = time.perf_counter()
            result = model.predict(frame, conf=args.conf, classes=class_ids, verbose=False)[0]
            t2 = time.perf_counter()

            view = frame.copy()
            for box, cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                      result.boxes.conf.tolist()):
                x1, y1, x2, y2 = box
                name = names[int(cls)]
                net_m = region_depth(depth, x1, y1, x2, y2)
                geo_m, why = pinhole_distance(name, y1, y2, undistort.focal_px, h)
                color = distance_color(net_m)
                cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                put_text(view, f"{name} {conf:.2f}", (int(x1) + 3, max(15, int(y1) - 24)), 0.5, color)
                text = "net " + (f"{net_m:.2f} m" if net_m else "?")
                text += "   geo " + (f"{geo_m:.2f} m" if geo_m else f"- ({why})")
                put_text(view, text, (int(x1) + 3, max(32, int(y1) - 6)), 0.5, color)

            put_text(view, f"{fps.tick():4.1f} FPS  depth {1000 * (t1 - t0):.0f} ms  "
                           f"detect {1000 * (t2 - t1):.0f} ms", (10, h - 12))
            both = cv2.hconcat([view, colorize_depth(depth)])

            if args.record:  # the recording always contains both panels
                if writer is None:
                    hh, ww = both.shape[:2]
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 10, (ww, hh))
                writer.write(both)

            cv2.imshow("detection + distance", both if show_depth else view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("d"):
                show_depth = not show_depth
            if key == ord("s"):
                config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                path = config.SNAPSHOT_DIR / time.strftime("detect_%Y%m%d_%H%M%S.png")
                cv2.imwrite(str(path), both)
                print(f"Saved {path}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
