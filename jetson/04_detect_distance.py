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
    # OpenCV colours are (Blue, Green, Red), not RGB.
    if meters is None:
        return (200, 200, 200)  # grey: no depth available
    if meters < 1.0:
        return (0, 0, 255)      # red
    if meters < 2.5:
        return (0, 220, 255)    # yellow
    return (0, 220, 0)          # green


def main():
    # --- Command-line options ---
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11n.pt", help=".pt (PyTorch) or .engine (TensorRT)")
    parser.add_argument("--conf", type=float, default=0.4, help="minimum detection confidence")
    parser.add_argument("--classes", nargs="*", help="only these class names, e.g. person cup")
    parser.add_argument("--record", help="also write the shown video to this .mp4 file")
    args = parser.parse_args()

    # --- Load everything once, before the loop (loading models is slow) ---
    undistort = Undistorter()   # calibration: undistortion + focal length
    depth_net = DepthNet()      # method 1: Depth Anything V2
    # YOLO11n pretrained on COCO (80 classes). A .engine file is the same network
    # converted by TensorRT: it runs about 3x faster on the Jetson's GPU.
    model = YOLO(args.model, task="detect")
    names = model.names  # class number -> name, e.g. 0 -> "person"
    class_ids = None     # None = show all 80 classes
    if args.classes:
        lookup = {name: i for i, name in names.items()}
        class_ids = [lookup[c] for c in args.classes]

    cap = open_camera()
    fps = FPSCounter()
    show_depth, writer = True, None

    try:
        while True:
            # 1. Grab a frame and remove the lens distortion.
            frame = undistort(read_frame(cap))
            h = frame.shape[0]

            # 2. Run both networks and time them separately (shown on screen,
            #    used for the speed table in the report).
            t0 = time.perf_counter()
            depth = depth_net(frame)
            t1 = time.perf_counter()
            result = model.predict(frame, conf=args.conf, classes=class_ids, verbose=False)[0]
            t2 = time.perf_counter()

            # 3. For every detected object: compute both distances and draw them.
            view = frame.copy()
            for box, cls, conf in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(),
                                      result.boxes.conf.tolist()):
                x1, y1, x2, y2 = box  # box corners in pixels (top-left, bottom-right)
                name = names[int(cls)]
                net_m = region_depth(depth, x1, y1, x2, y2)                         # method 1
                geo_m, why = pinhole_distance(name, y1, y2, undistort.focal_px, h)  # method 2
                color = distance_color(net_m)
                cv2.rectangle(view, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                # Two text lines above the box: "class confidence" and "net ... geo ...".
                # max(...) keeps the text inside the image for boxes at the very top.
                put_text(view, f"{name} {conf:.2f}", (int(x1) + 3, max(15, int(y1) - 24)), 0.5, color)
                text = "net " + (f"{net_m:.2f} m" if net_m else "?")
                text += "   geo " + (f"{geo_m:.2f} m" if geo_m else f"- ({why})")
                put_text(view, text, (int(x1) + 3, max(32, int(y1) - 6)), 0.5, color)

            # Status line: frame rate and how long each network took.
            put_text(view, f"{fps.tick():4.1f} FPS  depth {1000 * (t1 - t0):.0f} ms  "
                           f"detect {1000 * (t2 - t1):.0f} ms", (10, h - 12))
            # Camera view on the left, coloured depth map on the right.
            both = cv2.hconcat([view, colorize_depth(depth)])

            # 4. Optional video recording (the backup demo).
            if args.record:  # the recording always contains both panels
                if writer is None:
                    # Created on the first frame, when the output size is known.
                    # 10 = frames per second of the file, close to the real speed (~11 FPS).
                    hh, ww = both.shape[:2]
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 10, (ww, hh))
                writer.write(both)

            # 5. Show the window and react to keys.
            cv2.imshow("detection + distance", both if show_depth else view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # 27 = Esc
                break
            if key == ord("d"):
                show_depth = not show_depth
            if key == ord("s"):
                config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
                path = config.SNAPSHOT_DIR / time.strftime("detect_%Y%m%d_%H%M%S.png")
                cv2.imwrite(str(path), both)
                print(f"Saved {path}")
    finally:
        # Always free the camera, finish the video file and close the windows.
        cap.release()
        if writer is not None:
            writer.release()  # without this the .mp4 file would be broken
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
