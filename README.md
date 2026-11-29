# Stereo Vision on Jetson Orin Nano: Object Detection with Distance Estimation

Two e-CAM50_CUNANO cameras form a stereo pair. The Jetson detects objects with YOLO and measures
how far away each one is from the disparity between the two images (Z = f·B/d).

```
cam L ─┐                               ┌─> YOLO (left image) ──────────────> boxes
       ├─> grab ─> rectify (calibration)┤                                        │
cam R ─┘                               └─> StereoSGBM ─> disparity ─> depth ─> median depth per box ─> "person 1.85 m"
```

## Project layout

| Path | Runs on | Purpose |
|---|---|---|
| `jetson/config.py` | — | all settings (camera IDs, resolution, checkerboard, matcher) |
| `jetson/common.py` | — | shared code: cameras, rectification, depth |
| `jetson/01_camera_test.py` | Jetson | live view of both cameras, save checkerboard pairs |
| `jetson/02_calibrate.py` | Jetson or laptop | stereo calibration → `data/stereo_calib.npz` |
| `jetson/03_depth_live.py` | Jetson | live depth map, tune the matcher with sliders |
| `jetson/04_detect_distance.py` | Jetson | **the final application** |
| `jetson/05_measure_distance.py` | Jetson | accuracy test with a tape measure |
| `analysis/analyze_measurements.py` | laptop | table and plots of the accuracy test |
| `data/` | — | your images, calibration, results (not in git) |

---

## Phase 0: Jetson setup

- [ ] **Flash JetPack** on the Orin Nano with NVIDIA's SD Card Image or SDK Manager.
- [ ] **Install the e-con camera driver.** Download the e-CAM50_CUNANO release package for
      *your exact JetPack / L4T version* from e-con's developer portal and follow its install
      guide. Check the version with `cat /etc/nv_tegra_release`.
- [ ] **Check that both cameras exist.**
  ```bash
  ls /dev/video*                                   # expect video0 and video1
  v4l2-ctl -d /dev/video0 --list-formats-ext       # note pixel format + resolutions
  ```
- [ ] **Test one camera with GStreamer, without Python** (on the Jetson's desktop):
  ```bash
  gst-launch-1.0 v4l2src device=/dev/video0 ! \
      "video/x-raw, width=1280, height=720, format=UYVY" ! videoconvert ! autovideosink
  ```
  If the format isn't `UYVY`, use the one `v4l2-ctl` listed and set `GST_FORMAT` in `config.py`.
- [ ] **Check that OpenCV has GStreamer support.**
  ```bash
  python3 -c "import cv2; print(cv2.__version__); print(cv2.getBuildInformation())" | grep -i gstreamer
  ```
  You need `GStreamer: YES`. JetPack's OpenCV has it.
  ⚠️ **Never `pip install opencv-python` on the Jetson.** That version has no GStreamer and hides the
  system one. `pip install ultralytics` installs it as a dependency, so run
  `pip uninstall -y opencv-python` after it and check again.
- [ ] **Install PyTorch + Ultralytics for Jetson** by following the Ultralytics *NVIDIA Jetson*
      guide (docs.ultralytics.com/guides/nvidia-jetson). It lists the right PyTorch wheels for each JetPack.
- [ ] Copy this repo to the Jetson (`git clone`).

## Phase 1: Mount the cameras and test them

- [ ] **Mount both cameras rigidly** on one bar (aluminium profile, 3-D print, even a stiff
      ruler), **6–12 cm apart**, lenses parallel, same height. If they move after calibration,
      you must calibrate again.
- [ ] `cd jetson && python3 01_camera_test.py`: both images should show at a stable FPS.
- [ ] **Left/right check:** hold a finger ~30 cm in front of the cameras. In the **LEFT** image it
      must appear **further to the right** than in the RIGHT image. If it doesn't, swap
      `LEFT_DEVICE` / `RIGHT_DEVICE` in `config.py`.
- [ ] Set both cameras to the same exposure if the e-con driver allows it (`v4l2-ctl -l` lists controls).
      Very different brightness hurts matching.

## Phase 2: Calibration

- [ ] **Print a checkerboard.** OpenCV's `pattern.png` (10 × 7 squares = **9 × 6 inner corners**)
      works. Glue it **flat** onto cardboard or a board, since a curved board ruins calibration.
- [ ] **Measure one square** with a ruler and set `SQUARE_SIZE_M` in `config.py` (e.g. 0.025 for 25 mm).
- [ ] Run `01_camera_test.py` and press **s** for **25–40 pairs**. Vary them: near and far,
      every corner of the image, tilted left/right/up/down. The board must be visible in both
      images (the status line turns green) and held still, because of the rolling shutter.
- [ ] `python3 02_calibrate.py --show`. Targets:
  - stereo RMS **< 0.5 px** (< 1 px is still usable)
  - baseline matches your ruler measurement within a few mm
  - rectification mean row difference **< 0.5 px**
  - in `data/rectified_preview.png` the same corner sits on the same green line in both halves
- [ ] If the results are bad, delete blurry pairs from `data/calib_images/` and recalibrate.
      Write the final numbers down, because they go into the report.

## Phase 3: Live depth map

- [ ] `python3 03_depth_live.py`: warm colours = near, cold = far, black = no match.
- [ ] Click on objects and check distances roughly with a tape measure.
- [ ] Tune with the sliders, then press **p** and copy the values into `config.py`:
  - `numDisp/16`: increase if close objects turn black (closest measurable Z = f·B / numDisparities)
  - `blockSize`: larger = smoother but loses thin objects
  - `uniqueness`, `speckle*`: higher = fewer wrong matches but more black holes
- [ ] Press **s** to save snapshots: a textured scene (works well) and a blank wall, a window or a
      shiny surface (fails). You need both kinds for the discussion.

## Phase 4: Detection + distance

- [ ] `python3 04_detect_distance.py`: the first run downloads `yolo11n.pt` (COCO, 80 classes).
- [ ] **Speed it up with TensorRT** and write down the FPS before and after for the report:
  ```bash
  yolo export model=yolo11n.pt format=engine half=True
  python3 04_detect_distance.py --model yolo11n.engine
  ```
- [ ] Record a **backup demo video** in case the live demo has problems on the day:
      `python3 04_detect_distance.py --record ../data/demo.mp4`

## Phase 5: Evaluation (the "Results" section)

- [ ] **Distance accuracy with a tape measure.** Use a textured box at 0.5, 0.75, 1, 1.5, 2, 3, 4, 5 m:
  ```bash
  python3 05_measure_distance.py --true 1.5 --label box      # press r, repeat for every distance
  ```
  Copy `data/measurements.csv` to the laptop: `python analysis/analyze_measurements.py`.
  You get a table plus `measured_vs_true.png` and `error_vs_distance.png` (measured error vs. the
  Z² theory curve).
- [ ] Repeat a few distances with a **person** and with a **plain wall** for comparison.
- [ ] **Speed table:** FPS and ms per stage (shown on screen) for PyTorch vs. TensorRT, and for
      `PROCESS_SCALE` 0.5 vs. 1.0.
- [ ] **Public dataset** (requirement 2): evaluate depth on **KITTI Stereo 2015** with
      laser-measured ground truth. A Colab notebook for this is the next step to write.

## Phase 6: Report and presentation

Map onto the required structure:

1. **Introduction:** robots and cars need *what* and *how far*; one camera can't measure distance.
2. **Dataset:** KITTI Stereo 2015 (link + example images), COCO (the detector's training data),
   your own calibration pairs and measurement set.
3. **Methodology:** pinhole model, calibration, rectification and epipolar geometry, SGBM, Z = f·B/d,
   YOLO, combining the two (median depth in the box centre). Explain *why* stereo and not
   monocular depth (metric scale, no training needed).
4. **Results:** calibration numbers, KITTI error, tape-measure table and plots, FPS table,
   good and bad snapshots.
5. **Conclusion and improvements:** hardware-synchronised cameras, wider baseline for longer range,
   NVIDIA VPI stereo on the hardware accelerator, learned stereo networks, tracking for steadier distances.

**Discussion points:** error grows with Z²; no texture or reflections give no depth; the
unsynchronised cameras break depth for fast motion; a box that is mostly background gives the
wrong median; occlusion near object edges.
