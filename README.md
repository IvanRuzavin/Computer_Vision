# How far is it? Object detection with distance from a single camera

A Computer Vision final exam project. One USB webcam plus an NVIDIA Jetson Orin Nano: the program
**finds objects** in the image and **estimates how far away** each one is, live.

<p align="center"><img src="docs/images/demo.gif" alt="Live demo: boxes with distances on the left, depth map on the right" width="100%"></p>

*Left: what the camera sees, with every detected object and two distance estimates. Right: the depth map
(warm = near, cold = far). Recorded live on the Jetson.*

---

## The task

The exam asks for a practical Computer Vision application: pick a problem, use a public dataset, implement a
solution in Python, and evaluate it honestly (when does it work, when does it fail).

**Problem:** a robot, a smart doorbell or an assistive device for blind people needs to know two things:
**what** is in front of it and **how far away** it is. A normal camera only gives a flat picture, so the
distance has to be worked out from the image.

**Our approach:** compare two very different ways of getting the distance from one image.

| | Method 1: depth network | Method 2: geometry |
|---|---|---|
| Idea | A neural network has seen millions of images and learned how far things usually are | A known object looks smaller the further away it is |
| How | *Depth Anything V2* outputs a distance for every pixel | distance = focal length × real height ÷ height in pixels |
| Works for | anything in the image | only objects with a known size (person, bottle, cup) |
| Shown as | `net 3.09 m` | `geo 2.45 m` |

Objects are found with **YOLO11** (80 everyday object types).

---

## The hardware

<p align="center"><img src="docs/images/jetson_orin_nano_super_devkit.jpg" alt="NVIDIA Jetson Orin Nano Super Developer Kit" width="60%"></p>
<p align="center"><sub>NVIDIA Jetson Orin Nano Super Developer Kit (image: NVIDIA)</sub></p>

- **NVIDIA Jetson Orin Nano 8 GB** is a small computer with a graphics processor (GPU) built for running AI
  on the device itself, without the cloud. It uses about 25 W.
- **Samsung 970 EVO 250 GB SSD** as its disk.
- **A USB webcam** (640 × 480 pixels).
- A laptop to set everything up.

The Jetson runs **JetPack 6.2.1** (NVIDIA's Ubuntu 22.04 with CUDA 12.6 and TensorRT 10.3).
How it was installed is described step by step in the setup guides:

- 🪟 **[Setup from a Windows PC](docs/SETUP_WINDOWS.md)**: what was actually done for this project, including every problem and its fix
- 🐧 **[Setup from a Linux PC](docs/SETUP_LINUX.md)**: the shorter, officially supported route

---

## How it works

```
webcam ─> remove lens distortion ─┬─> YOLO11 ──────────────> boxes: "person", "bottle", ...
                                  │                                │
                                  ├─> Depth Anything V2 ─> depth map ─> median depth in the box ─> net
                                  │                                │
                                  └─> focal length f ─────────> f × real height ÷ box height ─────> geo
```

### Step 1: Camera calibration

Every lens bends the image a little. Our webcam bends it a lot (barrel distortion: straight lines curve
outwards). By photographing a checkerboard 27 times from different angles, OpenCV measures exactly
how the lens bends the image, and the camera's **focal length** (how strongly it "zooms").

<p align="center"><img src="docs/images/calibration_undistort.jpg" alt="Checkerboard before and after undistortion" width="90%"></p>

| Result | Value |
|---|---|
| Accuracy (reprojection error) | **0.14 pixels** (below 0.5 is considered good) |
| Focal length | 641 pixels |
| Field of view | 53° × 41° |

The checkerboard was shown on a laptop screen (a screen is perfectly flat), with 2 cm squares.

### Step 2: The depth network

*Depth Anything V2* (Small, "metric indoor" version) turns one image into a **depth map**: a distance in
metres for every pixel. It is a Vision Transformer that was trained on large image collections and then
fine-tuned on computer-generated indoor rooms, so it answers in metres.

<p align="center"><img src="docs/images/depth_maps.jpg" alt="Depth maps produced by the network" width="100%"></p>

It sees the room layout and people very clearly. It struggles with small and thin objects and with things
very close to the camera.

### Step 3: Object detection and both distances

**YOLO11n** finds objects. For each box the program reads the median depth in the middle of the box
(method 1, `net`) and, if the object's real height is known, uses geometry (method 2, `geo`).
Geometry refuses (`cut off`) when the object touches the image border, because then the box is not the
whole object.

<p align="center"><img src="docs/images/yolo_detections.jpg" alt="Detections with net and geo distances" width="100%"></p>

To run fast, YOLO is converted with NVIDIA **TensorRT** (16-bit precision):

| | Whole app | Depth network | YOLO |
|---|---|---|---|
| YOLO in PyTorch | 10 FPS | 47 ms | 28 ms |
| YOLO in **TensorRT** | 11 FPS | 48 ms | **9 ms** (3× faster) |

The depth network is now the slowest part.

---

## Results

### 1. Tape-measure test (our own data)

A bottle (27 cm) at 0.5–2 m, a person (1.75 m) at 3.5–5 m and a plain wall at 1–3 m, measured with a
tape measure, 30 frames each.

<p align="center"><img src="docs/images/measurement_plots.png" alt="Estimated vs. true distance, and error vs. distance" width="100%"></p>

| | Geometry (`geo`) | Depth network (`net`) |
|---|---|---|
| Bottle 0.5–2 m | **0.4–3 cm off** (0.7–2.6 %) | 0.7–3.7 m off (77–186 %) ❌ |
| Person 3.5–5 m | **0.6–8 cm off** (0.1–2.2 %) | 6–65 cm too far (1–18 %) |
| Wall 1–3 m | not possible (unknown size) | 4–13 cm off (2–8 %) ✅ |
| **Average** | **3 cm (1.3 %)** | 85 cm (62 %) |

- **Geometry is very precise**, but only for objects with a known size that are fully visible.
  Its error grows with distance², as the theory predicts (dashed lines): far objects are only a few pixels tall.
- **The depth network is good on large surfaces** (walls, people at a distance) but **fails on thin objects**:
  for the bottle it mostly measures the wall behind it.

### 2. Public dataset: NYU Depth V2

The depth network was tested on **[NYU Depth V2](https://www.kaggle.com/datasets/soumikrakshit/nyu-depth-v2)**:
indoor photos where a Kinect sensor measured the true distance of every pixel. The 654 test images were split
into 100 images to learn one correction factor and 554 images to test on
([notebook](analysis/nyu_depth_eval.ipynb), run in Google Colab).

| | Average error (AbsRel) | Typical error (RMSE) | Pixels within 25 % |
|---|---|---|---|
| Raw network output | 38 % | 1.02 m | 30 % |
| × correction factor 0.75 | **14 %** | **0.47 m** | **84 %** |

The network consistently says things are **about 1.34× further away** than they are. The Jetson test showed the
same (the person was measured too far). One simple correction factor fixes most of it.
A larger network input helps too: at 518 pixels instead of 364 the error drops from 38 % to 22 %, but it is about 2× slower.

### What we learned

- One camera can measure distance well **if you know the size** of the object (1.3 % error).
- A depth network works on **everything** but needs care: it can be off by a constant factor and misses thin objects.
- The two methods complement each other: geometry for known objects, the network for everything else.

**Ideas for improvement:** apply the 0.75 correction factor in the app, convert the depth network to TensorRT
too (faster, so a larger input becomes affordable), track objects over time for steadier numbers.

---

## Run it

After the [setup](docs/SETUP_WINDOWS.md), on the Jetson desktop:

```bash
cd ~/Computer_Vision/jetson
python3 01_camera_test.py      # check the camera, save checkerboard photos with "s"
python3 02_calibrate.py        # calibrate the camera from those photos
python3 03_depth_live.py       # live depth map, click to read distances
python3 04_detect_distance.py --model yolo11n.engine     # the application
python3 05_measure_distance.py --true 1.0 --target bottle --model yolo11n.engine   # tape-measure test
```
Then on any computer: `python analysis/analyze_measurements.py` for the tables and plots.
All settings (camera, checkerboard, object heights) are in [`jetson/config.py`](jetson/config.py).

## Project files

| Path | What it is |
|---|---|
| [`jetson/`](jetson) | the application: camera test, calibration, depth map, detection, measurement |
| [`analysis/`](analysis) | tape-measure analysis and the NYU Depth V2 notebook |
| [`setup/`](setup) | install scripts for the Jetson, plus a driver fix for flashing from Windows |
| [`docs/`](docs) | setup guides and README images |

## Project history

The original plan was **stereo vision** with two e-con cameras: two cameras side by side, like human eyes.
It turned out their driver only exists for the older Jetson Nano and their cables do not fit the Orin Nano,
so the project switched to one webcam and the two methods above.

## Credits

[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) ·
[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) ·
[NYU Depth V2](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html) ·
[OpenCV](https://opencv.org) · board image: [NVIDIA](https://docs.nvidia.com/jetson/orin-nano-devkit/user-guide/latest/index.html)
