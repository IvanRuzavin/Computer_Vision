# Object Detection with Monocular Distance Estimation on Jetson Orin Nano

One USB webcam, one Jetson Orin Nano. The application finds objects with **YOLO** and estimates how far
away each one is, in two different ways, so they can be compared:

1. **Depth network:** *Depth Anything V2 (metric indoor)* predicts a distance in metres for every pixel
   from a single image. The distance of an object is the median depth in the centre of its box.
2. **Pinhole geometry:** for objects with a known real height *H* (a person is about 1.70 m),
   distance = *f · H / h*, with *f* the focal length from camera calibration and *h* the box height in pixels.

```
webcam ─> undistort (calibration) ─┬─> YOLO ───────────────────────────> boxes ──┬─> "person  net 1.85 m  geo 1.79 m"
                                   ├─> Depth Anything V2 ─> depth map ─> median ─┘
                                   └─> focal length f ──────────────────> Z = f·H/h
```

**Dataset:** the depth network is evaluated on **NYU Depth V2** (Kinect-measured indoor depth),
<https://www.kaggle.com/datasets/soumikrakshit/nyu-depth-v2>, in `analysis/nyu_depth_eval.ipynb`.
YOLO11 is pretrained on **COCO** (80 classes).

## Project layout

| Path | Runs on | Purpose |
|---|---|---|
| `jetson/config.py` | — | all settings (camera, checkerboard, depth model, known object heights) |
| `jetson/common.py` | — | shared code: camera, undistortion, depth network, pinhole distance |
| `jetson/01_camera_test.py` | Jetson | live view, save checkerboard images |
| `jetson/02_calibrate.py` | Jetson or laptop | camera calibration → `data/camera_calib.npz` |
| `jetson/03_depth_live.py` | Jetson | live depth map, click to read distances |
| `jetson/04_detect_distance.py` | Jetson | **the final application** |
| `jetson/05_measure_distance.py` | Jetson | accuracy test with a tape measure (both methods) |
| `analysis/analyze_measurements.py` | laptop | table and plots of the accuracy test |
| `analysis/nyu_depth_eval.ipynb` | Google Colab | evaluation on NYU Depth V2 |
| `setup/jetson_install_python.sh` | Jetson | installs PyTorch, YOLO, transformers |
| `setup/wsl_build_rndis.sh` | laptop (WSL) | driver fix needed to flash the Jetson from WSL |
| `data/` | — | your images, calibration, results (not in git) |

---

## Phase 0: Jetson setup (how it was actually done)

Hardware: Jetson Orin Nano 8GB Developer Kit (it identifies as the *Super* version, module P3767-0005),
Samsung 970 EVO 250 GB NVMe SSD (no microSD card), Windows 10 laptop connected with a USB-C cable.

Without a microSD card, JetPack has to be flashed onto the SSD from a Linux PC. The laptop runs Windows,
so Linux ran inside **WSL2**.

### 0.1 Laptop: WSL2 + Ubuntu 22.04
1. Enable **Intel Virtualization Technology** in the BIOS (Acer: press F2 at the logo).
2. Admin PowerShell: `wsl --install --no-distribution`, then reboot.
3. Normal PowerShell (**not** the VS Code terminal):
   `wsl --install -d Ubuntu-22.04 --location D:\WSL\Ubuntu-22.04 --web-download`
   (`--location` puts it on D: because C: was nearly full. Without `--web-download` the Store download hung at 0.0 %.)
4. In Ubuntu: `sudo apt update && sudo apt upgrade -y`.

### 0.2 Laptop: USB pass-through and SDK Manager
1. Admin PowerShell: `winget install --interactive --exact dorssel.usbipd-win`.
2. In Ubuntu, install NVIDIA SDK Manager from NVIDIA's apt repository:
   ```bash
   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb && sudo apt-get update && sudo apt-get -y install sdkmanager
   ```

### 0.3 Recovery mode
1. Power off. Put a jumper on **FC REC + GND** (button header J14, under the module). Read the tiny labels with a
   flashlight: with the jumper on the wrong pins the laptop sees nothing.
2. Power on. Windows shows `0955:7523 APX` in `usbipd list` (BUSID `2-3` here).
3. Admin PowerShell, and keep this window open while flashing:
   ```
   usbipd bind --busid 2-3
   usbipd attach --wsl --busid 2-3 --auto-attach
   ```
   `lsusb` in Ubuntu shows `NVIDIA Corp. APX`.

### 0.4 Flashing JetPack 6.2.1 to the NVMe SSD
JetPack **6.2.1** was required because the e-con cameras originally planned (see "Project history") only had a driver for it.

1. Run `sdkmanager`, choose Jetson Orin Nano, **JetPack 6.2.1**, *Jetson Linux* only (untick Host Machine,
   Runtime and SDK Components). SDK Manager downloads and prepares everything. On WSL its "Proceed Anyway" dialog
   ignored clicks, so it was cancelled and the flash was run by hand with the files it had prepared.
2. WSL problem: during flashing the Jetson boots a helper system that talks to the laptop over a USB network
   of type **RNDIS**. The WSL kernel has no RNDIS driver, so the flash stopped at
   `Waiting for target to boot-up... Timeout`. Two fixes were needed:
   - the helper system shows up as a **new USB device** (`0955:7035`). While it is connected, run `usbipd bind --busid 2-3` again so it is passed to WSL too.
   - build and load the missing drivers: `sudo bash setup/wsl_build_rndis.sh` (must print `LOADED OK`; repeat after every WSL restart).
3. Put the Jetson back into recovery mode (power-cycle with the jumper), then:
   ```bash
   cd ~/nvidia/nvidia_sdk/JetPack_6.2.1_Linux_JETSON_ORIN_NANO_TARGETS/Linux_for_Tegra
   sudo ./tools/l4t_flash_prerequisites.sh
   sudo ./tools/l4t_create_default_user.sh -u admin -p '<password>' -n jetson -a --accept-license
   sudo ./tools/kernel_flash/l4t_initrd_flash.sh --external-device nvme0n1p1 \
       -c tools/kernel_flash/flash_l4t_t234_nvme.xml -p "-c bootloader/generic/cfg/flash_t234_qspi.xml" \
       --showlogs --network usb0 jetson-orin-nano-devkit-super internal 2>&1 | tee ~/flash.log
   ```
   Result: `Flash is successful` after about 6 minutes.

### 0.5 First boot
1. Stop `usbipd attach` (Ctrl+C), **remove the jumper**, connect monitor, keyboard, mouse and power on.
   The system logs in automatically as `admin`. Connect to Wi-Fi.
2. Over SSH the USB-C link (`192.168.55.1`) kept dropping, so the Jetson is reached over Wi-Fi:
   `ssh admin@jetson.local`.
3. On the Jetson's own terminal (a dropped SSH session would interrupt it):
   `sudo apt install -y nvidia-jetpack`. That gives CUDA 12.6, TensorRT 10.3, cuDNN and so on.
   Installed: L4T 36.4.7, kernel 5.15.148-tegra. **Do not** run `sudo apt upgrade` blindly.
4. JetPack's OpenCV 4.8.0 has `GStreamer: YES`.

## Phase 1: Python packages on the Jetson

```bash
cd ~ && git clone https://github.com/IvanRuzavin/Computer_Vision.git
bash ~/Computer_Vision/setup/jetson_install_python.sh
```
The last lines must show `CUDA available: True` and `GPU test OK`.
⚠️ Never keep pip's `opencv-python` on the Jetson: it has no GStreamer and hides JetPack's OpenCV.
The script removes it again after installing Ultralytics.

All following commands run on the Jetson in `~/Computer_Vision/jetson`, on the Jetson's screen.
The scripts open windows, so they need the desktop and not an SSH session.

## Phase 2: Camera test
- [ ] Plug in the webcam, `ls /dev/video*` (usually `/dev/video0`, then `CAMERA_INDEX = 0` in `config.py`).
- [ ] `python3 01_camera_test.py`: the image should appear at a steady FPS.
- [ ] If the camera gives another resolution than 640 x 480, set `WIDTH, HEIGHT` in `config.py`.
- [ ] Turn off autofocus if the camera has it (`v4l2-ctl -d /dev/video0 -l` lists the controls, e.g.
      `v4l2-ctl -d /dev/video0 -c focus_automatic_continuous=0`). Autofocus changes the focal length and breaks the calibration.

## Phase 3: Camera calibration
- [ ] Print a checkerboard (OpenCV's `pattern.png`: 10 × 7 squares = **9 × 6 inner corners**) and glue it **flat** on cardboard.
- [ ] Measure one square and set `SQUARE_SIZE_M` in `config.py`.
- [ ] `python3 01_camera_test.py`, press **s** for **20–30 images**: near and far, every corner of the image, tilted.
      Hold still while saving.
- [ ] `python3 02_calibrate.py --show`. Target: RMS **< 0.5 px** (< 1 px usable). Write down fx, fy and the field of view for the report.
- [ ] In `data/undistort_preview.png`, straight edges must look straight on the right side.

## Phase 4: Live depth map
- [ ] `python3 03_depth_live.py` (the first run downloads the model, about 100 MB).
- [ ] Click on objects and compare with a tape measure.
- [ ] Press **s** to save snapshots: scenes where it works and where it fails (mirror, window, blank wall, dark room).
- [ ] Speed vs. quality: `DEPTH_INPUT_HEIGHT` in `config.py` (308 = faster, 518 = sharper).

## Phase 5: Detection + distance (the application)
- [ ] `python3 04_detect_distance.py`. The first run downloads `yolo11n.pt`. Each box shows `net` (depth network) and `geo` (pinhole).
- [ ] Measure the real height of the objects you show and enter it in `KNOWN_HEIGHTS_M` in `config.py`.
- [ ] **TensorRT:** export once and note the FPS before and after:
  ```bash
  yolo export model=yolo11n.pt format=engine half=True
  python3 04_detect_distance.py --model yolo11n.engine
  ```
- [ ] Record a **backup demo video**: `python3 04_detect_distance.py --record ../data/demo.mp4`.

## Phase 6: Evaluation (the "Results" section)
- [ ] **Tape-measure test.** A person (and e.g. a bottle) at 0.5, 0.75, 1, 1.5, 2, 3, 4 m from the lens:
  ```bash
  python3 05_measure_distance.py --true 1.5 --target person       # press r, repeat for every distance
  python3 05_measure_distance.py --true 1.5 --target none --label wall
  ```
  Copy `data/measurements.csv` to the laptop: `python analysis/analyze_measurements.py`.
  You get a table per method plus `measured_vs_true.png` and `error_vs_distance.png`.
- [ ] **NYU Depth V2** (public dataset): open `analysis/nyu_depth_eval.ipynb` in Google Colab (GPU runtime), run all cells.
      Write down AbsRel, RMSE and δ < 1.25 and save the example and failure figures.
- [ ] **Speed table:** FPS, depth ms and detect ms (shown on screen) for YOLO PyTorch vs. TensorRT and `DEPTH_INPUT_HEIGHT` 308 / 364 / 518.

## Phase 7: Report and presentation

1. **Introduction:** robots, assistive devices and smart cameras need *what* is in front of them and *how far*.
   With one camera, distance cannot be measured directly. It has to be inferred.
2. **Dataset:** NYU Depth V2 (link, example images, Kinect ground truth, 654 test images split into
   100 calibration and 554 test images), COCO (YOLO's training data), and your own calibration images and tape-measure set.
3. **Methodology:** pinhole camera model and calibration (K, distortion), YOLO11, Depth Anything V2
   (ViT encoder + DPT decoder, metric fine-tuning), combining box and depth map (median in the box centre),
   pinhole distance Z = f·H/h. *Why both:* geometry is exact but needs a known size; the network works for anything but can be wrong in scale.
4. **Results:** calibration numbers, NYU metrics, tape-measure tables and plots, FPS table, good and bad snapshots.
5. **Conclusion and improvements:** TensorRT for the depth network too, a larger depth model, fine-tuning on your own
   room, tracking for steadier distances, a second camera (stereo) for true metric depth.

**Discussion points:**
- Pinhole error grows with Z² (a far person is only a few pixels tall).
- Geometry fails for sitting or cut-off people and for objects of unknown size.
- The depth network fails on mirrors, glass, dark areas and blank walls, and can be off by a constant scale.
- The box centre may hit the background (e.g. a chair seen through its gaps).
- Autofocus and lens distortion affect the focal length.

## Project history

The first plan was **stereo vision** with two e-con e-CAM50_CUNANO cameras. Those cameras came with a driver
only for the original Jetson Nano (L4T 32.3.1, kernel 4.9) and with 15-pin cables, while the Orin Nano has
22-pin camera connectors and needs a JetPack 6 driver from e-con. So the project switched to one USB webcam
and monocular distance estimation. The Jetson setup above (JetPack 6.2.1) was done for those cameras.
