# Setup from a Windows PC

This is how the Jetson was set up for this project: a **Windows 10 laptop**, a **Jetson Orin Nano
Developer Kit** and an **NVMe SSD**, without a microSD card. It is the longer route, because NVIDIA's
flashing tools need Linux. Every problem we hit is listed with its fix.

> **Shortcut:** if you have a **microSD card (64 GB+)**, you can skip parts 1–3: write NVIDIA's
> [SD card image](https://developer.nvidia.com/embedded/jetpack) with balenaEtcher, insert it and continue at part 4.

**What you need:** Jetson Orin Nano Developer Kit, NVMe SSD (M.2 2280) screwed in under the board,
USB-C data cable, a jumper wire, a monitor (DisplayPort), keyboard and mouse, and about 50 GB free disk space.

---

## Part 1: Linux inside Windows (WSL)

WSL runs a real Ubuntu inside Windows. NVIDIA's tools run there.

1. **Turn on virtualization** in the BIOS (Acer: press F2 at the logo → *Intel Virtualization Technology* → Enabled → F10).
   Check: Task Manager → Performance → CPU → *Virtualization: Enabled*.
2. **PowerShell as administrator:**
   ```powershell
   wsl --install --no-distribution
   ```
   Restart the laptop.
3. **Normal PowerShell window** (not the VS Code terminal):
   ```powershell
   wsl --install -d Ubuntu-22.04 --location D:\WSL\Ubuntu-22.04 --web-download
   ```
   Choose a username and password.
   - `--location` puts Ubuntu on drive D: (flashing needs about 30 GB).
   - Without `--web-download` the download hung at 0.0 %.
4. **In Ubuntu:** `sudo apt update && sudo apt upgrade -y`

## Part 2: Tools

1. **usbipd** lets Windows hand a USB device to Ubuntu. PowerShell as administrator:
   ```powershell
   winget install --interactive --exact dorssel.usbipd-win
   ```
2. **NVIDIA SDK Manager**, in Ubuntu:
   ```bash
   wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
   sudo dpkg -i cuda-keyring_1.1-1_all.deb
   sudo apt-get update && sudo apt-get -y install sdkmanager
   ```
   You also need a free NVIDIA Developer account.

## Part 3: Flash JetPack onto the SSD

### 3.1 Recovery mode ("ready to be flashed")
1. Unplug the Jetson's power. Connect the USB-C cable to the laptop.
2. Put the jumper on the pins **FC REC** and **GND** (the pin row under the module). The labels are tiny,
   so use a flashlight. *With the jumper on the wrong pins, the laptop sees nothing.*
3. Plug in the power. The monitor stays black, which is normal.
4. PowerShell: `usbipd list` should show **`0955:7523 APX`**. Note its BUSID (here `2-3`).
5. PowerShell as administrator, and **leave this window open** until flashing is finished:
   ```powershell
   usbipd bind --busid 2-3
   usbipd attach --wsl --busid 2-3 --auto-attach
   ```
   Ubuntu: `lsusb` shows `NVIDIA Corp. APX`.

### 3.2 Prepare the files with SDK Manager
Run `sdkmanager` in Ubuntu: **Jetson** → **Jetson Orin Nano** → **JetPack 6.2.1** → untick *Host Machine*,
keep only *Jetson Linux* → accept → it downloads about 3 GB and prepares everything.

On WSL, SDK Manager's last confirmation dialog ("Virtual Machine Detected → Proceed Anyway") ignored clicks.
That does not matter: the files are ready, so cancel it and flash by hand.

### 3.3 The WSL driver problem (and fix)
During flashing, the Jetson starts a small helper system that talks to the laptop through a
**USB network connection (RNDIS)**. WSL's Linux has **no driver for it**, so flashing stops with
`Waiting for target to boot-up... Timeout`. Two fixes:

1. The helper system appears as a **new USB device** (`0955:7035`). While it is connected (right after a
   failed attempt), share it too in admin PowerShell: `usbipd bind --busid 2-3`.
2. Build the missing driver from Microsoft's WSL source code and load it, in Ubuntu
   (this repository, about 10 minutes; it must print `LOADED OK`):
   ```bash
   sudo bash setup/wsl_build_rndis.sh
   ```
   This is lost when WSL restarts. Run it again before flashing.

### 3.4 Flash
Put the Jetson back into recovery mode (unplug power, jumper stays, plug in), then in Ubuntu:
```bash
cd ~/nvidia/nvidia_sdk/JetPack_6.2.1_Linux_JETSON_ORIN_NANO_TARGETS/Linux_for_Tegra
sudo ./tools/l4t_flash_prerequisites.sh
sudo ./tools/l4t_create_default_user.sh -u admin -p 'YOUR_PASSWORD' -n jetson -a --accept-license
sudo ./tools/kernel_flash/l4t_initrd_flash.sh --external-device nvme0n1p1 \
    -c tools/kernel_flash/flash_l4t_t234_nvme.xml -p "-c bootloader/generic/cfg/flash_t234_qspi.xml" \
    --showlogs --network usb0 jetson-orin-nano-devkit-super internal 2>&1 | tee ~/flash.log
```
After about 6 minutes: **`Flash is successful`**.

## Part 4: First start

1. Stop `usbipd attach` (Ctrl+C). **Remove the jumper.** Connect monitor, keyboard and mouse, then power on.
2. It logs in automatically as `admin`. Connect to Wi-Fi (top-right corner).
3. From the laptop, connect over Wi-Fi: `ssh admin@jetson.local`.
   (SSH over the USB-C cable, `192.168.55.1`, kept dropping.)
4. **In the Jetson's own terminal** (Ctrl+Alt+T), install CUDA, TensorRT and the rest:
   ```bash
   sudo apt update && sudo apt install -y nvidia-jetpack
   ```
   ⚠️ Do **not** run `sudo apt upgrade` blindly: it can update the core system.

## Part 5: The project

```bash
git clone https://github.com/IvanRuzavin/Computer_Vision.git ~/Computer_Vision
bash ~/Computer_Vision/setup/jetson_install_python.sh
```
The script installs PyTorch for Jetson, YOLO, Depth Anything and the TensorRT export tools. It ends with
`CUDA available: True` and `GPU test OK`.

Problems we hit there (all handled by the script now):

| Problem | Fix |
|---|---|
| `transformers` 5.x switched itself off (needs PyTorch 2.6) | use transformers 4.x |
| `Could not find DepthAnythingForDepthEstimation` | Ubuntu's Pillow is too old → newer Pillow from pip |
| TensorRT export: `onnxruntime-gpu` not found | Jetson build of onnxruntime-gpu |
| `compiled using NumPy 1.x cannot be run in NumPy 2` | keep NumPy 1.26, `onnx<1.18`, `ml_dtypes<0.5` |
| `CUDA error: out of memory` | close the browser and other apps; the 8 GB are shared with the GPU |

Faster settings, run after every restart:
```bash
sudo nvpmodel -m 2      # MAXN SUPER power mode (check the ID with: grep "POWER_MODEL ID" /etc/nvpmodel.conf)
sudo jetson_clocks      # processor at full speed
v4l2-ctl -d /dev/video0 -c exposure_dynamic_framerate=0     # webcam keeps its frame rate in dim light
```

Then continue with **[Run it](../README.md#run-it)**.
