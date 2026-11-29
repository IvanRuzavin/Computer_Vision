# Setup from a Linux PC

This is the **officially supported** route: an **Ubuntu 22.04** PC (or 20.04) flashes the Jetson directly.
It is much shorter than the [Windows route](SETUP_WINDOWS.md), because Ubuntu already has every driver
the flashing tools need.

> This project was set up from Windows. The steps below are NVIDIA's standard procedure with the same
> versions and options; they were not run on a Linux PC for this project.

> **Even simpler:** with a **microSD card (64 GB+)** you need no flashing at all. Download NVIDIA's
> [SD card image](https://developer.nvidia.com/embedded/jetpack), write it with balenaEtcher
> (or `dd`), insert it, power on and continue at part 3.

**What you need:** Jetson Orin Nano Developer Kit, NVMe SSD (M.2 2280) under the board, USB-C data cable,
a jumper wire, monitor (DisplayPort), keyboard, mouse, and about 40 GB free disk space on the PC.

---

## Part 1: SDK Manager

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update && sudo apt-get -y install sdkmanager
```
You also need a free NVIDIA Developer account.

## Part 2: Flash JetPack onto the SSD

1. **Recovery mode:** unplug the Jetson's power, connect the USB-C cable to the PC, put a jumper on
   **FC REC + GND** (pin row under the module, read the labels with a flashlight), plug in the power.
   `lsusb` must show `NVIDIA Corp. APX`.
2. Run `sdkmanager`:
   - **Jetson** → Target hardware **Jetson Orin Nano** (it is usually detected) → **JetPack 6.2.1**
   - untick *Host Machine*. Keep *Jetson Linux*, and optionally *Runtime/SDK Components* (or install them later, part 3)
   - in the flash dialog: **Manual setup** (already in recovery mode), **Pre-Config** (choose username and password),
     storage **NVMe** → **Flash**
3. Wait for *Installation completed successfully* (about 10–20 minutes).

The same flash by hand, using the files SDK Manager downloaded:
```bash
cd ~/nvidia/nvidia_sdk/JetPack_6.2.1_Linux_JETSON_ORIN_NANO_TARGETS/Linux_for_Tegra
sudo ./tools/l4t_flash_prerequisites.sh
sudo ./tools/l4t_create_default_user.sh -u admin -p 'YOUR_PASSWORD' -n jetson -a --accept-license
sudo ./tools/kernel_flash/l4t_initrd_flash.sh --external-device nvme0n1p1 \
    -c tools/kernel_flash/flash_l4t_t234_nvme.xml -p "-c bootloader/generic/cfg/flash_t234_qspi.xml" \
    --showlogs --network usb0 jetson-orin-nano-devkit-super internal
```
(For the original, non-Super kit use `jetson-orin-nano-devkit`.)

## Part 3: First start

1. **Remove the jumper**, connect monitor, keyboard and mouse, power on, connect to Wi-Fi.
2. From the PC: `ssh admin@jetson.local`
3. In the Jetson's own terminal (if not installed by SDK Manager):
   ```bash
   sudo apt update && sudo apt install -y nvidia-jetpack
   ```
   ⚠️ Do **not** run `sudo apt upgrade` blindly: it can update the core system.

## Part 4: The project

```bash
git clone https://github.com/IvanRuzavin/Computer_Vision.git ~/Computer_Vision
bash ~/Computer_Vision/setup/jetson_install_python.sh
```
It ends with `CUDA available: True` and `GPU test OK`. The version pins inside the script avoid the
problems listed in the [Windows guide](SETUP_WINDOWS.md#part-5-the-project).

Faster settings, run after every restart:
```bash
sudo nvpmodel -m 2      # MAXN SUPER power mode (check the ID with: grep "POWER_MODEL ID" /etc/nvpmodel.conf)
sudo jetson_clocks
v4l2-ctl -d /dev/video0 -c exposure_dynamic_framerate=0
```

Then continue with **[Run it](../README.md#run-it)**.
