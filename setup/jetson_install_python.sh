#!/bin/bash
# Installs the Python packages for this project on the Jetson Orin Nano (JetPack 6.2.x, Python 3.10).
#   - PyTorch + torchvision built for Jetson (GPU), from the wheels the Ultralytics Jetson guide uses
#   - Ultralytics (YOLO) and Hugging Face transformers (Depth Anything V2)
#   - keeps JetPack's OpenCV (has GStreamer); the pip "opencv-python" is removed again
# Run ON THE JETSON:  bash ~/Computer_Vision/setup/jetson_install_python.sh
set -e

WHEELS=https://github.com/ultralytics/assets/releases/download/v0.0.0
TORCH=torch-2.5.0a0+872d972e41.nv24.08-cp310-cp310-linux_aarch64.whl
VISION=torchvision-0.20.0a0+afc54f7-cp310-cp310-linux_aarch64.whl

step() { echo; echo "=== [$(date +%T)] $*"; }

step "1/6 system packages"
sudo apt-get update -qq
sudo apt-get install -y -qq python3-pip libopenblas-dev v4l-utils

step "2/6 pip itself"
python3 -m pip install -q --upgrade pip

step "3/6 PyTorch + torchvision for Jetson (GPU)"
python3 -m pip install -q "$WHEELS/$TORCH" "$WHEELS/$VISION"

step "4/6 cuSPARSELt (needed by this PyTorch build)"
if ! ldconfig -p | grep -q libcusparseLt; then
  wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/arm64/cuda-keyring_1.1-1_all.deb -O /tmp/cuda-keyring.deb
  sudo dpkg -i /tmp/cuda-keyring.deb
  sudo apt-get update -qq
  sudo apt-get install -y -qq libcusparselt0 libcusparselt-dev || echo "WARNING: cuSPARSELt install failed (see the torch check below)"
fi

step "5/6 Ultralytics (YOLO) + transformers (Depth Anything V2) + plotting"
# transformers 5.x needs PyTorch >= 2.6, but the Jetson wheel is 2.5 -> stay on 4.x.
# Ubuntu 22.04's own Pillow (9.0) and SciPy are too old for transformers / numpy 1.26 -> newer ones from pip.
python3 -m pip install -q ultralytics "transformers>=4.45,<5" matplotlib "numpy<2" --upgrade pillow scipy
# For the TensorRT export (yolo ... format=engine): ONNX tools + onnxruntime-gpu built for Jetson
# (PyPI has no aarch64 onnxruntime-gpu, so Ultralytics' auto-install fails without this).
# Pins: newer onnx / ml_dtypes pull or need NumPy 2 (breaks the Jetson's NumPy-1 modules);
# onnxslim needs sympy >= 1.13.3 (torch 2.5 asks for 1.13.1 but works with 1.13.3).
python3 -m pip install -q "onnx>=1.12,<1.18" "onnxslim>=0.1.82" "numpy<2" "ml_dtypes<0.5" "sympy==1.13.3" \
    "$WHEELS/onnxruntime_gpu-1.20.0-cp310-cp310-linux_aarch64.whl"
# Ultralytics pulls in pip's opencv-python, which has NO GStreamer and hides JetPack's OpenCV.
python3 -m pip uninstall -y -q opencv-python opencv-python-headless 2>/dev/null || true
grep -q 'HOME/.local/bin' ~/.bashrc || echo 'export PATH=$HOME/.local/bin:$PATH' >> ~/.bashrc

step "6/6 checks"
python3 - <<'EOF'
import cv2, numpy, torch, torchvision, ultralytics, transformers
print("OpenCV      ", cv2.__version__, "| GStreamer:", "YES" if "GStreamer:                   YES" in cv2.getBuildInformation() else "NO")
print("numpy       ", numpy.__version__)
print("torch       ", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print("torchvision ", torchvision.__version__)
print("ultralytics ", ultralytics.__version__)
print("transformers", transformers.__version__)
if torch.cuda.is_available():
    x = torch.rand(1000, 1000, device="cuda"); print("GPU test     OK, sum =", float((x @ x).sum()))
EOF
step "done"
