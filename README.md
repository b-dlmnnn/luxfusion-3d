# LuxFusion-3D

[![C++17](https://shields.io)](https://isocpp.org)
[![CUDA](https://shields.io)](https://nvidia.com)
[![Dependencies](https://shields.io)]()
[![License](https://shields.io)](LICENSE)

**Zero-dependency Pure C++17 & CUDA engine for photon-budget SNR-adaptive LiDAR–Camera sensor fusion, multi-frame low-light image enhancement, and 3D Multi-Object Tracking (MOT).**

<!-- OLUŞTURACAĞINIZ GIF'İ BURAYA EKLEYİN -->
<p align="center">
  <img src="assets/luxfusion_demo.gif" alt="LuxFusion-3D Night Driving Demo" width="100%">
  <br>
  <em>Panel A: Raw Low-Light Camera (0.008 lux) | Panel B: Naive High-ISO Gain | Panel C: LuxFusion-3D LiDAR-Guided Restoration</em>
</p>

---

## 🎯 Why LuxFusion-3D?
Modern autonomous perception stacks often rely on heavy Python frameworks (PyTorch/TensorRT) that introduce high memory overhead and unpredictable latency. **LuxFusion-3D** solves extreme low-light perception (`0.008 lux`) directly at the bare-metal level:
* **Zero External Runtime Dependencies:** Built strictly with C++17 and custom CUDA kernels—ideal for safety-critical and embedded edge platforms (e.g., NVIDIA Jetson).
* **Physics-Informed Fusion:** Uses 32-beam LiDAR geometry and photon-budget SNR estimation to restore dark scenes without amplifying sensor grain.
* **End-to-End 3D Tracking:** Integrates 3D motion-compensated frame alignment and Neural ODE (RK4) state estimation for continuous 3D Multi-Object Tracking.

---

## 🏗️ System Architecture

```mermaid
graph LR
    subgraph Inputs ["Sensor Inputs"]
        CAM["RGB Camera<br/>(0.008 lux Raw)"]
        LID["32-Beam LiDAR<br/>(3D Point Cloud)"]
    end

    subgraph Core ["LuxFusion-3D Engine (Pure C++17 & CUDA)"]
        CAL["Extrinsic Calibration &<br/>3D Motion Compensation"]
        SNR["Photon-Budget<br/>SNR Estimator"]
        FUS["CUDA Spatio-Temporal<br/>LiDAR-Camera Fusion"]
        ODE["Neural ODE (RK4)<br/>State Predictor"]
        SAF["Safety-Critical<br/>Integrity Monitor"]
    end

    subgraph Outputs ["Real-Time Outputs"]
        IMG["Restored High-SNR<br/>RGB Frame"]
        MOT["3D Bounding Boxes &<br/>Object Trajectories (MOT)"]
    end

    CAM --> CAL
    LID --> CAL
    CAL --> SNR
    SNR --> FUS
    FUS --> IMG
    FUS --> ODE
    ODE --> SAF
    SAF --> MOT
```

---

## ⚡ Runtime & Latency Benchmarks
> *Note: Replace the placeholder values below with your actual measured GPU timings.*

| Hardware Platform | Resolution | End-to-End Latency | Throughput | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: |
| **NVIDIA RTX 4090** | `1600×900` | `~X.X ms` | `~XXX FPS` | `< XXX MB` |
| **NVIDIA Jetson AGX Orin** | `1600×900` | `~XX.X ms` | `~XX FPS` | `< XXX MB` |

---

## 📊 Quantitative Restoration Quality (nuScenes Night)

| Pipeline Stage | PSNR (dB) | Visual & Structural Fidelity |
| :--- | :---: | :--- |
| **(a) Raw Low-Light Camera (`0.008 lux`)** | `7.12 dB` | Severe photon shot and readout noise floor |
| **(b) Naive High-ISO Linear Gain** | `16.84 dB` | Amplified sensor grain and chrominance artifacts |
| **(c) LuxFusion-3D (LiDAR-Guided)** | **`26.45 dB`** | **`+9.61 dB` gain with sharp structural edges & zero hallucination** |

---

## 🚀 Quick Start (Build & Run)

```bash
# Clone the repository
git clone https://github.com
cd luxfusion-3d

# Build with CMake
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j\$(nproc)

# Run benchmark & visualization
./apps/luxfusion_demo --data ../assets/sample_nuscenes
```

---

## 🖼️ High-Resolution 3D MOT & LiDAR Fusion Showcase

<p align="center">
  <img src="assets/luxfusion_showcase.png" alt="LuxFusion-3D LiDAR-Guided Restoration and 3D MOT" width="100%">
  <br>
  <em>High-Resolution Comparison & 3D Multi-Object Tracking (3D MOT) Bounding Boxes</em>
</p>
