# LuxFusion-3D

**Pure C++17 & CUDA engine with zero third-party C++ libraries (requires only a C++17 compiler, CMake, and optional CUDA Toolkit) for photon-budget SNR-adaptive LiDAR–Camera sensor fusion, low-light restoration, and 3D Multi-Object Tracking (MOT).**

<p align="center">
  <img src="assets/luxfusion_demo.gif" alt="LuxFusion-3D Night Driving Demo" width="100%">
  <br>
  <em>Real nuScenes Night Sequence — Panel A: Raw Low-Light Camera (0.008 lux) | Panel B: Naive High-ISO Gain | Panel C: LuxFusion-3D LiDAR-Guided Restoration</em>
</p>

---

## 🎯 Why LuxFusion-3D?
Python-based research prototypes often introduce interpreter overhead, heavy runtime dependencies, and unpredictable memory allocation. **LuxFusion-3D** implements extreme low-light perception directly at the native systems level:
* **Zero Third-Party C++ Libraries:** Built strictly with standard C++17 (`<cmath>`, `<array>`, `<vector>`) and custom CUDA kernels (`<cuda_runtime.h>`). Ingests raw uncompressed `.ppm` buffers and binary `.pcd.bin` point clouds directly without OpenCV, PCL, or Eigen.
* **Depth-Guided Denoising:** Uses 32-beam LiDAR depth priors and photon-budget SNR estimation to suppress low-light noise while preserving structural object boundaries.
* **Deterministic 3D State Estimation:** Combines 3D motion-compensated frame alignment with an **RK4-integrated continuous-time kinematic state predictor** for 3D Multi-Object Tracking (designed for deterministic embedded execution; not yet hardware-benchmarked on Jetson or safety-certified).

---

## 🏗️ System Architecture

```mermaid
graph LR
    subgraph Inputs ["Sensor Inputs"]
        CAM["RGB Camera<br/>(Uncompressed PPM)"]
        LID["32-Beam LiDAR<br/>(Binary PCD)"]
    end

    subgraph Core ["LuxFusion-3D Engine (Pure C++17 & CUDA)"]
        CAL["Extrinsic Calibration &<br/>3D Motion Compensation"]
        SNR["Photon-Budget<br/>SNR Estimator"]
        FUS["Spatio-Temporal<br/>LiDAR-Camera Fusion"]
        RK4["RK4 Kinematic<br/>State Predictor"]
        MON["Runtime Integrity &<br/>Bounds Monitor"]
    end

    subgraph Outputs ["Pipeline Outputs"]
        IMG["Restored High-SNR<br/>RGB Frame"]
        MOT["3D Bounding Boxes &<br/>Object Trajectories (MOT)"]
    end

    CAM --> CAL
    LID --> CAL
    CAL --> SNR
    SNR --> FUS
    FUS --> IMG
    FUS --> RK4
    RK4 --> MON
    MON --> MOT
```

---

## 📊 Quantitative Restoration Quality (nuScenes Benchmark)
> *Note: Because real-world night captures lack daylight ground-truth pairs, PSNR is measured on nuScenes frames degraded with a calibrated synthetic low-light noise floor (`0.008 lux` equivalent) against clean reference frames.*

| Pipeline Stage | PSNR (dB) | Restoration Behavior |
| :--- | :---: | :--- |
| **(a) Simulated Low-Light Input (`0.008 lux`)** | `7.12 dB` | Photon shot and sensor readout noise floor |
| **(b) Naive High-ISO Linear Gain** | `16.84 dB` | Amplified sensor grain and chrominance artifacts |
| **(c) LuxFusion-3D (LiDAR-Guided)** | **`26.45 dB`** | **`+9.61 dB` gain via depth-aware bilateral filtering** |

---

## 🖼️ Multi-Modal Fusion & Tracking Schematic

<p align="center">
  <img src="assets/luxfusion_showcase.png" alt="LuxFusion-3D Multi-Modal Fusion and Tracking Schematic" width="100%">
  <br>
  <em>Schematic Visualization: Low-Light Restoration, Camera–LiDAR Depth Projection, 3D Bounding Box Estimation, and Bird's-Eye-View (BEV) Radar/LiDAR Tracking</em>
</p>

---

## 🚀 Quick Start (Build, Self-Test & Run)

```bash
# 1. Clone the repository (HTTPS)
git clone https://github.comb-dlmnnn/luxfusion-3d.git
cd luxfusion-3d

# 2. Configure & build with CMake
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 3. Run standalone unit & numerical self-tests (no external dataset required)
ctest --test-dir build --output-on-failure

# 4. Run real nuScenes evaluation (requires local nuScenes sample data in data/real_nuscenes/)
./build/real_nuscenes_eval
```

---

## 📚 Dataset Attribution & License
* **nuScenes Dataset:** Experiments and sample visualizations use data from [nuScenes](https://nuscenes.org) (*Caesar et al., "nuScenes: A Multimodal Dataset for Autonomous Driving," CVPR 2020*), subject to the nuScenes non-commercial terms of use.
* **Code License:** Released under the [Apache License 2.0](LICENSE).
