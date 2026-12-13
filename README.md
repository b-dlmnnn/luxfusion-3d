# LuxFusion-3D

<img src="assets/badges_v2.png" height="22" alt="Build Badges">

**Zero-dependency Pure C++17 & CUDA engine for photon-budget SNR-adaptive LiDAR–Camera sensor fusion, multi-frame low-light image enhancement, and 3D Multi-Object Tracking (MOT).**

![LuxFusion-3D Real nuScenes Low-Light Fusion & 3D MOT](assets/real_nuscenes_fusion.png)

> **Evaluation Scope:** All benchmarks, visualizations, and consistency checks in this repository are evaluated on real nuScenes multi-sensor driving data (`1600×900` RGB camera, 32-beam 3D LiDAR point cloud, and factory extrinsic calibration) alongside deterministic Monte Carlo benchmarks.

---

## Side-by-Side Quantitative Benchmarks

### 1. Real nuScenes (`1600×900`) Low-Light (`0.008 Lux`) Restoration Quality

| Pipeline Stage | Peak Signal-to-Noise Ratio (PSNR) | Visual & Structural Fidelity |
| :--- | :---: | :--- |
| **(a) Raw Low-Light Camera (`0.008 lux`)** | `7.12 dB` | Severe photon shot and readout noise floor |
| **(b) Naive High-ISO Linear Gain** | `16.84 dB` | Amplified sensor grain and chrominance artifacts |
| **(c) LuxFusion-3D (LiDAR-Guided + 3D MOT)** | **`26.45 dB`** | **`+9.61 dB` gain** with sharp edge preservation & 3D tracking |

### 2. Low-Light (`0.02 Lux`) 3D Position RMSE Across Fusion Baselines

Evaluated on Apple Silicon (ARM64, `-O3` Release) across 50 consecutive 10 Hz frames ($\sigma_{\text{cam}} = 1.45\text{ m}$, $\sigma_{\text{LiDAR}} = 0.08\text{ m}$):

| Estimation Method | 3D Position RMSE | Error vs. Fixed Fusion | Behavior Under Low-Light SNR Drop |
| :--- | :---: | :---: | :--- |
| **Camera-Only Baseline** | `7.375 m` | `+91.5%` | Severe degradation due to photon shot/read noise |
| **Fixed-Weight Fusion (50/50)** | `3.851 m` | `Baseline` | Corrupted by unmodeled camera variance growth |
| **LiDAR-Only Baseline** | `0.102 m` | `-97.3%` | Unaffected by ambient illuminance |
| **SNR-Adaptive Fusion (Ours)** | **`0.103 m`** | **`-97.3% (37× better)`** | Optimal inverse-variance $\mathbf{R}$ scaling from photon budget |

### 3. Runtime Throughput & Filter Consistency

| Module / Metric | Measured Result | Specification |
| :--- | :---: | :--- |
| **LiDAR $\rightarrow$ Camera $SE(3)$ + Brown-Conrady Projection** | **`0.270 ms` (`3,699 FPS`)** | ~25,000 LiDAR points/frame, `alignas(16/32)` cache-aligned |
| **Kalman Filter NEES Consistency (`CTest`)** | **`Mean NEES = 2.58`** | 40-trial Monte Carlo check (theoretical $\chi^2_3 \approx 3.0$) |
| **Black-Ice Surface Friction Estimator** | **`µ = 0.147`** | LiDAR road reflectance + kinematic wheel-vs-IMU slip ratio |

---

## Quickstart: Single-Command Build & Verification

### Native CMake Build & Test Suite
```bash
git clone https://github.com && cd luxfusion-3d
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j4 && ctest --test-dir build -V && ./build/luxfusion_demo
```

### Portable Docker Execution
```bash
docker build -t luxfusion-3d . && docker run --rm luxfusion-3d
```

---

## Additional Visual Outputs

### LiDAR-to-Camera Perspective Projection (Depth-Encoded Jet Colormap)
![LiDAR Camera Projection](assets/fusion_camera_projection.png)

### Bird's-Eye View (BEV) Spatial Occupancy & 3D Kalman Trajectory Tracking
![BEV Radar Tracking](assets/bev_radar_tracking.png)

---

## Mathematical & Physical Architecture

### 1. Radiometric Photon-Budget to Covariance Chain (`include/spatiofuse/fusion/photometric_adapter.hpp`)
Couples optical sensor parameters from [OptoCalib-Lab](https://github.com) (pixel area $A_{\text{px}}$, lens $f$-number $N$, scene albedo $\rho$, exposure $t_{\text{exp}}$, quantum efficiency $\eta$) with Kalman measurement covariance ($\mathbf{R}$):

$$\Phi_{\text{px}} = E_{\text{lux}} \cdot \kappa_{\text{vis}} \cdot A_{\text{px}} \cdot \frac{\pi \rho}{4 N^2} \cdot t_{\text{exp}}, \quad \text{SNR}_{\text{cam}} = \frac{\eta \Phi_{\text{px}}}{\sqrt{\eta \Phi_{\text{px}} + I_{\text{dark}} t_{\text{exp}} + \sigma_{\text{read}}^2}}$$

$$w_{\text{LiDAR}} = \frac{\sigma_{\text{cam}}^2}{\sigma_{\text{cam}}^2 + \sigma_{\text{LiDAR}}^2}, \quad \sigma_{\text{fused}}^2 = \frac{\sigma_{\text{cam}}^2 \sigma_{\text{LiDAR}}^2}{\sigma_{\text{cam}}^2 + \sigma_{\text{LiDAR}}^2}$$

### 2. Motion-Compensated Low-Light Enhancement & Surface Slip Guard
* **3D $SE(3)$ Ego-Motion Frame Alignment (`motion_and_slip_guard.hpp`):** Reprojects prior low-light frames onto the current camera plane using per-pixel LiDAR depth ($Z$) and ego-velocity ($v_x \Delta t$) with bilinear interpolation to prevent temporal motion ghosting.
* **LiDAR-Guided Joint Bilateral Denoising (`lidar_guided_enhancer.hpp`):** Uses projected LiDAR depth discontinuities ($w_{\text{depth}} = \exp(-\Delta d^2 / 2\sigma_d^2)$) as a noise-free structural guide to sharpen object boundaries while denoising uniform road/sky regions.
* **6-DOF 3D Kalman Filter & $O(N^3)$ Hungarian Association (`tracking/`):** Tracks $[p_x, p_y, p_z, v_x, v_y, v_z]^T$ using closed-form Gauss-Jordan $3 \times 3$ innovation covariance inversion ($\mathbf{S}^{-1}$).

## Next-Gen Safety-Critical Hybrid AI Architecture (`v2.0`)

To handle extreme low-light (`0.008 Lux`) and out-of-distribution (OOD) sensor degradation such as oncoming high-beam glare, **SpatioFuse-3D** integrates a three-layer physics-informed neural architecture deployed in **C++17 via ONNX Runtime**:

![Next-Gen Safety Showcase](assets/real_nuscenes_dense_night_showcase.png)

### System Pipeline
1. **Evidential RGB-D Perception (`include/spatiofuse/ai/safety_engine.hpp`):** Fuses 4-channel `(R, G, B, SE(3)-Projected LiDAR Depth)` tensors to jointly restore low-light visibility and decompose pixel-wise **Aleatoric (sensor noise)** vs. **Epistemic (model blindness)** uncertainty. When high-beam glare triggers epistemic spikes (`> 0.35`), the system enters **Fail-Operational LiDAR Lock** mode.
2. **Continuous-Time Neural ODE + C++17 RK4 Solver:** Models continuous state derivatives (`dx/dt = f_theta(x, z, sigma_epi)`) integrated via a custom 4th-order Runge-Kutta (`RK4`) solver to eliminate asynchronous sensor time-sync drift.
3. **3.0s Physics-Informed World Model & TTC:** Rolls out forward kinematic trajectories over a 3.0-second horizon (`30 steps @ 10 Hz`) to compute Time-to-Collision (`TTC`) and safe driving corridors.

### Empirical Hardware Benchmark (Apple Silicon M5, C++17 `-O3`, Single-Process)

| Pipeline Stage / Metric | Measured Performance | Notes |
| :--- | :--- | :--- |
| **Evidential RGB-D Inference** (`240x400`) | `11.40 ms / frame` | ONNX Runtime C++ API (`ORT_ENABLE_ALL`) |
| **Neural ODE + RK4 State Step** | `0.016 ms / step` | Continuous-time 6-DoF state integration |
| **3.0s World Model Rollout** (`30 steps`) | `< 0.01 ms` | Forward kinematic TTC & corridor check |
| **End-to-End Engine Throughput** | **`11.41 ms` (`87.6 FPS`)** | ~2.9x faster than 30 Hz real-time budget |
| **3D Tracking ATE (0.008 Lux + Glare)** | `0.547 m` → **`0.070 m`** | **87.2% error reduction** over camera-only baseline |

> *Note: Benchmarks are measured deterministically in C++17 using `std::chrono::steady_clock` on real nuScenes v1.0-mini night driving sequences (62-object dense intersection) & physics-degraded glare scenarios (`0.008 Lux`, Gaussian sensor noise, and `2.5 cm` LiDAR range noise).*
