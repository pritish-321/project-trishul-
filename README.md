# Project Trishul: Tactical Dead Reckoning (Phase 1, Phase 2 & Phase 3)

**Problem Statement ID:** `GITACVPS001` | **Track:** Option A — 100% Software & Simulation Track

- **Phase 1:** 3D Webots R2025a tactical battlefield, custom GPS-free quadcopter (`TrishulDrone.proto`), downward-facing camera (`/camera/image_raw`), virtual IMU (`/imu/data`), strict Ground Truth logging (`logs/ground_truth.csv`), and diagnostic UI.
- **Phase 2:** Camera-only monocular Visual Odometry baseline (`src/trishul/visual_odometry/`) and independent GT vs VO evaluation (`src/trishul/evaluation/trajectory_eval.py`).
- **Phase 3:** **Visual-Inertial Odometry (VIO) + A2 Smoke Screen Blackout Challenge** (`src/trishul/visual_inertial/` and `src/trishul/evaluation/phase3_eval.py`).

> **Scope Note (Phase 3):** Loop closure, long-term landmark memory, global map optimization, full SLAM, and GPS are intentionally excluded (deferred to Phase 4).

---

## Coordinate & Sensor Conventions

- **World Frame:** Webots `ENU` (`+X` East, `+Y` North, `+Z` Up; gravity $\mathbf{g}_w = [0, 0, -9.81]^\top\text{ m/s}^2$).
- **Drone Body Frame:** `FLU` (`+X` Forward, `+Y` Left, `+Z` Up).
- **Downward Camera (`/camera/image_raw`):** Mounted beneath the fuselage (`translation 0 0 -0.055`, `rotation 0 1 0 1.5708`), looking straight down along `-Z_body`, `320x240` `BGR8` at `30 ms` (`33.33 Hz` nominal).
- **Virtual IMU (`/imu/data`):** `10 ms` (`100.0 Hz` nominal) `Accelerometer` ($\text{m/s}^2$) and `Gyro` ($\text{rad/s}$) with configurable seeded Gaussian noise, turn-on bias, and random-walk bias drift.
  - Webots `Accelerometer` measures **proper acceleration** $\mathbf{a}_m = \mathbf{R}_{wb}^\top(\mathbf{a}_w - \mathbf{g}_w)$. World linear acceleration is recovered inside the strapdown integrator via $\hat{\mathbf{a}}_w = \mathbf{R}_{wb}(\mathbf{a}_m - \hat{\mathbf{b}}_a) + \mathbf{g}_w$.
- **Strict Ground Truth Isolation:** `GroundTruthRecorder` uses Webots `Supervisor` privileges solely to write `ground_truth.csv`. Neither `VisualOdometryEstimator` nor `VioEstimator` ever imports or reads Ground Truth, Supervisor pose, or GPS.

---

## Phase 3 VIO & A2 Blackout Architecture

1. **Timestamp-Based Synchronization (`src/trishul/visual_inertial/synchronizer.py`):**
   - Buffers incoming `100 Hz` `/imu/data` samples by `timestamp_sim`, handles out-of-order arrivals, rejects duplicates, detects missing IMU gaps ($\Delta t > 1.8 \cdot T_{\text{imu}}$), and slices intermediate IMU intervals between consecutive camera ticks (or blackout propagation ticks) without ever reusing an IMU measurement.
2. **Strapdown IMU Integration (`src/trishul/visual_inertial/imu_integrator.py`):**
   - Midpoint quaternion + velocity + position integration with ENU gravity compensation.
   - Runs a parallel `ImuOnlyDeadReckoner` baseline (`logs/phase3/imu_only.csv`) alongside the fused filter for direct comparison.
3. **15-State Error-State EKF (`src/trishul/visual_inertial/es_ekf.py`):**
   - **Nominal State:** $[\mathbf{p}, \mathbf{v}, \mathbf{q}, \mathbf{b}_a, \mathbf{b}_g]$ (`15`-DOF error state with Joseph-form covariance $P$ updates).
   - **IMU Propagation (`100 Hz`):** Propagates nominal state and linearized $F_x, Q_d$ covariance; applies adaptive gravity-direction updates when $|\|\mathbf{a}_m - \mathbf{b}_a\| - g| < \tau_g$ to bound roll/pitch against gyro drift, plus soft vertical velocity damping ($\sigma_{vz}$) since downward monocular VO lacks absolute altitude observability.
   - **Visual Motion Update (`~33.3 Hz`):** Converts valid Phase 2 RANSAC homography increments $(\Delta x_b, \Delta y_b, \Delta \psi)$ into body-plane velocity and consecutive heading constraints gated by a Mahalanobis $\chi^2$ test.
4. **A2 Software Smoke Screen Blackout & Visual Recovery (`src/trishul/visual_inertial/blackout.py`, `vio_estimator.py`):**
   - Operates **purely in the software VIO pipeline** (never modifies Webots `Camera` hardware or physical system/webcam drivers).
   - Supports both a scheduled `3.0 s` blackout (`t = 6.0 -> 9.0 s` in `config/phase3.yaml`) and manual `B` hotkey triggering.
   - During blackout: camera frames to VIO are suppressed, feature tracking is cleared, and `ErrorStateEKF` propagates exclusively on `/imu/data` while reporting growing uncertainty $\sigma_{xy}$.
   - Post-blackout: reinitializes feature tracking, validates RANSAC correspondences, and snaps inertial velocity/bias drift back via the EKF update, recording recovery time, frames to recover, and covariance contraction in `logs/phase3/blackout_events.json`.

---

## Known Limitations (Phase 3)

- **IMU-Only Drift During Blackout:** Without visual updates during a 3.0 s blackout, accelerometer noise and residual bias integrate into position drift (measured ~`0.48–1.18 m` RMSE during blackout vs `0.76 m` normal VIO RMSE) before visual recovery stabilizes velocity and bias.
- **Monocular VO Scale Ambiguity:** Downward homography translation $\mathbf{t}/d$ uses the configured nominal `visual_odometry.assumed_altitude_m` (`8.0 m`); flying significantly above or below `8.0 m` without an altimeter introduces proportional scale error.
- **Open-Loop Position Offset (No Loop Closure):** Post-blackout velocity/yaw updates prevent further drift growth and partially correct correlated position error, but absolute position offset accumulated during blackout is not globally re-localized until Phase 4 loop closure.

---

## Setup & Execution

### 1. Environment
```powershell
.\.venv\Scripts\Activate.ps1
```
*(No extra packages beyond `requirements.txt` are needed for Phase 3.)*

### 2. Run Phase 1 & Phase 2 Baseline
```powershell
.\.venv\Scripts\python.exe main.py --generate-world
.\.venv\Scripts\python.exe main.py --launch
.\.venv\Scripts\python.exe main.py --evaluate
```

### 3. Run Phase 3 (VIO + A2 3-Second Smoke Screen Blackout)
```powershell
.\.venv\Scripts\python.exe main.py --config config/phase3.yaml --launch
```
- Press `M` inside the Webots 3D viewport to start `AUTOPILOT` (or set `autopilot.enabled_on_start: true` in `config/phase3.yaml`).
- Scheduled blackout runs automatically at `t = 6.0 s` for `3.0 s`; press `B` anytime for a manual `3.0 s` blackout.

### 4. Evaluate Phase 3 Outputs (`logs/phase3/`)
```powershell
.\.venv\Scripts\python.exe main.py --config config/phase3.yaml --evaluate-phase3
```
Generates `logs/phase3/phase3_evaluation.json` and `logs/phase3/phase3_comparison.png` comparing Ground Truth vs Camera-Only VO vs IMU-Only vs Fused VIO.

---

## Keyboard Controls (Click Webots 3D Viewport First)

| Key | Action |
| :--- | :--- |
| `W` / `S` | Move Forward / Backward |
| `A` / `D` | Strafe Left / Right |
| `Q` / `E` | Yaw Left / Right |
| `Shift` | Hold for Speed Boost |
| `Up` / `Down` (or `Space` / `C`) | Increase / Decrease Altitude |
| `M` | Switch between `MANUAL` and `AUTOPILOT` |
| `B` | Trigger manual `3.0 s` A2 Smoke Screen Blackout (Phase 3) |
| `R` | Reset drone, VO, and VIO states to Home Base `(0, 0, 8.0)` |
| `P` | Pause / Resume drone motion |
| `K` | Save single camera snapshot |

---

## Automated Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```
