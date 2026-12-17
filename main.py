"""CLI entrypoint for Project Trishul (Phase 1 & 2).

Commands:
    python main.py --generate-world   Generate textures and Webots battlefield world
    python main.py --launch           Generate world (if needed) and launch Webots
    python main.py --plot             Plot Ground Truth and IMU telemetry from logs/
    python main.py --evaluate         Evaluate Camera VO vs Ground Truth and save comparison plot
    python main.py --evaluate-phase3  Evaluate Phase 3 VIO vs VO-Only, IMU-Only, and Ground Truth
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trishul.config import load_config  # noqa: E402
from trishul.environment import generate_world_file  # noqa: E402
from trishul.evaluation import plot_phase3_comparison, plot_vo_vs_gt_comparison  # noqa: E402
from trishul.visualization.telemetry_plots import plot_session_telemetry  # noqa: E402


def find_webots_executable() -> Path | None:
    candidates = [
        Path(os.environ.get("WEBOTS_HOME", "")) / "msys64" / "mingw64" / "bin" / "webotsw.exe",
        Path(os.environ.get("WEBOTS_HOME", "")) / "msys64" / "mingw64" / "bin" / "webots.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Webots" / "msys64" / "mingw64" / "bin" / "webotsw.exe",
        Path(r"C:\Program Files\Webots\msys64\mingw64\bin\webotsw.exe"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    found = shutil.which("webotsw") or shutil.which("webots")
    return Path(found) if found else None


def main() -> int:
    parser = argparse.ArgumentParser(description="Project Trishul Launcher")
    parser.add_argument("--config", type=str, default=None, help="Path to simulation.yaml")
    parser.add_argument("--generate-world", action="store_true", help="Regenerate Webots world & textures")
    parser.add_argument("--launch", action="store_true", help="Launch Webots with trishul_battlefield.wbt")
    parser.add_argument("--live-bridge", action="store_true", help="Enable local WebSocket live telemetry & camera bridge")
    parser.add_argument("--bridge-port", type=int, default=None, help="Override local WebSocket bridge port (default: 8765)")
    parser.add_argument("--batch", action="store_true", help="Pass --batch to Webots")
    parser.add_argument("--plot", action="store_true", help="Generate Matplotlib telemetry plots from logs/")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate VO trajectory vs Ground Truth")
    parser.add_argument("--evaluate-phase3", action="store_true", help="Evaluate Phase 3 VIO + blackout vs Ground Truth")
    args = parser.parse_args()

    cfg = load_config(args.config)
    world_path = PROJECT_ROOT / cfg.environment.world_file

    if args.generate_world or (args.launch and not world_path.exists()):
        out = generate_world_file(cfg, PROJECT_ROOT)
        print(f"Generated Webots world: {out}")

    if args.plot:
        out_png = plot_session_telemetry(
            PROJECT_ROOT / cfg.logging.ground_truth_csv,
            PROJECT_ROOT / cfg.logging.imu_csv,
            PROJECT_ROOT / cfg.logging.log_dir / "telemetry_summary.png",
        )
        print(f"Saved telemetry plot: {out_png}")

    if args.evaluate:
        report, comp_png = plot_vo_vs_gt_comparison(
            PROJECT_ROOT / cfg.logging.ground_truth_csv,
            PROJECT_ROOT / cfg.logging.vo_csv,
            PROJECT_ROOT / cfg.logging.log_dir / "vo_vs_gt_comparison.png",
            PROJECT_ROOT / cfg.logging.log_dir / "vo_evaluation.json",
        )
        print(
            f"VO Evaluation: samples={report.num_samples}, RMSE={report.rmse_xy_m:.3f}m, "
            f"Sim2_RMSE={report.rmse_sim2_aligned_m:.3f}m, ScaleRatio={report.scale_ratio:.3f}, "
            f"MeanProc={report.mean_processing_ms:.2f}ms | Plot: {comp_png}"
        )

    if args.evaluate_phase3:
        report, p3_png = plot_phase3_comparison(
            PROJECT_ROOT / cfg.logging.ground_truth_csv,
            PROJECT_ROOT / cfg.logging.vio_csv,
            PROJECT_ROOT / cfg.logging.blackout_json,
            PROJECT_ROOT / cfg.logging.log_dir / "phase3_comparison.png",
            PROJECT_ROOT / cfg.logging.log_dir / "phase3_evaluation.json",
        )
        print(
            f"Phase 3 Evaluation: samples={report.num_samples} (uniform={report.uniform_samples}), "
            f"VIO_RMSE={report.vio_rmse_xy_m:.3f}m (Sim2={report.vio_sim2_rmse_m:.3f}m), "
            f"Normal={report.vio_normal_flight_rmse_m:.3f}m, Blackout={report.vio_blackout_rmse_m:.3f}m, "
            f"Post={report.vio_post_recovery_rmse_m:.3f}m, VO_RMSE={report.vo_rmse_xy_m:.3f}m, "
            f"IMU_RMSE={report.imu_rmse_xy_m:.3f}m, BlackoutDur={report.blackout_duration_s:.2f}s, "
            f"Recovery={report.recovery_time_s}s | Plot: {p3_png}"
        )

    if args.launch:
        webots_exe = find_webots_executable()
        if webots_exe is None:
            print("ERROR: Webots executable not found. Install Webots R2025a or set WEBOTS_HOME.")
            return 1
        cmd = [str(webots_exe)]
        if args.batch:
            cmd.append("--batch")
        if cfg.simulation.headless:
            cmd.extend(["--mode=fast", "--no-rendering", "--minimize"])
        elif args.live_bridge:
            cmd.append("--mode=realtime")
        cmd.append(str(world_path))
        print(f"Launching Webots: {' '.join(cmd)}")
        env = os.environ.copy()
        if args.config is not None:
            env["TRISHUL_CONFIG_PATH"] = str(Path(args.config).resolve())
        if args.live_bridge:
            env["TRISHUL_LIVE_BRIDGE"] = "1"
            port = args.bridge_port or cfg.live_bridge.port
            if args.bridge_port is not None:
                env["TRISHUL_LIVE_BRIDGE_PORT"] = str(port)
            print(f"Live Telemetry Bridge enabled on ws://{cfg.live_bridge.host}:{port}")
            print(f"Dashboard Live URL: https://project-trishul.vercel.app/?mode=live&ws=ws://{cfg.live_bridge.host}:{port}")
        subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), env=env)

    if not (args.generate_world or args.launch or args.plot or args.evaluate or args.evaluate_phase3):
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
