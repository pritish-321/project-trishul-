import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trishul.config import AutopilotConfig
from trishul.drone.autopilot import AutopilotTrajectory


def test_figure_eight_is_closed_loop_and_varies_speed():
    cfg = AutopilotConfig(
        trajectory_type="figure_eight",
        figure_eight_radius_x_m=20.0,
        figure_eight_radius_y_m=12.0,
        cruise_speed_mps=3.5,
        speed_modulation_amplitude=0.35,
        altitude_m=8.0,
        loop_repeat=False,
    )
    ap = AutopilotTrajectory(cfg, home_xy=(0.0, 0.0))
    start = ap.evaluate_at(0.0)
    assert math.hypot(start.x, start.y) < 1e-6

    speeds = []
    for i in range(1, 60):
        pt = ap.evaluate_at(i * 0.5)
        speeds.append(math.hypot(pt.vx, pt.vy))
    assert max(speeds) > min(speeds) + 0.5

    end = ap.evaluate_at(1000.0)
    assert math.hypot(end.x, end.y) < 1e-6
    assert end.phase_name == "COMPLETE_HOME"


def test_urban_patrol_starts_and_returns_to_home():
    cfg = AutopilotConfig(trajectory_type="urban_patrol", loop_repeat=False)
    ap = AutopilotTrajectory(cfg, home_xy=(0.0, 0.0))

    start = ap.evaluate_at(0.0)
    end = ap.evaluate_at(1000.0)
    assert (start.x, start.y, start.z) == (0.0, 0.0, 8.0)
    assert (end.x, end.y, end.z) == (0.0, 0.0, 8.0)
