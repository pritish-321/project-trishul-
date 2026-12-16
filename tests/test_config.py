from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trishul.config import DEFAULT_CONFIG_PATH, TrishulConfig, load_config


def test_load_default_config():
    cfg = load_config(DEFAULT_CONFIG_PATH)
    assert cfg.environment.size_x_m == 100.0
    assert cfg.environment.size_y_m == 100.0
    assert cfg.drone.spawn_position == (0.0, 0.0, 8.0)
    assert cfg.camera.width == 320
    assert cfg.camera.height == 240
    assert cfg.camera.topic == "/camera/image_raw"
    assert cfg.imu.topic == "/imu/data"


def test_invalid_sampling_period_rejected():
    cfg = load_config(DEFAULT_CONFIG_PATH)
    bad = TrishulConfig(
        simulation=cfg.simulation,
        environment=cfg.environment,
        drone=cfg.drone,
        autopilot=cfg.autopilot,
        camera=type(cfg.camera)(
            **{**cfg.camera.__dict__, "sampling_period_ms": 25}
        ),
        imu=cfg.imu,
        logging=cfg.logging,
        diagnostics=cfg.diagnostics,
    )
    with pytest.raises(ValueError, match="multiple"):
        bad.validate()
