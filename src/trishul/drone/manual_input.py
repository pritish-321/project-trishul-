"""Keyboard input handler for manual drone flight and simulation mode toggles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ManualCommand:
    vx_body: float = 0.0
    vy_body: float = 0.0
    vz_world: float = 0.0
    yaw_rate: float = 0.0
    boost_active: bool = False
    toggle_mode: bool = False
    reset_requested: bool = False
    toggle_pause: bool = False
    save_snapshot: bool = False
    trigger_blackout: bool = False


class ManualInputHandler:
    """Translates Webots Keyboard polling into smooth velocity commands and actions."""

    def __init__(
        self,
        keyboard: Any,
        max_h_speed: float,
        boost_mult: float,
        max_v_speed: float,
        max_yaw_rate: float,
        timestep_ms: int,
    ) -> None:
        self._kb = keyboard
        self._kb.enable(timestep_ms)
        self._max_h = max_h_speed
        self._boost_mult = boost_mult
        self._max_v = max_v_speed
        self._max_yaw = max_yaw_rate
        self._prev_edge_keys: set[int] = set()

        self._shift_flag = getattr(keyboard, "SHIFT", 0x10000)
        self._up_key = getattr(keyboard, "UP", 315)
        self._down_key = getattr(keyboard, "DOWN", 317)

    def poll(self) -> ManualCommand:
        pressed: set[int] = set()
        shift_held = False

        while True:
            key = self._kb.getKey()
            if key == -1:
                break
            if key & self._shift_flag:
                shift_held = True
            base = key & 0xFFFF
            if base > 0:
                pressed.add(base)

        fwd = (1.0 if ord("W") in pressed else 0.0) - (1.0 if ord("S") in pressed else 0.0)
        strafe = (1.0 if ord("A") in pressed else 0.0) - (1.0 if ord("D") in pressed else 0.0)
        yaw = (1.0 if ord("Q") in pressed else 0.0) - (1.0 if ord("E") in pressed else 0.0)
        vert = (
            (1.0 if (self._up_key in pressed or ord(" ") in pressed) else 0.0)
            - (1.0 if (self._down_key in pressed or ord("C") in pressed) else 0.0)
        )

        # Normalize diagonal horizontal velocity so W+A doesn't exceed speed limit
        h_mag = (fwd * fwd + strafe * strafe) ** 0.5
        if h_mag > 1.0:
            fwd /= h_mag
            strafe /= h_mag

        speed = self._max_h * (self._boost_mult if shift_held else 1.0)

        edge_keys = {ord("M"), ord("R"), ord("P"), ord("K"), ord("B")}
        newly_pressed = (pressed & edge_keys) - self._prev_edge_keys
        self._prev_edge_keys = pressed & edge_keys

        return ManualCommand(
            vx_body=fwd * speed,
            vy_body=strafe * speed,
            vz_world=vert * self._max_v,
            yaw_rate=yaw * self._max_yaw,
            boost_active=shift_held,
            toggle_mode=ord("M") in newly_pressed,
            reset_requested=ord("R") in newly_pressed,
            toggle_pause=ord("P") in newly_pressed,
            save_snapshot=ord("K") in newly_pressed,
            trigger_blackout=ord("B") in newly_pressed,
        )
