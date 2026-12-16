"""Configurable Webots 3D battlefield world generator (`trishul_battlefield.wbt`)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import List, Tuple

import numpy as np

from trishul.config import PROJECT_ROOT, TrishulConfig
from trishul.environment.texture_generator import generate_battlefield_textures


def _overlaps_any(
    x: float,
    y: float,
    radius: float,
    occupied: List[Tuple[float, float, float]],
    margin: float = 1.5,
) -> bool:
    for ox, oy, orad in occupied:
        if math.hypot(x - ox, y - oy) < (radius + orad + margin):
            return True
    return False


def _terrain_height_at(
    x: float,
    y: float,
    craters: List[Tuple[float, float, float]],
    max_elev: float,
) -> float:
    # Keep Home Base and main road corridor flat for clean takeoffs and road rendering
    if math.hypot(x, y) < 8.0:
        return 0.0
    if abs(y - 12.0) < 4.5 or abs(x - 14.0) < 4.5 or abs(y + 22.0) < 4.0 or abs(x + 24.0) < 4.0:
        return 0.0

    h = 0.25 * max_elev * (
        math.sin(0.08 * x) * math.cos(0.07 * y)
        + 0.5 * math.sin(0.19 * x + 0.14 * y)
    )
    # Apply craters
    for cx, cy, crad in craters:
        d = math.hypot(x - cx, y - cy)
        if d < crad * 1.4:
            if d < crad:
                depth = -0.95 * (1.0 - (d / crad) ** 2)
                h += depth
            else:
                rim = 0.35 * math.exp(-((d - crad * 1.1) ** 2) / (0.12 * crad * crad))
                h += rim
    return float(h)


def generate_world_file(cfg: TrishulConfig, project_root: Path | None = None) -> Path:
    """Generate `worlds/trishul_battlefield.wbt` and its procedural textures."""
    root = project_root if project_root is not None else PROJECT_ROOT
    env = cfg.environment
    world_path = root / env.world_file
    world_path.parent.mkdir(parents=True, exist_ok=True)
    textures_dir = world_path.parent / "textures"

    rng = np.random.default_rng(env.texture_seed)
    half_x = env.size_x_m / 2.0
    half_y = env.size_y_m / 2.0

    # Reserve Home Base + main road corridors
    occupied: List[Tuple[float, float, float]] = [(0.0, 0.0, 9.5), (14.0, 12.0, 8.0)]

    # 1. Craters
    craters: List[Tuple[float, float, float]] = []
    for _ in range(env.num_craters):
        for _attempt in range(30):
            cx = float(rng.uniform(-half_x + 8, half_x - 8))
            cy = float(rng.uniform(-half_y + 8, half_y - 8))
            crad = float(rng.uniform(2.2, 4.2))
            if abs(cy - 12.0) < 6.0 or abs(cx - 14.0) < 6.0:
                continue
            if not _overlaps_any(cx, cy, crad, occupied, margin=2.0):
                craters.append((cx, cy, crad))
                occupied.append((cx, cy, crad))
                break

    # Generate ground + roof textures
    generate_battlefield_textures(
        output_dir=textures_dir,
        size_x_m=env.size_x_m,
        size_y_m=env.size_y_m,
        crater_centers_xy=craters,
        seed=env.texture_seed,
    )

    # 2. ElevationGrid terrain
    nx = max(int(env.terrain_resolution), 21)
    ny = max(int(env.terrain_resolution), 21)
    dx = env.size_x_m / (nx - 1)
    dy = env.size_y_m / (ny - 1)
    heights: List[str] = []
    for j in range(ny):
        wy = -half_y + j * dy
        for i in range(nx):
            wx = -half_x + i * dx
            heights.append(f"{_terrain_height_at(wx, wy, craters, env.max_elevation_m):.3f}")

    # 3. Buildings of varying heights & dimensions
    buildings_vrml: List[str] = []
    for idx in range(env.num_buildings):
        for _attempt in range(40):
            bx = float(rng.uniform(-half_x + 8, half_x - 8))
            by = float(rng.uniform(-half_y + 8, half_y - 8))
            bw = float(rng.uniform(4.5, 10.5))
            bd = float(rng.uniform(4.5, 10.5))
            bh = float(rng.uniform(3.0, 13.5))
            if abs(by - 12.0) < (bd / 2 + 4.5) or abs(bx - 14.0) < (bw / 2 + 4.5):
                continue
            if abs(by + 22.0) < (bd / 2 + 4.0) or abs(bx + 24.0) < (bw / 2 + 4.0):
                continue
            rad = 0.5 * math.hypot(bw, bd)
            if not _overlaps_any(bx, by, rad, occupied, margin=2.0):
                occupied.append((bx, by, rad))
                yaw = float(rng.choice([0.0, 0.35, -0.35, 1.5708]))
                roof_tex = "textures/building_roof_concrete.png" if idx % 2 == 0 else "textures/building_roof_metal.png"
                gz = _terrain_height_at(bx, by, craters, env.max_elevation_m)
                buildings_vrml.append(
                    f"""Solid {{
  translation {bx:.2f} {by:.2f} {gz + bh / 2.0:.2f}
  rotation 0 0 1 {yaw:.4f}
  name "building_{idx:02d}"
  children [
    Shape {{
      appearance PBRAppearance {{
        baseColorMap ImageTexture {{ url [ "textures/building_facade.png" ] }}
        roughness 0.85
      }}
      geometry Box {{ size {bw:.2f} {bd:.2f} {bh:.2f} }}
    }}
    Transform {{
      translation 0 0 {bh / 2.0 + 0.04:.2f}
      children [
        Shape {{
          appearance PBRAppearance {{
            baseColorMap ImageTexture {{ url [ "{roof_tex}" ] }}
            roughness 0.8
          }}
          geometry Box {{ size {bw * 1.02:.2f} {bd * 1.02:.2f} 0.08 }}
        }}
      ]
    }}
  ]
  boundingObject Box {{ size {bw:.2f} {bd:.2f} {bh:.2f} }}
}}"""
                )
                break

    # 4. Distinct Visual Landmarks (Comms Tower, Radar Dish, Helipad Beacons, Tactical Crates)
    landmarks_vrml: List[str] = [
        """Solid {
  translation 0 0 0.02
  name "home_base_pad"
  children [
    Transform {
      translation 4.2 4.2 0.15
      children [
        Shape {
          appearance PBRAppearance { baseColor 0.95 0.65 0.05 emissiveColor 0.3 0.2 0.0 roughness 0.4 }
          geometry Cylinder { height 0.3 radius 0.22 }
        }
      ]
    }
    Transform {
      translation -4.2 -4.2 0.15
      children [
        Shape {
          appearance PBRAppearance { baseColor 0.95 0.65 0.05 emissiveColor 0.3 0.2 0.0 roughness 0.4 }
          geometry Cylinder { height 0.3 radius 0.22 }
        }
      ]
    }
  ]
}"""
    ]

    landmark_specs = [
        (28.0, -14.0, (0.85, 0.25, 0.15), "comms_tower_e", 11.0),
        (-28.0, 26.0, (0.18, 0.55, 0.85), "depot_marker_nw", 4.5),
        (-15.0, -32.0, (0.85, 0.75, 0.18), "supply_hub_sw", 3.5),
        (30.0, 28.0, (0.25, 0.78, 0.45), "outpost_ne", 5.0),
    ]
    for lx, ly, col, lname, lh in landmark_specs[: env.num_landmarks]:
        gz = _terrain_height_at(lx, ly, craters, env.max_elevation_m)
        landmarks_vrml.append(
            f"""Solid {{
  translation {lx:.2f} {ly:.2f} {gz + lh / 2.0:.2f}
  name "{lname}"
  children [
    Shape {{
      appearance PBRAppearance {{
        baseColor {col[0]:.2f} {col[1]:.2f} {col[2]:.2f}
        roughness 0.5
        metalness 0.4
      }}
      geometry Cylinder {{ height {lh:.2f} radius 1.1 }}
    }}
  ]
  boundingObject Cylinder {{ height {lh:.2f} radius 1.1 }}
}}"""
        )

    # 5. Rubble & scattered debris clusters
    rubble_vrml: List[str] = []
    for idx in range(env.num_rubble_clusters):
        rx = float(rng.uniform(-half_x + 5, half_x - 5))
        ry = float(rng.uniform(-half_y + 5, half_y - 5))
        if _overlaps_any(rx, ry, 1.5, occupied, margin=0.5):
            continue
        gz = _terrain_height_at(rx, ry, craters, env.max_elevation_m)
        sx, sy, sz = (float(rng.uniform(0.5, 1.8)) for _ in range(3))
        sz *= 0.45
        yaw = float(rng.uniform(0, 3.14))
        shade = float(rng.uniform(0.28, 0.52))
        rubble_vrml.append(
            f"""Solid {{
  translation {rx:.2f} {ry:.2f} {gz + sz / 2.0:.2f}
  rotation 0 0 1 {yaw:.3f}
  name "rubble_{idx:02d}"
  children [
    Shape {{
      appearance PBRAppearance {{ baseColor {shade:.2f} {shade * 0.96:.2f} {shade * 0.9:.2f} roughness 0.95 }}
      geometry Box {{ size {sx:.2f} {sy:.2f} {sz:.2f} }}
    }}
  ]
}}"""
        )

    # 6. Vegetation patches
    veg_vrml: List[str] = []
    for idx in range(env.num_vegetation_patches):
        vx = float(rng.uniform(-half_x + 5, half_x - 5))
        vy = float(rng.uniform(-half_y + 5, half_y - 5))
        if _overlaps_any(vx, vy, 2.0, occupied, margin=0.5):
            continue
        if abs(vy - 12.0) < 4.5 or abs(vx - 14.0) < 4.5:
            continue
        gz = _terrain_height_at(vx, vy, craters, env.max_elevation_m)
        crown_r = float(rng.uniform(1.1, 2.4))
        crown_h = float(rng.uniform(2.0, 4.2))
        g_col = float(rng.uniform(0.32, 0.52))
        veg_vrml.append(
            f"""Solid {{
  translation {vx:.2f} {vy:.2f} {gz:.2f}
  name "vegetation_{idx:02d}"
  children [
    Transform {{
      translation 0 0 {crown_h * 0.25:.2f}
      children [
        Shape {{
          appearance PBRAppearance {{ baseColor 0.28 0.20 0.12 roughness 0.95 }}
          geometry Cylinder {{ height {crown_h * 0.5:.2f} radius 0.22 }}
        }}
      ]
    }}
    Transform {{
      translation 0 0 {crown_h * 0.72:.2f}
      children [
        Shape {{
          appearance PBRAppearance {{ baseColor 0.14 {g_col:.2f} 0.14 roughness 0.9 }}
          geometry Cone {{ bottomRadius {crown_r:.2f} height {crown_h * 0.75:.2f} }}
        }}
      ]
    }}
  ]
}}"""
        )

    sx, sy, sz = cfg.drone.spawn_position
    wbt_content = f"""#VRML_SIM R2025a utf8

EXTERNPROTO "../protos/TrishulDrone.proto"

WorldInfo {{
  info [
    "Project Trishul: Tactical Dead Reckoning (GITACVPS001)"
    "Phase 1: 3D Battlefield, Downward Camera, Virtual IMU, Isolated Ground Truth"
  ]
  title "Project Trishul Battlefield"
  basicTimeStep {cfg.simulation.basic_time_step_ms}
  coordinateSystem "ENU"
  FPS 60
}}

Viewpoint {{
  orientation -0.25 0.25 0.93 2.35
  position -18.0 -18.0 22.0
  follow "{cfg.drone.def_name}"
  followSmoothness 0.15
}}

Background {{
  skyColor [ 0.48 0.65 0.84 ]
}}

DirectionalLight {{
  ambientIntensity 0.55
  color 1.0 0.97 0.92
  direction -0.42 -0.35 -0.84
  intensity 1.45
  castShadows TRUE
}}

# Configurable {env.size_x_m:.0f}m x {env.size_y_m:.0f}m Textured Battlefield Terrain
Solid {{
  translation {-half_x:.2f} {-half_y:.2f} 0
  name "battlefield_terrain"
  children [
    Shape {{
      appearance PBRAppearance {{
        baseColorMap ImageTexture {{
          url [ "textures/battlefield_ground.png" ]
        }}
        roughness 0.92
        metalness 0.0
      }}
      geometry ElevationGrid {{
        xDimension {nx}
        xSpacing {dx:.6f}
        yDimension {ny}
        ySpacing {dy:.6f}
        height [
          {" ".join(heights)}
        ]
      }}
    }}
  ]
  boundingObject ElevationGrid {{
    xDimension {nx}
    xSpacing {dx:.6f}
    yDimension {ny}
    ySpacing {dy:.6f}
    height [
      {" ".join(heights)}
    ]
  }}
}}

# Virtual Quadcopter Drone (NO GPS)
DEF {cfg.drone.def_name} TrishulDrone {{
  translation {sx:.3f} {sy:.3f} {sz:.3f}
  rotation 0 0 1 {cfg.drone.spawn_yaw_rad:.4f}
  name "{cfg.drone.def_name}"
  controller "trishul_controller"
  supervisor TRUE
  cameraFov {cfg.camera.fov_rad:.4f}
  cameraWidth {cfg.camera.width}
  cameraHeight {cfg.camera.height}
}}

# Landmarks & Home Base Beacons
{chr(10).join(landmarks_vrml)}

# Urban Buildings
{chr(10).join(buildings_vrml)}

# Rubble & Debris
{chr(10).join(rubble_vrml)}

# Vegetation Patches
{chr(10).join(veg_vrml)}
"""

    world_path.write_text(wbt_content, encoding="utf-8")
    return world_path
