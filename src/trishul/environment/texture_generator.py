"""Procedural high-detail non-repetitive texture generator for the 3D battlefield."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Tuple

import cv2
import numpy as np


def _multi_octave_noise(
    rng: np.random.Generator,
    size: int,
    octaves: Tuple[int, ...] = (16, 48, 128, 384),
) -> np.ndarray:
    acc = np.zeros((size, size), dtype=np.float32)
    weight_sum = 0.0
    for idx, grid in enumerate(octaves):
        weight = 1.0 / (2**idx)
        coarse = rng.uniform(0.0, 1.0, size=(grid, grid)).astype(np.float32)
        up = cv2.resize(coarse, (size, size), interpolation=cv2.INTER_CUBIC)
        acc += weight * up
        weight_sum += weight
    acc /= max(weight_sum, 1e-6)
    return np.clip(acc, 0.0, 1.0)


def generate_battlefield_textures(
    output_dir: str | Path,
    size_x_m: float = 100.0,
    size_y_m: float = 100.0,
    crater_centers_xy: Iterable[Tuple[float, float, float]] = (),
    seed: int = 101,
) -> Dict[str, Path]:
    """Generate non-repetitive terrain, road, helipad, roof, and landmark PNG textures."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    tex_size = 2048
    # Base multi-scale earth/gravel/concrete variation
    n1 = _multi_octave_noise(rng, tex_size, (12, 32, 96, 256))
    n2 = _multi_octave_noise(rng, tex_size, (20, 64, 192, 512))

    ground = np.zeros((tex_size, tex_size, 3), dtype=np.uint8)
    # BGR channels: sandy-olive-earth + rocky patches
    ground[:, :, 0] = np.clip(62 + 48 * n1 + 25 * n2, 25, 190).astype(np.uint8)
    ground[:, :, 1] = np.clip(82 + 52 * n1 + 22 * n2, 35, 200).astype(np.uint8)
    ground[:, :, 2] = np.clip(92 + 56 * n1 - 18 * n2, 40, 210).astype(np.uint8)

    # Fine gravel/pebble micro-texture for rich optical features
    speckles = rng.normal(0.0, 11.0, size=(tex_size, tex_size, 1))
    ground = np.clip(ground.astype(np.float32) + speckles, 0, 255).astype(np.uint8)

    def world_to_px(wx: float, wy: float) -> Tuple[int, int]:
        u = int(((wx / size_x_m) + 0.5) * tex_size)
        # Webots ElevationGrid ImageTexture V=0 is at -Y (bottom), V=1 at +Y (top),
        # while image row 0 is top (+Y). Flip Y so world +Y maps to top of PNG.
        v = int((0.5 - (wy / size_y_m)) * tex_size)
        return (u, v)

    px_per_m = tex_size / max(size_x_m, 1.0)

    # Intersecting tactical asphalt roads + diagonal bypass
    road_color = (56, 58, 62)
    road_w = max(int(6.0 * px_per_m), 12)
    # Main East-West & North-South roads offset slightly from Home Base
    cv2.line(ground, world_to_px(-50, 12), world_to_px(50, 12), road_color, road_w)
    cv2.line(ground, world_to_px(14, -50), world_to_px(14, 50), road_color, road_w)
    cv2.line(ground, world_to_px(-50, -22), world_to_px(50, -22), road_color, int(road_w * 0.8))
    cv2.line(ground, world_to_px(-24, -50), world_to_px(-24, 50), road_color, int(road_w * 0.8))
    # Diagonal tactical connector
    cv2.line(ground, world_to_px(-38, 38), world_to_px(14, 12), road_color, int(road_w * 0.65))

    # Dashed lane markings & intersection crosswalks
    for m in range(-46, 48, 6):
        cv2.line(ground, world_to_px(m, 12), world_to_px(m + 3, 12), (195, 200, 205), 3)
        cv2.line(ground, world_to_px(14, m), world_to_px(14, m + 3), (195, 200, 205), 3)
        cv2.line(ground, world_to_px(m, -22), world_to_px(m + 2.5, -22), (175, 180, 185), 2)

    # Intersection roundabout / plaza at (14, 12)
    c_int = world_to_px(14, 12)
    cv2.circle(ground, c_int, int(6.5 * px_per_m), (72, 74, 78), -1)
    cv2.circle(ground, c_int, int(6.5 * px_per_m), (210, 210, 180), 3)
    cv2.circle(ground, c_int, int(2.4 * px_per_m), (95, 110, 88), -1)

    # Paint scorch marks around crater coordinates
    for cx, cy, crad in crater_centers_xy:
        p = world_to_px(cx, cy)
        r_px = max(int(crad * px_per_m), 8)
        cv2.circle(ground, p, int(r_px * 1.45), (42, 44, 48), -1)
        cv2.circle(ground, p, r_px, (30, 32, 36), -1)
        cv2.circle(ground, p, int(r_px * 0.55), (22, 24, 28), -1)

    # Scattered tactical sector grid markers (unique visual cues, not repetitive)
    stencils = [("SEC-NW", -34, 34), ("SEC-NE", 32, 34), ("SEC-SW", -34, -34), ("SEC-SE", 32, -34)]
    for label, sx, sy in stencils:
        pt = world_to_px(sx, sy)
        cv2.rectangle(ground, (pt[0] - 45, pt[1] - 20), (pt[0] + 65, pt[1] + 20), (70, 75, 80), -1)
        cv2.putText(ground, label, (pt[0] - 38, pt[1] + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (220, 220, 190), 2)

    # Distinct Home Base / Launch Pad at (0, 0)
    hb = world_to_px(0.0, 0.0)
    pad_r = int(4.5 * px_per_m)
    cv2.rectangle(ground, (hb[0] - pad_r, hb[1] - pad_r), (hb[0] + pad_r, hb[1] + pad_r), (86, 90, 96), -1)
    cv2.rectangle(ground, (hb[0] - pad_r, hb[1] - pad_r), (hb[0] + pad_r, hb[1] + pad_r), (0, 215, 255), 5)
    cv2.circle(ground, hb, int(3.2 * px_per_m), (45, 50, 56), -1)
    cv2.circle(ground, hb, int(3.2 * px_per_m), (0, 220, 255), 4)
    cv2.putText(ground, "H", (hb[0] - 24, hb[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (245, 245, 245), 6)
    cv2.putText(ground, "TRISHUL BASE", (hb[0] - 66, hb[1] + pad_r - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)

    ground_path = out / "battlefield_ground.png"
    cv2.imwrite(str(ground_path), ground)

    # Building roof textures (concrete & corrugated metal)
    roof_conc = _make_roof_concrete(rng)
    roof_conc_path = out / "building_roof_concrete.png"
    cv2.imwrite(str(roof_conc_path), roof_conc)

    roof_metal = _make_roof_metal(rng)
    roof_metal_path = out / "building_roof_metal.png"
    cv2.imwrite(str(roof_metal_path), roof_metal)

    facade = _make_building_facade(rng)
    facade_path = out / "building_facade.png"
    cv2.imwrite(str(facade_path), facade)

    return {
        "ground": ground_path,
        "roof_concrete": roof_conc_path,
        "roof_metal": roof_metal_path,
        "facade": facade_path,
    }


def _make_roof_concrete(rng: np.random.Generator) -> np.ndarray:
    sz = 512
    noise = _multi_octave_noise(rng, sz, (8, 24, 64, 192))
    img = np.zeros((sz, sz, 3), dtype=np.uint8)
    val = np.clip(95 + 65 * noise, 50, 195).astype(np.uint8)
    img[:, :, 0] = val
    img[:, :, 1] = np.clip(val.astype(np.int16) + 3, 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(val.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (16, 16), (sz - 16, sz - 16), (70, 72, 76), 12)
    cv2.rectangle(img, (90, 90), (190, 175), (62, 66, 72), -1)
    cv2.rectangle(img, (310, 290), (410, 385), (140, 145, 150), -1)
    cv2.line(img, (40, 400), (260, 400), (185, 185, 60), 4)
    return img


def _make_roof_metal(rng: np.random.Generator) -> np.ndarray:
    sz = 512
    img = np.full((sz, sz, 3), (112, 108, 102), dtype=np.uint8)
    for x in range(0, sz, 16):
        cv2.line(img, (x, 0), (x, sz), (78, 76, 72), 4)
        cv2.line(img, (x + 5, 0), (x + 5, sz), (138, 134, 128), 2)
    noise = rng.normal(0, 8, (sz, sz, 1))
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def _make_building_facade(rng: np.random.Generator) -> np.ndarray:
    sz = 512
    noise = _multi_octave_noise(rng, sz, (8, 32, 96))
    img = np.zeros((sz, sz, 3), dtype=np.uint8)
    base = np.clip(110 + 45 * noise, 70, 180).astype(np.uint8)
    img[:, :, 0] = base
    img[:, :, 1] = np.clip(base.astype(np.int16) + 6, 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(base.astype(np.int16) + 10, 0, 255).astype(np.uint8)
    for row in range(48, sz - 48, 88):
        for col in range(44, sz - 44, 72):
            cv2.rectangle(img, (col, row), (col + 42, row + 54), (48, 56, 66), -1)
            cv2.rectangle(img, (col, row), (col + 42, row + 54), (82, 86, 90), 2)
    return img
