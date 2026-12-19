#!/usr/bin/env python3
"""RMUC 2027 compliant S120-S130 dot-matrix armor module & static field armor audit.

IMPORTANT DISCLAIMER:
  Official RoboMaster 2027 Robot Spec 2.1.4 states the exact dot-matrix screen
  glyph bitmap is TBD ("具体样式后续更新"). The 16x16 dot-matrix glyphs here
  are replaceable simulation approximations explicitly tagged:
    is_official_glyph = False
    pattern_version = "sim_approx_dotmatrix_v1"
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class ArmorModuleConfig:
    pitch_rad: float = -math.radians(15.0)  # S120: 75 deg between normal and +Z => +15 deg upward tilt
    plate_w: float = 0.140                  # Real small armor housing width (m)
    plate_h: float = 0.125                  # Real small armor housing height (m)
    plate_d: float = 0.022                  # Armor module thickness (m)
    screen_w: float = 0.104                 # Active dot-matrix screen width (m)
    screen_h: float = 0.104                 # Active dot-matrix screen height (m)
    light_bar_offset_y: float = 0.0655      # +/- 65.5 mm from center (131 mm bar-to-bar)
    light_bar_w: float = 0.011              # Real LED light bar width (m)
    light_bar_h: float = 0.055              # Real LED light bar active height (m)
    light_bar_d: float = 0.014              # LED light bar thickness (m)
    bracket_w: float = 0.090                # Official support bracket base width (m)
    bracket_h: float = 0.070                # Official support bracket height (m)
    bracket_d: float = 0.045                # Bracket depth behind armor (m)
    dot_grid: int = 16                      # 16x16 dot-matrix array
    dot_radius_frac: float = 0.34           # Emitter circle radius as fraction of cell pitch
    emissive_scale: float = 0.65            # Configurable screen LED emissive brightness
    light_emissive_scale: float = 0.90      # Configurable side light bar brightness
    pattern_version: str = "sim_approx_dotmatrix_v1"
    is_official_glyph: bool = False


@dataclass(frozen=True)
class ArmorMountSpec:
    name: str  # front, back, left, right
    cx: float
    cy: float
    cz: float
    yaw: float
    pitch: float = -math.radians(15.0)
    roll: float = 0.0
    side: str = "+X"


# 16x16 binary dot-matrix approximations for RoboMaster digits 1, 3, 4, 7.
# Pure monochrome 1/0 matrices; LED color & brightness are controlled separately in material script.
DOT_MATRIX_GLYPHS_16X16: Dict[str, List[str]] = {
    "1": [
        "................",
        ".......###......",
        "......####......",
        ".....#####......",
        "....######......",
        ".......###......",
        ".......###......",
        ".......###......",
        ".......###......",
        ".......###......",
        ".......###......",
        ".......###......",
        ".......###......",
        "....#########...",
        "....#########...",
        "................",
    ],
    "3": [
        "................",
        "....########....",
        "...##########...",
        "..........###...",
        "..........###...",
        "..........###...",
        ".....#######....",
        ".....#######....",
        "..........###...",
        "..........###...",
        "..........###...",
        "..........###...",
        "...##########...",
        "....########....",
        "................",
        "................",
    ],
    "4": [
        "................",
        "........####....",
        ".......#####....",
        "......######....",
        ".....###.###....",
        "....###..###....",
        "...###...###....",
        "...###...###....",
        "..###########...",
        "..###########...",
        ".........###....",
        ".........###....",
        ".........###....",
        ".........###....",
        ".........###....",
        "................",
    ],
    "7": [
        "................",
        "..###########...",
        "..###########...",
        "..........###...",
        ".........###....",
        "........###.....",
        ".......###......",
        "......###.......",
        "......###.......",
        ".....###........",
        ".....###........",
        "....###.........",
        "....###.........",
        "....###.........",
        "....###.........",
        "................",
    ],
}


def default_basic_armor_mounts(config: Optional[ArmorModuleConfig] = None) -> List[ArmorMountSpec]:
    """Return S120-S130 compliant mounts on the standard basic 0.63x0.55 m bumper frame."""
    cfg = config or ArmorModuleConfig()
    # Recessed inside bumper_ring (half_x=0.315, half_y=0.275) even with 15 deg tilt:
    # protrusion along normal side = plate_h/2 * sin(15deg) + plate_d/2 * cos(15deg) ~ 0.0162 + 0.0106 = 0.0268m
    return [
        ArmorMountSpec("front", 0.285, 0.0, 0.165, 0.0, cfg.pitch_rad, 0.0, "+X"),
        ArmorMountSpec("back", -0.285, 0.0, 0.165, math.pi, cfg.pitch_rad, 0.0, "-X"),
        ArmorMountSpec("left", 0.0, 0.245, 0.165, math.pi / 2.0, cfg.pitch_rad, 0.0, "+Y"),
        ArmorMountSpec("right", 0.0, -0.245, 0.165, -math.pi / 2.0, cfg.pitch_rad, 0.0, "-Y"),
    ]


def _rot_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def verify_armor_mounts_s120_s130(
    mounts: Sequence[ArmorMountSpec],
    *,
    bumper_half_xy: Tuple[float, float],
    config: Optional[ArmorModuleConfig] = None,
    role: str = "3",
    support_z_m: float = 0.0,
) -> Dict[str, Any]:
    """Verify RMUC 2027 Robot Spec S120-S130 geometric constraints for 4 armor mounts."""
    cfg = config or ArmorModuleConfig()
    if len(mounts) != 4:
        return {"passed": False, "error": f"expected 4 armor mounts, got {len(mounts)}", "faces": {}}

    expected_dirs = {
        "+X": np.array([1.0, 0.0]),
        "-X": np.array([-1.0, 0.0]),
        "+Y": np.array([0.0, 1.0]),
        "-Y": np.array([0.0, -1.0]),
    }
    faces: Dict[str, Any] = {}
    lower_zs: List[float] = []
    centers_by_axis: Dict[str, np.ndarray] = {}
    all_ok = True

    for m in mounts:
        R = _rot_matrix(m.roll, m.pitch, m.yaw)
        normal_w = R @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
        horiz_y = R @ np.array([0.0, 1.0, 0.0], dtype=np.float64)

        # S120: angle between impact normal line and +Z_world (Spec -Z) must be 75 deg
        cos_up = max(-1.0, min(1.0, float(normal_w[2])))
        normal_to_up_deg = math.degrees(math.acos(abs(cos_up)))
        angle_with_horiz_ok = abs(normal_to_up_deg - 75.0) <= 0.5 and normal_w[2] > 0.0

        # S120: horizontal edge tilt relative to XY plane < 5 deg
        horiz_tilt_deg = math.degrees(math.asin(min(1.0, abs(float(horiz_y[2])))))

        # S120: XY direction vector matches +X, -X, +Y, -Y within 5 deg (here < 0.01 deg)
        n_xy = np.array([normal_w[0], normal_w[1]], dtype=np.float64)
        n_xy_norm = float(np.linalg.norm(n_xy))
        if n_xy_norm < 1e-9 or m.side not in expected_dirs:
            xy_dir_err_deg = 180.0
        else:
            dot_dir = max(-1.0, min(1.0, float(np.dot(n_xy / n_xy_norm, expected_dirs[m.side]))))
            xy_dir_err_deg = math.degrees(math.acos(dot_dir))

        # Corners of the armor outer plate + light bars to check lower edge Z and bumper clearance (S124/S125/S127)
        half_w = max(cfg.plate_w * 0.5, cfg.light_bar_offset_y + cfg.light_bar_w * 0.5)
        half_h = cfg.plate_h * 0.5
        front_off = cfg.plate_d * 0.5
        corners_local = [
            np.array([sx * front_off, sy * half_w, sz * half_h], dtype=np.float64)
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ]
        corners_w = np.array([R @ c + np.array([m.cx, m.cy, m.cz]) for c in corners_local])
        lower_edge_z_m = float(corners_w[:, 2].min() - support_z_m)
        lower_zs.append(lower_edge_z_m)
        s125_ok = 0.0 < lower_edge_z_m <= 0.40

        # S127: recessed behind rigid bumper plane along outward axis
        bx_half, by_half = float(bumper_half_xy[0]), float(bumper_half_xy[1])
        if m.side == "+X":
            recess_m = bx_half - float(corners_w[:, 0].max())
        elif m.side == "-X":
            recess_m = bx_half + float(corners_w[:, 0].min())
        elif m.side == "+Y":
            recess_m = by_half - float(corners_w[:, 1].max())
        else:
            recess_m = by_half + float(corners_w[:, 1].min())
        s127_ok = recess_m >= -1e-4

        face_ok = angle_with_horiz_ok and horiz_tilt_deg < 5.0 and xy_dir_err_deg < 5.0 and s125_ok and s127_ok
        if not face_ok:
            all_ok = False
        centers_by_axis[m.side] = np.array([m.cx, m.cy, m.cz], dtype=np.float64)
        faces[m.name] = {
            "side": m.side,
            "normal_w": [round(float(v), 6) for v in normal_w],
            "normal_to_up_deg": round(normal_to_up_deg, 4),
            "horiz_tilt_deg": round(horiz_tilt_deg, 4),
            "xy_dir_err_deg": round(xy_dir_err_deg, 4),
            "lower_edge_z_m": round(lower_edge_z_m, 5),
            "bumper_recess_m": round(recess_m, 5),
            "recessed_behind_bumper": bool(s127_ok),
            "passed": bool(face_ok),
        }

    # S121: X-axis armors orthogonal to Y-axis armors, lateral offset <= 50 mm
    s121_ok = False
    axis_ortho_deg = 90.0
    max_center_offset_m = 0.0
    if all(k in centers_by_axis for k in ("+X", "-X", "+Y", "-Y")):
        vx = centers_by_axis["+X"][:2] - centers_by_axis["-X"][:2]
        vy = centers_by_axis["+Y"][:2] - centers_by_axis["-Y"][:2]
        nx_norm = float(np.linalg.norm(vx))
        ny_norm = float(np.linalg.norm(vy))
        if nx_norm > 1e-6 and ny_norm > 1e-6:
            cos_o = max(-1.0, min(1.0, float(np.dot(vx, vy) / (nx_norm * ny_norm))))
            axis_ortho_deg = math.degrees(math.acos(cos_o))
        max_center_offset_m = max(
            abs(float(centers_by_axis["+X"][1])),
            abs(float(centers_by_axis["-X"][1])),
            abs(float(centers_by_axis["+Y"][0])),
            abs(float(centers_by_axis["-Y"][0])),
        )
        s121_ok = abs(axis_ortho_deg - 90.0) <= 5.0 and max_center_offset_m <= 0.050

    lower_spread_m = (max(lower_zs) - min(lower_zs)) if lower_zs else 999.0
    s124_ok = lower_spread_m <= 0.100
    overall = bool(all_ok and s121_ok and s124_ok)

    return {
        "passed": overall,
        "role": str(role),
        "s121_axis_ortho_deg": round(axis_ortho_deg, 4),
        "s121_max_lateral_offset_m": round(max_center_offset_m, 5),
        "s124_lower_edge_spread_m": round(lower_spread_m, 5),
        "lower_edge_spread_m": round(lower_spread_m, 5),
        "s129_s130_required_clear_cones_deg": {
            "bottom_deg": 105.0,
            "top_deg": 120.0,
            "left_right_deg": 145.0,
            "heavy_role1_conditional_faces": 1 if str(role) == "1" else 0,
        },
        "faces": faces,
    }


def render_dotmatrix_digit_png(
    digit: str,
    *,
    size_px: int = 256,
    config: Optional[ArmorModuleConfig] = None,
) -> np.ndarray:
    """Render a 16x16 simulated dot-matrix LED armor screen texture (256x256 BGR)."""
    cfg = config or ArmorModuleConfig()
    if digit not in DOT_MATRIX_GLYPHS_16X16:
        raise ValueError(f"Unsupported dot-matrix digit {digit!r}; expected one of {sorted(DOT_MATRIX_GLYPHS_16X16)}")

    rows = DOT_MATRIX_GLYPHS_16X16[digit]
    grid = cfg.dot_grid
    # Dark anodized bezel around recessed black diffuser lens
    img = np.full((size_px, size_px, 3), 10, dtype=np.uint8)
    pad = int(round(size_px * 0.06))
    cv2.rectangle(img, (2, 2), (size_px - 3, size_px - 3), (28, 28, 32), 3)
    inner_span = size_px - 2 * pad
    cell = inner_span / float(grid)
    radius = max(2, int(round(cell * cfg.dot_radius_frac)))

    for r_idx, line in enumerate(rows):
        for c_idx, ch in enumerate(line):
            cx = int(round(pad + (c_idx + 0.5) * cell))
            cy = int(round(pad + (r_idx + 0.5) * cell))
            if ch == "#":
                # Soft phosphor halo + bright LED pixel core (slightly warm white to mimic white matrix LEDs)
                cv2.circle(img, (cx, cy), min(size_px // 2 - 1, radius + 2), (75, 75, 78), -1, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), radius, (242, 245, 248), -1, cv2.LINE_AA)
            else:
                # Subtle unlit LED package cell
                cv2.circle(img, (cx, cy), max(1, radius - 1), (18, 18, 20), -1, cv2.LINE_AA)
    return img


def build_dotmatrix_material_script(config: Optional[ArmorModuleConfig] = None) -> str:
    cfg = config or ArmorModuleConfig()
    e_scr = max(0.0, min(1.5, float(cfg.emissive_scale)))
    e_bar = max(0.0, min(1.5, float(cfg.light_emissive_scale)))

    lines = [
        f"// RMUC 2027 simulated dot-matrix armor materials ({cfg.pattern_version}, is_official_glyph={cfg.is_official_glyph})",
        f"""material RM27/ArmorHousing
{{
  technique
  {{
    pass
    {{
      ambient 0.045 0.047 0.052 1
      diffuse 0.065 0.068 0.075 1
      specular 0.14 0.14 0.15 1 20
    }}
  }}
}}""",
        f"""material RM27/ArmorBracket
{{
  technique
  {{
    pass
    {{
      ambient 0.10 0.105 0.115 1
      diffuse 0.16 0.17 0.18 1
      specular 0.20 0.20 0.22 1 24
    }}
  }}
}}""",
        f"""material RM27/RedLightBar
{{
  technique
  {{
    pass
    {{
      lighting on
      ambient 0 0 0 1
      diffuse 0.08 0.01 0.01 1
      emissive {e_bar:.3f} {0.012 * e_bar:.3f} {0.012 * e_bar:.3f} 1
    }}
  }}
}}""",
        f"""material RM27/BlueLightBar
{{
  technique
  {{
    pass
    {{
      lighting on
      ambient 0 0 0 1
      diffuse 0.01 0.03 0.09 1
      emissive {0.012 * e_bar:.3f} {0.045 * e_bar:.3f} {e_bar:.3f} 1
    }}
  }}
}}""",
    ]
    for d in ("1", "3", "4", "7"):
        lines.append(
            f"""material RM27/DotMatrixNum{d}
{{
  technique
  {{
    pass
    {{
      lighting on
      ambient 0.75 0.75 0.75 1
      diffuse 0.80 0.80 0.80 1
      emissive {e_scr:.3f} {e_scr:.3f} {e_scr:.3f} 1
      texture_unit
      {{
        texture rm27_dotmatrix_{d}.png
        tex_address_mode clamp
        filtering trilinear
      }}
    }}
  }}
}}"""
        )
    return "\n\n".join(lines) + "\n"


def write_dotmatrix_armor_assets(
    assets_dir: Path, *, config: Optional[ArmorModuleConfig] = None
) -> Dict[str, Any]:
    """Write dot-matrix PNG textures, OGRE .material script, and metadata JSON into assets_dir."""
    cfg = config or ArmorModuleConfig()
    assets_dir = Path(assets_dir)
    tex_dir = assets_dir / "textures"
    scr_dir = assets_dir / "scripts"
    tex_dir.mkdir(parents=True, exist_ok=True)
    scr_dir.mkdir(parents=True, exist_ok=True)

    for d in ("1", "3", "4", "7"):
        img = render_dotmatrix_digit_png(d, size_px=256, config=cfg)
        cv2.imwrite(str(tex_dir / f"rm27_dotmatrix_{d}.png"), img)

    mat_path = scr_dir / "rm27_dotmatrix.material"
    mat_path.write_text(build_dotmatrix_material_script(cfg), encoding="utf-8")

    meta = {
        "schema": "uprising.radar.sim_armor_assets.v1",
        "pattern_version": cfg.pattern_version,
        "is_official_glyph": cfg.is_official_glyph,
        "warning": "Simulated 16x16 dot-matrix approximation; not an official RMUC 2027 glyph bitmap.",
        "config": asdict(cfg),
    }
    (assets_dir / "armor_assets_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return meta


def write_gazebo_armor_asset_model(
    models_out_dir: Path, *, config: Optional[ArmorModuleConfig] = None
) -> Path:
    """Create a standalone Gazebo material model (model://rm27_armor_assets) under models_out_dir."""
    cfg = config or ArmorModuleConfig()
    model_dir = Path(models_out_dir) / "rm27_armor_assets"
    mat_dir = model_dir / "materials"
    meta = write_dotmatrix_armor_assets(mat_dir, config=cfg)
    (model_dir / "model.config").write_text(
        """<?xml version="1.0"?>
<model>
  <name>rm27_armor_assets</name>
  <version>1.0</version>
  <description>Isolated RMUC 2027 S120-S130 simulated dot-matrix armor textures and materials</description>
</model>
""",
        encoding="utf-8",
    )
    (model_dir / "armor_assets_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return model_dir


def build_armor_assembly_xml(
    mounts: Sequence[ArmorMountSpec],
    team: str,
    number: str,
    *,
    mode: str = "dotmatrix",
    config: Optional[ArmorModuleConfig] = None,
) -> str:
    """Generate SDF <visual> elements for all 4 armor modules attached to a robot chassis link.

    Modes:
      - 'angle15': S120 real-size 0.140x0.125 plate @ -15 deg with legacy RM/ArmorNum{N} sticker (size/mount ablation)
      - 'dotmatrix': V2+ RM27 S120-S130 real-size 0.140x0.125 small armor with RM27/DotMatrixNum{N} & support bracket
    """
    cfg = config or ArmorModuleConfig()
    if mode not in ("angle15", "dotmatrix"):
        raise ValueError(f"Unsupported armor assembly mode {mode!r}")

    parts: List[str] = []
    if mode == "angle15":
        light_mat = "RM/RedLightBar" if team == "red" else "RM/BlueLightBar"
        sticker_mat = f"RM/ArmorNum{number}"
        for m in mounts:
            R = _rot_matrix(m.roll, m.pitch, m.yaw)

            def off(lx: float, ly: float, lz: float) -> Tuple[float, float, float]:
                w = R @ np.array([lx, ly, lz], dtype=np.float64) + np.array([m.cx, m.cy, m.cz])
                return float(w[0]), float(w[1]), float(w[2])

            bx, by, bz = off(0.0, 0.0, 0.0)
            sx, sy, sz = off(cfg.plate_d * 0.5 + 0.0008, 0.0, 0.0)
            l1x, l1y, l1z = off(cfg.plate_d * 0.5 + 0.002, -cfg.light_bar_offset_y, 0.0)
            l2x, l2y, l2z = off(cfg.plate_d * 0.5 + 0.002, cfg.light_bar_offset_y, 0.0)
            parts.append(
                f"""      <visual name="armor_{m.name}_plate">
        <pose>{bx:.4f} {by:.4f} {bz:.4f} {m.roll:.4f} {m.pitch:.6f} {m.yaw:.4f}</pose>
        <geometry><box><size>{cfg.plate_d:.3f} {cfg.plate_w:.3f} {cfg.plate_h:.3f}</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>RM/ArmorBody</name></script></material>
      </visual>
      <visual name="armor_{m.name}_sticker">
        <pose>{sx:.4f} {sy:.4f} {sz:.4f} {m.roll:.4f} {m.pitch:.6f} {m.yaw:.4f}</pose>
        <geometry><mesh><uri>model://rm_field/meshes/armor_face.dae</uri><scale>1 {cfg.screen_w:.3f} {cfg.screen_h:.3f}</scale></mesh></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><uri>model://rm_field/materials/textures</uri><name>{sticker_mat}</name></script></material>
      </visual>
      <visual name="armor_{m.name}_light_l">
        <pose>{l1x:.4f} {l1y:.4f} {l1z:.4f} {m.roll:.4f} {m.pitch:.6f} {m.yaw:.4f}</pose>
        <geometry><box><size>{cfg.light_bar_d:.3f} {cfg.light_bar_w:.3f} {cfg.light_bar_h:.3f}</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>{light_mat}</name></script></material>
      </visual>
      <visual name="armor_{m.name}_light_r">
        <pose>{l2x:.4f} {l2y:.4f} {l2z:.4f} {m.roll:.4f} {m.pitch:.6f} {m.yaw:.4f}</pose>
        <geometry><box><size>{cfg.light_bar_d:.3f} {cfg.light_bar_w:.3f} {cfg.light_bar_h:.3f}</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>{light_mat}</name></script></material>
      </visual>"""
            )
        return "\n".join(parts)

    light_mat = "RM27/RedLightBar" if team == "red" else "RM27/BlueLightBar"
    sticker_mat = f"RM27/DotMatrixNum{number}"
    mat_uris = "<uri>model://rm27_armor_assets/materials/scripts</uri><uri>model://rm27_armor_assets/materials/textures</uri>"
    for m in mounts:
        R = _rot_matrix(m.roll, m.pitch, m.yaw)
        cyaw, syaw = math.cos(m.yaw), math.sin(m.yaw)

        def off_d(lx: float, ly: float, lz: float) -> Tuple[float, float, float]:
            w = R @ np.array([lx, ly, lz], dtype=np.float64) + np.array([m.cx, m.cy, m.cz])
            return float(w[0]), float(w[1]), float(w[2])

        # Support bracket behind tilted armor, horizontal bottom aligned with chassis XY (S117/S120)
        kx = m.cx - 0.026 * cyaw
        ky = m.cy - 0.026 * syaw
        kz = m.cz - 0.012

        bx, by, bz = off_d(0.0, 0.0, 0.0)
        sx, sy, sz = off_d(cfg.plate_d * 0.5 + 0.0008, 0.0, 0.0)
        l1x, l1y, l1z = off_d(cfg.plate_d * 0.5 + 0.002, -cfg.light_bar_offset_y, 0.0)
        l2x, l2y, l2z = off_d(cfg.plate_d * 0.5 + 0.002, cfg.light_bar_offset_y, 0.0)

        parts.append(
            f"""      <visual name="armor_{m.name}_bracket">
        <pose>{kx:.4f} {ky:.4f} {kz:.4f} 0 0 {m.yaw:.4f}</pose>
        <geometry><box><size>{cfg.bracket_d:.3f} {cfg.bracket_w:.3f} {cfg.bracket_h:.3f}</size></box></geometry>
        <material><script>{mat_uris}<name>RM27/ArmorBracket</name></script></material>
      </visual>
      <visual name="armor_{m.name}_plate">
        <pose>{bx:.4f} {by:.4f} {bz:.4f} {m.roll:.4f} {m.pitch:.6f} {m.yaw:.4f}</pose>
        <geometry><box><size>{cfg.plate_d:.3f} {cfg.plate_w:.3f} {cfg.plate_h:.3f}</size></box></geometry>
        <material><script>{mat_uris}<name>RM27/ArmorHousing</name></script></material>
      </visual>
      <visual name="armor_{m.name}_sticker">
        <pose>{sx:.4f} {sy:.4f} {sz:.4f} {m.roll:.4f} {m.pitch:.6f} {m.yaw:.4f}</pose>
        <geometry><mesh><uri>model://rm_field/meshes/armor_face.dae</uri><scale>1 {cfg.screen_w:.3f} {cfg.screen_h:.3f}</scale></mesh></geometry>
        <material><script>{mat_uris}<name>{sticker_mat}</name></script></material>
      </visual>
      <visual name="armor_{m.name}_light_l">
        <pose>{l1x:.4f} {l1y:.4f} {l1z:.4f} {m.roll:.4f} {m.pitch:.6f} {m.yaw:.4f}</pose>
        <geometry><box><size>{cfg.light_bar_d:.3f} {cfg.light_bar_w:.3f} {cfg.light_bar_h:.3f}</size></box></geometry>
        <material><script>{mat_uris}<name>{light_mat}</name></script></material>
      </visual>
      <visual name="armor_{m.name}_light_r">
        <pose>{l2x:.4f} {l2y:.4f} {l2z:.4f} {m.roll:.4f} {m.pitch:.6f} {m.yaw:.4f}</pose>
        <geometry><box><size>{cfg.light_bar_d:.3f} {cfg.light_bar_w:.3f} {cfg.light_bar_h:.3f}</size></box></geometry>
        <material><script>{mat_uris}<name>{light_mat}</name></script></material>
      </visual>"""
        )
    return "\n".join(parts)


def audit_static_field_armors() -> Dict[str, Any]:
    """Compare static field base/outpost armors against mobile robot 2027 dot-matrix armors."""
    import generate_sim_assets as gsa

    items: List[Dict[str, Any]] = []
    zs: List[float] = []
    for name, face_mat, scale_y, light_mat, pose_str in gsa.STATIC_FIELD_ARMORS:
        vals = [float(x) for x in pose_str.split()]
        zs.append(vals[2])
        items.append({
            "name": name,
            "face_material": face_mat,
            "light_material": light_mat,
            "width_m": float(scale_y),
            "height_m": 0.10,
            "world_xyz": vals[:3],
            "rpy": vals[3:],
            "kind": "base" if "base" in name else "outpost",
        })
    return {
        "count": len(items),
        "all_base_or_outpost": all(it["kind"] in ("base", "outpost") for it in items),
        "min_z_m": round(min(zs), 4),
        "max_z_m": round(max(zs), 4),
        "uses_dotmatrix_digit": False,
        "uses_base_or_outpost_symbol": True,
        "items": items,
    }
