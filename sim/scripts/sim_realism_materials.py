#!/usr/bin/env python3
"""Realistic procedural PBR-like OGRE materials and lighting helpers for Stage 4 Gazebo simulation."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import cv2
import numpy as np


def _make_carbon_weave_png(size: int = 256) -> np.ndarray:
    """Create a tileable 2x2 twill carbon-fiber weave texture."""
    y, x = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    cell = 8
    tx = (x // cell) % 4
    ty = (y // cell) % 4
    diag = ((x + y) // cell) % 4
    base = np.full((size, size, 3), 26, dtype=np.uint8)
    warp = (diag < 2)
    base[warp] = (44, 46, 50)
    # Subtle micro-fiber specular highlight along weave ridges
    sub = ((x % cell == 0) | (y % cell == 0))
    base[sub] = (20, 21, 24)
    return base


def _make_brushed_alu_png(size: int = 256) -> np.ndarray:
    """Create a subtle directional brushed aluminum texture."""
    rng = np.random.default_rng(2027)
    row_noise = rng.normal(0.0, 5.5, size=(size, 1))
    fine = rng.normal(0.0, 2.0, size=(size, size))
    vals = np.clip(172.0 + row_noise + fine, 145, 200).astype(np.uint8)
    return np.stack([vals, vals + 2, np.clip(vals.astype(np.int16) + 5, 0, 255).astype(np.uint8)], axis=-1)


def build_realism_material_script() -> str:
    return """// RMUC 2027 realistic mechanical & neutral ablation OGRE materials

material RM27/CadNeutral
{
  technique
  {
    pass
    {
      lighting on
      cull_hardware none
      cull_software none
      ambient 0.24 0.25 0.27 1
      diffuse 0.34 0.35 0.38 1
      specular 0.08 0.08 0.08 1 12
    }
  }
}

material RM27/CadNeutralDark
{
  technique
  {
    pass
    {
      lighting on
      cull_hardware none
      cull_software none
      ambient 0.14 0.15 0.16 1
      diffuse 0.20 0.21 0.23 1
      specular 0.05 0.05 0.05 1 10
    }
  }
}

material RM27/BrushedAlum
{
  technique
  {
    pass
    {
      lighting on
      cull_hardware none
      cull_software none
      ambient 0.42 0.44 0.47 1
      diffuse 0.64 0.66 0.70 1
      specular 0.42 0.44 0.48 1 36
    }
  }
}

material RM27/CarbonFiber
{
  technique
  {
    pass
    {
      lighting on
      cull_hardware none
      cull_software none
      ambient 0.14 0.15 0.17 1
      diffuse 0.22 0.23 0.26 1
      specular 0.26 0.27 0.29 1 32
    }
  }
}

material RM27/MatteRubber
{
  technique
  {
    pass
    {
      lighting on
      cull_hardware none
      cull_software none
      ambient 0.040 0.042 0.045 1
      diffuse 0.060 0.062 0.065 1
      specular 0.03 0.03 0.03 1 8
    }
  }
}

material RM27/DarkAnodized
{
  technique
  {
    pass
    {
      lighting on
      cull_hardware none
      cull_software none
      ambient 0.11 0.115 0.125 1
      diffuse 0.16 0.17 0.18 1
      specular 0.20 0.21 0.23 1 24
    }
  }
}

material RM27/RedShell
{
  technique
  {
    pass
    {
      lighting on
      cull_hardware none
      cull_software none
      ambient 0.40 0.06 0.06 1
      diffuse 0.58 0.08 0.08 1
      specular 0.14 0.10 0.10 1 18
    }
  }
}

material RM27/BlueShell
{
  technique
  {
    pass
    {
      lighting on
      cull_hardware none
      cull_software none
      ambient 0.06 0.14 0.44 1
      diffuse 0.08 0.20 0.62 1
      specular 0.10 0.12 0.16 1 18
    }
  }
}
"""


def write_gazebo_realism_material_model(models_out_dir: Path) -> Path:
    """Write standalone model://rm27_realism_materials into models_out_dir."""
    model_dir = Path(models_out_dir) / "rm27_realism_materials"
    tex_dir = model_dir / "materials" / "textures"
    scr_dir = model_dir / "materials" / "scripts"
    tex_dir.mkdir(parents=True, exist_ok=True)
    scr_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(tex_dir / "rm27_carbon_weave.png"), _make_carbon_weave_png(256))
    cv2.imwrite(str(tex_dir / "rm27_brushed_alu.png"), _make_brushed_alu_png(256))
    (scr_dir / "rm27_realism.material").write_text(build_realism_material_script(), encoding="utf-8")
    (model_dir / "model.config").write_text(
        """<?xml version="1.0"?>
<model>
  <name>rm27_realism_materials</name>
  <version>1.0</version>
  <description>Isolated RMUC 2027 robot mechanical and chassis realistic OGRE materials</description>
</model>
""",
        encoding="utf-8",
    )
    return model_dir


BUCKET_MATERIAL_MAP: Dict[str, Dict[str, str]] = {
    "cad": {
        "rubber": "RM27/CadNeutralDark",
        "carbon": "RM27/CadNeutralDark",
        "aluminum": "RM27/CadNeutral",
        "dark": "RM27/CadNeutralDark",
        "shell": "RM27/CadNeutral",
    },
    "cad_mat": {
        "rubber": "RM27/MatteRubber",
        "carbon": "RM27/CarbonFiber",
        "aluminum": "RM27/BrushedAlum",
        "dark": "RM27/DarkAnodized",
        "shell_red": "RM27/RedShell",
        "shell_blue": "RM27/BlueShell",
    },
}


def resolve_bucket_material(robot_profile: str, bucket: str, team: str) -> str:
    if robot_profile in ("cad", "shared_2026"):
        return BUCKET_MATERIAL_MAP["cad"].get(bucket, "RM27/CadNeutral")
    if bucket == "shell":
        return BUCKET_MATERIAL_MAP["cad_mat"]["shell_red" if team == "red" else "shell_blue"]
    return BUCKET_MATERIAL_MAP["cad_mat"].get(bucket, "RM27/DarkAnodized")
