#!/usr/bin/env python3
"""
Generate RMUC 2027 Gazebo radar simulation assets (idempotent & self-contained):
  1. Armor number sticker textures (1, 3, 4, 7) and OGRE materials
  2. Radar station camera model (radar_camera) publishing /radar/camera/image_raw
  3. Six RM27 ground robot models (rm_robot_{r,b}{1,3,4})
  4. Blue & Red RMUC 2027 radar worlds (rmuc2027_radar_{blue,red}.world)
  5. Exact 2-layer homography matrices (sim/calibration/arrays_sim_{blue,red}.npy)
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robot_profiles as rp  # noqa: E402
import sim_armor_module as sam  # noqa: E402
import sim_camera_profiles as scp  # noqa: E402
import sim_realism_materials as srm  # noqa: E402
import sim_scenes  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_DIR = REPO_ROOT / "sim"
MODELS_DIR = SIM_DIR / "gazebo" / "models"
WORLDS_DIR = SIM_DIR / "gazebo" / "worlds"
CALIB_DIR = SIM_DIR / "calibration"
RM_FIELD_DIR = MODELS_DIR / "rm_field"

_LEGACY_CAM = scp.get_camera_profile("legacy_4p3m")
CAM_WIDTH = _LEGACY_CAM.width
CAM_HEIGHT = _LEGACY_CAM.height
CAM_HFOV = _LEGACY_CAM.hfov  # rad (~71.0 deg)
CAM_FPS = _LEGACY_CAM.fps

CAMERA_POSES = dict(_LEGACY_CAM.poses)

# Initial poses (x, y, z, yaw) inside open lanes well within both camera FOVs
ROBOT_SPECS = [
    ("r1", "red", "1", (-7.5, -1.6, 0.0, 0.15)),
    ("r3", "red", "3", (-3.2, 2.6, 0.0, -0.35)),
    ("r4", "red", "4", (-2.2, -2.2, 0.30, 0.20)),
    ("b1", "blue", "1", (6.2, 1.6, 0.0, math.pi - 0.15)),
    ("b3", "blue", "3", (3.2, -2.6, 0.0, math.pi + 0.35)),
    ("b4", "blue", "4", (2.2, 2.2, 0.30, math.pi + 0.20)),
]

# Official RMUC 2027 base & outpost standard armor visual poses (CAD-audited, meters)
STATIC_FIELD_ARMORS = [
    ("red_base_armor_0", "RM/BaseArmorFace", "0.1149925", "RM/RedLightBar",
     "-11.454730816 0.000039751 1.078304558 0.000000000 -1.090830781 0.000023612"),
    ("red_base_armor_1", "RM/BaseArmorFace", "0.1149925", "RM/RedLightBar",
     "-11.650920559 -0.113309943 1.078304558 -0.000000000 -1.090830781 -2.094371490"),
    ("red_base_armor_2", "RM/BaseArmorFace", "0.1149925", "RM/RedLightBar",
     "-11.650989402 0.113270205 1.078304558 -0.000000000 -1.090830781 2.094418715"),
    ("blue_base_armor_0", "RM/BaseArmorFace", "0.1149925", "RM/BlueLightBar",
     "11.456321443 -0.000039707 1.078304558 0.000000000 -1.090830781 -3.141569041"),
    ("blue_base_armor_1", "RM/BaseArmorFace", "0.1149925", "RM/BlueLightBar",
     "11.652511186 0.113309987 1.078304558 -0.000000000 -1.090830781 1.047221163"),
    ("blue_base_armor_2", "RM/BaseArmorFace", "0.1149925", "RM/BlueLightBar",
     "11.652580029 -0.113270161 1.078304558 -0.000000000 -1.090830781 -1.047173939"),
    ("red_outpost_armor_0", "RM/OutpostArmorFace", "0.1141791", "RM/RedLightBar",
     "-3.374337565 -3.890619444 1.355539204 -0.027103023 0.261707569 3.134578676"),
    ("red_outpost_armor_1", "RM/OutpostArmorFace", "0.1141791", "RM/RedLightBar",
     "-2.962852160 -4.133480348 1.553377736 0.013636854 0.284448128 -1.043518848"),
    ("red_outpost_armor_2", "RM/OutpostArmorFace", "0.1141791", "RM/RedLightBar",
     "-2.962875576 -3.655804179 1.463401871 0.013472147 0.239104718 1.050536777"),
    ("blue_outpost_armor_0", "RM/OutpostArmorFace", "0.1141791", "RM/BlueLightBar",
     "3.374323152 3.890619491 1.355539204 -0.027103023 0.261707569 -0.007013977"),
    ("blue_outpost_armor_1", "RM/OutpostArmorFace", "0.1141791", "RM/BlueLightBar",
     "2.962837747 4.133480395 1.553377736 0.013636854 0.284448128 2.098073806"),
    ("blue_outpost_armor_2", "RM/OutpostArmorFace", "0.1141791", "RM/BlueLightBar",
     "2.962861163 3.655804226 1.463401871 0.013472147 0.239104718 -2.091055877"),
]


def generate_armor_textures_and_materials() -> None:
    tex_dir = RM_FIELD_DIR / "materials" / "textures"
    mat_path = RM_FIELD_DIR / "materials" / "scripts" / "rm_field.material"
    tex_dir.mkdir(parents=True, exist_ok=True)

    for num in ("1", "3", "4", "7"):
        img = np.full((256, 256, 3), 12, dtype=np.uint8)
        cv2.rectangle(img, (8, 8), (247, 247), (35, 35, 38), 2)
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = 6.2
        thickness = 18
        (tw, th), baseline = cv2.getTextSize(num, font, scale, thickness)
        org = ((256 - tw) // 2, (256 + th) // 2 - 4)
        cv2.putText(img, num, org, font, scale, (245, 245, 245), thickness, cv2.LINE_AA)
        cv2.imwrite(str(tex_dir / f"rm_armor_num_{num}.png"), img)

    marker_start = "// --- SIM_ROBOT_ARMOR_NUMBERS_START ---"
    marker_end = "// --- SIM_ROBOT_ARMOR_NUMBERS_END ---"
    raw = mat_path.read_text(encoding="utf-8")
    if marker_start in raw and marker_end in raw:
        raw = raw[: raw.index(marker_start)].rstrip()

    extra_blocks = [marker_start]
    for num in ("1", "3", "4", "7"):
        extra_blocks.append(
            f"""
material RM/ArmorNum{num}
{{
  technique
  {{
    pass
    {{
      ambient 1 1 1 1
      diffuse 0.85 0.85 0.85 1
      emissive 0.45 0.45 0.45 1
      texture_unit
      {{
        texture rm_armor_num_{num}.png
        tex_address_mode clamp
      }}
    }}
  }}
}}""".rstrip()
        )
    extra_blocks.append(marker_end)
    mat_path.write_text(raw + "\n\n" + "\n".join(extra_blocks) + "\n", encoding="utf-8")


def write_radar_camera_model(models_dir: Path = MODELS_DIR, profile: scp.CameraProfile = _LEGACY_CAM) -> None:
    cam_dir = models_dir / "radar_camera"
    cam_dir.mkdir(parents=True, exist_ok=True)
    (cam_dir / "model.config").write_text(
        """<?xml version="1.0"?>
<model>
  <name>radar_camera</name>
  <version>1.0</version>
  <sdf version="1.6">model.sdf</sdf>
  <description>RM27 radar station overhead pinhole camera publishing /radar/camera/image_raw</description>
</model>
""",
        encoding="utf-8",
    )
    (cam_dir / "model.sdf").write_text(
        f"""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="radar_camera">
    <static>true</static>
    <link name="camera_link">
      <visual name="housing">
        <pose>-0.08 0 0 0 0 0</pose>
        <geometry><box><size>0.10 0.08 0.08</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>RM/MechanismShell</name></script></material>
      </visual>
      <visual name="lens">
        <pose>-0.01 0 0 0 1.5707963 0</pose>
        <geometry><cylinder><radius>0.032</radius><length>0.04</length></cylinder></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>RM/ArmorBody</name></script></material>
      </visual>
      <sensor name="camera" type="camera">
        <always_on>true</always_on>
        <update_rate>{profile.fps}</update_rate>
        <visualize>false</visualize>
        <camera name="radar">
          <horizontal_fov>{profile.hfov}</horizontal_fov>
          <image>
            <width>{profile.width}</width>
            <height>{profile.height}</height>
            <format>R8G8B8</format>
          </image>
          <clip>
            <near>0.1</near>
            <far>80.0</far>
          </clip>
        </camera>
        <plugin name="radar_camera_controller" filename="libgazebo_ros_camera.so">
          <ros>
            <namespace>/radar</namespace>
          </ros>
          <camera_name>camera</camera_name>
          <frame_name>radar_camera_optical_frame</frame_name>
          <hack_baseline>0.0</hack_baseline>
        </plugin>
      </sensor>
    </link>
  </model>
</sdf>
""",
        encoding="utf-8",
    )


def build_robot_model_sdf(
    model_name: str,
    team: str,
    number: str,
    *,
    robot_profile: str = "basic",
    armor_config: sam.ArmorModuleConfig | None = None,
) -> str:
    light_mat = "RM/RedLightBar" if team == "red" else "RM/BlueLightBar"
    paint_mat = "RM/RedPaint" if team == "red" else "RM/BluePaint"
    sticker_mat = f"RM/ArmorNum{number}"

    wheels = [
        ("wheel_fl", 0.21, 0.28, 0.085),
        ("wheel_fr", 0.21, -0.28, 0.085),
        ("wheel_rl", -0.21, 0.28, 0.085),
        ("wheel_rr", -0.21, -0.28, 0.085),
    ]
    wheel_xml = "\n".join(
        f"""      <visual name="{wn}">
        <pose>{wx:.3f} {wy:.3f} {wz:.3f} 1.5707963 0 0</pose>
        <geometry><cylinder><radius>0.085</radius><length>0.060</length></cylinder></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>RM/Rubber</name></script></material>
      </visual>"""
        for wn, wx, wy, wz in wheels
    )

    if robot_profile in (
        "basic",
        "angle15_large",
        "sf_housing_small",
        "sf_mount_recess",
        "sf_lightbar_small",
        "sf_glyph_dotmatrix",
    ):
        # Controlled pure single-factor armor isolation profiles on legacy basic chassis:
        #   basic              : tilt=-0.44,  plate=(0.014,0.195,0.155), mount=(0.315,0.275,0.175), bar=(0.025,0.095)@0.082, RM/ArmorNum{N}@(0.150,0.138)
        #   angle15_large      : ONLY tilt -> -15.0 deg
        #   sf_housing_small   : ONLY plate (w,h) -> (0.140, 0.125)
        #   sf_mount_recess    : ONLY mount -> (0.285, 0.245, 0.165)
        #   sf_lightbar_small  : ONLY lightbar -> (0.011, 0.055) @ 0.0655
        #   sf_glyph_dotmatrix : ONLY sticker -> RM27/DotMatrixNum{N} @ (0.104, 0.104)
        recessed = robot_profile in ("sf_mount_recess", "sf_lightbar_small", "sf_glyph_dotmatrix")
        ax_f, ay_l, az_c = (0.285, 0.245, 0.165) if recessed else (0.315, 0.275, 0.175)
        armors = [
            ("front", ax_f, 0.0, az_c, 0.0),
            ("back", -ax_f, 0.0, az_c, math.pi),
            ("left", 0.0, ay_l, az_c, math.pi / 2.0),
            ("right", 0.0, -ay_l, az_c, -math.pi / 2.0),
        ]
        p = -0.44 if robot_profile == "basic" else -math.radians(15.0)
        small_housing = robot_profile in ("sf_housing_small", "sf_mount_recess", "sf_lightbar_small", "sf_glyph_dotmatrix")
        pw, ph = (0.140, 0.125) if small_housing else (0.195, 0.155)
        small_bar = robot_profile in ("sf_lightbar_small", "sf_glyph_dotmatrix")
        bw, bh, boff = (0.011, 0.055, 0.0655) if small_bar else (0.025, 0.095, 0.082)
        use_dm = robot_profile == "sf_glyph_dotmatrix"
        s_scale = "1 0.104 0.104" if use_dm else "1 0.150 0.138"
        s_mat = f"RM27/DotMatrixNum{number}" if use_dm else sticker_mat
        s_uris = (
            "<uri>model://rm27_armor_assets/materials/scripts</uri><uri>model://rm27_armor_assets/materials/textures</uri>"
            if use_dm
            else "<uri>model://rm_field/materials/scripts</uri><uri>model://rm_field/materials/textures</uri>"
        )
        armor_xml_parts = []
        for side_name, ax, ay, az, ayaw in armors:
            ca, sa = math.cos(ayaw), math.sin(ayaw)

            def world_off(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
                xp = lx * math.cos(p) + lz * math.sin(p)
                yp = ly
                zp = -lx * math.sin(p) + lz * math.cos(p)
                return ax + xp * ca - yp * sa, ay + xp * sa + yp * ca, az + zp

            bx, by, bz = world_off(0.0, 0.0, 0.0)
            sx, sy, sz = world_off(0.009, 0.0, 0.0)
            l1x, l1y, l1z = world_off(0.011, -boff, 0.0)
            l2x, l2y, l2z = world_off(0.011, boff, 0.0)
            armor_xml_parts.append(
                f"""      <visual name="armor_{side_name}_plate">
        <pose>{bx:.4f} {by:.4f} {bz:.4f} 0 {p:.4f} {ayaw:.4f}</pose>
        <geometry><box><size>0.014 {pw:.3f} {ph:.3f}</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>RM/ArmorBody</name></script></material>
      </visual>
      <visual name="armor_{side_name}_sticker">
        <pose>{sx:.4f} {sy:.4f} {sz:.4f} 0 {p:.4f} {ayaw:.4f}</pose>
        <geometry><mesh><uri>model://rm_field/meshes/armor_face.dae</uri><scale>{s_scale}</scale></mesh></geometry>
        <material><script>{s_uris}<name>{s_mat}</name></script></material>
      </visual>
      <visual name="armor_{side_name}_light_l">
        <pose>{l1x:.4f} {l1y:.4f} {l1z:.4f} 0 {p:.4f} {ayaw:.4f}</pose>
        <geometry><box><size>0.014 {bw:.3f} {bh:.3f}</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>{light_mat}</name></script></material>
      </visual>
      <visual name="armor_{side_name}_light_r">
        <pose>{l2x:.4f} {l2y:.4f} {l2z:.4f} 0 {p:.4f} {ayaw:.4f}</pose>
        <geometry><box><size>0.014 {bw:.3f} {bh:.3f}</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>{light_mat}</name></script></material>
      </visual>"""
            )
        armor_xml = "\n".join(armor_xml_parts)
    elif robot_profile in ("angle15", "dotmatrix"):
        cfg = armor_config or sam.ArmorModuleConfig()
        mounts = sam.default_basic_armor_mounts(cfg)
        armor_xml = sam.build_armor_assembly_xml(
            mounts,
            team,
            number,
            mode=robot_profile,
            config=cfg,
        )
    else:
        raise ValueError(f"Unsupported basic builder profile {robot_profile!r}")
    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="{model_name}">
    <static>false</static>
    <link name="base_link">
      <kinematic>true</kinematic>
      <gravity>false</gravity>
      <inertial>
        <mass>18.0</mass>
        <inertia><ixx>0.4</ixx><iyy>0.5</iyy><izz>0.6</izz></inertia>
      </inertial>
      <visual name="chassis">
        <pose>0 0 0.145 0 0 0</pose>
        <geometry><box><size>0.58 0.50 0.14</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>RM/MechanismEdge</name></script></material>
      </visual>
      <visual name="bumper_ring">
        <pose>0 0 0.095 0 0 0</pose>
        <geometry><box><size>0.63 0.55 0.04</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>RM/ArmorBody</name></script></material>
      </visual>
      <visual name="chassis_top_frame">
        <pose>0 0 0.222 0 0 0</pose>
        <geometry><box><size>0.48 0.42 0.018</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>RM/Screw</name></script></material>
      </visual>
      <visual name="turret_base">
        <pose>0 0 0.29 0 0 0</pose>
        <geometry><cylinder><radius>0.155</radius><length>0.12</length></cylinder></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>RM/MechanismEdge</name></script></material>
      </visual>
      <visual name="turret_head">
        <pose>-0.02 0 0.405 0 0 0</pose>
        <geometry><box><size>0.27 0.24 0.17</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>RM/Screw</name></script></material>
      </visual>
      <visual name="turret_cage_top">
        <pose>-0.02 0 0.495 0 0 0</pose>
        <geometry><box><size>0.21 0.19 0.02</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>RM/ArmorBody</name></script></material>
      </visual>
      <visual name="referee_light">
        <pose>-0.08 0 0.525 0 0 0</pose>
        <geometry><box><size>0.03 0.14 0.018</size></box></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>RM/GreenGuide</name></script></material>
      </visual>
      <visual name="barrel">
        <pose>0.25 0 0.395 0 1.5707963 0</pose>
        <geometry><cylinder><radius>0.018</radius><length>0.30</length></cylinder></geometry>
        <material><script><uri>model://rm_field/materials/scripts</uri><name>RM/Screw</name></script></material>
      </visual>
{wheel_xml}
{armor_xml}
    </link>
  </model>
</sdf>
"""


ALL_ROBOT_MODEL_SPECS = [
    ("r1", "red", "1"),
    ("r3", "red", "3"),
    ("r4", "red", "4"),
    ("r7", "red", "7"),
    ("b1", "blue", "1"),
    ("b3", "blue", "3"),
    ("b4", "blue", "4"),
    ("b7", "blue", "7"),
]


def build_cad_robot_sdf(
    model_name: str,
    team: str,
    number: str,
    *,
    robot_profile: str = "cad_mat",
    spec: rp.RobotGeometrySpec,
    meshes_info: dict[str, dict],
    armor_config: sam.ArmorModuleConfig | None = None,
) -> str:
    """Build kinematic Gazebo robot SDF backed by converted CAD/URDF meshes + S120-S130 dot-matrix armor."""
    cfg = armor_config or sam.ArmorModuleConfig()
    armor_xml = sam.build_armor_assembly_xml(
        spec.armor_mounts_local,
        team,
        number,
        mode="dotmatrix",
        config=cfg,
    )
    hx, hy = spec.bumper_half_xy
    bz_max = max(0.35, float(spec.bbox_max_xyz[2]))
    turret_h = max(0.14, bz_max - 0.27)
    turret_z = 0.27 + 0.5 * turret_h

    coll_parts = [
        f"""      <collision name="chassis_collision">
        <pose>0 0 0.1600 0 0 0</pose>
        <geometry><box><size>{hx * 2.0:.4f} {hy * 2.0:.4f} 0.2200</size></box></geometry>
      </collision>""",
        f"""      <collision name="turret_collision">
        <pose>0 0 {turret_z:.4f} 0 0 0</pose>
        <geometry><box><size>{hx * 0.95:.4f} {hy * 0.95:.4f} {turret_h:.4f}</size></box></geometry>
      </collision>""",
    ]
    for lbl, wx, wy, _ in spec.wheel_contacts_local:
        if lbl == "center":
            continue
        coll_parts.append(
            f"""      <collision name="{lbl}_collision">
        <pose>{wx:.4f} {wy:.4f} 0.0600 1.5707963 0 0</pose>
        <geometry><cylinder><radius>0.0600</radius><length>0.0450</length></cylinder></geometry>
      </collision>"""
        )
    coll_xml = "\n".join(coll_parts)

    vis_parts = []
    for bname, minfo in sorted(meshes_info.items()):
        stl_uri = Path(minfo["lod0_stl"]).resolve().as_uri()
        mat_name = srm.resolve_bucket_material(robot_profile, bname, team)
        vis_parts.append(
            f"""      <visual name="cad_{bname}">
        <pose>0 0 0 0 0 0</pose>
        <geometry><mesh><uri>{stl_uri}</uri><scale>1 1 1</scale></mesh></geometry>
        <material><script><uri>model://rm27_realism_materials/materials/scripts</uri><name>{mat_name}</name></script></material>
      </visual>"""
        )
    vis_xml = "\n".join(vis_parts)

    inertia_xx = round(max(0.25, spec.mass_kg * (hy ** 2 + 0.08) / 3.0), 4)
    inertia_yy = round(max(0.25, spec.mass_kg * (hx ** 2 + 0.08) / 3.0), 4)
    inertia_zz = round(max(0.35, spec.mass_kg * (hx ** 2 + hy ** 2) / 3.0), 4)

    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="{model_name}">
    <static>false</static>
    <link name="base_link">
      <kinematic>true</kinematic>
      <gravity>false</gravity>
      <inertial>
        <mass>{spec.mass_kg:.2f}</mass>
        <inertia><ixx>{inertia_xx}</ixx><iyy>{inertia_yy}</iyy><izz>{inertia_zz}</izz></inertia>
      </inertial>
{coll_xml}
{vis_xml}
{armor_xml}
    </link>
  </model>
</sdf>
"""


def write_robot_models(
    *,
    models_out_dir: Path | None = None,
    robot_profile: str = "basic",
    armor_emissive: float | None = None,
    asset_cache_dir: Path | None = None,
) -> Path:
    if robot_profile != "basic" and models_out_dir is None:
        raise ValueError(
            "robot_profile != 'basic' requires isolated models_out_dir so checked-in sim/gazebo/models remain intact"
        )
    target_models_dir = Path(models_out_dir) if models_out_dir is not None else MODELS_DIR
    target_models_dir.mkdir(parents=True, exist_ok=True)

    armor_cfg = sam.ArmorModuleConfig(
        emissive_scale=(float(armor_emissive) if armor_emissive is not None else sam.ArmorModuleConfig.emissive_scale)
    )
    man = None
    if robot_profile in ("sf_glyph_dotmatrix", "dotmatrix", "cad", "cad_mat", "shared_2026"):
        sam.write_gazebo_armor_asset_model(target_models_dir, config=armor_cfg)
    if robot_profile in ("cad", "cad_mat", "shared_2026"):
        man = (rp.require_shared_manifest(asset_cache_dir) if robot_profile == "shared_2026"
               else rp.require_converted_manifest(asset_cache_dir))
        srm.write_gazebo_realism_material_model(target_models_dir)

    for code, team, number in ALL_ROBOT_MODEL_SPECS:
        model_name = f"rm_robot_{code}"
        robot_dir = target_models_dir / model_name
        robot_dir.mkdir(parents=True, exist_ok=True)
        (robot_dir / "model.config").write_text(
            f"""<?xml version="1.0"?>
<model>
  <name>{model_name}</name>
  <version>1.0</version>
  <sdf version="1.6">model.sdf</sdf>
  <description>RM27 simulated {team} #{number} ground robot ({robot_profile})</description>
</model>
""",
            encoding="utf-8",
        )
        if robot_profile in ("cad", "cad_mat", "shared_2026"):
            assert man is not None
            spec = rp.get_robot_geometry_spec(
                robot_profile,
                number,
                asset_cache_dir=asset_cache_dir,
                manifest=man,
            )
            sdf_text = build_cad_robot_sdf(
                model_name,
                team,
                number,
                robot_profile=robot_profile,
                spec=spec,
                meshes_info=man["roles"]["shared" if robot_profile == "shared_2026" else number]["meshes"],
                armor_config=armor_cfg,
            )
        else:
            sdf_text = build_robot_model_sdf(
                model_name,
                team,
                number,
                robot_profile=robot_profile,
                armor_config=armor_cfg,
            )
        (robot_dir / "model.sdf").write_text(sdf_text, encoding="utf-8")
    return target_models_dir


def build_lighting_sdf_xml(lighting_profile: str = "legacy") -> tuple[str, str]:
    """Return (<scene>...</scene>, <light ...>...</light>) XML blocks."""
    lp = str(lighting_profile or "legacy").strip()
    if lp == "legacy":
        scene_xml = """    <scene>
      <ambient>0.26 0.26 0.28 1</ambient>
      <background>0.04 0.04 0.06 1</background>
      <shadows>false</shadows>
      <grid>false</grid>
    </scene>"""
        lights_xml = """    <light name="sun_main" type="directional">
      <pose>0 0 22 0 0 0</pose>
      <diffuse>0.36 0.36 0.38 1</diffuse>
      <specular>0.08 0.08 0.08 1</specular>
      <direction>-0.25 0.15 -1</direction>
      <cast_shadows>false</cast_shadows>
    </light>"""
        return scene_xml, lights_xml
    if lp == "realistic":
        scene_xml = """    <scene>
      <ambient>0.34 0.35 0.37 1</ambient>
      <background>0.05 0.06 0.08 1</background>
      <shadows>false</shadows>
      <grid>false</grid>
    </scene>"""
        lights_xml = """    <light name="arena_main_key" type="directional">
      <pose>0 0 18 0 0 0</pose>
      <diffuse>0.46 0.46 0.48 1</diffuse>
      <specular>0.14 0.14 0.14 1</specular>
      <direction>-0.20 0.12 -1.0</direction>
      <cast_shadows>false</cast_shadows>
    </light>
    <light name="arena_fill_east" type="directional">
      <pose>8 4 14 0 0 0</pose>
      <diffuse>0.20 0.20 0.22 1</diffuse>
      <specular>0.05 0.05 0.05 1</specular>
      <direction>0.30 -0.25 -0.92</direction>
      <cast_shadows>false</cast_shadows>
    </light>"""
        return scene_xml, lights_xml
    raise ValueError(f"Unknown lighting_profile {lighting_profile!r}; expected 'legacy' or 'realistic'")


def write_worlds(
    output_dir: Path | None = None,
    scene_name: str = "legacy",
    scene_file: Path | None = None,
    camera_profile: str = "legacy_4p3m",
    lighting_profile: str = "legacy",
    robot_profile: str = "basic",
    models_out_dir: Path | None = None,
    asset_cache_dir: Path | None = None,
    armor_emissive: float | None = None,
) -> Path:
    cam_prof = scp.get_camera_profile(camera_profile)
    if cam_prof.name != "legacy_4p3m" and output_dir is None:
        raise ValueError(
            "camera_profile != 'legacy_4p3m' requires an isolated output_dir to avoid overwriting checked-in worlds/calibrations"
        )
    if lighting_profile != "legacy" and output_dir is None:
        raise ValueError(
            "lighting_profile != 'legacy' requires an isolated output_dir to avoid overwriting checked-in worlds"
        )
    if output_dir is not None:
        eff_models_dir = Path(models_out_dir) if models_out_dir is not None else (Path(output_dir).parent / "models")
        if (cam_prof.width, cam_prof.height, cam_prof.hfov, cam_prof.fps) != (CAM_WIDTH, CAM_HEIGHT, CAM_HFOV, CAM_FPS):
            write_radar_camera_model(eff_models_dir, cam_prof)
    if robot_profile != "basic":
        if output_dir is None:
            raise ValueError(
                "robot_profile != 'basic' requires isolated output_dir to avoid overwriting checked-in models"
            )
        write_robot_models(
            models_out_dir=eff_models_dir,
            robot_profile=robot_profile,
            armor_emissive=armor_emissive,
            asset_cache_dir=asset_cache_dir,
        )

    target_worlds_dir = Path(output_dir) if output_dir is not None else WORLDS_DIR
    target_worlds_dir.mkdir(parents=True, exist_ok=True)
    specs = sim_scenes.get_scene(scene_name, scene_file)
    if output_dir is not None:
        sim_scenes.save_scene_json(target_worlds_dir / "scene.json", scene_name, specs)
        if cam_prof.name != "legacy_4p3m" or lighting_profile != "legacy":
            scp.write_isolated_calibration(target_worlds_dir, cam_prof)

    static_armors_xml = []
    for name, face_mat, scale_y, light_mat, pose in STATIC_FIELD_ARMORS:
        static_armors_xml.append(
            f"""    <model name="{name}_model">
      <static>true</static>
      <link name="{name}">
        <pose>{pose}</pose>
        <visual name="sticker">
          <pose>.0023 0 0 0 0 0</pose>
          <geometry><mesh><uri>model://rm_field/meshes/armor_face.dae</uri><scale>1 {scale_y} 0.1000000</scale></mesh></geometry>
          <material><script><uri>model://rm_field/materials/scripts</uri><uri>model://rm_field/materials/textures</uri><name>{face_mat}</name></script></material>
        </visual>
        <visual name="light_-1">
          <pose>.0028 -0.0625000 0 0 0 0</pose>
          <geometry><box><size>.0008 .012 0.0560000</size></box></geometry>
          <material><script><uri>model://rm_field/materials/scripts</uri><uri>model://rm_field/materials/textures</uri><name>{light_mat}</name></script></material>
        </visual>
        <visual name="light_1">
          <pose>.0028 0.0625000 0 0 0 0</pose>
          <geometry><box><size>.0008 .012 0.0560000</size></box></geometry>
          <material><script><uri>model://rm_field/materials/scripts</uri><uri>model://rm_field/materials/textures</uri><name>{light_mat}</name></script></material>
        </visual>
      </link>
    </model>"""
        )

    robots_xml = []
    for model_name, rspec in specs.items():
        rx, ry, rz, rr, rp, ryaw = rspec.spawn_pose
        if abs(rr) < 1e-9 and abs(rp) < 1e-9 and scene_name == "legacy" and scene_file is None:
            pose_str = f"{rx:.3f} {ry:.3f} {rz:.3f} 0 0 {ryaw:.4f}"
        else:
            pose_str = f"{rx:.6f} {ry:.6f} {rz:.6f} {rr:.6f} {rp:.6f} {ryaw:.6f}"
        robots_xml.append(
            f"""    <include>
      <uri>model://{model_name}</uri>
      <pose>{pose_str}</pose>
    </include>"""
        )

    scene_xml, lights_xml = build_lighting_sdf_xml(lighting_profile)
    for side_key, cam_pose in cam_prof.poses.items():
        cx, cy, cz, cr, cp, cyaw = cam_pose
        gui_pose = "18.5 0 9.5 0 0.45 3.14159" if side_key == "blue" else "-18.5 0 9.5 0 0.45 0"
        pedestal_xml = scp.build_pedestal_sdf_xml(side_key, cam_prof)
        pedestal_block = f"{pedestal_xml}\n" if pedestal_xml else ""
        world_xml = f"""<?xml version="1.0"?>
<sdf version="1.6">
  <world name="rmuc2027_radar_{side_key}">
    <plugin name="gazebo_ros_state" filename="libgazebo_ros_state.so">
      <ros>
        <namespace>/gazebo</namespace>
      </ros>
      <update_rate>25.0</update_rate>
    </plugin>
    <physics name="default" type="ode">
      <max_step_size>0.005</max_step_size>
      <real_time_update_rate>200</real_time_update_rate>
    </physics>
    <gravity>0 0 -9.81</gravity>
{scene_xml}
{lights_xml}
    <include>
      <uri>model://rmuc2027_official</uri>
    </include>
{chr(10).join(static_armors_xml)}
{pedestal_block}    <include>
      <uri>model://radar_camera</uri>
      <pose>{cx:.4f} {cy:.4f} {cz:.4f} {cr:.4f} {cp:.4f} {cyaw:.9f}</pose>
    </include>
{chr(10).join(robots_xml)}
    <gui fullscreen="0">
      <camera name="user_camera">
        <pose>{gui_pose}</pose>
      </camera>
    </gui>
  </world>
</sdf>
"""
        world_path = target_worlds_dir / f"rmuc2027_radar_{side_key}.world"
        ET.fromstring(world_xml)  # validate well-formed XML
        world_path.write_text(world_xml, encoding="utf-8")
    return target_worlds_dir


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rot_y(pitch: float) -> np.ndarray:
    c, s = math.cos(pitch), math.sin(pitch)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_x(roll: float) -> np.ndarray:
    c, s = math.cos(roll), math.sin(roll)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def world_to_vertical_map_cm(wx: float, wy: float, side: str) -> tuple[float, float]:
    """Match cpp/src/projector.cpp 1500x2800 vertical map coordinates exactly."""
    ref_x = (wx + 14.0) * 100.0
    ref_y = (wy + 7.5) * 100.0
    if side == "B":
        return ref_y, ref_x
    return 1500.0 - ref_y, 2800.0 - ref_x


def compute_exact_homography(cam_pose: tuple[float, ...], side: str, z_plane: float) -> np.ndarray:
    cx, cy, cz, roll, pitch, yaw = cam_pose
    pos_w = np.array([cx, cy, cz], dtype=np.float64)
    r_wc = rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)

    # Gazebo camera link (+X forward, +Y left, +Z up) -> OpenCV optical (+X right, +Y down, +Z forward)
    # p_opt = R_opt_cam @ p_cam
    r_opt_cam = np.array(
        [
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    r_ow = r_opt_cam @ r_wc.T
    t_ow = -r_ow @ pos_w

    fx = (CAM_WIDTH / 2.0) / math.tan(CAM_HFOV / 2.0)
    fy = fx
    px = CAM_WIDTH / 2.0
    py = CAM_HEIGHT / 2.0
    k = np.array([[fx, 0.0, px], [0.0, fy, py], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Project 4 widely spaced points on world Z = z_plane -> image (u, v) -> map (mx, my)
    sample_world_xy = [(-8.0, -4.5), (-8.0, 4.5), (8.0, -4.5), (8.0, 4.5), (0.0, 0.0)]
    src_pts = []
    dst_pts = []
    for wx, wy in sample_world_xy:
        p_w = np.array([wx, wy, z_plane], dtype=np.float64)
        p_o = r_ow @ p_w + t_ow
        assert p_o[2] > 0.5, f"Sample point {(wx, wy, z_plane)} behind camera for side={side}"
        uv_h = k @ p_o
        u, v = uv_h[0] / uv_h[2], uv_h[1] / uv_h[2]
        mx, my = world_to_vertical_map_cm(wx, wy, side)
        src_pts.append([u, v])
        dst_pts.append([mx, my])

    h, _ = cv2.findHomography(np.array(src_pts, dtype=np.float64), np.array(dst_pts, dtype=np.float64), 0)
    # Self-check reprojection accuracy
    src_h = np.hstack([np.array(src_pts), np.ones((len(src_pts), 1))])
    pred = (h @ src_h.T).T
    pred_xy = pred[:, :2] / pred[:, 2:3]
    err = np.linalg.norm(pred_xy - np.array(dst_pts), axis=1).max()
    assert err < 1e-3, f"Homography verification error too high: {err}"
    return h.astype(np.float64)


def write_sim_calibrations() -> None:
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    for side_key, side_char in (("blue", "B"), ("red", "R")):
        pose = CAMERA_POSES[side_key]
        h_ground = compute_exact_homography(pose, side_char, z_plane=0.0)
        h_high = compute_exact_homography(pose, side_char, z_plane=0.30)
        arr = np.stack([h_ground, h_high], axis=0).astype(np.float64)
        out = CALIB_DIR / f"arrays_sim_{side_key}.npy"
        np.save(out, arr)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate RM27 Gazebo radar simulation assets")
    ap.add_argument("--scene", default="legacy", choices=sorted(sim_scenes.BUILTIN_SCENES), help="Shared robot spawn/route scene")
    ap.add_argument("--scene-file", type=Path, default=None, help="Optional scene JSON overriding --scene")
    ap.add_argument("--output-dir", type=Path, default=None, help="Generate worlds & scene.json into isolated output dir without overwriting repo assets")
    ap.add_argument("--camera-profile", default="legacy_4p3m", choices=scp.list_camera_profiles(), help="Shared radar camera & pedestal profile")
    ap.add_argument("--lighting-profile", default="legacy", choices=("legacy", "realistic"), help="Gazebo arena lighting profile")
    ap.add_argument("--robot-profile", default="basic", choices=rp.list_robot_profiles(), help="Robot geometry/armor profile")
    ap.add_argument("--models-out-dir", type=Path, default=None, help="Isolated output directory for non-basic robot models")
    ap.add_argument("--asset-cache-dir", type=Path, default=None, help="External CAD cache dir")
    ap.add_argument("--armor-emissive", type=float, default=None, help="Optional dot-matrix emissive scale")
    ap.add_argument("--worlds-only", action="store_true", help="Skip regenerating textures, SDF models, and calibrations")
    ap.add_argument("--models-only", action="store_true", help="Regenerate robot SDF models only without rewriting worlds or calibrations")
    args = ap.parse_args()
    if args.models_only:
        write_robot_models(
            models_out_dir=args.models_out_dir,
            robot_profile=args.robot_profile,
            armor_emissive=args.armor_emissive,
            asset_cache_dir=args.asset_cache_dir,
        )
        return

    if args.output_dir is not None or args.worlds_only:
        out = write_worlds(
            output_dir=args.output_dir,
            scene_name=args.scene,
            scene_file=args.scene_file,
            camera_profile=args.camera_profile,
            lighting_profile=args.lighting_profile,
            robot_profile=args.robot_profile,
            models_out_dir=args.models_out_dir,
            asset_cache_dir=args.asset_cache_dir,
            armor_emissive=args.armor_emissive,
        )
        print(f"Generated scene={args.scene!r} camera={args.camera_profile!r} robot={args.robot_profile!r} worlds under {out}")
        return

    generate_armor_textures_and_materials()
    write_radar_camera_model()
    write_robot_models()
    write_worlds(
        output_dir=None,
        scene_name=args.scene,
        scene_file=args.scene_file,
        camera_profile=args.camera_profile,
        lighting_profile=args.lighting_profile,
    )
    write_sim_calibrations()
    print(f"Generated RM27 Gazebo simulation assets under {SIM_DIR}")


if __name__ == "__main__":
    main()
