#!/usr/bin/env python3
"""
Generate isolated RMUC 2027 high-fidelity Gazebo radar simulation assets:
  1. S120-S130 dot-matrix armor module assets (rm27_armor_assets)
  2. Physically-based robot material model (rm27_realism_materials)
  3. Radar station camera model (radar_camera) publishing /radar/camera/image_raw
  4. Eight shared_2026 CAD-backed robot models (rm_robot_{r,b}{1,3,4,7})
  5. Blue & Red RMUC 2027 radar worlds (rmuc2027_radar_{blue,red}.world)
  6. Isolated 2-layer homography calibrations (arrays_sim_{blue,red}.npy) & camera_profile.json
"""
from __future__ import annotations

import argparse
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robot_profiles as rp  # noqa: E402
import sim_armor_module as sam  # noqa: E402
import sim_camera_profiles as scp  # noqa: E402
import sim_realism_materials as srm  # noqa: E402
import sim_scenes  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_DIR = REPO_ROOT / "sim"
DEFAULT_SCENE = "match_2027"
DEFAULT_CAMERA_PROFILE = "rm27_s98_hd_offset"
DEFAULT_ROBOT_PROFILE = "shared_2026"
DEFAULT_LIGHTING_PROFILE = "realistic"

_DEFAULT_CAM = scp.get_camera_profile(DEFAULT_CAMERA_PROFILE)
CAM_WIDTH = _DEFAULT_CAM.width
CAM_HEIGHT = _DEFAULT_CAM.height
CAM_HFOV = _DEFAULT_CAM.hfov
CAM_FPS = _DEFAULT_CAM.fps
CAMERA_POSES = dict(_DEFAULT_CAM.poses)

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


def write_radar_camera_model(models_dir: Path, profile: scp.CameraProfile = _DEFAULT_CAM) -> None:
    cam_dir = Path(models_dir) / "radar_camera"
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


def build_cad_robot_sdf(
    model_name: str,
    team: str,
    number: str,
    *,
    robot_profile: str = DEFAULT_ROBOT_PROFILE,
    spec: rp.RobotGeometrySpec,
    meshes_info: dict[str, dict],
    armor_config: sam.ArmorModuleConfig | None = None,
) -> str:
    """Build kinematic Gazebo robot SDF backed by shared_2026 CAD meshes + S120-S130 dot-matrix armor."""
    if robot_profile != DEFAULT_ROBOT_PROFILE:
        raise ValueError(f"Unsupported robot_profile {robot_profile!r}; only {DEFAULT_ROBOT_PROFILE!r} is supported")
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
    models_out_dir: Path,
    robot_profile: str = DEFAULT_ROBOT_PROFILE,
    armor_emissive: float | None = None,
    asset_cache_dir: Path | None = None,
) -> Path:
    if robot_profile != DEFAULT_ROBOT_PROFILE:
        raise ValueError(f"Unsupported robot_profile {robot_profile!r}; only {DEFAULT_ROBOT_PROFILE!r} is supported")
    target_models_dir = Path(models_out_dir)
    target_models_dir.mkdir(parents=True, exist_ok=True)

    armor_cfg = sam.ArmorModuleConfig(
        emissive_scale=(float(armor_emissive) if armor_emissive is not None else sam.ArmorModuleConfig.emissive_scale)
    )
    sam.write_gazebo_armor_asset_model(target_models_dir, config=armor_cfg)
    man = rp.require_shared_manifest(asset_cache_dir)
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
            meshes_info=man["roles"]["shared"]["meshes"],
            armor_config=armor_cfg,
        )
        (robot_dir / "model.sdf").write_text(sdf_text, encoding="utf-8")
    return target_models_dir


def build_lighting_sdf_xml(lighting_profile: str = DEFAULT_LIGHTING_PROFILE) -> tuple[str, str]:
    """Return (<scene>...</scene>, <light ...>...</light>) XML blocks for realistic lighting."""
    lp = str(lighting_profile or DEFAULT_LIGHTING_PROFILE).strip()
    if lp != DEFAULT_LIGHTING_PROFILE:
        raise ValueError(f"Unsupported lighting_profile {lighting_profile!r}; only {DEFAULT_LIGHTING_PROFILE!r} is supported")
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


def write_worlds(
    output_dir: Path,
    scene_name: str = DEFAULT_SCENE,
    scene_file: Path | None = None,
    camera_profile: str = DEFAULT_CAMERA_PROFILE,
    lighting_profile: str = DEFAULT_LIGHTING_PROFILE,
    robot_profile: str = DEFAULT_ROBOT_PROFILE,
    models_out_dir: Path | None = None,
    asset_cache_dir: Path | None = None,
    armor_emissive: float | None = None,
) -> Path:
    if output_dir is None:
        raise ValueError("Isolated output_dir is required; generated worlds are never checked into git")
    if robot_profile != DEFAULT_ROBOT_PROFILE:
        raise ValueError(f"Unsupported robot_profile {robot_profile!r}; only {DEFAULT_ROBOT_PROFILE!r} is supported")
    if lighting_profile != DEFAULT_LIGHTING_PROFILE:
        raise ValueError(f"Unsupported lighting_profile {lighting_profile!r}; only {DEFAULT_LIGHTING_PROFILE!r} is supported")

    cam_prof = scp.get_camera_profile(camera_profile)
    target_worlds_dir = Path(output_dir)
    target_worlds_dir.mkdir(parents=True, exist_ok=True)
    eff_models_dir = Path(models_out_dir) if models_out_dir is not None else (target_worlds_dir.parent / "models")

    write_radar_camera_model(eff_models_dir, cam_prof)
    write_robot_models(
        models_out_dir=eff_models_dir,
        robot_profile=robot_profile,
        armor_emissive=armor_emissive,
        asset_cache_dir=asset_cache_dir,
    )

    specs = sim_scenes.get_scene(scene_name, scene_file)
    sim_scenes.save_scene_json(target_worlds_dir / "scene.json", scene_name, specs)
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
        rx, ry, rz, rr, rp_ang, ryaw = rspec.spawn_pose
        pose_str = f"{rx:.6f} {ry:.6f} {rz:.6f} {rr:.6f} {rp_ang:.6f} {ryaw:.6f}"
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
        ET.fromstring(world_xml)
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate isolated high-fidelity RM27 Gazebo simulation assets")
    ap.add_argument("--scene", default=DEFAULT_SCENE, choices=sorted(sim_scenes.BUILTIN_SCENES), help="Robot spawn/route scene")
    ap.add_argument("--scene-file", type=Path, default=None, help="Optional scene JSON overriding --scene")
    ap.add_argument("--output-dir", type=Path, default=None, help="Isolated directory for worlds, scene.json, and calibrations")
    ap.add_argument("--camera-profile", default=DEFAULT_CAMERA_PROFILE, choices=scp.list_camera_profiles(), help="S98 HD camera & pedestal profile")
    ap.add_argument("--lighting-profile", default=DEFAULT_LIGHTING_PROFILE, choices=(DEFAULT_LIGHTING_PROFILE,), help="Arena lighting profile")
    ap.add_argument("--robot-profile", default=DEFAULT_ROBOT_PROFILE, choices=rp.list_robot_profiles(), help="Robot geometry/armor profile")
    ap.add_argument("--models-out-dir", type=Path, default=None, help="Isolated output directory for generated Gazebo models")
    ap.add_argument("--asset-cache-dir", type=Path, default=None, help="External CAD cache dir")
    ap.add_argument("--armor-emissive", type=float, default=None, help="Optional dot-matrix emissive scale")
    ap.add_argument("--models-only", action="store_true", help="Generate robot, camera-independent armor, and material models only")
    args = ap.parse_args()

    if args.models_only:
        if args.models_out_dir is None:
            ap.error("--models-only requires --models-out-dir")
        write_robot_models(
            models_out_dir=args.models_out_dir,
            robot_profile=args.robot_profile,
            armor_emissive=args.armor_emissive,
            asset_cache_dir=args.asset_cache_dir,
        )
        return

    if args.output_dir is None:
        ap.error("--output-dir is required (high-fidelity assets are always generated in an isolated directory)")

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


if __name__ == "__main__":
    main()
