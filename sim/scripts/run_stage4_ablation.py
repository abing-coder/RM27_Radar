#!/usr/bin/env python3
"""Stage 4 single-factor V0-V6 visual realism ablation, targeted re-tests & G0/G1/G2 runner.

Runs isolated headless Gazebo + C++ radar_vision_cpp experiments with identical
OpenVINO weights, thresholds, routes, and seed, strictly separating vision/eval
metrics from GT labeling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import audit_field_terrain as aft  # noqa: E402
import eval_e2_projection as e2  # noqa: E402
import label_patrol_tracks_independent as lpt  # noqa: E402
import robot_profiles as rp  # noqa: E402
import sim_camera_profiles as scp  # noqa: E402
import sim_eval  # noqa: E402
import stage4_visibility_eval as sve  # noqa: E402

SIM_RADAR_SH = REPO_ROOT / "scripts" / "sim_radar.sh"
DEFAULT_OUT_DIR = Path.home() / ".gemini/antigravity/brain/e5bdb089-7557-4fba-a15c-fe723cc02851/scratch/stage4_realism_logs/p4_ablation"
DEFAULT_SEED = 42
MODEL_WEIGHT_REL_PATHS: Dict[str, str] = {
    "car_xml": "models/car_openvino_model/car.xml",
    "car_bin": "models/car_openvino_model/car.bin",
    "armor_xml": "models/armor_batch_openvino_model/armor_batch.xml",
    "armor_bin": "models/armor_batch_openvino_model/armor_batch.bin",
}


def compute_model_weight_hashes() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for key, rel in MODEL_WEIGHT_REL_PATHS.items():
        p = REPO_ROOT / rel
        if p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            out[key] = h.hexdigest()
        else:
            out[key] = None
    return out


@dataclass(frozen=True)
class AblationVariant:
    variant_id: str
    description: str
    side: str
    scene: str
    robot_profile: str
    camera_profile: str
    lighting_profile: str
    freeze: bool
    gt_rate: float
    min_eval_frames: int
    active_hold_s: float
    max_wall_s: float
    ros_domain_id: int
    gazebo_port: int
    min_sim_elapsed_s: float = 0.0


def build_ablation_variants(
    *,
    base_domain_id: int = 191,
    base_gazebo_port: int = 19191,
) -> List[AblationVariant]:
    specs = [
        ("V0_basic_legacy", "Baseline basic box robots, 25.21 deg, legacy 4.3m cam & lighting", "B", "rules_2027_8car", "basic", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 48.0),
        ("V1_angle15", "Single-factor: armor tilt 25.21 deg -> S120 15.0 deg", "B", "rules_2027_8car", "angle15", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 48.0),
        ("V2_dotmatrix", "Single-factor: S120-S130 16x16 dot-matrix armor module", "B", "rules_2027_8car", "dotmatrix", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 48.0),
        ("V3_cad_neutral", "Single-factor: CAD/URDF silhouettes (neutral grey materials)", "B", "rules_2027_8car", "cad", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 55.0),
        ("V4_cad_mat_light", "Single-factor: differentiated PBR-like materials + realistic lighting", "B", "rules_2027_8car", "cad_mat", "legacy_4p3m", "realistic", True, 20.0, 22, 5.5, 55.0),
        ("V5_basic_s98cam", "Single-factor: RM27 S98 3.78m camera + pedestal/railing occlusion", "B", "rules_2027_8car", "basic", "rm27_s98", "legacy", True, 20.0, 22, 5.5, 48.0),
        ("V6_full_blue_freeze", "Full realism (Blue freeze): cad_mat + rm27_s98 + realistic lighting", "B", "rules_2027_8car", "cad_mat", "rm27_s98", "realistic", True, 20.0, 24, 6.0, 58.0),
        ("V6_full_red_freeze", "Full realism (Red freeze): cad_mat + rm27_s98 + realistic lighting", "R", "rules_2027_8car", "cad_mat", "rm27_s98", "realistic", True, 20.0, 24, 6.0, 58.0),
        ("V6_full_blue_patrol", "Full realism (Blue patrol): cad_mat + rm27_s98 + realistic lighting", "B", "rules_2027_8car", "cad_mat", "rm27_s98", "realistic", False, 40.0, 28, 9.0, 62.0),
        ("V6_full_red_patrol", "Full realism (Red patrol): cad_mat + rm27_s98 + realistic lighting", "R", "rules_2027_8car", "cad_mat", "rm27_s98", "realistic", False, 40.0, 28, 9.0, 62.0),
    ]
    out: List[AblationVariant] = []
    for i, (vid, desc, side, sc, rp_name, cp_name, lp_name, frz, gr, mfr, hold_s, max_s) in enumerate(specs):
        out.append(
            AblationVariant(
                variant_id=vid,
                description=desc,
                side=side,
                scene=sc,
                robot_profile=rp_name,
                camera_profile=cp_name,
                lighting_profile=lp_name,
                freeze=frz,
                gt_rate=gr,
                min_eval_frames=mfr,
                active_hold_s=hold_s,
                max_wall_s=max_s,
                ros_domain_id=base_domain_id + i,
                gazebo_port=base_gazebo_port + i,
            )
        )
    return out


def build_single_factor_variants(
    *,
    base_domain_id: int = 201,
    base_gazebo_port: int = 19201,
) -> List[AblationVariant]:
    """True single-factor isolation suite (tilt / size / dotmatrix, 2x2 mat x light, pedestal)."""
    specs = [
        ("SF_A0_basic_25deg_large", "Armor base: legacy 195x155mm plate @ 25.21 deg tilt", "B", "rules_2027_8car", "basic", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 60.0),
        ("SF_A1_basic_15deg_large", "Armor tilt only: 195x155mm plate @ 15.0 deg tilt", "B", "rules_2027_8car", "angle15_large", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 60.0),
        ("SF_A2_basic_15deg_small", "Armor size only: S120 140x125mm plate @ 15.0 deg tilt", "B", "rules_2027_8car", "angle15", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 60.0),
        ("SF_A3_basic_15deg_dotmatrix", "Armor texture only: 140x125mm @ 15.0 deg + 16x16 dotmatrix", "B", "rules_2027_8car", "dotmatrix", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 60.0),
        ("SF_M0_cad_legacy", "2x2 base: neutral CAD meshes + legacy lighting", "B", "rules_2027_8car", "cad", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 60.0),
        ("SF_M1_cad_realistic", "2x2 light only: neutral CAD meshes + realistic lighting", "B", "rules_2027_8car", "cad", "legacy_4p3m", "realistic", True, 20.0, 22, 5.5, 60.0),
        ("SF_M2_cadmat_legacy", "2x2 mat only: PBR-like CAD materials + legacy lighting", "B", "rules_2027_8car", "cad_mat", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 60.0),
        ("SF_M3_cadmat_realistic", "2x2 both: PBR-like CAD materials + realistic lighting", "B", "rules_2027_8car", "cad_mat", "legacy_4p3m", "realistic", True, 20.0, 22, 5.5, 60.0),
        ("SF_C0_s98_nopedestal", "Cam base: RM27 S98 3.78m pose without pedestal/railing", "B", "rules_2027_8car", "basic", "rm27_s98_nopedestal", "legacy", True, 20.0, 22, 5.5, 60.0),
        ("SF_C1_s98_withpedestal", "Cam railing only: RM27 S98 3.78m pose with pedestal/railing", "B", "rules_2027_8car", "basic", "rm27_s98", "legacy", True, 20.0, 22, 5.5, 60.0),
    ]
    out: List[AblationVariant] = []
    for i, (vid, desc, side, sc, rp_name, cp_name, lp_name, frz, gr, mfr, hold_s, max_s) in enumerate(specs):
        out.append(
            AblationVariant(
                variant_id=vid,
                description=desc,
                side=side,
                scene=sc,
                robot_profile=rp_name,
                camera_profile=cp_name,
                lighting_profile=lp_name,
                freeze=frz,
                gt_rate=gr,
                min_eval_frames=mfr,
                active_hold_s=hold_s,
                max_wall_s=max_s,
                ros_domain_id=base_domain_id + i,
                gazebo_port=base_gazebo_port + i,
            )
        )
    return out


def build_v6_recheck_variants(
    *,
    base_domain_id: int = 151,
    base_gazebo_port: int = 19151,
) -> List[AblationVariant]:
    """Fresh V6 suite: 3x Blue/Red freeze + 3x Blue/Red >=60s continuous sim-time patrol."""
    if base_domain_id + 11 > 220:
        raise ValueError(f"base_domain_id={base_domain_id} exceeds safe FastDDS cap (max 209 for 12 runs)")
    out: List[AblationVariant] = []
    idx = 0
    for side, sname in (("B", "blue"), ("R", "red")):
        for rep in (1, 2, 3):
            out.append(
                AblationVariant(
                    variant_id=f"V6_{sname}_freeze_rep{rep}",
                    description=f"Fresh V6 {sname} freeze replicate {rep}/3 (cad_mat + rm27_s98 + realistic)",
                    side=side,
                    scene="rules_2027_8car",
                    robot_profile="cad_mat",
                    camera_profile="rm27_s98",
                    lighting_profile="realistic",
                    freeze=True,
                    gt_rate=20.0,
                    min_eval_frames=24,
                    active_hold_s=6.0,
                    max_wall_s=110.0,
                    ros_domain_id=base_domain_id + idx,
                    gazebo_port=base_gazebo_port + idx,
                    min_sim_elapsed_s=0.0,
                )
            )
            idx += 1
    for side, sname in (("B", "blue"), ("R", "red")):
        for rep in (1, 2, 3):
            out.append(
                AblationVariant(
                    variant_id=f"V6_{sname}_patrol_rep{rep}",
                    description=f"Fresh V6 {sname} patrol replicate {rep}/3 (>=60s sim after stable)",
                    side=side,
                    scene="rules_2027_8car",
                    robot_profile="cad_mat",
                    camera_profile="rm27_s98",
                    lighting_profile="realistic",
                    freeze=False,
                    gt_rate=40.0,
                    min_eval_frames=28,
                    active_hold_s=10.0,
                    max_wall_s=260.0,
                    ros_domain_id=base_domain_id + idx,
                    gazebo_port=base_gazebo_port + idx,
                    min_sim_elapsed_s=60.0,
                )
            )
            idx += 1
    return out


def _read_last_gt_stamp_ns(gt_path: Path) -> Optional[int]:
    if not gt_path.is_file():
        return None
    try:
        with gt_path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            if size <= 0:
                return None
            fh.seek(max(0, size - 8192), os.SEEK_SET)
            chunk = fh.read().decode("utf-8", errors="ignore")
        for ln in reversed(chunk.splitlines()):
            s = ln.strip()
            if not s:
                continue
            try:
                j = json.loads(s)
            except json.JSONDecodeError:
                continue
            if j.get("stamp_ns") is not None:
                return int(j["stamp_ns"])
    except OSError:
        return None
    return None


def _match_ps_line(
    line: str,
    run_tag: str,
    world_path: Optional[Path] = None,
) -> Optional[Tuple[str, int, float, float]]:
    parts = line.strip().split(None, 4)
    if len(parts) < 5:
        return None
    pid_s, pcpu_s, rss_s, comm, args = parts
    comm_l = comm.strip().lower()
    if comm_l in ("xvfb-run", "bash", "sh", "dash"):
        return None
    argv0 = args.strip().split(None, 1)[0] if args.strip() else ""
    base0 = os.path.basename(argv0).lower()
    if base0 in ("xvfb-run", "bash", "sh", "dash"):
        return None
    try:
        pid = int(pid_s)
        pcpu = float(pcpu_s)
        rss_mb = float(rss_s) / 1024.0
    except ValueError:
        return None

    world_str = str(world_path) if world_path is not None else None
    if comm_l == "radar_vision_cpp" or base0 == "radar_vision_cpp":
        if run_tag in args:
            return ("cpp", pid, pcpu, rss_mb)
    if comm_l == "gzserver" or base0 == "gzserver":
        if run_tag in args or (world_str is not None and world_str in args):
            return ("gz", pid, pcpu, rss_mb)
    return None


def _sample_proc_resources(run_tag: str, world_path: Optional[Path] = None) -> Dict[str, Any]:
    """Sample CPU% and RSS MB for real gzserver (skipping xvfb-run) & radar_vision_cpp."""
    res: Dict[str, Any] = {
        "gz_cpu_pct": 0.0,
        "gz_rss_mb": 0.0,
        "cpp_cpu_pct": 0.0,
        "cpp_rss_mb": 0.0,
        "gz_pids": [],
        "cpp_pids": [],
    }
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,pcpu,rss,comm,args"], text=True, timeout=3.0)
    except Exception:
        return res
    for ln in out.splitlines()[1:]:
        hit = _match_ps_line(ln, run_tag, world_path=world_path)
        if hit is None:
            continue
        kind, pid, pcpu, rss_mb = hit
        if kind == "cpp":
            res["cpp_cpu_pct"] += pcpu
            res["cpp_rss_mb"] += rss_mb
            res["cpp_pids"].append(pid)
        elif kind == "gz":
            res["gz_cpu_pct"] += pcpu
            res["gz_rss_mb"] += rss_mb
            res["gz_pids"].append(pid)
    return res


def extract_sdf_summary(vdir: Path, variant: AblationVariant) -> Dict[str, Any]:
    side_key = "blue" if variant.side == "B" else "red"
    prefix = "r" if variant.side == "B" else "b"
    world_path = vdir / "run" / "worlds" / f"rmuc2027_radar_{side_key}.world"
    rob_path = vdir / "run" / "models" / f"rm_robot_{prefix}1" / "model.sdf"
    if not rob_path.is_file():
        rob_path = REPO_ROOT / "sim" / "gazebo" / "models" / f"rm_robot_{prefix}1" / "model.sdf"

    info: Dict[str, Any] = {
        "world_sdf_path": str(world_path) if world_path.is_file() else None,
        "robot_sdf_path": str(rob_path) if rob_path.is_file() else None,
        "armor_tilt_deg": None,
        "armor_size_wh_m": None,
        "uses_dotmatrix_material": False,
        "cull_hardware_none_count": 0,
        "camera_pose": None,
        "camera_hfov": None,
        "camera_resolution": None,
        "has_pedestal_model": False,
        "lighting_ambient": None,
        "lighting_shadows": None,
        "robot_profile": variant.robot_profile,
        "camera_profile": variant.camera_profile,
        "lighting_profile": variant.lighting_profile,
    }
    if world_path.is_file():
        wtxt = world_path.read_text(encoding="utf-8", errors="ignore")
        info["has_pedestal_model"] = ("radar_pedestal" in wtxt)
        try:
            wroot = ET.fromstring(wtxt)
            cam_el = wroot.find(".//sensor[@type='camera']")
            if cam_el is not None:
                hf = cam_el.findtext("camera/horizontal_fov")
                cw = cam_el.findtext("camera/image/width")
                ch = cam_el.findtext("camera/image/height")
                if hf is not None:
                    info["camera_hfov"] = round(float(hf), 6)
                if cw is not None and ch is not None:
                    info["camera_resolution"] = [int(cw), int(ch)]
            for mdl in wroot.findall(".//model"):
                if "radar_camera" in (mdl.attrib.get("name") or ""):
                    ptxt = mdl.findtext("pose")
                    if ptxt:
                        info["camera_pose"] = [round(float(x), 4) for x in ptxt.split()]
                    break
            if info["camera_pose"] is None:
                for inc in wroot.findall(".//include"):
                    uri = inc.findtext("uri") or ""
                    if "radar_camera" in uri:
                        ptxt = inc.findtext("pose")
                        if ptxt:
                            info["camera_pose"] = [round(float(x), 4) for x in ptxt.split()]
                        break
            if info["camera_hfov"] is None or info["camera_resolution"] is None:
                cprof = scp.get_camera_profile(variant.camera_profile)
                info["camera_hfov"] = round(float(cprof.hfov), 6)
                info["camera_resolution"] = [int(cprof.width), int(cprof.height)]
            amb = wroot.findtext(".//scene/ambient")
            if amb:
                info["lighting_ambient"] = [round(float(x), 4) for x in amb.split()]
            shd = wroot.findtext(".//scene/shadows")
            if shd is not None:
                info["lighting_shadows"] = (shd.strip().lower() in ("1", "true"))
        except ET.ParseError:
            pass

    if rob_path.is_file():
        rtxt = rob_path.read_text(encoding="utf-8", errors="ignore")
        info["uses_dotmatrix_material"] = ("dotmatrix" in rtxt.lower())
        try:
            rroot = ET.fromstring(rtxt)
            plate = rroot.find(".//visual[@name='armor_front_plate']")
            if plate is not None:
                sz = plate.findtext("geometry/box/size")
                pt = plate.findtext("pose")
                if sz:
                    dims = [float(x) for x in sz.split()]
                    if len(dims) == 3:
                        sdims = sorted(dims, reverse=True)
                        info["armor_size_wh_m"] = [round(sdims[0], 4), round(sdims[1], 4)]
                if pt:
                    vals = [float(x) for x in pt.split()]
                    if len(vals) == 6:
                        info["armor_tilt_deg"] = round(abs(math.degrees(vals[4])), 3)
                        info["armor_front_xyz_m"] = [round(vals[0], 4), round(vals[1], 4), round(vals[2], 4)]
        except ET.ParseError:
            pass

    mat_dir = vdir / "run" / "models"
    if mat_dir.is_dir():
        cnt = 0
        for mp in mat_dir.rglob("*.material"):
            cnt += mp.read_text(encoding="utf-8", errors="ignore").count("cull_hardware none")
        info["cull_hardware_none_count"] = cnt
    return info


def compute_sdf_diffs(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_id = {r["variant_id"]: r.get("sdf_params") or {} for r in results}
    pairs = [
        ("SF_A0_basic_25deg_large", "SF_A1_basic_15deg_large"),
        ("SF_A1_basic_15deg_large", "SF_A2_basic_15deg_small"),
        ("SF_A2_basic_15deg_small", "SF_A3_basic_15deg_dotmatrix"),
        ("SF_M0_cad_legacy", "SF_M1_cad_realistic"),
        ("SF_M0_cad_legacy", "SF_M2_cadmat_legacy"),
        ("SF_M0_cad_legacy", "SF_M3_cadmat_realistic"),
        ("SF_C0_s98_nopedestal", "SF_C1_s98_withpedestal"),
    ]
    ignore = {"world_sdf_path", "robot_sdf_path", "robot_profile", "camera_profile", "lighting_profile"}
    diffs: Dict[str, Any] = {}
    for a, b in pairs:
        if a not in by_id or b not in by_id:
            continue
        da, db = by_id[a], by_id[b]
        changed: Dict[str, Any] = {}
        for k in sorted((set(da.keys()) | set(db.keys())) - ignore):
            if da.get(k) != db.get(k):
                changed[k] = {"from": da.get(k), "to": db.get(k)}
        diffs[f"{a}__vs__{b}"] = changed
    return diffs


def _stop_process_group(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        return
    proc.wait(timeout=5)


def _save_lossless_png_from_diag(diag_dir: Path, out_png: Path, pick: str = "mid") -> bool:
    """Save lossless PNG copy of a captured diag frame."""
    frames = sorted(diag_dir.glob("frame_*.jpg"))
    if not frames:
        return False
    if pick == "first":
        src = frames[0]
    elif pick == "last":
        src = frames[-1]
    else:
        src = frames[len(frames) // 2]
    img = cv2.imread(str(src))
    if img is None:
        return False
    out_png.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(out_png), img))


def _write_ros_snap_script(path: Path) -> None:
    code = """import os, sys, time
import cv2, numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

out_png = sys.argv[1]
min_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 4

class Snap(Node):
    def __init__(self):
        super().__init__('stage4_png_snap')
        self.count = 0
        self.saved = False
        self.stamps = []
        self.sub = self.create_subscription(Image, '/radar/camera/image_raw', self.cb, qos_profile_sensor_data)
    def cb(self, msg):
        st = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        self.stamps.append(st)
        self.count += 1
        if self.count >= min_frames and not self.saved:
            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
            if msg.encoding == 'rgb8':
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            os.makedirs(os.path.dirname(out_png), exist_ok=True)
            cv2.imwrite(out_png, arr)
            self.saved = True
            raise SystemExit(0)

rclpy.init()
node = Snap()
t0 = time.monotonic()
try:
    while rclpy.ok() and not node.saved and (time.monotonic() - t0) < 35.0:
        rclpy.spin_once(node, timeout_sec=0.25)
except SystemExit:
    pass
finally:
    print(f"SNAP saved={node.saved} count={node.count} path={out_png}", flush=True)
    node.destroy_node()
    rclpy.shutdown()
"""
    path.write_text(code, encoding="utf-8")


def _bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    u = area_a + area_b - inter
    return inter / u if u > 0.0 else 0.0


def _width_stratum(width_px: float) -> str:
    if width_px < 16.0:
        return "<16px"
    if width_px < 24.0:
        return "16-23px"
    return ">=24px"


def _dist_stratum(depth_m: float) -> str:
    return "near_<14m" if depth_m < 14.0 else "far_>=14m"


def _safe_rate(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den > 0 else None


def _summarize_errs(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0, "mean_cm": None, "p50_cm": None, "p95_cm": None, "ge_160_count": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean_cm": round(float(arr.mean()), 3),
        "p50_cm": round(float(np.percentile(arr, 50)), 3),
        "p95_cm": round(float(np.percentile(arr, 95)), 3),
        "ge_160_count": int((arr >= 160.0).sum()),
    }


def _count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for ln in fh if ln.strip())


def build_armor_isolation_variants(
    *,
    base_domain_id: int = 141,
    base_gazebo_port: int = 19141,
) -> List[AblationVariant]:
    """Pure single-factor armor isolation suite (each step mutates only its whitelisted SDF attributes)."""
    specs = [
        ("SF_ISO_0_15deg_large", "Base: 195x155mm @ 15 deg, mount (0.315,0.275,0.175), large bars, OpenCV glyph", "B", "rules_2027_8car", "angle15_large", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 60.0),
        ("SF_ISO_1_housing_small", "Isolate housing size only: plate (w,h) -> 140x125mm (thickness 14mm unchanged)", "B", "rules_2027_8car", "sf_housing_small", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 60.0),
        ("SF_ISO_2_mount_recess", "Isolate mount recess only: (0.315,0.275,0.175) -> (0.285,0.245,0.165)", "B", "rules_2027_8car", "sf_mount_recess", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 60.0),
        ("SF_ISO_3_lightbar_small", "Isolate lightbar only: (25x95)@82mm -> (11x55)@65.5mm", "B", "rules_2027_8car", "sf_lightbar_small", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 60.0),
        ("SF_ISO_4_glyph_dotmatrix", "Isolate glyph/dotmatrix only: RM/ArmorNum -> RM27/DotMatrixNum @ 104x104mm", "B", "rules_2027_8car", "sf_glyph_dotmatrix", "legacy_4p3m", "legacy", True, 20.0, 22, 5.5, 60.0),
    ]
    out: List[AblationVariant] = []
    for i, (vid, desc, side, sc, rp_name, cp_name, lp_name, frz, gr, mfr, hold_s, max_s) in enumerate(specs):
        out.append(
            AblationVariant(
                variant_id=vid,
                description=desc,
                side=side,
                scene=sc,
                robot_profile=rp_name,
                camera_profile=cp_name,
                lighting_profile=lp_name,
                freeze=frz,
                gt_rate=gr,
                min_eval_frames=mfr,
                active_hold_s=hold_s,
                max_wall_s=max_s,
                ros_domain_id=base_domain_id + i,
                gazebo_port=base_gazebo_port + i,
            )
        )
    return out


def check_eval_span_status(
    eval_path: Path,
    *,
    min_eval_span_s: float = 0.0,
    early_exit: bool = False,
    timed_out: bool = False,
    unflushed_tail: bool = False,
) -> Dict[str, Any]:
    """Compute same-epoch valid eval.jsonl image_stamp_ns span & eval rate."""
    by_epoch: Dict[int, List[int]] = defaultdict(list)
    total_rows = 0
    if eval_path.is_file():
        with eval_path.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                total_rows += 1
                try:
                    j = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                st = j.get("image_stamp_ns")
                if st is not None:
                    by_epoch[int(j.get("sim_epoch", 1))].append(int(st))

    best_epoch = None
    best_span_s = 0.0
    best_n = 0
    for ep, sts in sorted(by_epoch.items()):
        if len(sts) >= 2:
            span = (max(sts) - min(sts)) / 1e9
            if span >= best_span_s:
                best_span_s = span
                best_epoch = ep
                best_n = len(sts)
        elif len(sts) == 1 and best_epoch is None:
            best_epoch = ep
            best_n = 1

    eval_img_hz = round((best_n - 1) / best_span_s, 3) if (best_n >= 2 and best_span_s > 0.0) else None
    eval_span_met = (min_eval_span_s <= 0.0) or (best_span_s >= min_eval_span_s and not early_exit and not timed_out)
    return {
        "eval_total_rows": total_rows,
        "eval_best_epoch": best_epoch,
        "eval_epoch_count": len(by_epoch),
        "eval_epoch_rows": best_n,
        "eval_img_span_s": round(best_span_s, 3),
        "eval_img_hz": eval_img_hz,
        "eval_span_met": bool(eval_span_met),
        "early_exit": bool(early_exit),
        "timed_out": bool(timed_out),
        "unflushed_tail": bool(unflushed_tail),
    }


def _extract_armor_whitelist_attrs(run_dir: Path, side: str = "B") -> Dict[str, Any]:
    prefix = "r" if side.upper().startswith("B") else "b"
    rob_path = run_dir / "models" / f"rm_robot_{prefix}1" / "model.sdf"
    if not rob_path.is_file():
        rob_path = REPO_ROOT / "sim" / "gazebo" / "models" / f"rm_robot_{prefix}1" / "model.sdf"
    attrs: Dict[str, Any] = {
        "armor_plate_size": None,
        "armor_tilt_deg": None,
        "armor_mount_xyz": None,
        "armor_plate_material": None,
        "armor_sticker_material": None,
        "armor_sticker_scale": None,
        "armor_lightbar_size_and_offset": None,
        "armor_lightbar_material": None,
        "armor_bracket_present": False,
        "material_sha256": {},
    }
    if not rob_path.is_file():
        return attrs
    rtxt = rob_path.read_text(encoding="utf-8", errors="ignore")
    root = ET.fromstring(rtxt)
    attrs["armor_bracket_present"] = (root.find(".//visual[@name='armor_front_bracket']") is not None)
    plate = root.find(".//visual[@name='armor_front_plate']")
    if plate is not None:
        sz = plate.findtext("geometry/box/size")
        pt = plate.findtext("pose")
        if sz:
            attrs["armor_plate_size"] = [round(float(x), 4) for x in sz.split()]
        if pt:
            vals = [float(x) for x in pt.split()]
            attrs["armor_mount_xyz"] = [round(vals[0], 4), round(vals[1], 4), round(vals[2], 4)]
            attrs["armor_tilt_deg"] = round(abs(math.degrees(vals[4])), 3)
        attrs["armor_plate_material"] = plate.findtext("material/script/name")
    sticker = root.find(".//visual[@name='armor_front_sticker']")
    if sticker is not None:
        sc = sticker.findtext("geometry/mesh/scale")
        if sc:
            attrs["armor_sticker_scale"] = [round(float(x), 4) for x in sc.split()]
        attrs["armor_sticker_material"] = sticker.findtext("material/script/name")
    ll = root.find(".//visual[@name='armor_front_light_l']")
    if ll is not None:
        sz = ll.findtext("geometry/box/size")
        pt = ll.findtext("pose")
        l_size = [round(float(x), 4) for x in sz.split()] if sz else None
        l_y = round(abs(float(pt.split()[1])), 4) if pt else None
        attrs["armor_lightbar_size_and_offset"] = {"size": l_size, "y_offset_m": l_y}
        attrs["armor_lightbar_material"] = ll.findtext("material/script/name")

    mat_hashes: Dict[str, str] = {}
    for mat_uri in sorted(set(el.text.strip() for el in root.findall(".//material/script/uri") if el.text)):
        if mat_uri.startswith("model://"):
            rel = mat_uri[len("model://"):]
            cand = run_dir / "models" / rel
            if not cand.is_dir():
                cand = REPO_ROOT / "sim" / "gazebo" / "models" / rel
            if cand.is_dir():
                for mp in sorted(cand.glob("*.material")):
                    h = hashlib.sha256(mp.read_bytes()).hexdigest()
                    mat_hashes[f"{rel}/{mp.name}"] = h
    attrs["material_sha256"] = mat_hashes
    return attrs


def verify_sdf_whitelist_diff(
    run_dir_a: Path,
    run_dir_b: Path,
    *,
    allowed_keys: set[str] | frozenset[str],
    side: str = "B",
) -> Dict[str, Any]:
    """Compare full armor SDF attributes + material SHA-256 hashes against an explicit whitelist."""
    aa = _extract_armor_whitelist_attrs(run_dir_a, side=side)
    ab = _extract_armor_whitelist_attrs(run_dir_b, side=side)
    changed: Dict[str, Any] = {}
    unexpected: List[str] = []
    for k in sorted(set(aa.keys()) | set(ab.keys())):
        if aa.get(k) != ab.get(k):
            changed[k] = {"from": aa.get(k), "to": ab.get(k)}
            if k not in allowed_keys:
                unexpected.append(k)
    return {
        "passed": len(unexpected) == 0,
        "allowed_keys": sorted(allowed_keys),
        "changed_keys": sorted(changed.keys()),
        "unexpected_changes": unexpected,
        "diff": changed,
    }


def _parse_runtime_log(
    log_path: Path,
    gt_path: Path,
    diag_path: Path,
    res_samples: List[Dict[str, Any]],
    active_wall_s: float,
    *,
    eval_path: Optional[Path] = None,
    camera_profile: str = "legacy_4p3m",
    min_eval_span_s: float = 0.0,
    early_exit: bool = False,
    timed_out: bool = False,
) -> Dict[str, Any]:
    text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.is_file() else ""
    cpp_fps = None
    m_fps = re.search(r"avg total=[\d.]+\s*ms\s*\(([\d.]+)\s*FPS\)", text)
    if m_fps:
        cpp_fps = float(m_fps.group(1))
    ov_devices = None
    m_ov = re.search(r"openvino=([A-Za-z0-9_+]+)", text)
    if m_ov:
        ov_devices = m_ov.group(1)
    rx_fps = None
    m_rx = re.findall(r"rx_fps=([\d.]+)", text)
    if m_rx:
        rx_fps = float(m_rx[-1])
    eval_fps_log = None
    m_ev = re.findall(r"eval_fps=([\d.]+)", text)
    if m_ev:
        eval_fps_log = float(m_ev[-1])

    sim_span_s = None
    if gt_path.is_file():
        stamps = []
        for ln in gt_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            j = json.loads(ln)
            if j.get("stamp_ns") is not None:
                stamps.append(int(j["stamp_ns"]))
        if len(stamps) >= 2:
            sim_span_s = (max(stamps) - min(stamps)) / 1e9

    cam_stamps = []
    if diag_path.is_file():
        for ln in diag_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            j = json.loads(ln)
            if j.get("image_stamp_ns") is not None:
                cam_stamps.append(int(j["image_stamp_ns"]))
    uniq_cam = sorted(set(cam_stamps))
    cam_fps_est = None
    if len(uniq_cam) >= 2 and (uniq_cam[-1] - uniq_cam[0]) > 0:
        cam_fps_est = round((len(uniq_cam) - 1) / ((uniq_cam[-1] - uniq_cam[0]) / 1e9), 3)

    unflushed_tail = False
    eval_span_info: Dict[str, Any] = {}
    if eval_path is not None and eval_path.is_file():
        ev_n = _count_lines(eval_path)
        unflushed_tail = (len(cam_stamps) > ev_n)
        eval_span_info = check_eval_span_status(
            eval_path,
            min_eval_span_s=min_eval_span_s,
            early_exit=early_exit,
            timed_out=timed_out,
            unflushed_tail=unflushed_tail,
        )

    sensor_fps_cfg = float(scp.get_camera_profile(camera_profile).fps)
    rtf = round(sim_span_s / active_wall_s, 3) if (sim_span_s is not None and active_wall_s > 0.5) else None
    def _avg(key: str) -> Optional[float]:
        vals = [s[key] for s in res_samples if s[key] > 0.0]
        return round(sum(vals) / len(vals), 2) if vals else None

    gz_pids = sorted({int(p) for s in res_samples for p in (s.get("gz_pids") or [])})
    cpp_pids = sorted({int(p) for s in res_samples for p in (s.get("cpp_pids") or [])})
    out_rt = {
        "rtf_estimate": rtf,
        "sim_span_s": round(sim_span_s, 3) if sim_span_s is not None else None,
        "sim_gt_span_s": round(sim_span_s, 3) if sim_span_s is not None else None,
        "active_wall_s": round(active_wall_s, 3),
        "sensor_fps_config": sensor_fps_cfg,
        "cam_rx_fps": rx_fps,
        "cam_unique_fps_sim": cam_fps_est,
        "cpp_proc_fps": cpp_fps,
        "cpp_inference_fps": cpp_fps,
        "eval_fps": eval_fps_log,
        "eval_img_hz": eval_span_info.get("eval_img_hz"),
        "tx_rate_est_hz": None,
        "eval_img_span_s": eval_span_info.get("eval_img_span_s"),
        "eval_span_met": eval_span_info.get("eval_span_met"),
        "early_exit": eval_span_info.get("early_exit"),
        "timed_out": eval_span_info.get("timed_out"),
        "unflushed_tail": eval_span_info.get("unflushed_tail"),
        "openvino_devices": ov_devices,
        "gpu_used": bool(ov_devices and "GPU" in ov_devices),
        "gzserver_cpu_pct_avg": _avg("gz_cpu_pct"),
        "gzserver_rss_mb_avg": _avg("gz_rss_mb"),
        "gzserver_pids": gz_pids,
        "cpp_cpu_pct_avg": _avg("cpp_cpu_pct"),
        "cpp_rss_mb_avg": _avg("cpp_rss_mb"),
        "cpp_pids": cpp_pids,
        "resource_samples": len(res_samples),
    }
    return out_rt


def evaluate_variant_files(
    variant: AblationVariant,
    vdir: Path,
    *,
    field_audit: Optional[Any] = None,
    g2_bundle: Optional[Any] = None,
) -> Dict[str, Any]:
    eval_path = vdir / "eval.jsonl"
    gt_path = vdir / "eval.gt.jsonl"
    diag_path = vdir / "diag" / "diag_frames.jsonl"
    labels_path = vdir / "independent_labels.jsonl"
    labels_summary_path = vdir / "independent_labels_summary.json"
    if not eval_path.is_file() or not gt_path.is_file() or not diag_path.is_file():
        raise FileNotFoundError(f"Missing required logs in {vdir}")

    eval_summary = sim_eval.recompute_jsonl_summary(eval_path)
    ge160_e2e = 0
    for ln in eval_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        for rob in (rec.get("robots") or {}).values():
            if rob.get("state") == "measured" and rob.get("err_cm") is not None and float(rob["err_cm"]) >= 160.0:
                ge160_e2e += 1

    label_summary = lpt.label_patrol_sequence(
        diag_path,
        gt_path,
        labels_path,
        side=variant.side,
        summary_json=labels_summary_path,
        robot_profile=variant.robot_profile,
        camera_profile=variant.camera_profile,
    )

    gt_series = lpt.load_gt_series(gt_path)
    cam = e2.PinholeCameraModel.from_profile(variant.camera_profile, variant.side)
    cam_prof = scp.get_camera_profile(variant.camera_profile)
    ped_boxes = scp.pedestal_occlusion_boxes("blue" if variant.side == "B" else "red", cam_prof) if cam_prof.has_pedestal else None
    geom_by_role = {r: rp.get_robot_geometry_spec(variant.robot_profile, r) for r in ("1", "3", "4", "7")}

    label_map: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for ln in labels_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        j = json.loads(ln)
        label_map[int(j["proc_seq"])] = j["tracks"]

    # Recall / identity / targeted confusions / strata accumulators
    car_total = car_hit = 0
    b3_car_total = b3_car_hit = 0
    armor_q_total = armor_hit = 0
    b1_armor_q_total = b1_armor_hit = 0
    id_total = id_correct = 0
    raw_7_to_1 = raw_7_total = 0
    raw_3_to_5 = raw_3_total = 0
    raw_confusion: Counter[str] = Counter()
    final_confusion: Counter[str] = Counter()
    by_target: Dict[str, Dict[str, int]] = defaultdict(lambda: {"gt": 0, "car_hit": 0, "armor_q": 0, "armor_hit": 0, "id_tot": 0, "id_ok": 0})
    by_width: Dict[str, Dict[str, int]] = defaultdict(lambda: {"car_tot": 0, "car_hit": 0, "armor_q": 0, "armor_hit": 0, "id_tot": 0, "id_ok": 0})
    by_dist: Dict[str, Dict[str, int]] = defaultdict(lambda: {"car_tot": 0, "car_hit": 0, "armor_q": 0, "armor_hit": 0, "id_tot": 0, "id_ok": 0})

    # Pixel-matched G0/G1/G2 records collected strictly using exact proj_input_px
    g_samples: List[Dict[str, Any]] = []
    side_key = "blue" if variant.side == "B" else "red"
    cal_dir = vdir / "run" / "worlds"
    cal_path = cal_dir / f"arrays_sim_{side_key}.npy"
    if not cal_path.is_file():
        if variant.camera_profile != "legacy_4p3m":
            raise FileNotFoundError(f"Non-default camera profile {variant.camera_profile!r} missing isolated calibration {cal_path}")
        cal_path = REPO_ROOT / "sim" / "calibration" / f"arrays_sim_{side_key}.npy"
    h_arr = np.load(str(cal_path))
    mask_img = cv2.imread(str(REPO_ROOT / "assets/maps/2027/map_mask27.png"))
    g0_proj = e2.Homography2LayerProjector(variant.side, h_pair=h_arr, mask_img=mask_img) if mask_img is not None else None

    for ln in diag_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        pseq = int(rec["proc_seq"])
        stamp_ns = int(rec["image_stamp_ns"])
        frame_gt = lpt.lookup_frame_gt(gt_series, stamp_ns, max_dt_ns=120_000_000)
        raw_cars = [c["box"] for c in (rec.get("raw_car_detections") or []) if c.get("box")]
        flabels = label_map.get(pseq, {})

        # 1. Raw car recall against visible projected GT robots
        for tgt, gt_row in frame_gt.items():
            role = rp.role_from_target_or_model(tgt)
            proj = lpt.project_gt_robot_bbox(
                cam,
                float(gt_row["x_cm"]),
                float(gt_row["y_cm"]),
                float(gt_row.get("z_cm", 0.0)),
                roll=float(gt_row.get("roll", 0.0) or 0.0),
                pitch=float(gt_row.get("pitch", 0.0) or 0.0),
                yaw=float(gt_row.get("yaw", 0.0) or 0.0),
                robot_geom=geom_by_role[role],
                pedestal_boxes=ped_boxes,
            )
            if proj is None or proj.get("pedestal_occluded"):
                continue
            gt_box = proj["bbox"]
            cu, cv_ = proj["center_uv"]
            hit = any(
                _bbox_iou(cb, gt_box) >= 0.12 or lpt._point_in_expanded_box(cu, cv_, tuple(cb))
                for cb in raw_cars
            )
            car_total += 1
            by_target[tgt]["gt"] += 1
            ws = _width_stratum(float(proj["max_armor_width_px"]))
            ds = _dist_stratum(float(proj["depth_m"]))
            by_width[ws]["car_tot"] += 1
            by_dist[ds]["car_tot"] += 1
            if hit:
                car_hit += 1
                by_target[tgt]["car_hit"] += 1
                by_width[ws]["car_hit"] += 1
                by_dist[ds]["car_hit"] += 1
            if tgt == "B3":
                b3_car_total += 1
                if hit:
                    b3_car_hit += 1

        # 2. Per-track armor recall, identity accuracy, raw confusion, and pixel-matched projection
        for tr in (rec.get("tracks") or []):
            tid = str(int(tr["track_id"]))
            lbl_info = flabels.get(tid) or {}
            true_lbl = str(lbl_info.get("true_label") or "")
            if not true_lbl or true_lbl == "reject" or lbl_info.get("unjudgeable"):
                continue
            wpx = float(lbl_info.get("expected_armor_width_px", 0.0) or 0.0)
            depth_m = float(lbl_info.get("depth_m", 0.0) or 0.0)
            ws = _width_stratum(wpx)
            ds = _dist_stratum(depth_m)

            armors = tr.get("armors") or []
            if tr.get("armor_queried"):
                armor_q_total += 1
                by_target[true_lbl]["armor_q"] += 1
                by_width[ws]["armor_q"] += 1
                by_dist[ds]["armor_q"] += 1
                if len(armors) > 0:
                    armor_hit += 1
                    by_target[true_lbl]["armor_hit"] += 1
                    by_width[ws]["armor_hit"] += 1
                    by_dist[ds]["armor_hit"] += 1
                if true_lbl == "B1":
                    b1_armor_q_total += 1
                    if len(armors) > 0:
                        b1_armor_hit += 1

            for am in armors:
                raw_cls = str(am.get("raw_class_name") or "")
                raw_confusion[f"{true_lbl}->{raw_cls}"] += 1
                if true_lbl.endswith("7"):
                    raw_7_total += 1
                    if raw_cls.endswith("1"):
                        raw_7_to_1 += 1
                if true_lbl.endswith("3"):
                    raw_3_total += 1
                    if raw_cls.endswith("5"):
                        raw_3_to_5 += 1

            final_state = str(tr.get("final_state") or "")
            final_tgt = str(tr.get("final_target") or "")
            if final_state == "measured" and final_tgt:
                id_total += 1
                by_target[true_lbl]["id_tot"] += 1
                by_width[ws]["id_tot"] += 1
                by_dist[ds]["id_tot"] += 1
                final_confusion[f"{true_lbl}->{final_tgt}"] += 1
                if final_tgt == true_lbl:
                    id_correct += 1
                    by_target[true_lbl]["id_ok"] += 1
                    by_width[ws]["id_ok"] += 1
                    by_dist[ds]["id_ok"] += 1

            # Collect exact proj_input_px for G0/G1/G2 comparison on judgeable true_label with valid GT
            px = tr.get("proj_input_px")
            if px and len(px) == 2 and true_lbl in frame_gt:
                gt_r = frame_gt[true_lbl]
                g_samples.append({
                    "target": true_lbl,
                    "u": float(px[0]),
                    "v": float(px[1]),
                    "gt_x_cm": float(gt_r["x_cm"]),
                    "gt_y_cm": float(gt_r["y_cm"]),
                    "gt_z_cm": float(gt_r.get("z_cm", 0.0)),
                })

    # Compute pixel-matched G0/G1/G2 using exact proj_input_px
    geom_comp: Dict[str, Any] = {}
    if g_samples and g0_proj is not None:
        g1_proj = e2.LocalTerrainPlanesProjector(cam, audit=field_audit, mask_img=mask_img) if field_audit is not None else None
        g2_proj = e2.RayMeshOpen3DProjector(cam, g2_bundle) if g2_bundle is not None else None
        g0_errs: List[float] = []
        g1_errs: List[float] = []
        g2_errs: List[float] = []
        for s in g_samples:
            gt_xy = (s["gt_x_cm"], s["gt_y_cm"])
            r0 = g0_proj.project(s["u"], s["v"])
            if r0.ok and r0.referee_xy_cm is not None:
                g0_errs.append(math.hypot(r0.referee_xy_cm[0] - gt_xy[0], r0.referee_xy_cm[1] - gt_xy[1]))
            if g1_proj is not None:
                r1 = g1_proj.project(s["u"], s["v"])
                if r1.ok and r1.referee_xy_cm is not None:
                    g1_errs.append(math.hypot(r1.referee_xy_cm[0] - gt_xy[0], r1.referee_xy_cm[1] - gt_xy[1]))
            if g2_proj is not None:
                r2 = g2_proj.project(s["u"], s["v"])
                if r2.ok and r2.referee_xy_cm is not None:
                    g2_errs.append(math.hypot(r2.referee_xy_cm[0] - gt_xy[0], r2.referee_xy_cm[1] - gt_xy[1]))
        geom_comp = {
            "sample_count": len(g_samples),
            "G0_homography_mask": _summarize_errs(g0_errs),
        }
        if g1_proj is not None:
            geom_comp["G1_local_plane"] = _summarize_errs(g1_errs)
        if g2_proj is not None:
            geom_comp["G2_mesh_raycast"] = _summarize_errs(g2_errs)

    width_out = {
        k: {
            "car_tot": v["car_tot"],
            "car_recall": _safe_rate(v["car_hit"], v["car_tot"]),
            "armor_q": v["armor_q"],
            "armor_recall": _safe_rate(v["armor_hit"], v["armor_q"]),
            "id_tot": v["id_tot"],
            "id_acc": _safe_rate(v["id_ok"], v["id_tot"]),
        }
        for k, v in sorted(by_width.items())
    }
    dist_out = {
        k: {
            "car_tot": v["car_tot"],
            "car_recall": _safe_rate(v["car_hit"], v["car_tot"]),
            "armor_q": v["armor_q"],
            "armor_recall": _safe_rate(v["armor_hit"], v["armor_q"]),
            "id_tot": v["id_tot"],
            "id_acc": _safe_rate(v["id_ok"], v["id_tot"]),
        }
        for k, v in sorted(by_dist.items())
    }
    target_out = {
        t: {
            "gt": v["gt"],
            "car_recall": _safe_rate(v["car_hit"], v["gt"]),
            "armor_q": v["armor_q"],
            "armor_recall": _safe_rate(v["armor_hit"], v["armor_q"]),
            "id_tot": v["id_tot"],
            "id_acc": _safe_rate(v["id_ok"], v["id_tot"]),
        }
        for t, v in sorted(by_target.items())
    }

    v2_metrics = sve.evaluate_run_v2(
        vdir,
        side=variant.side,
        robot_profile=variant.robot_profile,
        camera_profile=variant.camera_profile,
        field_audit=field_audit,
        field_scene=(g2_bundle[0] if g2_bundle is not None else None),
        g2_bundle=g2_bundle,
        require_isolated_cal=(variant.camera_profile != "legacy_4p3m"),
    )

    return {
        "variant_id": variant.variant_id,
        "description": variant.description,
        "config": {
            "side": variant.side,
            "scene": variant.scene,
            "robot_profile": variant.robot_profile,
            "camera_profile": variant.camera_profile,
            "lighting_profile": variant.lighting_profile,
            "freeze": variant.freeze,
            "gt_rate": variant.gt_rate,
            "seed": DEFAULT_SEED,
            "headless": True,
            "min_sim_elapsed_s": variant.min_sim_elapsed_s,
        },
        "eval_e2e": {
            "frames": eval_summary.get("frames"),
            "N": eval_summary.get("N"),
            "G": eval_summary.get("G"),
            "M": eval_summary.get("M"),
            "P_pairs": eval_summary.get("P_pairs"),
            "coverage": round(float(eval_summary["coverage"]), 4) if eval_summary.get("coverage") is not None else None,
            "pair_rate": round(float(eval_summary["pair_rate"]), 4) if eval_summary.get("pair_rate") is not None else None,
            "mean_cm": round(float(eval_summary["mean_cm"]), 3) if eval_summary.get("mean_cm") is not None else None,
            "p50_cm": round(float(eval_summary["median_cm"]), 3) if eval_summary.get("median_cm") is not None else None,
            "p95_cm": round(float(eval_summary["p95_cm"]), 3) if eval_summary.get("p95_cm") is not None else None,
            "ge_160_count": ge160_e2e,
        },
        "detection_and_identity": {
            "car_total": car_total,
            "car_hit": car_hit,
            "car_recall": _safe_rate(car_hit, car_total),
            "armor_queried": armor_q_total,
            "armor_hit": armor_hit,
            "armor_recall": _safe_rate(armor_hit, armor_q_total),
            "id_total": id_total,
            "id_correct": id_correct,
            "id_accuracy": _safe_rate(id_correct, id_total),
            "judgeable_tracks": label_summary.get("judgeable_roster"),
            "reject_spurious": label_summary.get("reject_spurious"),
            "unjudgeable_overlap": label_summary.get("unjudgeable_overlap"),
        },
        "targeted_retests": {
            "B3_car_recall": _safe_rate(b3_car_hit, b3_car_total),
            "B3_car_counts": [b3_car_hit, b3_car_total],
            "B1_armor_recall": _safe_rate(b1_armor_hit, b1_armor_q_total),
            "B1_armor_counts": [b1_armor_hit, b1_armor_q_total],
            "raw_7_to_1_rate": _safe_rate(raw_7_to_1, raw_7_total),
            "raw_7_to_1_counts": [raw_7_to_1, raw_7_total],
            "raw_3_to_5_rate": _safe_rate(raw_3_to_5, raw_3_total),
            "raw_3_to_5_counts": [raw_3_to_5, raw_3_total],
            "raw_confusion_top": raw_confusion.most_common(12),
            "final_confusion_top": final_confusion.most_common(12),
        },
        "strata_armor_width": width_out,
        "strata_distance": dist_out,
        "per_target": target_out,
        "geometry_pixel_matched": geom_comp,
        "v2_metrics": v2_metrics,
    }


def run_variant(
    variant: AblationVariant,
    out_dir: Path,
    *,
    field_audit: Optional[Any] = None,
    g2_bundle: Optional[Any] = None,
    timing_trace: bool = False,
    identity_overlay_yaml: Optional[Path] = None,
) -> Dict[str, Any]:
    vdir = out_dir / variant.variant_id
    if vdir.exists():
        for fn in ("eval.jsonl", "eval.gt.jsonl", "eval.drops.jsonl", "timing_trace.jsonl", "sim_radar.log"):
            p = vdir / fn
            if p.exists():
                p.unlink()
    vdir.mkdir(parents=True, exist_ok=True)
    eval_path = vdir / "eval.jsonl"
    gt_path = vdir / "eval.gt.jsonl"
    drop_path = vdir / "eval.drops.jsonl"
    trace_path = vdir / "timing_trace.jsonl"
    diag_dir = vdir / "diag"
    run_dir = vdir / "run"
    log_path = vdir / "sim_radar.log"
    run_tag = f"s4-{variant.variant_id}"

    cmd = [
        str(SIM_RADAR_SH),
        "--side", variant.side,
        "--headless",
        "--scene", variant.scene,
        "--robot-profile", variant.robot_profile,
        "--camera-profile", variant.camera_profile,
        "--lighting-profile", variant.lighting_profile,
        "--gt-rate", f"{variant.gt_rate:.1f}",
        "--ros-domain-id", str(variant.ros_domain_id),
        "--gazebo-port", str(variant.gazebo_port),
        "--run-id", run_tag,
        "--run-dir", str(run_dir),
        "--eval-jsonl", str(eval_path),
        "--sim-diag-dir", str(diag_dir),
    ]
    if timing_trace:
        cmd.extend(["--timing-trace-jsonl", str(trace_path)])
    if identity_overlay_yaml is not None:
        cmd.extend(["--identity-overlay-yaml", str(identity_overlay_yaml)])
    if variant.freeze:
        cmd.append("--freeze")

    print(f"[Ablation] Starting {variant.variant_id} (side={variant.side} robot={variant.robot_profile} cam={variant.camera_profile} light={variant.lighting_profile} freeze={variant.freeze} min_eval_span={variant.min_sim_elapsed_s}s)...", flush=True)
    side_key = "blue" if variant.side == "B" else "red"
    world_path = run_dir / "worlds" / f"rmuc2027_radar_{side_key}.world"
    t0 = time.monotonic()
    first_eval_t: Optional[float] = None
    eval_img_span_s = 0.0
    early_exit = False
    timed_out = False
    last_sample_t = 0.0
    res_samples: List[Dict[str, Any]] = []

    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                now = time.monotonic()
                n_eval = _count_lines(eval_path)
                if n_eval > 0 and first_eval_t is None:
                    first_eval_t = now
                if n_eval >= 2:
                    st_chk = check_eval_span_status(eval_path, min_eval_span_s=variant.min_sim_elapsed_s)
                    eval_img_span_s = float(st_chk["eval_img_span_s"])
                if first_eval_t is not None and (now - last_sample_t) >= 1.0:
                    res_samples.append(_sample_proc_resources(run_tag, world_path=world_path))
                    last_sample_t = now
                sim_ok = (variant.min_sim_elapsed_s <= 0.0) or (eval_img_span_s >= variant.min_sim_elapsed_s)
                if (
                    n_eval >= variant.min_eval_frames
                    and first_eval_t is not None
                    and (now - first_eval_t) >= variant.active_hold_s
                    and sim_ok
                ):
                    break
                if proc.poll() is not None:
                    early_exit = True
                    break
                if (now - t0) >= variant.max_wall_s:
                    timed_out = True
                    break
                time.sleep(0.5)
        finally:
            _stop_process_group(proc)

    active_wall_s = (time.monotonic() - first_eval_t) if first_eval_t is not None else (time.monotonic() - t0)
    png_path = vdir / "camera_full.png"
    _save_lossless_png_from_diag(diag_dir, png_path, pick="mid")

    res = evaluate_variant_files(variant, vdir, field_audit=field_audit, g2_bundle=g2_bundle)
    rt_info = _parse_runtime_log(
        log_path,
        gt_path,
        diag_dir / "diag_frames.jsonl",
        res_samples,
        active_wall_s,
        eval_path=eval_path,
        camera_profile=variant.camera_profile,
        min_eval_span_s=variant.min_sim_elapsed_s,
        early_exit=early_exit,
        timed_out=timed_out,
    )
    rt_info["sim_elapsed_after_stable_s"] = rt_info["eval_img_span_s"]
    res["runtime"] = rt_info
    res["sdf_params"] = extract_sdf_summary(vdir, variant)
    res["armor_whitelist_attrs"] = _extract_armor_whitelist_attrs(run_dir, side=variant.side)
    res["screenshot_png"] = str(png_path) if png_path.is_file() else None
    (vdir / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ev = res["eval_e2e"]
    rt = res["runtime"]
    print(
        f"[Ablation] Done {variant.variant_id}: frames={ev['frames']} eval_span={rt['eval_img_span_s']}s met={rt['eval_span_met']} "
        f"eval_hz={rt['eval_img_hz']} gz_cpu={rt['gzserver_cpu_pct_avg']} gz_rss={rt['gzserver_rss_mb_avg']}MB "
        f"cov={ev['coverage']} mean={ev['mean_cm']}cm p95={ev['p95_cm']}cm rtf={rt['rtf_estimate']}",
        flush=True,
    )
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run Stage 4/5 visual realism ablation & recheck suites")
    ap.add_argument("--suite", choices=("legacy_v0_v6", "single_factor", "armor_isolation", "v6_recheck"), default="legacy_v0_v6")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--only", nargs="*", default=None, help="Run subset of variant IDs")
    ap.add_argument("--skip-g2", action="store_true", help="Skip Open3D BVH G2 projector comparison")
    ap.add_argument("--timing-trace", action="store_true", help="Enable opt-in sim_patrol_and_eval timing trace JSONL")
    ap.add_argument("--identity-overlay-yaml", type=Path, default=None, help="Optional YAML fragment merged into runtime identity config")
    ap.add_argument("--base-domain-id", type=int, default=151, help="Base ROS_DOMAIN_ID for isolated suite runs (must keep <=220)")
    ap.add_argument("--base-gazebo-port", type=int, default=19151, help="Base Gazebo master port for isolated suite runs")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.suite == "single_factor":
        variants = build_single_factor_variants()
    elif args.suite == "armor_isolation":
        variants = build_armor_isolation_variants()
    elif args.suite == "v6_recheck":
        variants = build_v6_recheck_variants(
            base_domain_id=args.base_domain_id,
            base_gazebo_port=args.base_gazebo_port,
        )
    else:
        variants = build_ablation_variants()
    if args.only:
        allow = set(args.only)
        variants = [v for v in variants if v.variant_id in allow]

    field_audit = None
    g2_bundle = None
    try:
        field_audit = aft.FieldCollisionAudit(aft.OFFICIAL_MODEL_DIR)
        if not args.skip_g2:
            g2_bundle = e2.RayMeshOpen3DProjector.build_scene_from_audit(field_audit)
    except Exception as exc:
        print(f"[Ablation] Warning: FieldCollisionAudit/G2 unavailable ({exc}), continuing with G0 only", flush=True)

    results: List[Dict[str, Any]] = []
    for v in variants:
        results.append(
            run_variant(
                v,
                args.out_dir,
                field_audit=field_audit,
                g2_bundle=g2_bundle,
                timing_trace=args.timing_trace,
                identity_overlay_yaml=args.identity_overlay_yaml,
            )
        )

    armor_iso_checks: Dict[str, Any] = {}
    if args.suite == "armor_isolation":
        by_id = {r["variant_id"]: args.out_dir / r["variant_id"] / "run" for r in results}
        chain_rules = [
            ("SF_ISO_0_15deg_large", "SF_ISO_1_housing_small", {"armor_plate_size"}),
            ("SF_ISO_1_housing_small", "SF_ISO_2_mount_recess", {"armor_mount_xyz"}),
            ("SF_ISO_2_mount_recess", "SF_ISO_3_lightbar_small", {"armor_lightbar_size_and_offset"}),
            ("SF_ISO_3_lightbar_small", "SF_ISO_4_glyph_dotmatrix", {"armor_sticker_material", "armor_sticker_scale", "material_sha256"}),
        ]
        for a, b, allow in chain_rules:
            if a in by_id and b in by_id:
                armor_iso_checks[f"{a}__vs__{b}"] = verify_sdf_whitelist_diff(by_id[a], by_id[b], allowed_keys=allow, side="B")

    report = {
        "schema": "uprising.radar.stage4_ablation.v1",
        "v3_schema": "uprising.radar.stage4_ablation.v3",
        "suite": args.suite,
        "seed": DEFAULT_SEED,
        "is_sim_only": True,
        "generated_at_epoch_s": round(time.time(), 3),
        "model_weights": {
            "car": MODEL_WEIGHT_REL_PATHS["car_xml"],
            "armor": MODEL_WEIGHT_REL_PATHS["armor_xml"],
        },
        "model_weights_sha256": compute_model_weight_hashes(),
        "sdf_diffs": compute_sdf_diffs(results),
        "armor_isolation_whitelist_checks": armor_iso_checks,
        "variants": results,
    }
    out_json = args.out_dir / "ablation_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Ablation] Wrote report: {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
