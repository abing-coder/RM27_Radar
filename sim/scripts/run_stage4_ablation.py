#!/usr/bin/env python3
"""Stage 4 single-factor V0-V6 visual realism ablation, targeted re-tests & G0/G1/G2 runner.

Runs isolated headless Gazebo + C++ radar_vision_cpp experiments with identical
OpenVINO weights, thresholds, routes, and seed, strictly separating vision/eval
metrics from GT labeling.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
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

SIM_RADAR_SH = REPO_ROOT / "scripts" / "sim_radar.sh"
DEFAULT_OUT_DIR = Path.home() / ".gemini/antigravity/brain/e5bdb089-7557-4fba-a15c-fe723cc02851/scratch/stage4_realism_logs/p4_ablation"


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
        ("V5_basic_s98cam", "Single-factor: RM27 S98 3.2m camera + pedestal/railing occlusion", "B", "rules_2027_8car", "basic", "rm27_s98", "legacy", True, 20.0, 22, 5.5, 48.0),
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


def _count_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as fh:
        return sum(1 for ln in fh if ln.strip())


def _sample_proc_resources(run_tag: str) -> Dict[str, float]:
    """Sample CPU% and RSS MB for gzserver & radar_vision_cpp belonging to run_tag."""
    res = {"gz_cpu_pct": 0.0, "gz_rss_mb": 0.0, "cpp_cpu_pct": 0.0, "cpp_rss_mb": 0.0}
    try:
        out = subprocess.check_output(["ps", "-eo", "pcpu,rss,args"], text=True, timeout=3.0)
    except Exception:
        return res
    for ln in out.splitlines()[1:]:
        parts = ln.strip().split(None, 2)
        if len(parts) < 3:
            continue
        pcpu_s, rss_s, args = parts
        if run_tag not in args and "gzserver" not in args:
            continue
        try:
            pcpu = float(pcpu_s)
            rss_mb = float(rss_s) / 1024.0
        except ValueError:
            continue
        if "radar_vision_cpp" in args and run_tag in args:
            res["cpp_cpu_pct"] += pcpu
            res["cpp_rss_mb"] += rss_mb
        elif "gzserver" in args and run_tag in args:
            res["gz_cpu_pct"] += pcpu
            res["gz_rss_mb"] += rss_mb
    return res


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


def _parse_runtime_log(log_path: Path, gt_path: Path, diag_path: Path, res_samples: List[Dict[str, float]], active_wall_s: float) -> Dict[str, Any]:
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
    eval_fps = None
    m_ev = re.findall(r"eval_fps=([\d.]+)", text)
    if m_ev:
        eval_fps = float(m_ev[-1])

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
        cam_fps_est = round((len(uniq_cam) - 1) / ((uniq_cam[-1] - uniq_cam[0]) / 1e9), 2)

    rtf = round(sim_span_s / active_wall_s, 3) if (sim_span_s is not None and active_wall_s > 0.5) else None
    def _avg(key: str) -> Optional[float]:
        vals = [s[key] for s in res_samples if s[key] > 0.0]
        return round(sum(vals) / len(vals), 2) if vals else None

    return {
        "rtf_estimate": rtf,
        "sim_span_s": round(sim_span_s, 3) if sim_span_s is not None else None,
        "active_wall_s": round(active_wall_s, 3),
        "cam_rx_fps": rx_fps,
        "cam_unique_fps_sim": cam_fps_est,
        "eval_fps": eval_fps,
        "cpp_inference_fps": cpp_fps,
        "openvino_devices": ov_devices,
        "gpu_used": bool(ov_devices and "GPU" in ov_devices),
        "gzserver_cpu_pct_avg": _avg("gz_cpu_pct"),
        "gzserver_rss_mb_avg": _avg("gz_rss_mb"),
        "cpp_cpu_pct_avg": _avg("cpp_cpu_pct"),
        "cpp_rss_mb_avg": _avg("cpp_rss_mb"),
        "resource_samples": len(res_samples),
    }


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
    cal_dir = vdir / "run" / "worlds"
    if not (cal_dir / f"arrays_sim_{'blue' if variant.side == 'B' else 'red'}.npy").is_file():
        cal_dir = REPO_ROOT / "sim" / "calibration"
    side_key = "blue" if variant.side == "B" else "red"
    h_arr = np.load(str(cal_dir / f"arrays_sim_{side_key}.npy"))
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
    }


def run_variant(
    variant: AblationVariant,
    out_dir: Path,
    *,
    field_audit: Optional[Any] = None,
    g2_bundle: Optional[Any] = None,
) -> Dict[str, Any]:
    vdir = out_dir / variant.variant_id
    if vdir.exists():
        for fn in ("eval.jsonl", "eval.gt.jsonl", "eval.drops.jsonl", "sim_radar.log"):
            p = vdir / fn
            if p.exists():
                p.unlink()
    vdir.mkdir(parents=True, exist_ok=True)
    eval_path = vdir / "eval.jsonl"
    gt_path = vdir / "eval.gt.jsonl"
    drop_path = vdir / "eval.drops.jsonl"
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
    if variant.freeze:
        cmd.append("--freeze")

    print(f"[Ablation] Starting {variant.variant_id} (side={variant.side} robot={variant.robot_profile} cam={variant.camera_profile} light={variant.lighting_profile} freeze={variant.freeze})...", flush=True)
    t0 = time.monotonic()
    first_eval_t: Optional[float] = None
    last_sample_t = 0.0
    res_samples: List[Dict[str, float]] = []

    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                now = time.monotonic()
                n_eval = _count_lines(eval_path)
                if n_eval > 0 and first_eval_t is None:
                    first_eval_t = now
                if first_eval_t is not None and (now - last_sample_t) >= 1.0:
                    res_samples.append(_sample_proc_resources(run_tag))
                    last_sample_t = now
                if n_eval >= variant.min_eval_frames and first_eval_t is not None and (now - first_eval_t) >= variant.active_hold_s:
                    break
                if proc.poll() is not None:
                    break
                if (now - t0) >= variant.max_wall_s:
                    break
                time.sleep(0.5)
        finally:
            _stop_process_group(proc)

    active_wall_s = (time.monotonic() - first_eval_t) if first_eval_t is not None else (time.monotonic() - t0)
    png_path = vdir / "camera_full.png"
    _save_lossless_png_from_diag(diag_dir, png_path, pick="mid")

    res = evaluate_variant_files(variant, vdir, field_audit=field_audit, g2_bundle=g2_bundle)
    res["runtime"] = _parse_runtime_log(log_path, gt_path, diag_dir / "diag_frames.jsonl", res_samples, active_wall_s)
    res["screenshot_png"] = str(png_path) if png_path.is_file() else None
    (vdir / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    ev = res["eval_e2e"]
    di = res["detection_and_identity"]
    rt = res["runtime"]
    print(
        f"[Ablation] Done {variant.variant_id}: frames={ev['frames']} car_rec={di['car_recall']} "
        f"armor_rec={di['armor_recall']} id_acc={di['id_accuracy']} cov={ev['coverage']} "
        f"mean={ev['mean_cm']}cm p95={ev['p95_cm']}cm rtf={rt['rtf_estimate']} fps={rt['cpp_inference_fps']}",
        flush=True,
    )
    return res


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run Stage 4 V0-V6 single-factor visual realism ablation")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--only", nargs="*", default=None, help="Run subset of variant IDs")
    ap.add_argument("--skip-g2", action="store_true", help="Skip Open3D BVH G2 projector comparison")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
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
        results.append(run_variant(v, args.out_dir, field_audit=field_audit, g2_bundle=g2_bundle))

    report = {
        "schema": "uprising.radar.stage4_ablation.v1",
        "is_sim_only": True,
        "generated_at_epoch_s": round(time.time(), 3),
        "model_weights": {
            "car": "models/car_openvino_model/car.xml",
            "armor": "models/armor_batch_openvino_model/armor_batch.xml",
        },
        "variants": results,
    }
    out_json = args.out_dir / "ablation_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Ablation] Wrote report: {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
