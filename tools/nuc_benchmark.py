"""Offline OpenVINO / NUC 225H benchmark & paired scheduling selector.

Supports two explicit modes without modifying controlled YAMLs:
- screen (default): single-run quick screening; NEVER writes a formal
  recommended_overlay.yaml (writes screen_candidate.yaml tagged screen_only).
- paired: alternating AB/BA repeated paired comparison (warmup + steady-state
  measurement) with provenance hashes, device/pool/timeline checks, deferred
  compare_replay_outputs.py verification, and two-stage layout vs cross-frame
  decision logic.

Unavailable GPU/NPU devices are always tested with --strict-device and reported
as unavailable (never substituted with CPU).
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import compare_replay_outputs as cmp_replay  # noqa: E402
import launch_policy  # noqa: E402


RECOMMENDATION_SCHEMA = "rm27.openvino_recommendation.v1"
DEFAULT_MANDATORY_LAYOUTS = ("CPU+CPU", "GPU+CPU", "GPU+NPU")
OPTIONAL_DEVICE_LAYOUTS = ("GPU+GPU", "CPU+NPU", "NPU+GPU")
ROLLBACK_CMD = (
    "./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml "
    "--schedule serial --car-device CPU --armor-device CPU"
)
NUC_RETEST_CMD = (
    "python3 tools/nuc_benchmark.py --mode paired --video raw/ultra2025_radar_data/ultra2025_match.mp4 "
    "--start-frame 1500 --warmup-frames 20 --frames 150 --repeats 3 --pool-size 16 "
    "--layouts CPU+CPU,GPU+CPU,GPU+NPU "
    + ("--deploy-config configs/competition.yaml " if (ROOT / "configs/competition.yaml").is_file() else "")
    + "--cpp-bin ./cpp/build/radar_vision_cpp --out-dir .runtime/nuc_bench_225h"
)
FLOAT_EPS = 1e-9


# Keep backward-compatible entries plus matched serial counterparts for every pipeline case.
CASES = [
    ("cpu_cpu_serial_p16", "CPU", "CPU", "serial", 16, False, False),
    ("cpu_cpu_pipeline_p16", "CPU", "CPU", "pipeline", 16, False, False),
    ("cpu_cpu_serial_p4", "CPU", "CPU", "serial", 4, False, False),
    ("cpu_cpu_pipeline_p4", "CPU", "CPU", "pipeline", 4, False, False),
    ("cpu_cpu_serial_p1", "CPU", "CPU", "serial", 1, False, False),
    ("cpu_cpu_pipeline_p1", "CPU", "CPU", "pipeline", 1, False, False),
    ("cpu_cpu_pipeline_p16_rec", "CPU", "CPU", "pipeline", 16, True, False),
    ("gpu_cpu_serial_strict", "GPU", "CPU", "serial", 16, False, True),
    ("gpu_cpu_pipeline_strict", "GPU", "CPU", "pipeline", 16, False, True),
    ("gpu_npu_serial_strict", "GPU", "NPU", "serial", 16, False, True),
    ("gpu_npu_pipeline_strict", "GPU", "NPU", "pipeline", 16, False, True),
    ("gpu_gpu_serial_strict", "GPU", "GPU", "serial", 8, False, True),
    ("gpu_gpu_strict", "GPU", "GPU", "pipeline", 8, False, True),
    ("npu_gpu_serial_strict", "NPU", "GPU", "serial", 8, False, True),
    ("npu_gpu_strict", "NPU", "GPU", "pipeline", 8, False, True),
    ("cpu_npu_serial_strict", "CPU", "NPU", "serial", 8, False, True),
    ("cpu_npu_strict", "CPU", "NPU", "pipeline", 8, False, True),
]


@dataclass(frozen=True)
class SelectionThresholds:
    """Configurable engineering gates (NOT competition rules)."""
    min_repeats: int = 3
    min_measure_frames: int = 150
    min_p95_improve_pct: float = 10.0
    max_fps_drop_pct: float = 5.0
    max_single_repeat_regress_pct: float = 10.0

    def validate(self) -> None:
        if type(self.min_repeats) is not int or self.min_repeats < 1:
            raise ValueError("min_repeats must be a positive integer")
        if type(self.min_measure_frames) is not int or self.min_measure_frames < 1:
            raise ValueError("min_measure_frames must be a positive integer")
        for name, upper in (
            ("min_p95_improve_pct", 100.0),
            ("max_fps_drop_pct", 100.0),
            ("max_single_repeat_regress_pct", 1000.0),
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite number")
            if val < 0.0 or val >= upper:
                raise ValueError(f"{name} must be in [0, {upper})")


def _is_finite_pos(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val)) and float(val) > FLOAT_EPS


def _is_finite_num(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val))


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _model_hashes(model_dir_or_xml: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"path": str(model_dir_or_xml), "xml_sha256": None, "bin_sha256": None}
    xml_path: Path | None = None
    if model_dir_or_xml.is_file() and model_dir_or_xml.suffix == ".xml":
        xml_path = model_dir_or_xml
    elif model_dir_or_xml.is_dir():
        xmls = sorted(model_dir_or_xml.glob("*.xml"))
        if xmls:
            xml_path = xmls[0]
    if xml_path is not None:
        out["xml_path"] = str(xml_path)
        out["xml_sha256"] = _sha256_file(xml_path)
        bin_path = xml_path.with_suffix(".bin")
        if bin_path.is_file():
            out["bin_path"] = str(bin_path)
            out["bin_sha256"] = _sha256_file(bin_path)
    return out


def _git_info() -> dict[str, str]:
    info = {"commit": "unknown", "branch": "unknown"}
    for key, args in (
        ("commit", ["git", "rev-parse", "HEAD"]),
        ("branch", ["git", "branch", "--show-current"]),
    ):
        try:
            proc = subprocess.run(args, cwd=str(ROOT), capture_output=True, text=True, timeout=3)
            if proc.returncode == 0 and proc.stdout.strip():
                info[key] = proc.stdout.strip()
        except Exception:
            pass
    return info


def _video_frame_count(path: Path) -> int | None:
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            return None
        cnt = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        return cnt if cnt > 0 else None
    except Exception:
        return None


def _percentile(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    idx = max(0, min(len(s) - 1, math.ceil(q * len(s)) - 1))
    return round(s[idx], 3)


def repeat_execution_order(repeat_idx: int) -> tuple[str, str]:
    """Alternating AB/BA order to balance warm-cache and thermal drift."""
    return ("serial", "pipeline") if repeat_idx % 2 == 0 else ("pipeline", "serial")


def _verified_device(manifest: dict[str, Any], model: str, expected: str) -> bool:
    report = manifest.get(model + "_compile_report", {})
    execution = str(report.get("execution_devices") or "").strip()
    if manifest.get("strict_device") and report.get("fallback_steps"):
        return False
    return bool(
        report.get("compiled_ok")
        and manifest.get("resolved_" + model + "_device") == expected
        and execution.split(".")[0] == expected
        and "," not in execution
    )


def _check_pool_integrity(manifest: dict[str, Any], requested_pool: int) -> tuple[bool, int | None]:
    eff = manifest.get("effective_armor_pool_size")
    if eff is None:
        eff = (manifest.get("armor_compile_report") or {}).get("effective_pool_size")
    if type(eff) is not int or eff <= 0:
        return True, None
    if requested_pool > 0 and eff != requested_pool:
        return True, eff
    return False, eff


def _row_is_eligible(row: dict[str, Any]) -> bool:
    if row.get("status") != "ok":
        return False
    if not row.get("validated") or not row.get("parity_ok"):
        return False
    if row.get("record_overlay") or row.get("record_raw"):
        return False
    if row.get("pool_clamped") or row.get("device_fallback"):
        return False
    if not _is_finite_pos(row.get("e2e_wall_ms_p95")):
        return False
    if not _is_finite_pos(row.get("wall_fps")):
        return False
    if "steady_fps" in row and row["steady_fps"] is not None and not _is_finite_pos(row["steady_fps"]):
        return False
    if "steady_fps" in row and row["steady_fps"] is None:
        return False
    if "e2e_wall_ms_p99" in row and row["e2e_wall_ms_p99"] is not None and not _is_finite_pos(row["e2e_wall_ms_p99"]):
        return False
    return True


def _pair_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("car_device"),
        row.get("armor_device"),
        row.get("pool_size"),
        bool(row.get("strict_device", False)),
        bool(row.get("record_overlay", False)),
        bool(row.get("record_raw", False)),
    )


def choose_best(rows: list[dict[str, Any]], *, thresholds: SelectionThresholds | None = None) -> dict[str, Any] | None:
    """Single-run screening selector (strictly rejects bad/unpaired/sub-threshold candidates)."""
    th = thresholds or SelectionThresholds()
    th.validate()
    eligible = [r for r in rows if _row_is_eligible(r)]
    if not eligible:
        return None

    serial_by_key: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in eligible:
        if r.get("schedule", "serial") == "serial":
            k = _pair_key(r)
            prev = serial_by_key.get(k)
            if prev is None or (r["e2e_wall_ms_p95"], -r["wall_fps"]) < (prev["e2e_wall_ms_p95"], -prev["wall_fps"]):
                serial_by_key[k] = r

    finalists: list[dict[str, Any]] = list(serial_by_key.values())
    for r in eligible:
        if r.get("schedule", "serial") != "pipeline":
            continue
        partner = serial_by_key.get(_pair_key(r))
        if partner is None:
            continue
        s_p95 = float(partner["e2e_wall_ms_p95"])
        p_p95 = float(r["e2e_wall_ms_p95"])
        s_fps = float(partner["steady_fps"] if partner.get("steady_fps") is not None else partner["wall_fps"])
        p_fps = float(r["steady_fps"] if r.get("steady_fps") is not None else r["wall_fps"])
        p95_improve_pct = (s_p95 - p_p95) / s_p95 * 100.0
        fps_drop_pct = (s_fps - p_fps) / s_fps * 100.0
        if (
            p95_improve_pct + FLOAT_EPS >= th.min_p95_improve_pct
            and fps_drop_pct <= th.max_fps_drop_pct + FLOAT_EPS
        ):
            finalists.append(r)

    if not finalists:
        return None

    def _sort_key(r: dict[str, Any]) -> tuple[float, float, int]:
        fps_val = float(r["steady_fps"] if r.get("steady_fps") is not None else r["wall_fps"])
        sched_pen = 0 if r.get("schedule", "serial") == "serial" else 1
        return (float(r["e2e_wall_ms_p95"]), -fps_val, sched_pen)

    return min(finalists, key=_sort_key)


def _formal_series(pairs, layout, schedule):
    """Keep rounds intact. A filtered list could pair unrelated AB/BA runs."""
    rows = []
    for idx, pair in enumerate(pairs):
        row = pair.get(schedule)
        if not row or not _row_is_eligible(row):
            return []
        if (pair.get("repeat") != idx or pair.get("order") != ("AB" if idx % 2 == 0 else "BA")
                or row.get("repeat", idx) != idx or row.get("order", pair["order"]) != pair["order"]
                or row.get("schedule") != schedule
                or f"{row.get('car_device')}+{row.get('armor_device')}" != layout):
            return []
        pool = row.get("effective_pool_size")
        if (type(pool) is not int or pool <= 0 or row.get("pool_size") not in (0, pool)
                or row.get("requested_pool_size") != row.get("pool_size")
                or not _is_finite_pos(row.get("steady_fps"))
                or not _is_finite_pos(row.get("e2e_wall_ms_p99"))):
            return []
        if rows and (_pair_key(row) != _pair_key(rows[0]) or pool != rows[0]["effective_pool_size"]):
            return []
        rows.append(row)
    return rows


def _compare_paired_series(
    cand_rows: list[dict[str, Any]],
    ref_rows: list[dict[str, Any]],
    th: SelectionThresholds,
) -> dict[str, Any]:
    reasons: list[str] = []
    if len(cand_rows) != len(ref_rows) or len(cand_rows) < th.min_repeats:
        return {
            "accepted": False,
            "status": "insufficient_samples",
            "pairs": min(len(cand_rows), len(ref_rows)),
            "reasons": [f"insufficient_repeats:{min(len(cand_rows), len(ref_rows))}<{th.min_repeats}"],
            "per_repeat": [],
        }
    per_repeat: list[dict[str, Any]] = []
    p95_improves: list[float] = []
    fps_drops: list[float] = []
    max_p95_reg = -math.inf
    max_p99_reg = -math.inf
    for idx, (c, r) in enumerate(zip(cand_rows, ref_rows)):
        if not _row_is_eligible(r):
            reasons.append(f"r{idx}:invalid_reference")
            continue
        if not _row_is_eligible(c):
            reasons.append(f"r{idx}:invalid_candidate")
            continue
        s_p95 = float(r["e2e_wall_ms_p95"])
        c_p95 = float(c["e2e_wall_ms_p95"])
        if (c["pool_size"] != r["pool_size"] or c["effective_pool_size"] != r["effective_pool_size"]
                or (c["schedule"] != r["schedule"] and
                    (c["car_device"], c["armor_device"]) == (r["car_device"], r["armor_device"])
                    and _pair_key(c) != _pair_key(r))):
            reasons.append(f"r{idx}:incompatible_conditions")
            continue
        s_p99, c_p99 = float(r["e2e_wall_ms_p99"]), float(c["e2e_wall_ms_p99"])
        s_fps, c_fps = float(r["steady_fps"]), float(c["steady_fps"])
        if not all(_is_finite_pos(v) for v in (s_p95, c_p95, s_p99, c_p99, s_fps, c_fps)):
            reasons.append(f"r{idx}:non_positive_or_non_finite_metric")
            continue
        p95_imp = (s_p95 - c_p95) / s_p95 * 100.0
        p95_reg = -p95_imp
        p99_reg = (c_p99 - s_p99) / s_p99 * 100.0
        fps_drop = (s_fps - c_fps) / s_fps * 100.0
        p95_improves.append(p95_imp)
        fps_drops.append(fps_drop)
        max_p95_reg = max(max_p95_reg, p95_reg)
        max_p99_reg = max(max_p99_reg, p99_reg)
        per_repeat.append({
            "repeat": idx,
            "ref_p95_ms": round(s_p95, 3),
            "cand_p95_ms": round(c_p95, 3),
            "p95_improve_pct": round(p95_imp, 3),
            "p95_regress_pct": round(p95_reg, 3),
            "ref_p99_ms": round(s_p99, 3),
            "cand_p99_ms": round(c_p99, 3),
            "p99_regress_pct": round(p99_reg, 3),
            "ref_steady_fps": round(s_fps, 3),
            "cand_steady_fps": round(c_fps, 3),
            "fps_drop_pct": round(fps_drop, 3),
        })
        if p95_reg > th.max_single_repeat_regress_pct + FLOAT_EPS:
            reasons.append(f"r{idx}:p95_regress={p95_reg:.2f}%>{th.max_single_repeat_regress_pct:.2f}%")
        if p99_reg > th.max_single_repeat_regress_pct + FLOAT_EPS:
            reasons.append(f"r{idx}:p99_regress={p99_reg:.2f}%>{th.max_single_repeat_regress_pct:.2f}%")

    if len(per_repeat) < len(cand_rows):
        return {
            "accepted": False,
            "status": "invalid_repeat",
            "pairs": len(per_repeat),
            "reasons": reasons,
            "per_repeat": per_repeat,
        }

    med_p95_imp = statistics.median(p95_improves)
    med_fps_drop = statistics.median(fps_drops)
    if med_p95_imp + FLOAT_EPS < th.min_p95_improve_pct:
        reasons.append(f"median_p95_improve={med_p95_imp:.2f}%<{th.min_p95_improve_pct:.2f}%")
    if med_fps_drop > th.max_fps_drop_pct + FLOAT_EPS:
        reasons.append(f"median_fps_drop={med_fps_drop:.2f}%>{th.max_fps_drop_pct:.2f}%")
    accepted = not reasons
    return {
        "accepted": accepted,
        "status": "accepted" if accepted else "rejected",
        "pairs": len(per_repeat),
        "median_p95_improve_pct": round(med_p95_imp, 3),
        "median_fps_drop_pct": round(med_fps_drop, 3),
        "max_p95_regress_pct": round(max_p95_reg, 3),
        "max_p99_regress_pct": round(max_p99_reg, 3),
        "reasons": reasons,
        "per_repeat": per_repeat,
    }


def evaluate_paired_selection(
    repeats_by_layout: dict[str, list[dict[str, Any]]],
    *,
    baseline_layout: str = "CPU+CPU",
    deploy_layout: str | None = None,
    thresholds: SelectionThresholds | None = None,
) -> dict[str, Any]:
    """Two-stage paired selection:
    Stage 1: compare device layouts in serial mode against baseline_layout.
    Stage 2: compare winning layout's pipeline mode against same-layout serial.
    """
    th = thresholds or SelectionThresholds()
    th.validate()
    rejection_reasons: dict[str, list[str]] = {}
    comparisons: dict[str, Any] = {}

    base_pairs = repeats_by_layout.get(baseline_layout) or []
    valid_base_serial = _formal_series(base_pairs, baseline_layout, "serial")
    if not valid_base_serial:
        return {
            "status": "no_valid_baseline",
            "selected_layout": baseline_layout,
            "selected_schedule": "serial",
            "deployment_baseline_verified": False,
            "recommend_overwrite_deploy": False,
            "auto_apply": False,
            "thresholds": asdict(th),
            "comparisons": comparisons,
            "rejection_reasons": {baseline_layout: ["no_valid_baseline_serial"]},
        }
    if len(valid_base_serial) < th.min_repeats:
        return {
            "status": "insufficient_samples",
            "selected_layout": baseline_layout,
            "selected_schedule": "serial",
            "deployment_baseline_verified": False,
            "recommend_overwrite_deploy": False,
            "auto_apply": False,
            "thresholds": asdict(th),
            "comparisons": comparisons,
            "rejection_reasons": {baseline_layout: [f"insufficient_repeats:{len(valid_base_serial)}<{th.min_repeats}"]},
        }

    # Stage 1: device layout comparison in serial mode.
    selected_layout = baseline_layout
    best_layout_med_p95 = statistics.median([float(r["e2e_wall_ms_p95"]) for r in valid_base_serial])
    valid_serial_by_layout: dict[str, list[dict[str, Any]]] = {baseline_layout: valid_base_serial}

    for layout, pairs in repeats_by_layout.items():
        if layout == baseline_layout:
            continue
        ser_rows = _formal_series(pairs, layout, "serial")
        if not ser_rows:
            rejection_reasons[f"{layout}_serial"] = ["missing_or_invalid_serial_repeats"]
            continue
        if len(ser_rows) == len(valid_base_serial):
            valid_serial_by_layout[layout] = ser_rows
        cmp_res = _compare_paired_series(ser_rows, valid_base_serial, th)
        comparisons[f"{layout}_serial_vs_{baseline_layout}_serial"] = cmp_res
        if cmp_res["accepted"]:
            cand_med_p95 = statistics.median([float(r["e2e_wall_ms_p95"]) for r in ser_rows])
            if cand_med_p95 < best_layout_med_p95:
                best_layout_med_p95 = cand_med_p95
                selected_layout = layout
        else:
            rejection_reasons[f"{layout}_serial"] = cmp_res["reasons"]

    # Stage 2: cross-frame pipeline vs same-layout serial.
    win_pairs = repeats_by_layout.get(selected_layout) or []
    win_serial = valid_serial_by_layout[selected_layout]
    win_pipe = _formal_series(win_pairs, selected_layout, "pipeline")
    selected_schedule = "serial"
    if win_pipe:
        pipe_cmp = _compare_paired_series(win_pipe, win_serial, th)
        comparisons[f"{selected_layout}_pipeline_vs_{selected_layout}_serial"] = pipe_cmp
        if pipe_cmp["accepted"]:
            selected_schedule = "pipeline"
        else:
            rejection_reasons[f"{selected_layout}_pipeline"] = pipe_cmp["reasons"]
    else:
        rejection_reasons[f"{selected_layout}_pipeline"] = ["missing_or_invalid_pipeline_repeats"]

    deploy_verified = bool(
        deploy_layout
        and deploy_layout in valid_serial_by_layout
        and len(valid_serial_by_layout[deploy_layout]) >= th.min_repeats
    )
    recommend_overwrite_deploy = False
    if deploy_layout is not None:
        if not deploy_verified:
            rejection_reasons["deploy_baseline"] = [f"deploy_layout_unverified:{deploy_layout}"]
            recommend_overwrite_deploy = False
        elif selected_layout == deploy_layout and selected_schedule == "serial":
            recommend_overwrite_deploy = False
        else:
            # Verify candidate against deployment baseline serial too.
            deploy_ref = valid_serial_by_layout[deploy_layout]
            cand_series = win_pipe if selected_schedule == "pipeline" else win_serial
            dep_cmp = _compare_paired_series(cand_series, deploy_ref, th)
            comparisons[f"{selected_layout}_{selected_schedule}_vs_deploy_{deploy_layout}_serial"] = dep_cmp
            recommend_overwrite_deploy = bool(dep_cmp["accepted"])

    return {
        "status": "validated",
        "selected_layout": selected_layout,
        "selected_schedule": selected_schedule,
        "deployment_layout": deploy_layout,
        "deployment_baseline_verified": deploy_verified,
        "recommend_overwrite_deploy": recommend_overwrite_deploy,
        "auto_apply": False,
        "thresholds": asdict(th),
        "comparisons": comparisons,
        "rejection_reasons": rejection_reasons,
    }


def load_recommendation_overlay(path: Path) -> dict[str, Any]:
    """Load a formal paired recommendation YAML; reject screen_only or legacy stale files."""
    if not path.is_file():
        raise FileNotFoundError(f"Recommendation overlay not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Invalid recommendation YAML root")
    if data.get("schema") != RECOMMENDATION_SCHEMA:
        raise ValueError(f"Missing or incompatible recommendation schema: {data.get('schema')!r}")
    kind = data.get("recommendation_kind")
    if kind != "paired_validated":
        raise ValueError(f"Refusing non-formal recommendation_kind={kind!r} (screen_only cannot be deployed)")
    if data.get("auto_apply") is not False:
        raise ValueError("Recommendation overlay must explicitly set auto_apply: false")
    prov = data.get("provenance")
    if not isinstance(prov, dict) or not prov.get("git_commit") or not prov.get("video_sha256"):
        raise ValueError("Recommendation overlay missing required provenance fields")
    if not isinstance(data.get("inference"), dict):
        raise ValueError("Recommendation overlay missing inference section")
    return data


def _compare(reference: Path, diag: Path) -> dict[str, Any]:
    cp = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "compare_replay_outputs.py"),
         str(reference), str(diag), "--require-measured", "--json"],
        cwd=ROOT, capture_output=True, text=True,
    )
    if not cp.stdout.strip():
        return {"checked": False, "ok": False, "error": cp.stderr[-300:]}
    report = json.loads(cp.stdout)
    report.update(checked=True, exit_code=cp.returncode)
    report["ok"] = cp.returncode == 0 and report.get("ok") is True
    return report


def _run_probe(cpp_bin: Path, cfg_path: Path) -> dict[str, Any]:
    proc = subprocess.run(
        [str(cpp_bin), "--probe-devices", "--config", str(cfg_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return {"error": proc.stderr.strip(), "available_devices": []}
    return json.loads(proc.stdout)


def _summarize_frames(
    frames_path: Path,
    tl_path: Path,
    *,
    warmup_frames: int = 1,
    expected_total_frames: int | None = None,
) -> dict[str, Any]:
    frame_rows: list[dict[str, Any]] = []
    clock_domain_ok = True
    frames_seq_ok = True
    prev_fidx: int | None = None
    if frames_path.is_file():
        for line in frames_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            frame_rows.append(r)
            fidx = r.get("frame_idx")
            if isinstance(fidx, bool) or not isinstance(fidx, int):
                frames_seq_ok = False
            elif prev_fidx is not None and fidx <= prev_fidx:
                frames_seq_ok = False
            else:
                prev_fidx = fidx
            if r.get("clock_domain") == "sim_ros_clock":
                clock_domain_ok = False

    _, measured_slots = cmp_replay.count_sample_slots(frame_rows)

    steady_rows = frame_rows[warmup_frames:]
    _, steady_measured = cmp_replay.count_sample_slots(steady_rows)
    car_ms = [float(r.get("car_ms") or 0.0) for r in steady_rows]
    armor_ms = [float(r.get("armor_ms") or 0.0) for r in steady_rows]
    post_ms = [float(r.get("post_ms") or 0.0) for r in steady_rows]
    total_ms = [float(r.get("total_ms") or 0.0) for r in steady_rows]

    tl_entries: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    prev_key: tuple[int, int] | None = None
    valid = True
    tl_error = ""
    overlapped = 0
    inflight_peak = 0
    stamp_keys = (
        "capture_mono_ms", "car_start_mono_ms", "car_end_mono_ms",
        "stateful_start_mono_ms", "stateful_end_mono_ms", "publish_mono_ms",
    )
    if tl_path.is_file():
        for line in tl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            tl_entries.append(t)
            try:
                gen = t["stream_generation"]
                seq = t["seq"]
                if isinstance(gen, bool) or isinstance(seq, bool) or not isinstance(gen, int) or not isinstance(seq, int):
                    raise ValueError("non-int seq/gen")
                key = (gen, seq)
                stamps = []
                for k in stamp_keys:
                    v = t[k]
                    if not _is_finite_num(v):
                        raise ValueError(f"non-finite {k}")
                    stamps.append(float(v))
                e2e_v = t["e2e_wall_ms"]
                if not _is_finite_num(e2e_v) or float(e2e_v) < 0.0:
                    raise ValueError("invalid e2e_wall_ms")
            except (KeyError, ValueError, TypeError) as exc:
                valid = False
                tl_error = str(exc)
                continue
            if key in seen:
                valid = False
                tl_error = f"duplicate_seq:{key}"
            elif prev_key is not None and key <= prev_key:
                valid = False
                tl_error = f"out_of_order_seq:{key}<={prev_key}"
            seen.add(key)
            prev_key = key
            if stamps != sorted(stamps):
                valid = False
                tl_error = tl_error or f"non_monotonic_stamps:{key}"
            if abs((stamps[-1] - stamps[0]) - float(e2e_v)) >= 0.01:
                valid = False
                tl_error = tl_error or f"e2e_mismatch:{key}"
            if t.get("overlapped_with_prev"):
                overlapped += 1
            inflight_peak = max(inflight_peak, int(t.get("inflight_at_car_start") or 0))
    else:
        valid = False
        tl_error = "missing_timeline_file"

    if expected_total_frames is not None:
        if len(frame_rows) != expected_total_frames:
            frames_seq_ok = False
        if len(tl_entries) != expected_total_frames:
            valid = False
            tl_error = tl_error or f"missing_timeline_event:{len(tl_entries)}!={expected_total_frames}"

    # These are deterministic, single-generation video trials. Cross-check both
    # streams before dropping warmup rows, including continuity across the cut.
    if valid and len(tl_entries) == len(frame_rows) and tl_entries:
        first = tl_entries[0]
        start = frame_rows[0].get("start_frame", frame_rows[0].get("source_frame_idx"))
        if type(start) is not int:
            valid, tl_error = False, "missing_start_frame"
        else:
            for i, (frame, event) in enumerate(zip(frame_rows, tl_entries)):
                expected = {"seq": first["seq"] + i, "stream_generation": first["stream_generation"],
                            "source_frame_idx": start + i}
                if (frame.get("frame_idx") != i + 1 or frame.get("source_frame_idx") != start + i
                        or any(event.get(k) != v or frame.get(k, v) != v for k, v in expected.items())):
                    valid, tl_error = False, f"frame_timeline_mismatch:{i}"
                    break
                if i and any(event[k] < tl_entries[i-1][k] for k in stamp_keys):
                    valid, tl_error = False, f"cross_frame_time_reversal:{i}"
                    break
    elif len(tl_entries) != len(frame_rows):
        valid, tl_error = False, tl_error or "frame_timeline_length_mismatch"

    first_frame_e2e_ms: float | None = None
    warmup_window_ms: float | None = None
    steady_ages: list[float] = []
    steady_fps: float | None = None
    if tl_entries and valid:
        first_frame_e2e_ms = round(float(tl_entries[0]["publish_mono_ms"]) - float(tl_entries[0]["capture_mono_ms"]), 3)
        if warmup_frames >= 1 and len(tl_entries) >= warmup_frames:
            warmup_window_ms = round(
                float(tl_entries[warmup_frames - 1]["publish_mono_ms"]) - float(tl_entries[0]["capture_mono_ms"]), 3
            )
        steady_tl = tl_entries[warmup_frames:]
        steady_ages = [float(t["publish_mono_ms"]) - float(t["capture_mono_ms"]) for t in steady_tl]
        if steady_tl:
            if warmup_frames >= 1 and len(tl_entries) > warmup_frames:
                span_ms = float(steady_tl[-1]["publish_mono_ms"]) - float(tl_entries[warmup_frames - 1]["publish_mono_ms"])
            else:
                span_ms = float(steady_tl[-1]["publish_mono_ms"]) - float(steady_tl[0]["capture_mono_ms"])
            if span_ms > FLOAT_EPS:
                steady_fps = round(len(steady_tl) / (span_ms / 1000.0), 3)

    def _avg(xs: list[float]) -> float | None:
        return round(sum(xs) / len(xs), 3) if xs else None

    return {
        "total_frames_seen": len(frame_rows),
        "steady_frames": len(total_ms),
        "frames_seq_ok": frames_seq_ok,
        "clock_domain_ok": clock_domain_ok,
        "timeline_frames": len(tl_entries),
        "timeline_valid": bool(valid and steady_ages and frames_seq_ok),
        "timeline_error": tl_error,
        "measured_slots": measured_slots,
        "steady_measured_slots": steady_measured,
        "first_frame_e2e_ms": first_frame_e2e_ms,
        "warmup_window_ms": warmup_window_ms,
        "e2e_wall_ms_p50": _percentile(steady_ages, 0.50) if valid else None,
        "e2e_wall_ms_p95": _percentile(steady_ages, 0.95) if valid else None,
        "e2e_wall_ms_p99": _percentile(steady_ages, 0.99) if valid else None,
        "steady_fps": steady_fps if valid else None,
        "car_ms_avg": _avg(car_ms),
        "armor_ms_avg": _avg(armor_ms),
        "post_ms_avg": _avg(post_ms),
        "total_ms_avg": _avg(total_ms),
        "total_ms_p95": _percentile(total_ms, 0.95),
        "overlapped_frames": overlapped,
        "inflight_peak": inflight_peak,
    }


def _clean_trial_dir(sdir: Path) -> None:
    if sdir.exists():
        shutil.rmtree(sdir)
    sdir.mkdir(parents=True, exist_ok=True)


def _run_single_trial(
    *,
    name: str,
    sdir: Path,
    binary: Path,
    eff_cfg: Path,
    car_d: str,
    armor_d: str,
    sched: str,
    pool: int,
    rec_overlay: bool,
    rec_raw: bool,
    strict: bool,
    total_frames: int,
    warmup_frames: int,
    start_frame: int,
    avail: set[str],
    repeat_idx: int | None = None,
    order_tag: str | None = None,
) -> dict[str, Any]:
    _clean_trial_dir(sdir)
    row: dict[str, Any] = {
        "case": name,
        "repeat": repeat_idx,
        "order": order_tag,
        "car_device": car_d,
        "armor_device": armor_d,
        "schedule": sched,
        "pool_size": pool,
        "requested_pool_size": pool,
        "effective_pool_size": None,
        "pool_clamped": False,
        "device_fallback": False,
        "record_overlay": rec_overlay,
        "record_raw": rec_raw,
        "strict_device": strict,
        "status": "pending",
        "wall_s": None,
        "wall_fps": None,
        "steady_fps": None,
        "validated": False,
        "parity_ok": False,
        "note": "",
        "diag_path": str(sdir / "diag.jsonl"),
    }
    if strict and (car_d not in avail or armor_d not in avail):
        missing = [d for d in (car_d, armor_d) if d not in avail]
        row["status"] = "unavailable"
        row["note"] = f"device_unavailable:{','.join(sorted(set(missing)))}"
        return row

    tl_path = sdir / "timeline.jsonl"
    diag_path = sdir / "diag.jsonl"
    cmd = [
        str(binary),
        "--config", str(eff_cfg),
        "--headless",
        "--frames", str(total_frames),
        "--start-frame", str(start_frame),
        "--schedule", sched,
        "--car-device", car_d,
        "--armor-device", armor_d,
        "--armor-pool-size", str(pool),
        "--offline-deterministic",
        "--session-dir", str(sdir),
        "--diag-jsonl", str(diag_path),
        "--timeline-jsonl", str(tl_path),
    ]
    if strict:
        cmd.append("--strict-device")
    if rec_overlay:
        cmd.append("--record-overlay")
    if rec_raw:
        cmd.append("--record-raw")

    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        row.update(status="failed", note="timeout")
        return row
    wall = time.monotonic() - t0
    row["wall_s"] = round(wall, 3)
    row["exit_code"] = proc.returncode
    if proc.returncode != 0:
        err_txt = (proc.stderr or proc.stdout).strip()
        row["status"] = "unavailable" if ("device_unavailable" in err_txt) else "failed"
        row["note"] = err_txt.splitlines()[-1][:200] if err_txt else f"exit_{proc.returncode}"
        return row

    try:
        manifest = json.loads((sdir / "session_manifest.json").read_text(encoding="utf-8"))
        summary = _summarize_frames(
            sdir / "frames.jsonl",
            tl_path,
            warmup_frames=warmup_frames,
            expected_total_frames=total_frames,
        )
        row.update(summary)
        row["car_compile_ms"] = round(float((manifest.get("car_compile_report") or {}).get("compile_ms") or 0.0), 3)
        row["armor_compile_ms"] = round(float((manifest.get("armor_compile_report") or {}).get("compile_ms") or 0.0), 3)
        row["car_warmup_ms"] = round(float((manifest.get("car_compile_report") or {}).get("warmup_ms") or 0.0), 3)
        row["armor_warmup_ms"] = round(float((manifest.get("armor_compile_report") or {}).get("warmup_ms") or 0.0), 3)
        row["resolved_car_device"] = manifest.get("resolved_car_device")
        row["resolved_armor_device"] = manifest.get("resolved_armor_device")
        row["car_execution_devices"] = (manifest.get("car_compile_report") or {}).get("execution_devices")
        row["armor_execution_devices"] = (manifest.get("armor_compile_report") or {}).get("execution_devices")
        row["drops"] = manifest.get("drops")
        astats = manifest.get("async_stats") or {}
        row["runtime_errors"] = int(astats.get("runtime_errors") or 0)
        row["queue_waits"] = int(astats.get("queue_waits") or 0)
        row["queue_replacements"] = int(astats.get("queue_replacements") or 0)

        clamped, eff_pool = _check_pool_integrity(manifest, pool)
        row["pool_clamped"] = clamped
        row["effective_pool_size"] = eff_pool
        row["optimal_requests"] = (manifest.get("armor_compile_report") or {}).get("optimal_requests")
        car_ok = _verified_device(manifest, "car", car_d)
        armor_ok = _verified_device(manifest, "armor", armor_d)
        row["device_fallback"] = not (car_ok and armor_ok)
        row["wall_fps"] = round(total_frames / wall, 2) if wall > 0 else None

        expected_steady = max(0, total_frames - warmup_frames)
        row["validated"] = bool(
            row["timeline_valid"]
            and row["clock_domain_ok"]
            and row["timeline_frames"] == total_frames
            and row["steady_frames"] == expected_steady
            and manifest.get("frames_processed") == total_frames
            and manifest.get("drops") == 0
            and row["runtime_errors"] == 0
            and manifest.get("schedule_mode") == sched
            and manifest.get("strict_device") is strict
            and manifest.get("record_raw") is rec_raw
            and manifest.get("record_overlay") is rec_overlay
            and manifest.get("requested_armor_pool_size") == pool
            and not clamped
            and car_ok
            and armor_ok
            and row["steady_measured_slots"] > 0
        )
        if not row["validated"]:
            reasons = []
            if (manifest.get("strict_device") is not strict or manifest.get("record_raw") is not rec_raw
                    or manifest.get("record_overlay") is not rec_overlay
                    or manifest.get("requested_armor_pool_size") != pool):
                reasons.append("session_options_mismatch")
            if clamped:
                reasons.append(f"pool_clamped:{eff_pool}!={pool}")
            if not (car_ok and armor_ok):
                reasons.append("device_mismatch_or_fallback")
            if not row["clock_domain_ok"]:
                reasons.append("clock_domain_invalid")
            if not row["timeline_valid"]:
                reasons.append(row["timeline_error"] or "timeline_invalid")
            if row["steady_measured_slots"] <= 0:
                reasons.append("no_steady_measured_slots")
            if manifest.get("drops") != 0:
                reasons.append(f"drops={manifest.get('drops')}")
            if row["runtime_errors"] != 0:
                reasons.append(f"runtime_errors={row['runtime_errors']}")
            row["status"] = "rejected"
            row["note"] = ";".join(reasons) or "invalid_session"
        else:
            row["status"] = "validated_pending_parity"
    except (OSError, ValueError, KeyError, TypeError) as error:
        row.update(status="failed", note=str(error)[:200])
    return row


def _apply_parity(row: dict[str, Any], ref_diag: Path | None, expected_frames: int, *, label: str = "cpu_ref") -> dict[str, Any]:
    if row["status"] not in ("validated_pending_parity", "ok"):
        return {"checked": False, "ok": False}
    if ref_diag is None or not ref_diag.is_file():
        row["parity_ok"] = False
        row["status"] = "rejected"
        row["note"] = f"missing_{label}"
        return {"checked": False, "ok": False, "status": f"missing_{label}"}
    report = _compare(ref_diag, Path(row["diag_path"]))
    ok = (
        report.get("ok") is True
        and report.get("frames_a") == expected_frames
        and report.get("frames_b") == expected_frames
    )
    row["parity_ok"] = bool(row.get("parity_ok", True) and ok) if label != "cpu_ref" else ok
    if ok:
        if row["status"] == "validated_pending_parity":
            row["status"] = "ok"
    else:
        row["status"] = "rejected"
        row["note"] = f"{label}_{report.get('status', 'PARITY_FAIL')}"
    return report


def _parse_layouts(raw: str | None, avail: set[str]) -> list[str]:
    if raw:
        items = [x.strip().upper() for x in raw.split(",") if x.strip()]
        for item in items:
            parts = item.split("+")
            if len(parts) != 2 or any(d not in {"CPU", "GPU", "NPU"} for d in parts):
                raise ValueError(f"Invalid layout '{item}' (expected CAR+ARMOR, e.g. GPU+NPU)")
        return list(dict.fromkeys(["CPU+CPU", *items]))
    layouts = list(DEFAULT_MANDATORY_LAYOUTS)
    for opt in OPTIONAL_DEVICE_LAYOUTS:
        c, a = opt.split("+")
        if c in avail and a in avail and opt not in layouts:
            layouts.append(opt)
    return layouts


def _parse_deploy_layout(deploy_cfg_path: Path | None) -> str | None:
    if deploy_cfg_path is None:
        return None
    data = yaml.safe_load(deploy_cfg_path.read_text(encoding="utf-8")) or {}
    inf = data.get("inference") or {}
    if not isinstance(inf, dict) or not any(k in inf for k in ("openvino_device", "car_openvino_device", "armor_openvino_device")):
        raise ValueError("Deployment YAML must specify OpenVINO devices")
    base = str(inf.get("openvino_device") or "CPU").strip().upper()
    car = str(inf.get("car_openvino_device") or base).strip().upper()
    armor = str(inf.get("armor_openvino_device") or base).strip().upper()
    return f"{car}+{armor}"


def _deployment_conditions_match(inference, rounds):
    """A fixed-pool trial may differ from a deployment using device defaults."""
    if not rounds or inference.get("schedule_mode", "serial") != "serial":
        return False
    requested = inference.get("armor_pool_size", 0)
    if type(requested) is not int or not 0 <= requested <= 32:
        return False
    for pair in rounds:
        row = pair.get("serial") or {}
        expected = requested
        if not requested:
            optimal = row.get("optimal_requests")
            if type(optimal) is not int or optimal <= 0:
                return False
            expected = min(16, optimal)  # See the automatic pool limit in openvino_detector.cpp
        if row.get("effective_pool_size") != expected:
            return False
    return True


def _prepare_effective_config(
    out_dir: Path,
    base_config: Path | None,
    video: Path | None,
    start_frame: int,
) -> tuple[Path, Path, dict[str, Any]]:
    cfg_src = base_config or launch_policy.default_offline_config_path(ROOT)
    base_cfg = yaml.safe_load(cfg_src.read_text(encoding="utf-8"))
    video_path = str((base_cfg.get("global") or {}).get("test", {}).get("video_path") or "")
    if video is not None:
        video_path = str(video.resolve())
    if not video_path:
        fallback_vid = ROOT / "raw" / "ultra2025_radar_data" / "ultra2025_match.mp4"
        if fallback_vid.is_file():
            video_path = "raw/ultra2025_radar_data/ultra2025_match.mp4"
    v_abs = Path(video_path) if Path(video_path).is_absolute() else (ROOT / video_path)
    if not video_path or not v_abs.is_file():
        raise FileNotFoundError(f"Benchmark requires an existing video file (got {video_path!r}).")

    base_cfg.setdefault("global", {}).update(
        camera_mode="test", use_serial=False,
        test={"video_path": str(v_abs), "start_frame": start_frame, "loop": False},
    )
    base_cfg.setdefault("runtime", {})["profile"] = "demo"
    base_cfg.setdefault("referee", {})["transport"] = "disabled"
    base_cfg.setdefault("inference", {})["openvino_cache_dir"] = str(out_dir / "ov_cache")
    merged = launch_policy.video_profile(base_cfg, ROOT)
    eff_cfg = launch_policy.write_effective_config(merged, out_dir / "effective_bench.yaml", project_root=ROOT)
    return eff_cfg, v_abs, merged


def _write_csv(path: Path, results: list[dict[str, Any]]) -> None:
    csv_fields = [
        "case", "repeat", "order", "status", "car_device", "armor_device", "schedule",
        "pool_size", "requested_pool_size", "effective_pool_size", "pool_clamped",
        "device_fallback", "record_overlay", "record_raw", "wall_s", "wall_fps",
        "steady_fps", "steady_frames", "first_frame_e2e_ms", "warmup_window_ms",
        "car_ms_avg", "armor_ms_avg", "post_ms_avg", "total_ms_avg", "total_ms_p95",
        "overlapped_frames", "inflight_peak", "drops", "runtime_errors", "measured_slots",
        "e2e_wall_ms_p50", "e2e_wall_ms_p95", "e2e_wall_ms_p99", "validated", "parity_ok", "note",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(r)


def _render_markdown(payload: dict[str, Any]) -> str:
    probe = payload["probe"]
    prov = payload["provenance"]
    th = payload.get("thresholds") or {}
    md = [
        "# OpenVINO / NUC 225H 调度基准报告",
        "",
        f"- 模式：`{payload['mode']}` | 推荐类别：`{payload['recommendation_kind']}` | 自动应用：`false`",
        f"- OpenVINO 版本：`{probe.get('ov_version', 'unknown')}` | 枚举设备：`{probe.get('available_devices', [])}`",
        f"- Git：`{prov['git']['branch']}@{prov['git']['commit'][:7]}` | ROS2 编译开关：`{probe.get('ros2_enabled')}`",
        f"- 视频区间：`start_frame={payload['start_frame']}`, `warmup_frames={payload['warmup_frames']}`, `measure_frames={payload['frames']}`, `repeats={payload['repeats']}`",
        f"- 工程门槛（可配置，非比赛规则）：P95 改善中位数 >= `{th.get('min_p95_improve_pct')}%`，稳态 FPS 降幅中位数 <= `{th.get('max_fps_drop_pct')}%`，单轮 P95/P99 退化 <= `{th.get('max_single_repeat_regress_pct')}%`",
        "- 帧龄定义：同一单调时钟下 `publish_mono_ms - capture_mono_ms`（仅到软件发布打点，不等同于裁判接收延迟）。",
        f"- 结论：layout=`{payload.get('selected_layout')}` | schedule=`{payload.get('selected_schedule')}` | formal_recommended=`{payload.get('recommended')}`",
        f"- 保留原方案回退命令：`{ROLLBACK_CMD}`",
        f"- 225H 现场复测命令：`{NUC_RETEST_CMD}`",
        "",
        "| Case | Repeat | Order | Status | Devices | Schedule | Pool(req/eff) | Wall FPS | Steady FPS | Age P50/P95/P99 ms | Overlap | Peak | Note |",
        "|---|---:|---|---|---|---:|---|---:|---:|---|---:|---:|---|",
    ]
    for r in payload["results"]:
        age_str = (
            f"{r.get('e2e_wall_ms_p50')} / {r.get('e2e_wall_ms_p95')} / {r.get('e2e_wall_ms_p99')}"
            if r.get("e2e_wall_ms_p95") is not None else "-"
        )
        pool_str = f"{r.get('requested_pool_size')}/{r.get('effective_pool_size')}"
        md.append(
            f"| {r['case']} | {r.get('repeat') if r.get('repeat') is not None else '-'} | {r.get('order') or '-'} | "
            f"{r['status']} | {r['car_device']}+{r['armor_device']} | {r['schedule']} | {pool_str} | "
            f"{r.get('wall_fps') if r.get('wall_fps') is not None else '-'} | "
            f"{r.get('steady_fps') if r.get('steady_fps') is not None else '-'} | {age_str} | "
            f"{r.get('overlapped_frames', '-')} | {r.get('inflight_peak', '-')} | {r.get('note', '')} |"
        )
    if payload.get("decision") and payload["decision"].get("rejection_reasons"):
        md.extend(["", "## 拒绝/保留原因", ""])
        for k, reasons in payload["decision"]["rejection_reasons"].items():
            md.append(f"- `{k}`: {', '.join(reasons)}")
    return "\n".join(md) + "\n"


def run_benchmark(
    *,
    out_dir: Path,
    mode: str = "screen",
    frames: int = 40,
    warmup_frames: int | None = None,
    repeats: int | None = None,
    start_frame: int = 1500,
    pool_size: int = 16,
    layouts: str | None = None,
    pool_sweep: str | None = None,
    check_record_overhead: bool = False,
    screen_frames: int = 0,
    base_config: Path | None = None,
    deploy_config: Path | None = None,
    cpp_bin: Path | None = None,
    video: Path | None = None,
    thresholds: SelectionThresholds | None = None,
) -> dict[str, Any]:
    if mode not in ("screen", "paired"):
        raise ValueError(f"Unsupported mode: {mode}")
    if frames < 2 or start_frame < 0:
        raise ValueError("Need at least two frames and a non-negative start frame")
    if pool_size < 0 or pool_size > 32:
        raise ValueError("pool_size must be in [0, 32]")
    th = thresholds or SelectionThresholds()
    th.validate()

    eff_warmup = (20 if mode == "paired" else 1) if warmup_frames is None else warmup_frames
    eff_repeats = (3 if mode == "paired" else 1) if repeats is None else repeats
    if eff_warmup < 0 or eff_repeats < 1:
        raise ValueError("warmup_frames must be >= 0 and repeats must be >= 1")

    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    formal_overlay = out_dir / "recommended_overlay.yaml"
    screen_overlay = out_dir / "screen_candidate.yaml"
    formal_overlay.unlink(missing_ok=True)
    screen_overlay.unlink(missing_ok=True)

    binary = Path(cpp_bin).resolve() if cpp_bin is not None else launch_policy.find_cpp_binary(ROOT)
    if binary is None or not binary.is_file():
        raise RuntimeError("Compiled radar_vision_cpp not found; run bash scripts/build_v1.sh first")

    eff_cfg, v_abs, merged_cfg = _prepare_effective_config(out_dir, base_config, video, start_frame)
    probe = _run_probe(binary, eff_cfg)
    avail = {dev.split(".")[0] for dev in probe.get("available_devices") or []}

    models_cfg = (merged_cfg.get("paths") or {}).get("models") or {}
    car_model_p = ROOT / str(models_cfg.get("car") or "models/car_openvino_model")
    armor_model_p = ROOT / str(models_cfg.get("armor_batch") or "models/armor_batch_openvino_model")
    video_total_frames = _video_frame_count(v_abs)
    total_run_frames = eff_warmup + frames

    provenance = {
        "git": _git_info(),
        "cpp_bin": {"path": str(binary), "sha256": _sha256_file(binary), "ros2_enabled": probe.get("ros2_enabled")},
        "video": {"path": str(v_abs), "sha256": _sha256_file(v_abs), "total_frames": video_total_frames},
        "models": {"car": _model_hashes(car_model_p), "armor": _model_hashes(armor_model_p)},
        "effective_config": {"path": str(eff_cfg), "sha256": _sha256_file(eff_cfg)},
        "openvino_cache_dir": str(out_dir / "ov_cache"),
        "warmup_strategy": f"discard_first_{eff_warmup}_frames",
        "range": {"start_frame": start_frame, "warmup_frames": eff_warmup, "measure_frames": frames, "total_frames": total_run_frames},
        "rollback_command": ROLLBACK_CMD,
        "nuc_retest_command": NUC_RETEST_CMD,
    }

    if mode == "paired" and video_total_frames is not None and start_frame + total_run_frames > video_total_frames:
        payload = {
            "schema": "rm27.nuc_benchmark.v2",
            "mode": mode,
            "status": "insufficient_samples",
            "recommendation_kind": "none",
            "auto_apply": False,
            "frames": frames,
            "warmup_frames": eff_warmup,
            "repeats": eff_repeats,
            "start_frame": start_frame,
            "thresholds": asdict(th),
            "probe": probe,
            "provenance": provenance,
            "parity_serial_vs_pipeline": {"checked": False, "ok": False},
            "selected_layout": "CPU+CPU",
            "selected_schedule": "serial",
            "recommended": None,
            "results": [],
            "note": f"video_too_short:{start_frame + total_run_frames}>{video_total_frames}",
        }
        (out_dir / "benchmark.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        _write_csv(out_dir / "benchmark.csv", [])
        (out_dir / "benchmark_summary.md").write_text(_render_markdown(payload), encoding="utf-8")
        return payload

    results: list[dict[str, Any]] = []
    parity = {"checked": False, "ok": False}

    if mode == "screen":
        # Backward-compatible single-run screening; never writes formal recommended_overlay.yaml.
        total_screen = frames
        cpu_ref_diag: Path | None = None
        screen_rows_by_case: dict[str, dict[str, Any]] = {}
        for name, car_d, armor_d, sched, psize, rec, strict in CASES:
            row = _run_single_trial(
                name=name,
                sdir=out_dir / "cases" / name,
                binary=binary,
                eff_cfg=eff_cfg,
                car_d=car_d,
                armor_d=armor_d,
                sched=sched,
                pool=psize,
                rec_overlay=rec,
                rec_raw=False,
                strict=strict,
                total_frames=total_screen,
                warmup_frames=eff_warmup,
                start_frame=start_frame,
                avail=avail,
            )
            if name == "cpu_cpu_serial_p16" and row["status"] == "validated_pending_parity":
                cpu_ref_diag = Path(row["diag_path"])
            results.append(row)
            screen_rows_by_case[name] = row

        # Deferred parity check against verified CPU serial reference.
        for row in results:
            rep = _apply_parity(row, cpu_ref_diag, total_screen, label="cpu_ref")
            if row["case"] == "cpu_cpu_pipeline_p16":
                parity = rep
        best = choose_best(results, thresholds=th)
        if best is not None:
            screen_doc = {
                "schema": RECOMMENDATION_SCHEMA,
                "recommendation_kind": "screen_only",
                "auto_apply": False,
                "provenance": {"git_commit": provenance["git"]["commit"], "video_sha256": provenance["video"]["sha256"]},
                "note": "Single-run screening only; run --mode paired --repeats 3 --warmup-frames 20 --frames 150 before deployment.",
                "rollback_command": ROLLBACK_CMD,
                "inference": {
                    "schedule_mode": best["schedule"],
                    "car_openvino_device": best["car_device"],
                    "armor_openvino_device": best["armor_device"],
                    "armor_pool_size": best["pool_size"],
                },
            }
            screen_overlay.write_text(yaml.safe_dump(screen_doc, sort_keys=False), encoding="utf-8")

        payload = {
            "schema": "rm27.nuc_benchmark.v2",
            "mode": "screen",
            "status": "screen_ok" if best else "no_candidate",
            "recommendation_kind": "screen_only",
            "auto_apply": False,
            "frames": frames,
            "warmup_frames": eff_warmup,
            "repeats": 1,
            "start_frame": start_frame,
            "thresholds": asdict(th),
            "probe": probe,
            "provenance": provenance,
            "parity_serial_vs_pipeline": parity,
            "selected_layout": f"{best['car_device']}+{best['armor_device']}" if best else None,
            "selected_schedule": best["schedule"] if best else "serial",
            "recommended": None,
            "screen_candidate": best["case"] if best else None,
            "results": results,
        }
    else:
        target_layouts = _parse_layouts(layouts, avail)
        deploy_layout = _parse_deploy_layout(deploy_config)
        deploy_inf = None
        if deploy_config is not None:
            deploy_inf = yaml.safe_load(deploy_config.read_text(encoding="utf-8"))["inference"]
            provenance["deployment_config_sha256"] = _sha256_file(deploy_config)
        # Optional quick pre-screen to skip broken layouts before repeated runs.
        active_layouts = list(target_layouts)
        if screen_frames > 0:
            screened_out: list[str] = []
            for lay in list(active_layouts):
                cd, ad = lay.split("+")
                strict = lay != "CPU+CPU"
                sr = _run_single_trial(
                    name=f"prescreen_{cd}_{ad}_serial",
                    sdir=out_dir / "prescreen" / f"{cd}_{ad}_serial",
                    binary=binary,
                    eff_cfg=eff_cfg,
                    car_d=cd,
                    armor_d=ad,
                    sched="serial",
                    pool=pool_size,
                    rec_overlay=False,
                    rec_raw=False,
                    strict=strict,
                    total_frames=screen_frames,
                    warmup_frames=min(1, screen_frames - 1),
                    start_frame=start_frame,
                    avail=avail,
                )
                results.append(sr)
                if sr["status"] != "validated_pending_parity":
                    screened_out.append(lay)
            active_layouts = [lay for lay in active_layouts if lay not in screened_out or lay == "CPU+CPU"]

        # Run alternating AB/BA paired repeats, saving all logs first.
        repeats_by_layout: dict[str, list[dict[str, Any]]] = {lay: [] for lay in active_layouts}
        for r_idx in range(eff_repeats):
            order = repeat_execution_order(r_idx)
            order_tag = "AB" if order == ("serial", "pipeline") else "BA"
            for lay in active_layouts:
                cd, ad = lay.split("+")
                strict = lay != "CPU+CPU"
                pair_entry: dict[str, Any] = {"repeat": r_idx, "order": order_tag}
                for sched in order:
                    cname = f"r{r_idx}_{cd}_{ad}_{sched}"
                    row = _run_single_trial(
                        name=cname,
                        sdir=out_dir / "repeats" / cname,
                        binary=binary,
                        eff_cfg=eff_cfg,
                        car_d=cd,
                        armor_d=ad,
                        sched=sched,
                        pool=pool_size,
                        rec_overlay=False,
                        rec_raw=False,
                        strict=strict,
                        total_frames=total_run_frames,
                        warmup_frames=eff_warmup,
                        start_frame=start_frame,
                        avail=avail,
                        repeat_idx=r_idx,
                        order_tag=order_tag,
                    )
                    pair_entry[sched] = row
                    results.append(row)
                repeats_by_layout[lay].append(pair_entry)

        # Deferred parity: find first valid CPU+CPU serial reference (reused across all runs).
        cpu_ref_diag = None
        for p in repeats_by_layout.get("CPU+CPU") or []:
            s_row = p.get("serial")
            if s_row and s_row["status"] == "validated_pending_parity":
                cpu_ref_diag = Path(s_row["diag_path"])
                break

        for lay, pairs in repeats_by_layout.items():
            for p in pairs:
                s_row = p.get("serial")
                pip_row = p.get("pipeline")
                if s_row:
                    _apply_parity(s_row, cpu_ref_diag, total_run_frames, label="cpu_ref")
                if pip_row:
                    rep_cpu = _apply_parity(pip_row, cpu_ref_diag, total_run_frames, label="cpu_ref")
                    if lay == "CPU+CPU" and p["repeat"] == 0:
                        parity = rep_cpu
                    if s_row and s_row["status"] == "ok" and pip_row["status"] == "ok":
                        _apply_parity(pip_row, Path(s_row["diag_path"]), total_run_frames, label="same_layout_serial")

        # Optional single-factor pool sweep on CPU+CPU (isolated, never mixed into layout choice).
        pool_sweep_rows: list[dict[str, Any]] = []
        if pool_sweep:
            for ps in [int(x.strip()) for x in pool_sweep.split(",") if x.strip()]:
                for sched in ("serial", "pipeline"):
                    cname = f"pool_{ps}_{sched}"
                    pr = _run_single_trial(
                        name=cname,
                        sdir=out_dir / "pool_sweep" / cname,
                        binary=binary,
                        eff_cfg=eff_cfg,
                        car_d="CPU",
                        armor_d="CPU",
                        sched=sched,
                        pool=ps,
                        rec_overlay=False,
                        rec_raw=False,
                        strict=False,
                        total_frames=total_run_frames,
                        warmup_frames=eff_warmup,
                        start_frame=start_frame,
                        avail=avail,
                    )
                    _apply_parity(pr, cpu_ref_diag, total_run_frames, label="cpu_ref")
                    pool_sweep_rows.append(pr)
                    results.append(pr)

        # Optional single recording overhead check (explicitly excluded from recommendation).
        record_check_row: dict[str, Any] | None = None
        if check_record_overhead:
            rr = _run_single_trial(
                name="record_overhead_check_serial",
                sdir=out_dir / "record_check" / "serial_rec_overlay",
                binary=binary,
                eff_cfg=eff_cfg,
                car_d="CPU",
                armor_d="CPU",
                sched="serial",
                pool=pool_size,
                rec_overlay=True,
                rec_raw=False,
                strict=False,
                total_frames=total_run_frames,
                warmup_frames=eff_warmup,
                start_frame=start_frame,
                avail=avail,
            )
            _apply_parity(rr, cpu_ref_diag, total_run_frames, label="cpu_ref")
            record_check_row = rr
            results.append(rr)

        decision = evaluate_paired_selection(
            repeats_by_layout,
            baseline_layout="CPU+CPU",
            deploy_layout=deploy_layout,
            thresholds=th,
        )
        if decision["deployment_baseline_verified"] and not _deployment_conditions_match(
                deploy_inf, repeats_by_layout[deploy_layout]):
            decision["deployment_baseline_verified"] = False
            decision["recommend_overwrite_deploy"] = False
            decision["rejection_reasons"]["deploy_baseline"] = ["deployment_schedule_or_pool_mismatch"]
        sel_layout = decision["selected_layout"]
        sel_sched = decision["selected_schedule"]
        rec_name: str | None = None
        rec_kind = "none"
        if decision["status"] == "validated" and frames < th.min_measure_frames:
            decision["status"] = "insufficient_samples"
            decision["recommend_overwrite_deploy"] = False
            decision["deployment_baseline_verified"] = False
            decision.setdefault("rejection_reasons", {})["measure_frames"] = [
                f"measure_frames:{frames}<{th.min_measure_frames}"
            ]
        if decision["status"] == "validated":
            cd, ad = sel_layout.split("+")
            rec_name = f"{sel_layout}_{sel_sched}_p{pool_size}"
            rec_kind = "paired_validated"
            overlay_doc = {
                "schema": RECOMMENDATION_SCHEMA,
                "recommendation_kind": rec_kind,
                "auto_apply": False,
                "provenance": {
                    "git_commit": provenance["git"]["commit"],
                    "git_branch": provenance["git"]["branch"],
                    "video_sha256": provenance["video"]["sha256"],
                    "car_model_xml_sha256": provenance["models"]["car"].get("xml_sha256"),
                    "armor_model_xml_sha256": provenance["models"]["armor"].get("xml_sha256"),
                    "effective_config_sha256": provenance["effective_config"]["sha256"],
                },
                "deployment_baseline_verified": decision["deployment_baseline_verified"],
                "recommend_overwrite_deploy": decision["recommend_overwrite_deploy"],
                "rollback_command": ROLLBACK_CMD,
                "inference": {
                    "schedule_mode": sel_sched,
                    "car_openvino_device": cd,
                    "armor_openvino_device": ad,
                    "armor_pool_size": pool_size,
                },
            }
            formal_overlay.write_text(yaml.safe_dump(overlay_doc, sort_keys=False), encoding="utf-8")

        payload = {
            "schema": "rm27.nuc_benchmark.v2",
            "mode": "paired",
            "status": decision["status"],
            "recommendation_kind": rec_kind,
            "auto_apply": False,
            "frames": frames,
            "warmup_frames": eff_warmup,
            "repeats": eff_repeats,
            "start_frame": start_frame,
            "pool_size": pool_size,
            "thresholds": asdict(th),
            "probe": probe,
            "provenance": provenance,
            "parity_serial_vs_pipeline": parity,
            "decision": decision,
            "selected_layout": sel_layout,
            "selected_schedule": sel_sched,
            "recommended": rec_name,
            "pool_sweep_count": len(pool_sweep_rows),
            "record_overhead_checked": record_check_row is not None,
            "results": results,
        }

    (out_dir / "benchmark.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_csv(out_dir / "benchmark.csv", results)
    (out_dir / "benchmark_summary.md").write_text(_render_markdown(payload), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("screen", "paired"), default="screen", help="Benchmark mode")
    ap.add_argument("--out-dir", default=".runtime/nuc_benchmark", help="Output directory")
    ap.add_argument("--frames", type=int, default=40, help="Measured frames per run (after warmup)")
    ap.add_argument("--warmup-frames", type=int, default=None, help="Warmup frames discarded (default: 1 screen / 20 paired)")
    ap.add_argument("--repeats", type=int, default=None, help="Paired repeat count (default: 1 screen / 3 paired)")
    ap.add_argument("--start-frame", type=int, default=1500, help="Start frame index")
    ap.add_argument("--pool-size", type=int, default=16, help="Armor request pool size for paired runs")
    ap.add_argument("--layouts", default=None, help="Comma-separated CAR+ARMOR layouts (e.g. CPU+CPU,GPU+CPU,GPU+NPU)")
    ap.add_argument("--pool-sweep", default=None, help="Optional single-factor CPU+CPU pool sweep, e.g. 16,8,4,1")
    ap.add_argument("--check-record-overhead", action="store_true", help="Run one recording overhead check (excluded from selection)")
    ap.add_argument("--screen-frames", type=int, default=0, help="Optional fast pre-screen frame count in paired mode")
    ap.add_argument("--video", type=Path, help="Offline input containing measured targets")
    ap.add_argument("--config", default=None, help="Optional base YAML config")
    ap.add_argument("--deploy-config", default=None, help="Read-only deployment YAML baseline for two-stage comparison")
    ap.add_argument("--cpp-bin", type=Path, default=None, help="Explicit radar_vision_cpp executable path")
    ap.add_argument("--min-p95-improve-pct", type=float, default=10.0, help="Engineering gate: min median P95 improvement %")
    ap.add_argument("--max-fps-drop-pct", type=float, default=5.0, help="Engineering gate: max median steady FPS drop %")
    ap.add_argument("--max-single-repeat-regress-pct", type=float, default=10.0, help="Engineering gate: max single-repeat P95/P99 regression %")
    args = ap.parse_args(argv)

    thresholds = SelectionThresholds(
        min_repeats=3 if args.mode == "paired" else 1,
        min_measure_frames=min(150, args.frames) if args.mode == "screen" else 150,
        min_p95_improve_pct=args.min_p95_improve_pct,
        max_fps_drop_pct=args.max_fps_drop_pct,
        max_single_repeat_regress_pct=args.max_single_repeat_regress_pct,
    )
    payload = run_benchmark(
        out_dir=Path(args.out_dir),
        mode=args.mode,
        frames=args.frames,
        warmup_frames=args.warmup_frames,
        repeats=args.repeats,
        start_frame=args.start_frame,
        pool_size=args.pool_size,
        layouts=args.layouts,
        pool_sweep=args.pool_sweep,
        check_record_overhead=args.check_record_overhead,
        screen_frames=args.screen_frames,
        base_config=Path(args.config) if args.config else None,
        deploy_config=Path(args.deploy_config) if args.deploy_config else None,
        cpp_bin=args.cpp_bin,
        video=args.video,
        thresholds=thresholds,
    )
    print(
        f"Benchmark done: mode={payload['mode']} status={payload['status']} "
        f"kind={payload['recommendation_kind']} layout={payload.get('selected_layout')} "
        f"schedule={payload.get('selected_schedule')} recommended={payload.get('recommended')} "
        f"parity={payload['parity_serial_vs_pipeline'].get('ok')}"
    )
    if args.mode == "screen":
        return 0 if payload.get("screen_candidate") else 1
    return 0 if payload.get("status") == "validated" and payload.get("recommended") else 1


if __name__ == "__main__":
    raise SystemExit(main())
