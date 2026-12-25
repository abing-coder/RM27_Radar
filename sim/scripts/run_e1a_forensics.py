#!/usr/bin/env python3
"""Isolated Gazebo E1a forensics runner & full-chain diagnostic summarizer.

Runs isolated 1-car and 2-car (native & pose-swapped) frozen Gazebo scenarios
from ``match_2027`` using ``scripts/sim_radar.sh`` with ``--sim-diag-dir``,
captures every pipeline stage (car box, armor top-k, light color, resolved
label, identity scores/confirmation, out-of-roster roles, projection point vs
box bottom, and final telemetry/eval counts), and writes Markdown + JSON
reports for E1a static identity confusion analysis.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sim_scenes  # noqa: E402
from sim_scenes import RobotRouteSpec, get_scene, save_scene_json  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_RADAR_SH = REPO_ROOT / "scripts" / "sim_radar.sh"


@dataclass(frozen=True)
class E1aScenarioSpec:
    name: str
    side: str  # "B" or "R"
    model_names: Tuple[str, ...]
    ros_domain_id: int
    gazebo_port: int
    description: str
    base_scene: str = "match_2027"
    swap_poses: Optional[Tuple[str, str]] = None


def build_e1a_scenarios(
    *,
    base_domain_id: int = 131,
    base_gazebo_port: int = 17531,
) -> List[E1aScenarioSpec]:
    """Return the 12 isolated E1a scenarios covering 1/7/3/far confusion."""
    defs: List[Tuple[str, str, Tuple[str, ...], Optional[Tuple[str, str]], str]] = [
        ("blue_B1_only", "B", ("rm_robot_b1",), None, "Blue camera watching B1 alone"),
        ("blue_B7_only", "B", ("rm_robot_b7",), None, "Blue camera watching B7 alone"),
        ("blue_B1_B7_native", "B", ("rm_robot_b1", "rm_robot_b7"), None, "Blue camera watching B1+B7 in native slots"),
        (
            "blue_B1_B7_swapped",
            "B",
            ("rm_robot_b1", "rm_robot_b7"),
            ("rm_robot_b1", "rm_robot_b7"),
            "Blue camera watching B7 at B1 slot and B1 at B7 slot",
        ),
        ("blue_B3_only", "B", ("rm_robot_b3",), None, "Blue camera watching B3 alone"),
        ("blue_far_R1_R7", "B", ("rm_robot_r1", "rm_robot_r7"), None, "Blue camera far observation of R1+R7"),
        ("red_R1_only", "R", ("rm_robot_r1",), None, "Red camera watching R1 alone"),
        ("red_R7_only", "R", ("rm_robot_r7",), None, "Red camera watching R7 alone"),
        ("red_R1_R7_native", "R", ("rm_robot_r1", "rm_robot_r7"), None, "Red camera watching R1+R7 in native slots"),
        (
            "red_R1_R7_swapped",
            "R",
            ("rm_robot_r1", "rm_robot_r7"),
            ("rm_robot_r1", "rm_robot_r7"),
            "Red camera watching R7 at R1 slot and R1 at R7 slot",
        ),
        ("red_R3_only", "R", ("rm_robot_r3",), None, "Red camera watching R3 alone (check R5 leakage)"),
        ("red_far_B1_B7", "R", ("rm_robot_b1", "rm_robot_b7"), None, "Red camera far observation of B1+B7"),
    ]
    out: List[E1aScenarioSpec] = []
    for idx, (name, side, models, swap_pair, desc) in enumerate(defs):
        out.append(
            E1aScenarioSpec(
                name=name,
                side=side,
                model_names=models,
                swap_poses=swap_pair,
                ros_domain_id=base_domain_id + idx,
                gazebo_port=base_gazebo_port + idx,
                description=desc,
            )
        )
    return out


def materialize_scene_specs(
    scenario: E1aScenarioSpec,
    base_specs: Optional[Dict[str, RobotRouteSpec]] = None,
) -> Dict[str, RobotRouteSpec]:
    """Slice ``base_specs`` down to ``scenario.model_names`` and apply optional pose swap.

    Preserves each robot's physical ``code``, ``model_name``, ``team``, ``number``,
    and ``target`` so Gazebo loads the intended CAD model & digit texture while GT
    stays bound to the physical model at the swapped pose.
    """
    source = base_specs if base_specs is not None else get_scene(scenario.base_scene)
    missing = [m for m in scenario.model_names if m not in source]
    if missing:
        raise KeyError(f"Scenario {scenario.name} references unknown model(s): {missing}")

    selected: Dict[str, RobotRouteSpec] = {m: source[m] for m in scenario.model_names}
    if scenario.swap_poses is not None:
        a, b = scenario.swap_poses
        if a not in selected or b not in selected:
            raise KeyError(f"Scenario {scenario.name} swap_poses {scenario.swap_poses} not in {scenario.model_names}")
        spec_a = selected[a]
        spec_b = selected[b]
        selected[a] = replace(
            spec_a,
            spawn_pose=spec_b.spawn_pose,
            waypoints=list(spec_b.waypoints),
            speed_mps=spec_b.speed_mps,
            support_zone=spec_b.support_zone,
            leg_seconds=spec_b.leg_seconds,
            hold_seconds=spec_b.hold_seconds,
            notes=f"[E1a swapped onto {b} slot] {spec_a.notes}",
        )
        selected[b] = replace(
            spec_b,
            spawn_pose=spec_a.spawn_pose,
            waypoints=list(spec_a.waypoints),
            speed_mps=spec_a.speed_mps,
            support_zone=spec_a.support_zone,
            leg_seconds=spec_a.leg_seconds,
            hold_seconds=spec_a.hold_seconds,
            notes=f"[E1a swapped onto {a} slot] {spec_b.notes}",
        )
    return selected


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _count_nonempty_lines(path: Path) -> int:
    if not path.exists():
        return 0
    cnt = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                cnt += 1
    return cnt


def summarize_e1a_scenario(
    scenario: E1aScenarioSpec,
    scene_specs: Dict[str, RobotRouteSpec],
    diag_dir: Path,
    eval_jsonl_path: Path,
) -> Dict[str, Any]:
    """Summarize full-chain E1a diagnostics and eval outputs for one scenario."""
    diag_frames = _load_jsonl(diag_dir / "diag_frames.jsonl")
    eval_records = _load_jsonl(eval_jsonl_path)

    armor_class_names: List[str] = []
    if diag_frames:
        armor_class_names = list(diag_frames[0].get("armor_class_names") or [])

    total_car_dets = 0
    frames_with_car = 0
    armor_queried_tracks = 0
    armor_skip_reasons: Counter[str] = Counter()
    raw_armor_class_counts: Counter[str] = Counter()
    raw_armor_conf_sums: Dict[str, float] = defaultdict(float)
    top2_runner_up_counts: Counter[str] = Counter()
    top_k_examples: List[Dict[str, Any]] = []
    light_color_counts: Counter[str] = Counter()
    used_color_hold_counts: Counter[str] = Counter()
    resolved_label_counts: Counter[str] = Counter()
    proposed_label_counts: Counter[str] = Counter()
    confirmed_after_counts: Counter[str] = Counter()
    identity_reject_reasons: Counter[str] = Counter()
    out_of_roster_counts: Counter[str] = Counter()
    final_measured_counts: Counter[str] = Counter()
    final_hold_counts: Counter[str] = Counter()
    final_blind_counts: Counter[str] = Counter()
    track_score_sums: Dict[str, float] = defaultdict(float)
    track_score_samples: Counter[str] = Counter()
    proj_diff_cms: List[float] = []
    crop_files: List[str] = []

    for frame in diag_frames:
        cars = frame.get("raw_car_detections") or []
        total_car_dets += len(cars)
        if cars:
            frames_with_car += 1
        for k in (frame.get("out_of_roster_targets") or {}).keys():
            out_of_roster_counts[str(k)] += 1
        targets = frame.get("targets") or {}
        for tid, info in targets.items():
            st = str(info.get("state", ""))
            if st == "measured":
                final_measured_counts[str(tid)] += 1
            elif st == "occlusion_hold":
                final_hold_counts[str(tid)] += 1
            elif st == "blind_prediction":
                final_blind_counts[str(tid)] += 1

        for tr in frame.get("tracks") or []:
            if tr.get("roi_crop_file") and len(crop_files) < 12:
                crop_files.append(str(tr["roi_crop_file"]))
            if tr.get("armor_queried"):
                armor_queried_tracks += 1
            else:
                reason = str(tr.get("armor_skip_reason") or "unknown")
                armor_skip_reasons[reason] += 1

            for arm in tr.get("armors") or []:
                if arm.get("armor_crop_file") and len(crop_files) < 20:
                    crop_files.append(str(arm["armor_crop_file"]))
                rc = str(arm.get("raw_class_name") or arm.get("class_id"))
                raw_armor_class_counts[rc] += 1
                raw_armor_conf_sums[rc] += float(arm.get("confidence", 0.0))
                topk = arm.get("top_k") or []
                if len(topk) >= 2:
                    second = str(topk[1].get("class_name") or topk[1].get("class_id"))
                    top2_runner_up_counts[f"{rc}->{second}"] += 1
                if len(top_k_examples) < 5 and topk:
                    top_k_examples.append(
                        {
                            "proc_seq": frame.get("proc_seq"),
                            "raw_class": rc,
                            "conf": round(float(arm.get("confidence", 0.0)), 4),
                            "light_color": arm.get("light_color"),
                            "used_color_hold": arm.get("used_color_hold"),
                            "resolved_label": arm.get("resolved_label"),
                            "top_k": [
                                {
                                    "name": item.get("class_name"),
                                    "score": round(float(item.get("score", 0.0)), 4),
                                }
                                for item in topk
                            ],
                        }
                    )
                light_color_counts[str(arm.get("light_color", ""))] += 1
                if arm.get("used_color_hold"):
                    used_color_hold_counts[str(arm.get("light_color", ""))] += 1
                res_lbl = str(arm.get("resolved_label") or "")
                if res_lbl:
                    resolved_label_counts[res_lbl] += 1

            for lbl, val in (tr.get("raw_scores") or {}).items():
                track_score_sums[str(lbl)] += float(val)
                track_score_samples[str(lbl)] += 1
            prop = str(tr.get("proposed_label") or "")
            if prop:
                proposed_label_counts[prop] += 1
            conf_after = str(tr.get("confirmed_after") or "")
            if conf_after:
                confirmed_after_counts[conf_after] += 1
            rej = str(tr.get("identity_reject_reason") or "")
            if rej:
                identity_reject_reasons[rej] += 1

            raw_p = tr.get("raw_proj_referee_xy")
            bot_p = tr.get("box_bottom_proj_referee_xy")
            if isinstance(raw_p, list) and len(raw_p) == 2 and isinstance(bot_p, list) and len(bot_p) == 2:
                proj_diff_cms.append(math.hypot(float(raw_p[0]) - float(bot_p[0]), float(raw_p[1]) - float(bot_p[1])))

    # Eval summary
    expected_targets = [s.target for s in scene_specs.values()]
    unexpected_eval_ids: Counter[str] = Counter()
    eval_per_target: Dict[str, Dict[str, Any]] = {}
    for t in expected_targets:
        errs: List[float] = []
        states: Counter[str] = Counter()
        for rec in eval_records:
            rob = (rec.get("robots") or {}).get(t)
            if not rob:
                continue
            st = str(rob.get("state", ""))
            states[st] += 1
            if st == "measured" and rob.get("err_cm") is not None:
                errs.append(float(rob["err_cm"]))
        eval_per_target[t] = {
            "states": dict(states),
            "measured_paired": len(errs),
            "mean_err_cm": round(sum(errs) / len(errs), 3) if errs else None,
            "max_err_cm": round(max(errs), 3) if errs else None,
        }
    for rec in eval_records:
        for uid in rec.get("unexpected_valid_ids") or []:
            unexpected_eval_ids[str(uid)] += 1

    raw_armor_mean_conf = {
        k: round(raw_armor_conf_sums[k] / cnt, 4) for k, cnt in sorted(raw_armor_class_counts.items()) if cnt > 0
    }
    mean_track_scores = {
        k: round(track_score_sums[k] / cnt, 4) for k, cnt in sorted(track_score_samples.items()) if cnt > 0
    }

    return {
        "name": scenario.name,
        "side": scenario.side,
        "description": scenario.description,
        "expected_targets": expected_targets,
        "robots": {
            m: {
                "target": s.target,
                "spawn_pose": list(s.spawn_pose),
                "support_zone": s.support_zone,
            }
            for m, s in scene_specs.items()
        },
        "diag_frames": len(diag_frames),
        "eval_frames": len(eval_records),
        "armor_class_names": armor_class_names,
        "frames_with_car": frames_with_car,
        "total_car_dets": total_car_dets,
        "armor_queried_tracks": armor_queried_tracks,
        "armor_skip_reasons": dict(armor_skip_reasons),
        "raw_armor_class_counts": dict(raw_armor_class_counts),
        "raw_armor_mean_conf": raw_armor_mean_conf,
        "top2_runner_up_counts": dict(top2_runner_up_counts),
        "top_k_examples": top_k_examples,
        "light_color_counts": dict(light_color_counts),
        "used_color_hold_counts": dict(used_color_hold_counts),
        "resolved_label_counts": dict(resolved_label_counts),
        "mean_track_scores": mean_track_scores,
        "proposed_label_counts": dict(proposed_label_counts),
        "confirmed_after_counts": dict(confirmed_after_counts),
        "identity_reject_reasons": dict(identity_reject_reasons),
        "out_of_roster_counts": dict(out_of_roster_counts),
        "final_measured_counts": dict(final_measured_counts),
        "final_hold_counts": dict(final_hold_counts),
        "final_blind_counts": dict(final_blind_counts),
        "proj_092_vs_100_diff_cm": {
            "count": len(proj_diff_cms),
            "mean": round(sum(proj_diff_cms) / len(proj_diff_cms), 2) if proj_diff_cms else None,
            "max": round(max(proj_diff_cms), 2) if proj_diff_cms else None,
        },
        "eval_per_target": eval_per_target,
        "unexpected_eval_ids": dict(unexpected_eval_ids),
        "sample_crop_files": crop_files,
    }


def format_forensic_markdown(results: Sequence[Dict[str, Any]]) -> str:
    """Render concise layer-by-layer E1a markdown report."""
    lines = [
        "# Stage 3 E1a Static Identity Confusion Forensics Report",
        "",
        "| Scenario | Side | Expected | Diag Frames | Cars | Raw Armor Classes (mean conf) | Lights | Resolved Labels | Out-of-Roster | Final Measured Targets | Unexpected Eval IDs |",
        "|---|---|---|---:|---:|---|---|---|---|---|---|",
    ]
    for r in results:
        raw_str = ", ".join(
            f"{k}:{v} ({r['raw_armor_mean_conf'].get(k, 0):.2f})"
            for k, v in sorted(r["raw_armor_class_counts"].items())
        ) or "none"
        light_str = ", ".join(f"{k}:{v}" for k, v in sorted(r["light_color_counts"].items())) or "none"
        res_str = ", ".join(f"{k}:{v}" for k, v in sorted(r["resolved_label_counts"].items())) or "none"
        oor_str = ", ".join(f"{k}:{v}" for k, v in sorted(r["out_of_roster_counts"].items())) or "none"
        meas_str = ", ".join(f"{k}:{v}" for k, v in sorted(r["final_measured_counts"].items())) or "none"
        unexp_str = ", ".join(f"{k}:{v}" for k, v in sorted(r["unexpected_eval_ids"].items())) or "none"
        lines.append(
            f"| {r['name']} | {r['side']} | {','.join(r['expected_targets'])} | {r['diag_frames']} | "
            f"{r['total_car_dets']} | {raw_str} | {light_str} | {res_str} | {oor_str} | {meas_str} | {unexp_str} |"
        )

    lines.append("")
    lines.append("## Detailed Top-K & Identity Evidence per Scenario")
    for r in results:
        lines.append(f"\n### {r['name']} ({r['side']}): {r['description']}")
        lines.append(f"- Expected targets: `{r['expected_targets']}`")
        lines.append(f"- Raw armor counts: `{r['raw_armor_class_counts']}` (mean conf `{r['raw_armor_mean_conf']}`)")
        lines.append(f"- Top-2 transitions: `{r['top2_runner_up_counts']}`")
        lines.append(f"- Lights / color-hold: `{r['light_color_counts']}` / `{r['used_color_hold_counts']}`")
        lines.append(f"- Resolved labels: `{r['resolved_label_counts']}`")
        lines.append(f"- Mean track scores: `{r['mean_track_scores']}`")
        lines.append(f"- Proposed / Confirmed after: `{r['proposed_label_counts']}` / `{r['confirmed_after_counts']}`")
        lines.append(f"- Reject reasons: `{r['identity_reject_reasons']}`")
        lines.append(f"- Out-of-roster: `{r['out_of_roster_counts']}` | Eval unexpected IDs: `{r['unexpected_eval_ids']}`")
        lines.append(f"- Eval per target: `{r['eval_per_target']}`")
        lines.append(f"- 0.92 vs 1.00 projection diff (cm): `{r['proj_092_vs_100_diff_cm']}`")
        if r["top_k_examples"]:
            lines.append("- First top-k examples:")
            for ex in r["top_k_examples"][:3]:
                lines.append(f"  - `{json.dumps(ex, ensure_ascii=False)}`")
    return "\n".join(lines) + "\n"


def run_single_scenario(
    scenario: E1aScenarioSpec,
    output_dir: Path,
    *,
    min_diag_frames: int = 60,
    max_wall_s: float = 40.0,
    min_after_first_s: float = 8.0,
) -> Dict[str, Any]:
    """Execute one isolated Gazebo E1a forensics run and summarize all layers."""
    scen_dir = output_dir / scenario.name
    scen_dir.mkdir(parents=True, exist_ok=True)
    scene_json_path = scen_dir / "scene.json"
    eval_jsonl_path = scen_dir / "eval.jsonl"
    diag_dir = scen_dir / "diag"
    run_dir = scen_dir / "run"
    console_log_path = scen_dir / "sim_radar.log"

    # Remove stale logs if rerunning into the same directory
    for p in (eval_jsonl_path, eval_jsonl_path.with_name(eval_jsonl_path.stem + ".gt.jsonl"), eval_jsonl_path.with_name(eval_jsonl_path.stem + ".drops.jsonl")):
        if p.exists():
            p.unlink()
    diag_jsonl = diag_dir / "diag_frames.jsonl"
    if diag_jsonl.exists():
        diag_jsonl.unlink()
    diag_dir.mkdir(parents=True, exist_ok=True)

    scene_specs = materialize_scene_specs(scenario)
    save_scene_json(scene_json_path, scenario.base_scene, scene_specs)

    run_id = f"e1a-{scenario.name}"
    cmd = [
        str(SIM_RADAR_SH),
        "--side",
        scenario.side,
        "--freeze",
        "--headless",
        "--gt-rate",
        "20.0",
        "--scene",
        scenario.base_scene,
        "--scene-file",
        str(scene_json_path),
        "--ros-domain-id",
        str(scenario.ros_domain_id),
        "--gazebo-port",
        str(scenario.gazebo_port),
        "--run-id",
        run_id,
        "--run-dir",
        str(run_dir),
        "--eval-jsonl",
        str(eval_jsonl_path),
        "--sim-diag-dir",
        str(diag_dir),
    ]

    t0 = time.monotonic()
    first_frame_t: Optional[float] = None
    with console_log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while True:
                now = time.monotonic()
                n_diag = _count_nonempty_lines(diag_jsonl)
                n_eval = _count_nonempty_lines(eval_jsonl_path)
                if n_diag > 0 and first_frame_t is None:
                    first_frame_t = now
                if n_diag >= min_diag_frames and n_eval >= 20 and first_frame_t is not None and (now - first_frame_t) >= min_after_first_s:
                    break
                if proc.poll() is not None:
                    break
                if (now - t0) >= max_wall_s:
                    break
                time.sleep(0.5)
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGINT)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait(timeout=5)

    return summarize_e1a_scenario(scenario, scene_specs, diag_dir, eval_jsonl_path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run isolated RM27 E1a Gazebo static confusion forensics")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenarios", nargs="*", default=None, help="Optional subset of scenario names to run")
    parser.add_argument("--min-frames", type=int, default=60)
    parser.add_argument("--max-wall-s", type=float, default=40.0)
    parser.add_argument("--min-after-first-s", type=float, default=8.0)
    parser.add_argument("--summarize-only", action="store_true", help="Re-summarize existing logs in --output-dir without running Gazebo")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = build_e1a_scenarios()
    if args.scenarios:
        want = set(args.scenarios)
        scenarios = [s for s in scenarios if s.name in want]
        if len(scenarios) != len(want):
            known = [s.name for s in build_e1a_scenarios()]
            raise ValueError(f"Unknown scenario(s) requested: {sorted(want)}; known={known}")

    results: List[Dict[str, Any]] = []
    for idx, scen in enumerate(scenarios, start=1):
        if args.summarize_only:
            scen_dir = args.output_dir / scen.name
            scene_specs = materialize_scene_specs(scen)
            res = summarize_e1a_scenario(scen, scene_specs, scen_dir / "diag", scen_dir / "eval.jsonl")
        else:
            print(
                f"[E1a {idx}/{len(scenarios)}] Running {scen.name} (side={scen.side}, domain={scen.ros_domain_id}, port={scen.gazebo_port})...",
                flush=True,
            )
            res = run_single_scenario(
                scen,
                args.output_dir,
                min_diag_frames=args.min_frames,
                max_wall_s=args.max_wall_s,
                min_after_first_s=args.min_after_first_s,
            )
            print(
                f"  -> diag={res['diag_frames']} eval={res['eval_frames']} raw_armor={res['raw_armor_class_counts']} resolved={res['resolved_label_counts']} out_of_roster={res['out_of_roster_counts']} measured={res['final_measured_counts']} unexpected={res['unexpected_eval_ids']}",
                flush=True,
            )
        results.append(res)

    summary_json_path = args.output_dir / "e1a_forensic_summary.json"
    summary_md_path = args.output_dir / "e1a_forensic_summary.md"
    summary_json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_text = format_forensic_markdown(results)
    summary_md_path.write_text(md_text, encoding="utf-8")
    print(f"\n[E1a] Wrote {summary_json_path} and {summary_md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
