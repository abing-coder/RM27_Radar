#!/usr/bin/env python3
"""T2 single-factor & dual-branch offline identity ablation over the 8 R4 runs.

Compiles/runs pure-shared tools/replay_identity_ablation.cpp on both main and sim/gazebo
binaries (asserting byte-exact identical outputs and SHA-256 hashes), verifies baseline
and blunt timeouts match docs/review/r4_identity_age.json, evaluates every single factor
against the T2 offline bar, and emits the winning candidate overlay YAML (if passing).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Dict, List

import yaml

R4_RUNS = [
    "pat_B_fus_1_60s",
    "pat_B_fus_2",
    "pat_B_fus_3",
    "pat_R_fus_1",
    "pat_R_fus_2",
    "pat_R_fus_3",
    "ho_cam_pat_B_fus",
    "ho_cam_pat_R_fus",
]

PRIMARY_B = ["pat_B_fus_1_60s", "pat_B_fus_2", "pat_B_fus_3"]
PRIMARY_R = ["pat_R_fus_1", "pat_R_fus_2", "pat_R_fus_3"]

DEFAULT_FACTORS: List[tuple[str, Dict[str, Any]]] = [
    ("B0_baseline", {"mode": "identity_only"}),
    ("T_0.5", {"mode": "identity_only", "stale_label_timeout_s": 0.5}),
    ("T_1.5", {"mode": "identity_only", "stale_label_timeout_s": 1.5}),
    ("T_3.0", {"mode": "identity_only", "stale_label_timeout_s": 3.0}),
    ("M_per_label_fresh_3s", {"mode": "identity_only", "per_label_freshness": True, "stale_label_timeout_s": 3.0}),
    ("M_challenger_only", {"mode": "identity_only", "per_label_freshness": True, "release_stale_on_challenger": True}),
    ("M_challenger_reset", {"mode": "identity_only", "per_label_freshness": True, "release_stale_on_challenger": True, "reset_filter_on_track_switch": True}),
    ("M_revoke_unverified", {"mode": "identity_only", "per_label_freshness": True, "revoke_unverified_reacq": True}),
    ("M_filter_stale_prior", {
        "mode": "identity_only",
        "per_label_freshness": True,
        "filter_unconfirmable_before_assign": True,
        "filter_unconfirmable_confirmed_when_stale": True,
        "evidence_strength_prior": 0.5,
    }),
    ("M_pnx_history", {"mode": "identity_only", "history_window_frames": 10, "switch_margin": 0.15}),
    ("M_tracker_low_reacq", {"mode": "tracker_replay", "restrict_lost_low_conf_reacq": True}),
    ("M_tracker_baseline", {"mode": "tracker_replay", "restrict_lost_low_conf_reacq": False}),
    ("COMBO_challenger_revoke_reset", {
        "mode": "identity_only",
        "per_label_freshness": True,
        "release_stale_on_challenger": True,
        "revoke_unverified_reacq": True,
        "reset_filter_on_track_switch": True,
    }),
    ("COMBO_tracker_full", {
        "mode": "tracker_replay",
        "restrict_lost_low_conf_reacq": True,
        "per_label_freshness": True,
        "release_stale_on_challenger": True,
        "revoke_unverified_reacq": True,
        "reset_filter_on_track_switch": True,
    }),
    ("M_revoke_lowconf_only", {
        "mode": "identity_only",
        "per_label_freshness": True,
        "revoke_unverified_reacq": True,
        "suspicious_reacq_lost_seconds": 0.0,
    }),
    ("COMBO_challenger_revoke_lowonly", {
        "mode": "identity_only",
        "per_label_freshness": True,
        "release_stale_on_challenger": True,
        "revoke_unverified_reacq": True,
        "reset_filter_on_track_switch": True,
        "suspicious_reacq_lost_seconds": 0.0,
    }),
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def score_run(frames: List[Dict[str, Any]], gt_rows: List[Dict[str, Any]], replay_rows: List[Dict[str, Any]],
              prefix: str, ref_errors: Dict[tuple[int, str], float] | None = None) -> tuple[Dict[str, Any], Dict[tuple[int, str], float]]:
    errors: Dict[tuple[int, str], float] = {}
    N = G = M = 0
    role_seqs: Dict[str, List[tuple[int, float, bool]]] = {}  # role -> (seq, ts, is_wrong_bind)

    for fr, gt, rr in zip(frames, gt_rows, replay_rows):
        seq = fr["proc_seq"]
        ts = fr["image_stamp_ns"] * 1e-9
        ids = rr["measured"]
        txy = rr["track_xy"]
        for name, slot in gt["robots"].items():
            if not name.startswith(prefix):
                continue
            N += 1
            if name in ids:
                M += 1
            if slot["gt_status"] != "ok" or slot["gt_xy"] is None:
                continue
            G += 1
            if name not in ids:
                role_seqs.setdefault(name, []).append((seq, ts, False))
                continue
            xy_raw = txy[name]
            xy = [math.floor(v + 0.5) for v in xy_raw]
            dist = math.dist(xy, slot["gt_xy"])
            errors[(seq, name)] = dist
            role_seqs.setdefault(name, []).append((seq, ts, dist >= 160.0))

    max_wrong_frames = 0
    max_wrong_s = 0.0
    for _role, seq_list in role_seqs.items():
        cur_f = 0
        start_ts = None
        for _sq, ts, bad in seq_list:
            if bad:
                if cur_f == 0:
                    start_ts = ts
                cur_f += 1
                if cur_f > max_wrong_frames:
                    max_wrong_frames = cur_f
                if start_ts is not None and (ts - start_ts) > max_wrong_s:
                    max_wrong_s = ts - start_ts
            else:
                cur_f = 0
                start_ts = None

    summary: Dict[str, Any] = {
        "N": N,
        "G": G,
        "M": M,
        "P": len(errors),
        "K": sum(1 for e in errors.values() if e < 80.0),
        "ge160": sum(1 for e in errors.values() if e >= 160.0),
        "sum_err_cm": sum(errors.values()),
        "mean_cm": round(sum(errors.values()) / len(errors), 3) if errors else None,
        "max_consecutive_wrong_bind_frames": max_wrong_frames,
        "max_consecutive_wrong_bind_s": round(max_wrong_s, 3),
    }
    if ref_errors is not None:
        old_bad = {k for k, v in ref_errors.items() if v >= 160.0}
        summary.update({
            "bad_to_good": sum(1 for k in old_bad if errors.get(k, math.inf) < 80.0),
            "bad_to_mid": sum(1 for k in old_bad if 80.0 <= errors.get(k, math.inf) < 160.0),
            "bad_still_bad": sum(1 for k in old_bad if k in errors and errors[k] >= 160.0),
            "bad_to_absent": sum(1 for k in old_bad if k not in errors),
            "new_bad": sum(1 for k, v in errors.items() if v >= 160.0 and k not in old_bad),
            "lost_good": sum(1 for k, v in ref_errors.items() if v < 80.0 and errors.get(k, math.inf) >= 80.0),
        })
    return summary, errors


def fold_summaries(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    P = sum(x["P"] for x in items)
    sum_err = sum(x["sum_err_cm"] for x in items)
    out = {
        "N": sum(x["N"] for x in items),
        "G": sum(x["G"] for x in items),
        "M": sum(x["M"] for x in items),
        "P": P,
        "K": sum(x["K"] for x in items),
        "ge160": sum(x["ge160"] for x in items),
        "mean_cm": round(sum_err / P, 3) if P else None,
        "max_consecutive_wrong_bind_frames": max((x["max_consecutive_wrong_bind_frames"] for x in items), default=0),
        "max_consecutive_wrong_bind_s": max((x["max_consecutive_wrong_bind_s"] for x in items), default=0.0),
    }
    for k in ("bad_to_good", "bad_to_mid", "bad_still_bad", "bad_to_absent", "new_bad", "lost_good"):
        if all(k in x for x in items):
            out[k] = sum(x[k] for x in items)
    return out


def check_gate(res: Dict[str, Any]) -> Dict[str, Any]:
    e_all = res["overall_8"]["enemy"]
    pat_b_k = sum(res["runs"][r]["enemy"]["K"] for r in PRIMARY_B)
    pat_r_k = sum(res["runs"][r]["enemy"]["K"] for r in PRIMARY_R)
    ho_r_k = res["runs"]["ho_cam_pat_R_fus"]["enemy"]["K"]
    ho_b_r1_k = res["runs"]["ho_cam_pat_B_fus"]["hero"]["K"]
    checks = {
        "8group_enemy_K_ge_7668": (e_all["K"], e_all["K"] >= 7668),
        "8group_enemy_ge160_le_39": (e_all["ge160"], e_all["ge160"] <= 39),
        "primary_B_enemy_K_ge_2915": (pat_b_k, pat_b_k >= 2915),
        "primary_R_enemy_K_ge_3021": (pat_r_k, pat_r_k >= 3021),
        "holdout_R_enemy_K_ge_999": (ho_r_k, ho_r_k >= 999),
        "holdout_B_R1_K_ge_168": (ho_b_r1_k, ho_b_r1_k >= 168),
    }
    return {"passed": all(ok for _, ok in checks.values()), "checks": {k: {"value": v, "ok": ok} for k, (v, ok) in checks.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--r4-root", type=Path, required=True)
    ap.add_argument("--bin-sim", type=Path, required=True)
    ap.add_argument("--bin-main", type=Path, default=None)
    ap.add_argument("--ref-age-json", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--write-overlay", type=Path, default=None)
    args = ap.parse_args()

    run_data = {}
    for rn in R4_RUNS:
        d = args.r4_root / rn
        frames = load_jsonl(d / "diag" / "diag_frames.jsonl")
        gt = load_jsonl(d / "eval.jsonl")
        side = gt[0]["side"][0].upper()
        enemy_p = "R" if side == "B" else "B"
        run_data[rn] = (d / "diag" / "diag_frames.jsonl", frames, gt, side, enemy_p)

    ref_age = json.loads(args.ref_age_json.read_text(encoding="utf-8")) if args.ref_age_json else None
    results: Dict[str, Any] = {}
    base_errors: Dict[str, Dict[str, Dict[tuple[int, str], float]]] = {}
    dual_branch_matches = 0
    dual_branch_checked = 0

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for fname, opts in DEFAULT_FACTORS:
            opt_path = td_p / f"{fname}.json"
            opt_path.write_text(json.dumps(opts), encoding="utf-8")
            per_run: Dict[str, Any] = {}
            for rn in R4_RUNS:
                diag_path, frames, gt, side, enemy_p = run_data[rn]
                out_sim = subprocess.check_output([str(args.bin_sim), str(diag_path), str(opt_path)])
                sha_sim = hashlib.sha256(out_sim).hexdigest()
                if args.bin_main is not None:
                    out_main = subprocess.check_output([str(args.bin_main), str(diag_path), str(opt_path)])
                    dual_branch_checked += 1
                    if out_main != out_sim:
                        raise RuntimeError(f"Dual-branch mismatch on {fname}/{rn}!")
                    dual_branch_matches += 1

                rrows = [json.loads(l) for l in out_sim.splitlines() if l.strip()]
                last_rr = rrows[-1] if rrows else {}
                r_out: Dict[str, Any] = {
                    "sha256": sha_sim,
                    "unknown_conf_matches": last_rr.get("unknown_conf_matches", 0),
                }
                if "tracker_replay_stats" in last_rr:
                    r_out["tracker_replay_stats"] = last_rr["tracker_replay_stats"]
                for grp, pref in (("enemy", enemy_p), ("ally", side), ("hero", enemy_p + "1")):
                    ref_e = None if fname == "B0_baseline" else base_errors[rn][grp]
                    sm, errs = score_run(frames, gt, rrows, pref, ref_errors=ref_e)
                    if fname == "B0_baseline":
                        base_errors.setdefault(rn, {})[grp] = errs
                    r_out[grp] = sm
                per_run[rn] = r_out

                # Cross-check baseline & blunt timeouts against r4_identity_age.json.
                if ref_age is not None and fname in ("B0_baseline", "T_0.5", "T_1.5", "T_3.0"):
                    age_key = "0" if fname == "B0_baseline" else fname.split("_", 1)[1]
                    want = ref_age[rn][age_key]["enemy"]
                    got = r_out["enemy"]
                    if (got["P"], got["K"], got["ge160"]) != (want["P"], want["K"], want["ge160"]):
                        raise RuntimeError(f"Ref mismatch {fname}/{rn}: got {got} != want {want}")

            overall_8 = {g: fold_summaries([per_run[r][g] for r in R4_RUNS]) for g in ("enemy", "ally", "hero")}
            primary_6 = {g: fold_summaries([per_run[r][g] for r in PRIMARY_B + PRIMARY_R]) for g in ("enemy", "ally", "hero")}
            holdout_2 = {g: fold_summaries([per_run[r][g] for r in ("ho_cam_pat_B_fus", "ho_cam_pat_R_fus")]) for g in ("enemy", "ally", "hero")}
            mode_name = str(opts.get("mode", "identity_only"))
            tr_stats_agg: Dict[str, int] = {}
            if mode_name == "tracker_replay":
                for k in ("unmatched_src_tracks", "unmatched_replay_tracks", "missing_sim_pos_dets", "missing_plate_team_dets"):
                    tr_stats_agg[k] = sum(int((per_run[r].get("tracker_replay_stats") or {}).get(k, 0)) for r in R4_RUNS)
            entry = {
                "family": mode_name,
                "options": opts,
                "overall_8": overall_8,
                "primary_6": primary_6,
                "holdout_2": holdout_2,
                "runs": per_run,
            }
            if tr_stats_agg:
                entry["tracker_replay_stats"] = tr_stats_agg
                entry["eligible_for_identity_only_selection"] = False
            else:
                entry["eligible_for_identity_only_selection"] = True
            entry["gate"] = check_gate(entry)
            results[fname] = entry

            e = overall_8["enemy"]
            ho_r1 = per_run["ho_cam_pat_B_fus"]["hero"]
            print(
                f"{fname:30s} | 8g E: P={e['P']} K={e['K']} ge160={e['ge160']:3d} mean={e['mean_cm']:6.3f} "
                f"lost={e.get('lost_good', 0):4d} b2g={e.get('bad_to_good', 0):3d} newB={e.get('new_bad', 0):2d} maxWB={e['max_consecutive_wrong_bind_frames']:3d}f | "
                f"hoB_R1 K={ho_r1['K']:3d} | gate={'PASS' if entry['gate']['passed'] else 'FAIL'}"
            )

    summary = {
        "schema": "rm27.t2_identity_ablation.v1",
        "dual_branch_checked": dual_branch_checked,
        "dual_branch_matches": dual_branch_matches,
        "factors": results,
    }
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {args.out_json} (dual_branch={dual_branch_matches}/{dual_branch_checked} exact)")

    if args.write_overlay is not None:
        # Select best passing identity_only combo strictly from identity_only family (never mixing tracker_replay).
        # Emits ONLY the exact switches evaluated in opts — ZERO silent extra switches!
        passing = [
            (fn, fv) for fn, fv in results.items()
            if fv["gate"]["passed"]
            and fn.startswith(("M_", "COMBO_"))
            and fv.get("family") == "identity_only"
            and fv.get("eligible_for_identity_only_selection", False)
        ]
        if passing:
            passing.sort(key=lambda kv: (kv[1]["overall_8"]["enemy"]["K"], -kv[1]["overall_8"]["enemy"]["ge160"], -(kv[1]["overall_8"]["enemy"]["mean_cm"] or 999.0)), reverse=True)
            best_name, best_val = passing[0]
            opts = best_val["options"]
            vt_keys = (
                "restrict_lost_low_conf_reacq",
                "max_lost_low_reacq_seconds",
                "lost_low_reacq_max_cost",
                "suspicious_reacq_lost_seconds",
                "low_conf_position_keep_max_cost",
            )
            overlay: Dict[str, Any] = {
                "selected_from_t2": best_name,
                "family": "identity_only",
                "identity": {
                    k: v for k, v in opts.items()
                    if k not in ("mode",) + vt_keys
                },
            }
            vt_section = {k: opts[k] for k in vt_keys if k in opts}
            if vt_section:
                overlay["vehicle_tracker"] = vt_section
            args.write_overlay.write_text(yaml.safe_dump(overlay, sort_keys=False), encoding="utf-8")
            eff_path = args.write_overlay.with_suffix(".effective_config.json")
            eff_payload = {
                "schema": "rm27.u4_effective_overlay.v1",
                "selected_from_t2": best_name,
                "family": "identity_only",
                "evaluated_options": opts,
                "emitted_overlay": overlay,
                "silent_extra_switches_injected": False,
            }
            eff_path.write_text(json.dumps(eff_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote exact candidate overlay ({best_name}) to {args.write_overlay} and {eff_path}")
        else:
            print("WARNING: No identity_only factor cleared all T2 offline gates; overlay NOT written.")


if __name__ == "__main__":
    main()
