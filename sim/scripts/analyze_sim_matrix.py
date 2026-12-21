#!/usr/bin/env python3
"""Clean repo-relative Gazebo simulation matrix analyzer (sim/gazebo only).

Uses true detection-independent 3D visibility (visibility_eval.py), sim_eval recompute,
and rule_replay_2027 3x3 link matrix. Zero hardcoded user paths.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sim" / "scripts"))

import rule_replay_2027 as rr  # noqa: E402
import sim_eval  # noqa: E402
import visibility_eval as ve  # noqa: E402


def _pct(vals: Sequence[float], q: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    idx = (len(s) - 1) * q
    lo = int(math.floor(idx))
    hi = min(lo + 1, len(s) - 1)
    f = idx - lo
    return s[lo] * (1.0 - f) + s[hi] * f


def _fold_metrics(errs: List[float], N: int, G: int, M: int, P: int, K: int, ge160: int,
                  hold: int, blind: int, miss: int, inv: int, rejects: Counter) -> Dict[str, Any]:
    return {
        "N": N, "G": G, "M": M, "P": P, "K_lt80": K,
        "hold": hold, "blind": blind, "miss": miss, "inv": inv,
        "P_over_G": round(P / G, 4) if G else None,
        "K_over_G": round(K / G, 4) if G else None,
        "K_over_N": round(K / N, 4) if N else None,
        "ge160_over_G": round(ge160 / G, 4) if G else None,
        "mean_cm": round(statistics.mean(errs), 2) if errs else None,
        "p50_cm": round(_pct(errs, 0.50), 2) if errs else None,
        "p95_cm": round(_pct(errs, 0.95), 2) if errs else None,
        "max_cm": round(max(errs), 2) if errs else None,
        "ge_160": ge160,
        "rejects": dict(rejects),
    }


def analyze_run_dir(run_dir: Path, *, cam_profile: str, robot_profile: str,
                    side: str, terrain_scene: Any = None, compute_vis: bool = True,
                    log_path: Optional[Path] = None) -> Dict[str, Any]:
    ev = run_dir / "eval.jsonl"
    rows = [json.loads(l) for l in ev.read_text(encoding="utf-8").splitlines() if l.strip()]
    ts = [int(r["image_stamp_ns"]) for r in rows if r.get("image_stamp_ns") is not None]
    span_s = round((max(ts) - min(ts)) / 1e9, 3) if len(ts) >= 2 else 0.0
    eff_fps = round((len(rows) - 1) / span_s, 3) if span_s > 0 else 0.0
    recomp = sim_eval.recompute_jsonl_summary(ev)
    side_u = "B" if side.upper().startswith("B") else "R"
    enemy_p = "R" if side_u == "B" else "B"

    per_robot: Dict[str, Dict[str, Any]] = {}
    all_r = sorted(rows[0]["robots"].keys())
    for rid in all_r:
        per_robot[rid] = {"errs": [], "N": 0, "G": 0, "M": 0, "P": 0, "K": 0, "ge160": 0, "hold": 0, "blind": 0, "miss": 0, "inv": 0, "rej": Counter()}
    for r in rows:
        for rid, slot in r["robots"].items():
            st = per_robot[rid]
            st["N"] += 1
            gt_ok = slot.get("gt_status") == "ok" and slot.get("gt_xy") is not None
            if gt_ok:
                st["G"] += 1
            else:
                st["rej"][slot.get("reject_reason") or slot.get("gt_status") or "no_gt"] += 1
            s = slot.get("state")
            if s == "measured":
                st["M"] += 1
                if gt_ok and slot.get("err_cm") is not None:
                    vis_xy = slot.get("vis_xy")
                    gt_xy = slot.get("gt_xy")
                    if vis_xy is not None and gt_xy is not None:
                        e = math.hypot(float(vis_xy[0]) - float(gt_xy[0]), float(vis_xy[1]) - float(gt_xy[1]))
                    else:
                        e = float(slot["err_cm"])
                    st["P"] += 1
                    st["errs"].append(e)
                    lt80 = slot.get("err_lt_80")
                    if (bool(lt80) if lt80 is not None else (e < 80.0)):
                        st["K"] += 1
                    ge160 = slot.get("err_ge_160")
                    if (bool(ge160) if ge160 is not None else (e >= 160.0)):
                        st["ge160"] += 1
            elif s == "occlusion_hold":
                st["hold"] += 1
            elif s == "blind_prediction":
                st["blind"] += 1
            elif s == "invalid":
                st["inv"] += 1
            else:
                st["miss"] += 1

    def fold(rids: Sequence[str]) -> tuple[Dict[str, Any], List[float]]:
        errs: List[float] = []
        N = G = M = P = K = ge160 = hold = blind = miss = inv = 0
        rej: Counter = Counter()
        for rid in rids:
            st = per_robot[rid]
            errs.extend(st["errs"])
            N += st["N"]; G += st["G"]; M += st["M"]; P += st["P"]; K += st["K"]; ge160 += st["ge160"]
            hold += st["hold"]; blind += st["blind"]; miss += st["miss"]; inv += st["inv"]
            rej.update(st["rej"])
        return _fold_metrics(errs, N, G, M, P, K, ge160, hold, blind, miss, inv, rej), errs

    enemy_r = [r for r in all_r if r.startswith(enemy_p)]
    ally_r = [r for r in all_r if r.startswith(side_u)]
    vis = None
    diag_p = run_dir / "diag" / "diag_frames.jsonl"
    gt_p = run_dir / "eval.gt.jsonl"
    if compute_vis and diag_p.exists() and gt_p.exists():
        vis = ve.evaluate_sequence_visibility(
            diag_jsonl=diag_p, gt_jsonl=gt_p, eval_jsonl=ev,
            side=side_u, robot_profile=robot_profile, camera_profile=cam_profile,
            terrain_scene=terrain_scene,
        )

    proc_stats = (run_dir / "proc_stats.txt").read_text().strip() if (run_dir / "proc_stats.txt").exists() else None
    drops = (run_dir / "eval.drops.jsonl").stat().st_size if (run_dir / "eval.drops.jsonl").exists() else None
    gt_poll_bad = 0
    if log_path is not None and log_path.exists():
        gt_poll_bad = sum(1 for ln in log_path.read_text(errors="ignore").splitlines() if "gt_poll=" in ln and "gt_poll=ok" not in ln)

    all_sm, all_errs = fold(all_r)
    enemy_sm, enemy_errs = fold(enemy_r)
    ally_sm, ally_errs = fold(ally_r)
    return {
        "name": run_dir.name,
        "side": side_u,
        "camera_profile": cam_profile,
        "robot_profile": robot_profile,
        "frames": len(rows),
        "sim_span_s": span_s,
        "effective_fps": eff_fps,
        "drops_bytes": drops,
        "gt_poll_non_ok": gt_poll_bad,
        "proc_stats": proc_stats,
        "recompute": {k: recomp[k] for k in ("N", "G", "M", "P_pairs", "mean_cm", "median_cm", "p95_cm", "max_cm", "coverage", "pair_rate")},
        "all": all_sm,
        "enemy": enemy_sm,
        "ally": ally_sm,
        "_raw_errs": {"all": all_errs, "enemy": enemy_errs, "ally": ally_errs},
        "per_robot": {rid: _fold_metrics(st["errs"], st["N"], st["G"], st["M"], st["P"], st["K"], st["ge160"], st["hold"], st["blind"], st["miss"], st["inv"], st["rej"]) for rid, st in per_robot.items()},
        "visibility_true": vis,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest-json", type=Path, required=True, help="List of {dir, group, side, cam, robot, log?}")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--no-open3d", action="store_true")
    ap.add_argument("--rule-replay", nargs="*", default=[], help="Run names for 3x3 rule replay")
    args = ap.parse_args()

    spec = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    scene = None if args.no_open3d else ve.try_load_terrain_scene()
    runs: Dict[str, Any] = {}
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for item in spec:
        rd = Path(item["dir"])
        if not (rd / "eval.jsonl").exists():
            continue
        res = analyze_run_dir(
            rd,
            cam_profile=item["cam"],
            robot_profile=item["robot"],
            side=item["side"],
            terrain_scene=scene,
            log_path=Path(item["log"]) if item.get("log") else None,
        )
        res["group"] = item["group"]
        runs[rd.name] = res
        groups.setdefault(item["group"], []).append(res)

    grp_sum: Dict[str, Any] = {}
    for gk, items in groups.items():
        def agg(scope: str) -> Dict[str, Any]:
            vs = [it["visibility_true"][scope] for it in items if it.get("visibility_true")]
            v_car = sum(v["V_car"] for v in vs)
            v_armor = sum(v["V_armor"] for v in vs)
            v_cm = sum(v["visible_car_matched"] for v in vs)
            v_id = sum(v["visible_correct_id"] for v in vs)
            v_gd = sum(v["visible_gt_denom"] for v in vs)
            v_gk = sum(v["visible_gt_k"] for v in vs)
            ks = [it[scope]["K_over_G"] for it in items if it[scope]["K_over_G"] is not None]
            ms = [it[scope]["mean_cm"] for it in items if it[scope]["mean_cm"] is not None]
            p95s = [it[scope]["p95_cm"] for it in items if it[scope]["p95_cm"] is not None]
            pooled_errs: List[float] = []
            for it in items:
                pooled_errs.extend((it.get("_raw_errs") or {}).get(scope) or [])
            N_tot = sum(it[scope]["N"] for it in items)
            G_tot = sum(it[scope]["G"] for it in items)
            P_tot = sum(it[scope]["P"] for it in items)
            K_tot = sum(it[scope]["K_lt80"] for it in items)
            ge160_tot = sum(it[scope]["ge_160"] for it in items)
            rej_tot = sum(sum((it[scope].get("rejects") or {}).values()) for it in items)
            return {
                "n_runs": len(items),
                "span_s": [min(it["sim_span_s"] for it in items), max(it["sim_span_s"] for it in items)],
                "N_total": N_tot,
                "K_total": K_tot,
                "P_total": P_tot,
                "G_total": G_tot,
                "ge160_total": ge160_tot,
                "K_over_G_pooled": round(K_tot / G_tot, 4) if G_tot else None,
                "ge160_over_G_pooled": round(ge160_tot / G_tot, 4) if G_tot else None,
                "reject_rate_total": round(rej_tot / N_tot, 4) if N_tot else None,
                "K_over_G_mean": round(statistics.mean(ks), 4) if ks else None,
                "K_over_G_std": round(statistics.stdev(ks), 4) if len(ks) >= 2 else 0.0,
                "pooled_mean_cm": round(statistics.mean(pooled_errs), 2) if pooled_errs else None,
                "pooled_p95_cm": round(_pct(pooled_errs, 0.95), 2) if pooled_errs else None,
                "mean_cm": round(statistics.mean(ms), 2) if ms else None,
                "mean_cm_std": round(statistics.stdev(ms), 2) if len(ms) >= 2 else 0.0,
                "p95_cm_mean": round(statistics.mean(p95s), 2) if p95s else None,
                "V_car_total": v_car,
                "V_armor_total": v_armor,
                "visible_car_match_rate": round(v_cm / v_car, 4) if v_car else None,
                "visible_correct_id_rate": round(v_id / v_car, 4) if v_car else None,
                "visible_gt_k_rate": round(v_gk / v_gd, 4) if v_gd else None,
            }
        a_modes = sorted({it["visibility_true"].get("armor_visibility_mode", "none") for it in items if it.get("visibility_true")})
        grp_sum[gk] = {"enemy": agg("enemy"), "ally": agg("ally"), "armor_visibility_modes": a_modes}

    rr_out: Dict[str, Any] = {}
    for rn in args.rule_replay:
        match = [Path(it["dir"]) for it in spec if Path(it["dir"]).name == rn]
        if not match:
            continue
        rd = match[0]
        rows = []
        for d in (0, 130, 200):
            for l in (0.0, 0.01, 0.03):
                rp = rr.replay_stage_b_jsonl(rd / "eval.jsonl", gt_jsonl_path=rd / "eval.gt.jsonl",
                                             link_delay_ms=float(d), packet_loss_rate=l, seed=42)["rule_replay"]
                rows.append({
                    "delay_ms": d, "loss": l, "dur_s": round(rp["duration_s"], 3),
                    "vuln_s": round(rp["opponent_union_vulnerable_s"], 3),
                    "dbl_unlocks": rp["double_vulnerability_unlocks"],
                    "dbl_s": round(rp["double_vulnerability_duration_available_s"], 3),
                    "tx_att": rp["tx_attempts"], "tx_deliv": rp["tx_delivered"], "tx_drop": rp["tx_dropped"],
                })
        rr_out[rn] = rows

    for res in runs.values():
        res.pop("_raw_errs", None)
    payload = {
        "schema": "rm27.t3_sim_matrix_summary.v1",
        "occlusion_backend": "open3d_cad_mesh+aabb" if scene is not None else "analytical_pedestal+robot_aabb",
        "runs": runs,
        "groups": grp_sum,
        "rule_replay_3x3": rr_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out_json} ({len(runs)} runs, backend={payload['occlusion_backend']})")
    for gk, gv in sorted(grp_sum.items()):
        e = gv["enemy"]
        print(f"  {gk:36s}: n={e['n_runs']} K={e['K_total']:4d}/{e['G_total']:4d} ge160={e['ge160_total']:3d} "
              f"mean={e['mean_cm']} V_car={e['V_car_total']} match={e['visible_car_match_rate']} "
              f"id_rec={e['visible_correct_id_rate']} k_rec={e['visible_gt_k_rate']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
