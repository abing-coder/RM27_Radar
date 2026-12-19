"""Offline audit of the eight-car route sampler and original Stage 4 JSONL files.

Run without flags for the forward regression check. Exit 1 means route mismatch.
--logs accepts the p4_ablation directory. --cad requires the external manifest.
"""
import argparse
import json
import math
import sys
from bisect import bisect_left
from collections import Counter
from itertools import accumulate, combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sim/scripts"))
import sim_scenes as scenes

SPECS = {s.target: s for s in scenes.get_scene("rules_2027_8car").values()}


def route(spec):
    points = spec.waypoints + spec.waypoints[:1]
    edges = list(zip(points, points[1:]))
    ends = list(accumulate(math.dist(a[:2], b[:2]) for a, b in edges))

    def reference(t):
        arc = (t * spec.speed_mps) % ends[-1]
        i = bisect_left(ends, arc)
        start = ends[i - 1] if i else 0
        fraction = (arc - start) / (ends[i] - start)
        a, b = edges[i]
        return tuple(x + fraction * (y - x) for x, y in zip(a[:3], b[:3]))

    return reference, ends


def observed(spec, t):
    return scenes.sample_closed_route_6dof(spec.waypoints, spec.speed_mps, t)[:3]


def check_routes():
    errors = 0
    for name, spec in SPECS.items():
        ref, ends = route(spec)
        misses = []
        for i, (a, b) in enumerate(zip([0.0] + ends, ends)):
            t = (a + b) / (2 * spec.speed_mps)
            if math.dist(ref(t), observed(spec, t)) > 1e-6:
                misses.append(i + 1)
        errors += len(misses)
        print(name, "incorrect segment midpoints (1-based)", misses)
    spec = SPECS["R1"]
    print("R1 3s expected", route(spec)[0](3)[:2], "got", observed(spec, 3)[:2])
    return errors


def clearance():
    import robot_profiles as profiles

    manifest = profiles.load_converted_manifest()
    if not manifest:
        raise FileNotFoundError("CAD manifest required")
    radii = {k: manifest["roles"][k[1]]["swept_radius_m"] for k in SPECS}
    refs = {k: route(s)[0] for k, s in SPECS.items()}
    for mode in ("runtime", "reference"):
        minima = []
        for i in range(1201):
            t = i * 0.05
            xy = {k: (observed(s, t) if mode == "runtime" else refs[k](t))[:2]
                  for k, s in SPECS.items()}
            minima.append(min((math.dist(xy[a], xy[b]) - radii[a] - radii[b], t, a, b)
                              for a, b in combinations(SPECS, 2)))
        print(mode, "min clearance (m, s, pair)", min(minima))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def compare_projectors(root):
    """Reuse historical labels and 120 ms GT lookup to isolate common-set bias."""
    import cv2
    import numpy as np
    import audit_field_terrain as terrain
    import eval_e2_projection as e2
    import label_patrol_tracks_independent as labels

    audit = terrain.FieldCollisionAudit()
    bundle = e2.RayMeshOpen3DProjector.build_scene_from_audit(audit)
    mask = cv2.imread(str(Path(__file__).resolve().parents[2] / "assets/maps/2027/map_mask27.png"))
    for color in ("blue", "red"):
        folder = root / f"V6_full_{color}_patrol"
        side = color[0].upper()
        series = labels.load_gt_series(folder / "eval.gt.jsonl")
        cam = e2.PinholeCameraModel.from_profile("rm27_s98", side)
        h = np.load(folder / "run/worlds" / f"arrays_sim_{color}.npy")
        projectors = [
            e2.Homography2LayerProjector(side, h_pair=h, mask_img=mask),
            e2.LocalTerrainPlanesProjector(cam, audit=audit, mask_img=mask),
            e2.RayMeshOpen3DProjector(cam, bundle),
        ]
        tracks = {r["proc_seq"]: r["tracks"] for r in rows(folder / "independent_labels.jsonl")}
        states, common, dropped = Counter(), [], []
        for r in rows(folder / "diag/diag_frames.jsonl"):
            gt = labels.lookup_frame_gt(series, r["image_stamp_ns"], max_dt_ns=120_000_000)
            for tr in r["tracks"]:
                info = tracks[r["proc_seq"]].get(str(tr["track_id"]), {})
                k = info.get("true_label", "")
                if k not in gt or info.get("unjudgeable") or not tr.get("proj_input_px"):
                    continue
                states[tr["final_state"]] += 1
                results = [p.project(*tr["proj_input_px"]) for p in projectors]
                if all(v.ok and v.referee_xy_cm is not None for v in results):
                    xy = gt[k]["x_cm"], gt[k]["y_cm"]
                    common.append([math.dist(v.referee_xy_cm, xy) for v in results])
                else:
                    dropped.append((r["proc_seq"], k, [v.invalid_reason for v in results]))
        print(color, "input states", dict(states), "common", len(common), "dropped", dropped)
        if common:
            print("G0/G1/G2 mean", np.mean(common, axis=0), "P95", np.percentile(common, 95, axis=0))


def check_logs(folder):
    errors = []
    g, pairs, good = Counter(), Counter(), Counter()
    seen = set()
    for row in rows(folder / "eval.jsonl"):
        key = row["run_id"], row["sim_epoch"], row["proc_seq"]
        if key in seen or set(row["robots"]) != set(SPECS):
            raise ValueError((folder.name, key))
        seen.add(key)
        enemy = {"blue": "R", "red": "B"}[row["side"]]
        for k, r in row["robots"].items():
            if r["gt_status"] != "ok":
                continue
            g[k] += 1
            if r["state"] != "measured":
                continue
            err = math.dist(r["vis_xy"], r["gt_xy"])
            if not math.isclose(err, r["err_cm"], abs_tol=0.001):
                raise ValueError((key, k, err))
            errors.append(err)
            pairs[k] += 1
            if err < 80:
                good[k] += 1
    summary = json.loads((folder / "summary.json").read_text())["eval_e2e"]
    mean = round(sum(errors) / len(errors), 3) if errors else None
    counts = len(seen), sum(g.values()), len(errors), mean
    if counts != tuple(summary[k] for k in ("frames", "G", "P_pairs", "mean_cm")):
        raise ValueError((folder.name, counts, summary))
    jumps, prev = Counter(), {}
    for r in rows(folder / "eval.gt.jsonl"):
        k = r["run_id"], r["sim_epoch"], r["target"]
        t, xy = r["stamp_ns"], (r["x_cm"], r["y_cm"])
        if k in prev:
            t0, last = prev[k]
            if 0 < t - t0 < 200_000_000 and math.dist(xy, last) > 100:
                jumps[k[-1]] += 1
        prev[k] = t, xy
    totals = [sum(c[k] for k in SPECS if k.startswith(enemy)) for c in (g, pairs, good)]
    print(folder.name, "frames/G/P/mean", counts, "enemy G/P/<80", totals,
          "P per ID", dict(pairs), "GT jumps >1m in <200ms", sum(jumps.values()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--logs", type=Path)
    ap.add_argument("--cad", action="store_true")
    ap.add_argument("--projectors", action="store_true", help="Replay original V6 labels with Open3D")
    args = ap.parse_args()
    if args.projectors and not args.logs:
        ap.error("--projectors requires --logs")
    failed = check_routes()
    if args.cad:
        clearance()
    if args.logs:
        files = sorted(args.logs.glob("V*/eval.jsonl"))
        if not files:
            ap.error("No V*/eval.jsonl files found")
        for f in files:
            check_logs(f.parent)
        if args.projectors:
            compare_projectors(args.logs)
    sys.exit(int(failed > 0))
