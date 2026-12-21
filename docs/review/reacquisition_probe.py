"""Reproduce two T1 identity failures or prepare controlled Ultra 2025 video variants."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def sequence(case):
    """10 Hz, two distinct vehicle boxes, one target label. No GT or images."""
    for seq in range(1, 25):
        tracks, detections = [], []
        lost = case == "lost" and 15 <= seq <= 16
        for tid in ([1, 2] if case != "lost" and seq >= 19 else [1]):
            vote = ((tid == 1 and seq <= 2) or
                    (tid == 2 and (seq == 19 or (case == "sustained" and seq >= 20))))
            plate = dict(in_roster=True, color_committed=True, resolved_label="R1", confidence=.95)
            box = [tid * 200, 100, tid * 200 + 90, 180]
            tracks.append(dict(track_id=tid, observed=not lost, state="lost" if lost else "confirmed",
                               car_box=box, armor_queried=not lost, has_projection=not lost,
                               proj_clamped=False, raw_proj_referee_xy=[tid * 500, 200],
                               armors=[plate] if vote else []))
            if not lost:
                confidence = .15 if case == "lost" and seq >= 17 else .9
                detections.append(dict(box=box, confidence=confidence))
        yield dict(run_id="probe", sim_epoch=0, proc_seq=seq, image_stamp_ns=seq * 100_000_000,
                   raw_car_detections=detections, tracks=tracks)


def switches(restrict=True, revoke=True, fresh=False):
    return dict(per_label_freshness=True, release_stale_on_challenger=True,
                revoke_unverified_reacq=revoke, reset_filter_on_track_switch=True,
                require_fresh_evidence_for_confirm=fresh,
                restrict_lost_low_conf_reacq=restrict, max_lost_low_reacq_seconds=.6,
                lost_low_reacq_max_cost=.55, suspicious_reacq_lost_seconds=0.0)


def replay(exe, case, fresh):
    opts = dict(mode="tracker_replay", high_confidence=.30, low_confidence=.10,
                min_confidence=.60, min_margin=.15, confirm_hits=2, switch_hits=5,
                **switches(fresh=fresh))
    frames = list(sequence(case))
    with tempfile.TemporaryDirectory() as tmp:
        inp, cfg = Path(tmp) / "frames.jsonl", Path(tmp) / "opts.json"
        inp.write_text("".join(json.dumps(r) + "\n" for r in frames))
        cfg.write_text(json.dumps(opts))
        rows = [json.loads(line) for line in
                subprocess.check_output([exe.resolve(), inp, cfg]).splitlines()]
    keys = ("run_id", "sim_epoch", "proc_seq", "image_stamp_ns")
    if len(rows) != len(frames) or any(a[k] != b[k] for a, b in zip(frames, rows) for k in keys):
        raise ValueError("incomplete or unaligned C++ output")
    owners = [r["measured"].get("R1") for r in rows]
    if owners[1:14] != [1] * 13:
        raise ValueError("positive control failed before loss")
    return owners


def check(exe, fresh):
    lost = replay(exe, "lost", fresh)
    single = replay(exe, "single", fresh)
    sustained = replay(exe, "sustained", fresh)
    result = {
        "fresh": fresh,
        "reissued_without_plate": [i for i, owner in enumerate(lost, 1) if i >= 17 and owner],
        "one_vote_takeover": [i for i, owner in enumerate(single, 1) if i >= 19 and owner == 2],
        "sustained_takeover": [i for i, owner in enumerate(sustained, 1) if i >= 19 and owner == 2],
    }
    print(json.dumps(result))
    return (not result["reissued_without_plate"] and not result["one_vote_takeover"]
            and sustained[-2:] == [2, 2])


def prepare(directory):
    import yaml
    import monocular_video_audit as video

    video.prepare(directory)
    base = (directory / "ultra1500.yaml").read_text()
    for name in ("challenge", "identity", "restrict", "full", "fresh", "color3"):
        cfg = yaml.safe_load(base)
        alg = cfg["algorithm"]
        flags = switches(restrict=name not in ("challenge", "identity"),
                         revoke=name not in ("challenge", "restrict"), fresh=name == "fresh")
        for k, v in flags.items():
            section = "vehicle_tracker" if k.startswith(("restrict_", "max_lost_", "lost_low_", "suspicious_")) else "identity"
            alg[section][k] = v
        alg["armor_roi"]["priority_reacq_budget"] = 2
        if name == "color3":
            cfg["vehicle_color_hold"]["compact_pair_confirmation_count"] = 3
        with (directory / (name + ".yaml")).open("x") as f:
            yaml.safe_dump(cfg, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--exe", type=Path, help="path to compiled tools/replay_identity_ablation.cpp")
    mode.add_argument("--prepare", type=Path, help="write offline video YAMLs to an empty directory")
    ap.add_argument("--check", action="store_true", help="exit 1 for candidate identity violations")
    args = ap.parse_args()
    if args.prepare:
        if args.check:
            ap.error("--check requires --exe")
        prepare(args.prepare)
    else:
        passed = check(args.exe, False)
        check(args.exe, True)  # diagnostic control, not a proposed default
        if args.check and not passed:
            raise SystemExit(1)
