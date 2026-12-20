#!/usr/bin/env python3
"""Read-only dual-branch sync checker for main (competition) and sim/gazebo (simulation)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from compare_replay_outputs import _load_jsonl, compare_replay_rows  # noqa: E402

REQUIRED_MANIFEST_KEYS = (
    "schema_version",
    "branches",
    "pure_shared_files",
    "hybrid_files",
    "required_readmes",
    "branch_only_exceptions",
)


def _git_stdout(repo: Path, args: List[str]) -> Tuple[int, str, str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def validate_manifest_schema(manifest: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if not isinstance(manifest, dict):
        return ["manifest root must be a JSON object"]
    for key in REQUIRED_MANIFEST_KEYS:
        if key not in manifest:
            errors.append(f"missing required manifest field: {key}")
    branches = manifest.get("branches")
    if isinstance(branches, dict):
        for role in ("competition", "simulation"):
            if not branches.get(role):
                errors.append(f"missing branch ref for role '{role}'")
    elif "branches" in manifest:
        errors.append("manifest.branches must be a JSON object")
    req_rm = manifest.get("required_readmes")
    if isinstance(req_rm, dict):
        for br in ("main", "sim/gazebo"):
            if br not in req_rm or not req_rm[br]:
                errors.append(f"required_readmes missing entry for '{br}'")
    return errors


def check_dual_branch_sync(
    repo: Path,
    manifest: Dict[str, Any],
    *,
    main_ref: Optional[str] = None,
    sim_ref: Optional[str] = None,
    changed_files_by_branch: Optional[Dict[str, List[str]]] = None,
    require_readme_on_change: bool = False,
) -> Dict[str, Any]:
    errors: List[str] = validate_manifest_schema(manifest)
    if errors:
        return {"ok": False, "errors": errors, "shared_mismatches": [], "missing_files": [], "checked_shared": 0}

    ref_a = main_ref or str(manifest["branches"]["competition"])
    ref_b = sim_ref or str(manifest["branches"]["simulation"])
    for ref in (ref_a, ref_b):
        rc, _, err = _git_stdout(repo, ["rev-parse", "--verify", f"{ref}^{{commit}}"])
        if rc != 0:
            errors.append(f"missing git ref '{ref}': {err}")
    if errors:
        return {"ok": False, "errors": errors, "shared_mismatches": [], "missing_files": [], "checked_shared": 0}

    shared_mismatches: List[Dict[str, Any]] = []
    missing_files: List[Dict[str, str]] = []
    pure_files = list(manifest.get("pure_shared_files") or [])
    for rel in pure_files:
        rc_a, sha_a, _ = _git_stdout(repo, ["rev-parse", "--verify", f"{ref_a}:{rel}"])
        rc_b, sha_b, _ = _git_stdout(repo, ["rev-parse", "--verify", f"{ref_b}:{rel}"])
        if rc_a != 0 or rc_b != 0:
            missing_files.append({
                "file": rel,
                "present_in_main": "yes" if rc_a == 0 else "no",
                "present_in_sim": "yes" if rc_b == 0 else "no",
            })
        elif sha_a != sha_b:
            shared_mismatches.append({"file": rel, "main_blob": sha_a, "sim_blob": sha_b})

    if require_readme_on_change and changed_files_by_branch:
        for br_key, changed in changed_files_by_branch.items():
            if not changed:
                continue
            reqs = list((manifest.get("required_readmes") or {}).get(br_key) or [])
            # Ignore pure branch-only exception changes only if every changed file is explicitly excepted
            excs = list((manifest.get("branch_only_exceptions") or {}).get(br_key) or [])
            non_exc = [
                f for f in changed
                if not any(f == e or (e.endswith("/") and f.startswith(e)) for e in excs)
            ]
            if non_exc:
                for rm in reqs:
                    if rm not in changed:
                        errors.append(f"branch '{br_key}' changed {non_exc} without updating required README '{rm}'")

    ok = (not errors and not missing_files and not shared_mismatches)
    return {
        "ok": ok,
        "main_ref": ref_a,
        "sim_ref": ref_b,
        "checked_shared": len(pure_files),
        "errors": errors,
        "missing_files": missing_files,
        "shared_mismatches": shared_mismatches,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--main-ref", default=None)
    ap.add_argument("--sim-ref", default=None)
    ap.add_argument("--compare-replay", nargs=2, type=Path, metavar=("MAIN_JSONL", "SIM_JSONL"))
    ap.add_argument("--float-tol-cm", type=float, default=0.01)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    manifest_path = args.manifest or (args.repo / "configs" / "shared_monocular_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    report = check_dual_branch_sync(args.repo, manifest, main_ref=args.main_ref, sim_ref=args.sim_ref)

    if args.compare_replay:
        ra = _load_jsonl(args.compare_replay[0])
        rb = _load_jsonl(args.compare_replay[1])
        r_ok, r_diffs = compare_replay_rows(ra, rb, float_tol_cm=args.float_tol_cm)
        report["replay_parity"] = {"ok": r_ok, "frames_main": len(ra), "frames_sim": len(rb), "diffs": r_diffs}
        if not r_ok:
            report["ok"] = False

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        status = "OK" if report["ok"] else "FAIL"
        print(f"DUAL_BRANCH_SYNC {status}: checked {report['checked_shared']} pure-shared files")
        for e in report["errors"]:
            print(f"  ERROR: {e}")
        for m in report["missing_files"]:
            print(f"  MISSING: {m['file']} (main={m['present_in_main']}, sim={m['present_in_sim']})")
        for mm in report["shared_mismatches"]:
            print(f"  BLOB_DIFF: {mm['file']} (main={mm['main_blob'][:8]}, sim={mm['sim_blob'][:8]})")
        if "replay_parity" in report:
            rp = report["replay_parity"]
            print(f"  REPLAY_PARITY: {'OK' if rp['ok'] else 'FAIL'} ({len(rp['diffs'])} diffs)")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
