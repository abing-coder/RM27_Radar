"""Step 3 config & replay allowlist checks for algorithm.identity.reacq_conflict_guard."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _compile_replay(tmp_path: Path) -> Path:
    exe = tmp_path / "replay_identity_ablation"
    cflags = subprocess.check_output(
        ["pkg-config", "--cflags", "--libs", "opencv4"], text=True
    ).split()
    cmd = [
        "c++", "-std=c++17", "-O1",
        f"-I{REPO_ROOT / 'cpp/include'}",
        "-I/usr/include/eigen3",
        str(REPO_ROOT / "tools/replay_identity_ablation.cpp"),
        str(REPO_ROOT / "cpp/src/tracker.cpp"),
        str(REPO_ROOT / "cpp/src/kalman.cpp"),
        str(REPO_ROOT / "cpp/src/blind_zone.cpp"),
        *cflags,
        "-o", str(exe),
    ]
    subprocess.check_call(cmd)
    return exe


def _compile_cfg_probe(tmp_path: Path) -> Path:
    src = tmp_path / "cfg_probe.cpp"
    src.write_text(
        """
#include "radar/config.hpp"
#include <iostream>
int main(int argc, char** argv) {
  if (argc != 2) return 2;
  auto cfg = radar::load_radar_config(argv[1]);
  std::cout << (cfg.identity.reacq_conflict_guard ? "true" : "false") << "\\n";
  return 0;
}
""",
        encoding="utf-8",
    )
    exe = tmp_path / "cfg_probe"
    cflags = subprocess.check_output(
        ["pkg-config", "--cflags", "--libs", "opencv4"], text=True
    ).split()
    cmd = [
        "c++", "-std=c++17", "-O1",
        f"-I{REPO_ROOT / 'cpp/include'}",
        "-I/usr/include/eigen3",
        str(src),
        str(REPO_ROOT / "cpp/src/config.cpp"),
        str(REPO_ROOT / "cpp/src/projection_anchor.cpp"),
        *cflags,
        "-lyaml-cpp",
        "-o", str(exe),
    ]
    subprocess.check_call(cmd)
    return exe


def test_default_reacq_conflict_guard_is_false_in_configs(tmp_path: Path) -> None:
    exe = _compile_cfg_probe(tmp_path)
    checked = 0
    for rel in ("config.yaml", "configs/sim.yaml", "configs/competition.yaml", "configs/demo.yaml", "configs/offline_video_template.yaml"):
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        id_cfg = (raw.get("algorithm") or {}).get("identity") or {}
        assert id_cfg.get("reacq_conflict_guard", False) is False, f"{rel} must default off"
        out = subprocess.check_output([str(exe), str(path)], text=True).strip()
        assert out == "false", f"{rel} parsed as {out}"
        checked += 1
    assert checked >= 1


def test_yaml_override_reacq_conflict_guard_true(tmp_path: Path) -> None:
    exe = _compile_cfg_probe(tmp_path)
    cfg_path = tmp_path / "override.yaml"
    cfg_path.write_text(
        yaml.safe_dump({"algorithm": {"identity": {"reacq_conflict_guard": True}}}),
        encoding="utf-8",
    )
    out = subprocess.check_output([str(exe), str(cfg_path)], text=True).strip()
    assert out == "true"


def test_replay_identity_ablation_rejects_unknown_option(tmp_path: Path) -> None:
    exe = _compile_replay(tmp_path)
    diag = tmp_path / "diag.jsonl"
    diag.write_text(
        json.dumps({
            "run_id": "r1",
            "sim_epoch": 0,
            "proc_seq": 1,
            "image_stamp_ns": 100000000,
            "raw_car_detections": [],
            "tracks": [],
        }) + "\n",
        encoding="utf-8",
    )
    opt = tmp_path / "bad_opts.json"
    opt.write_text(json.dumps({"mode": "identity_only", "nonexistent_option_xyz": True}), encoding="utf-8")
    res = subprocess.run([str(exe), str(diag), str(opt)], capture_output=True, text=True)
    assert res.returncode != 0, f"expected non-zero exit for unknown key, got {res.returncode}: {res.stdout}"
    assert "nonexistent_option_xyz" in (res.stderr + res.stdout)
