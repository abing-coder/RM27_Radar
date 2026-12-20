"""R3 tests: synthetic anchor ratio sensitivity proof + real C++ tracker ablation sanity."""
from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import eval_m2_anchors_and_geometry as em2  # noqa: E402


def test_r3_synthetic_anchor_winner_flips_with_q() -> None:
    winners = {}
    for q in (0.85, 0.92, 1.00):
        res = em2.run_comparison(box_foot_ratio_q=q)
        assert "sensitivity_only_warning" in res
        means = {k: v["metrics"]["mean_cm"] for k, v in res["anchors_on_G0"].items()}
        winners[q] = min(means, key=means.get)
    assert winners[0.85] == "A2_armor_bottom_150", winners
    assert winners[0.92] == "A0_car_bottom_092", winners
    assert winners[1.00] == "A1_car_bottom_100", winners


def test_r3_real_cpp_tracker_ablation_runs(tmp_path: Path) -> None:
    replay_bin = None
    env_bin = os.environ.get("RM27_REPLAY_CPP_BIN")
    if env_bin and Path(env_bin).is_file():
        replay_bin = Path(env_bin)
    elif (ROOT / "cpp" / "build" / "monocular_replay_cpp").is_file():
        replay_bin = ROOT / "cpp" / "build" / "monocular_replay_cpp"
    if replay_bin is None:
        pytest.skip("monocular_replay_cpp not found (set RM27_REPLAY_CPP_BIN)")

    import eval_r3_tracker_ablation as era  # noqa: E402

    out_json = tmp_path / "r3_ablation.json"
    rep = era.run_ablation(replay_bin, out_json)
    assert rep["schema"] == "rm27.r3_cpp_tracker_ablation.v1"
    assert "identity_ablation" in rep and "filter_ablation" in rep and "blind_zone_ablation" in rep
    assert rep["filter_ablation"]["none"]["static_rmse_cm"] is not None
    assert rep["filter_ablation"]["kalman"]["static_rmse_cm"] is not None
    assert rep["filter_ablation"]["sliding_window_5"]["static_rmse_cm"] is not None
