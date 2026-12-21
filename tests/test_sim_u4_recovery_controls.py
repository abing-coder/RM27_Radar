"""Controls for separating camera timestamps from wall-clock processing durations."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim/scripts"))
import audit_u4_recovery as audit


def row(age_ms):
    return dict(avail_sim_stamp_ns=1_000_000_000 + age_ms * 1_000_000,
                image_stamp_ns=1_000_000_000, sim_epoch=1, avail_sim_epoch=1,
                rx_mono_s=20., proc_done_mono_s=20.05)


def test_availability_boundary_and_mode_labels(tmp_path, monkeypatch):
    calls = []

    def replay(path, **kw):
        assert kw["max_frame_age_s"] == .5
        assert kw["tx_rate_hz"] == 4.8
        calls.append(kw["availability_mode"])
        return {"rule_replay": dict(scheduled_ticks=4, tx_attempts=len(calls),
                                    stale_ticks=4-len(calls), opponent_union_vulnerable_s=0,
                                    double_vulnerability_unlocks=0)}

    monkeypatch.setattr(audit, "replay_stage_b_jsonl", replay)
    out = audit.timing(tmp_path, [row(500), row(502)])
    assert out["already_stale_frames"] == 1
    assert out["median_capture_to_available_sim_ms"] == 501
    assert out["median_receive_to_done_wall_ms"] == 50
    assert calls == ["measured_sim_clock", "ideal_zero_latency", "wall_infer_approx"]
    assert out["measured_sim_clock"]["tx_attempts"] == 1


@pytest.mark.parametrize("override", [{"avail_sim_epoch": 2}, {"proc_done_mono_s": 19.},
                                      {"avail_sim_stamp_ns": 0}])
def test_mixed_or_negative_clocks_rejected(tmp_path, override):
    with pytest.raises(ValueError):
        audit.timing(tmp_path, [dict(row(50), **override)])


def test_reject_partial_archive(tmp_path):
    (tmp_path / "u4_manifest.json").write_text("[]")
    with pytest.raises(ValueError, match="incomplete"):
        audit.audit(tmp_path, Path("unused"))
