"""R4 fixed-track replay scoring with synthetic eight-slot ground truth."""
import json
from pathlib import Path

import pytest
import yaml

from sim.scripts import audit_identity_age as audit


@pytest.fixture
def run(tmp_path, monkeypatch):
    (tmp_path / "run").mkdir()
    (tmp_path / "diag").mkdir()
    cfg = {"global": {"state": "B"}, "projection": {"point_source": "shared_fused"},
           "algorithm": {"identity": dict(decay=.85, min_confidence=.55, min_margin=.12,
                                           confirm_hits=2, switch_hits=5)}}
    (tmp_path / "run/sim.yaml").write_text(yaml.safe_dump(cfg))
    key = dict(run_id="test", proc_seq=1, image_stamp_ns=123, sim_epoch=0)
    frame = dict(**key, rx_seq=3, side="blue", point_source="shared_fused",
                 targets={"R1": dict(state="measured", track_id=1)},
                 tracks=[dict(track_id=1, raw_proj_referee_xy=[260, 100]),
                         dict(track_id=2, raw_proj_referee_xy=[179.4, 100])])
    gt = dict(**key, rx_seq=3, side="blue", robots={
        k: dict(gt_status="ok", gt_xy=[100, 100], state="missing", err_cm=None)
        for k in audit.ROSTER})
    gt["robots"]["R1"].update(state="measured", err_cm=160)
    (tmp_path / "diag/diag_frames.jsonl").write_text(json.dumps(frame))

    def output(cmd):
        by_age = {"0": {"R1": 1}, "1": {"R1": 2}, "2": {}}
        return json.dumps(dict(**key, measured=by_age[cmd[-1]])).encode()

    monkeypatch.setattr(audit.subprocess, "check_output", output)
    return tmp_path, gt


def test_recovered_and_absent_are_distinct(run):
    directory, gt = run
    (directory / "eval.jsonl").write_text(json.dumps(gt))
    rows = audit.audit(Path("stub"), directory, [1, 2])
    assert rows["0"]["enemy"]["ge160"] == 1
    assert rows["1"]["enemy"]["bad_to_good"] == 1
    assert rows["1"]["enemy"]["K"] == 1
    assert rows["2"]["enemy"]["bad_to_absent"] == 1
    assert rows["2"]["enemy"]["K"] == 0
    assert rows["2"]["enemy"]["mean_cm"] is None
    assert rows["2"]["enemy"]["G"] == 4


@pytest.mark.parametrize("field", ["rx_seq", "sim_epoch", "side", "robots", "err_cm"])
def test_invalid_baseline_rejected(run, field):
    directory, gt = run
    if field == "err_cm":
        gt["robots"]["R1"]["err_cm"] = 159
    elif field == "robots":
        del gt["robots"]["R3"]
    else:
        gt[field] = 99 if field != "side" else "red"
    (directory / "eval.jsonl").write_text(json.dumps(gt))
    with pytest.raises(ValueError):
        audit.audit(Path("stub"), directory, [1])
