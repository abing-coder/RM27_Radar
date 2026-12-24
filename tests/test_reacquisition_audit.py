"""Gazebo offline scoring needs valid truth, matching frames and live identity parity."""
import pytest

from docs.review.reacquisition_audit import audit, index


def frame(**kw):
    return dict(run_id="a", sim_epoch=1, proc_seq=5, image_stamp_ns=900, **kw)


def inputs():
    gt = dict(gt_status="ok", gt_xy=[500, 500])
    evals = index([frame(side="blue", robots={
        "R1": gt, "R3": gt, "R4": gt, "R7": dict(gt_status="no_gt"), "B1": gt,
    })])
    diag = index([frame(tracks=[dict(observed=True, final_target=k, track_id=i,
                                    final_state="measured") for i, k in enumerate(("R1", "R3", "R7"))])])
    base = index([frame(measured={"R1": 0, "R3": 1, "R7": 2}, unknown_conf_matches=0,
                        track_xy={"R1": [579, 500], "R3": [660, 500], "R7": [800, 500]})])
    trial = index([frame(measured={"R3": 1, "R4": 2, "B1": 3}, unknown_conf_matches=0,
                         track_xy={"R3": [580, 500], "R4": [500, 500], "B1": [500, 500]})])
    return evals, diag, {"base": base, "trial": trial}


def test_boundaries_and_paired_counts():
    stats = audit(*inputs(), "base", "base")
    assert stats["base"] == dict(G=3, P=2, K=1, ge160=1, lost_K=0, gained_K=0, ally_K=0)
    assert stats["trial"] == dict(G=3, P=2, K=1, ge160=0, lost_K=1, gained_K=1, ally_K=1)


def test_duplicate_and_incomplete_runs():
    with pytest.raises(ValueError, match="duplicate"):
        index([frame(), frame()])
    with pytest.raises(ValueError, match="empty"):
        index([])
    evals, diag, outputs = inputs()
    with pytest.raises(ValueError, match="frame key"):
        audit(evals, {}, outputs, "base", "base")
    with pytest.raises(ValueError, match="assignment"):
        audit(evals, diag, outputs, "trial", "base")


@pytest.mark.parametrize("fault", ["unknown", "nan", "no_gt"])
def test_bad_evidence(fault):
    evals, diag, outputs = inputs()
    row = next(iter(outputs["trial"].values()))
    if fault == "unknown":
        row["unknown_conf_matches"] = 1
    elif fault == "nan":
        row["track_xy"]["R3"][0] = float("nan")
    else:
        for target in next(iter(evals.values()))["robots"].values():
            target["gt_status"] = "missing"
    with pytest.raises(ValueError):
        audit(evals, diag, outputs, "base", "base")
