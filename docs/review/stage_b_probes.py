"""Stage B review cases. Run explicitly with pytest from the repository root."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "sim" / "scripts"))

from sim_eval import EXPECTED_MODELS, TARGET_ORDER, StageBConfig, StageBEvaluator
from test_sim_node_faults import _load_node_module, _make_args
from test_sim_stage_b import _make_sim_eval_payload


def _image(stamp_ns):
    robots = {t: {"valid": False, "state": "missing"} for t in TARGET_ORDER}
    robots["R1"] = {"valid": True, "state": "measured", "x_cm": 1410, "y_cm": 750}
    return _make_sim_eval_payload(image_stamp_ns=stamp_ns, robots=robots)


def _read(ev, stamp_ns, now):
    for name in EXPECTED_MODELS:
        ev.record_gt_readback(
            name, success=True, x_m=0.0, y_m=0.0, z_m=0.0,
            stamp_sec=stamp_ns / 1e9, stamp_ns=stamp_ns, received_at=now,
        )


def test_freeze_needs_stable_reads_even_at_exact_stamp():
    ev = StageBEvaluator(StageBConfig(mode="freeze", freeze_stable_reads=3))
    _read(ev, 1_000_000_000, 1.0)
    assert ev.gt.snapshot(1.01, "freeze")["R1"].status == "unstable_gt"
    assert ev.ingest_eval_frame(_image(1_000_000_000), 1.01).accepted
    assert ev.summary_metrics()["mean_cm"] is None


def test_image_before_first_gt_can_still_pair():
    ev = StageBEvaluator()
    assert ev.ingest_eval_frame(_image(1_015_000_000), 1.1).accepted
    _read(ev, 1_000_000_000, 1.12)
    _read(ev, 1_030_000_000, 1.13)
    assert ev.summary_metrics()["paired_samples"] == 1
    assert ev.summary_metrics()["frames"] == 1


def test_gt_arriving_after_deadline_cannot_rescue_frame():
    ev = StageBEvaluator(StageBConfig(pending_wait_s=0.5))
    _read(ev, 1_000_000_000, 1.0)
    assert ev.ingest_eval_frame(_image(1_015_000_000), 1.1).queued
    # No report timer runs between the deadline at 1.6 and the next response.
    _read(ev, 1_030_000_000, 2.0)
    assert ev.summary_metrics()["frames"] == 1
    assert ev.summary_metrics()["paired_samples"] == 0


def test_epoch_change_clears_scored_window():
    ev = StageBEvaluator()
    ev.on_clock_msg(10_000_000_000, 10.0)
    _read(ev, 10_000_000_000, 10.01)
    assert ev.ingest_eval_frame(_image(10_000_000_000), 10.1).accepted
    assert ev.summary_metrics()["paired_samples"] == 1
    assert ev.on_clock_msg(1_000_000_000, 10.2).rollback
    assert ev.summary_metrics()["frames"] == 0
    assert ev.last_frame is None and ev.summary_metrics()["mean_cm"] is None


def _clock_msg(sec):
    return SimpleNamespace(clock=SimpleNamespace(sec=sec, nanosec=0))


def test_pre_reset_gt_callback_is_ignored():
    mod, response = _load_node_module()
    with patch.object(mod.time, "monotonic", return_value=20.0):
        node = mod.SimPatrolAndEvalNode(_make_args(eval_topic="/sim/eval"))
        node._on_clock(_clock_msg(10))
        node._on_gt_poll()
        client = node.clients["/gazebo/get_entity_state"]
        future, name = client.pending[0], client.requests[0].name
        node._on_clock(_clock_msg(1))
        assert node.stage_b.current_epoch == 2
        future.resolve(response(name=name, sec=10))
        target = EXPECTED_MODELS[name]
        assert node.stage_b.gt.snapshot(20.0, "patrol")[target].status == "no_gt"


def test_timeout_bookkeeping_is_bounded():
    mod, _ = _load_node_module()
    with patch.object(mod.time, "monotonic", return_value=0.0) as clock:
        node = mod.SimPatrolAndEvalNode(_make_args(eval_topic="/sim/eval"))
        for i in range(20):
            clock.return_value = i * 2.0
            node._on_gt_poll()
        assert len(node.clients["/gazebo/get_entity_state"].pending) <= 6
        assert len(getattr(node, "_read_sent_at", {})) <= 6


def test_no_patrol_writes_before_first_sim_clock():
    mod, _ = _load_node_module()
    with patch.object(mod.time, "monotonic", return_value=0.0) as clock:
        node = mod.SimPatrolAndEvalNode(_make_args(freeze=False, eval_topic="/sim/eval"))
        clock.return_value = 0.05
        node._on_patrol_step()
        assert len(node.clients["/gazebo/set_entity_state"].requests) == 0
        assert node.sim_elapsed == 0.0
