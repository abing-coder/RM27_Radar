"""仿真评估器回归测试（阶段 A）。

纯 Python，不依赖 rclpy / Gazebo / GPU / 显示器 / 模型。
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SIM_SCRIPTS = REPO_ROOT / "sim" / "scripts"
if str(SIM_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SIM_SCRIPTS))

import sim_eval  # noqa: E402
from sim_eval import (  # noqa: E402
    EXPECTED_MODELS,
    MODEL_BY_TARGET,
    PATROL_ROUTES,
    TARGET_ORDER,
    EvalConfig,
    GroundTruthTracker,
    InFlightRequestTracker,
    SimEvaluator,
    parse_telemetry_payload,
    sample_closed_route,
    world_to_referee_cm,
)

# A1 固定样本（单位 cm）
A1_ACTUAL_CM = {
    "R1": (650.0, 590.0),
    "R3": (1080.0, 1010.0),
    "R4": (1180.0, 530.0),
    "B1": (2020.0, 910.0),
    "B3": (1720.0, 490.0),
    "B4": (1620.0, 970.0),
}
A1_TELEMETRY_CM = {"R4": (1184.0, 525.0), "B4": (1635.0, 968.0)}
A1_EXPECTED_MEAN = 10.7679


# --------------------------------------------------------------------------- #
# 辅助函数
# --------------------------------------------------------------------------- #
def make_payload(side="blue", source_time=1000.0, entries=None, extra=None):
    """构造与 C++ build_telemetry_json 一致的完整 v1 遥测。

    entries: {target: (state, (x, y))}；未列出的目标为 missing。
    """
    robots = {}
    for prefix in ("R", "B"):
        for role in ("1", "2", "3", "4", "6", "7"):
            robots[prefix + role] = {
                "position_cm": {"x": 0, "y": 0},
                "valid": False,
                "state": "missing",
                "confidence": None,
                "observed_at": None,
            }
    for target, (state, xy) in (entries or {}).items():
        robots[target] = {
            "position_cm": {"x": xy[0], "y": xy[1]},
            "valid": True,
            "state": state,
            "confidence": 1.0 if state == "measured" else None,
            "observed_at": source_time,
        }
    if extra:
        robots.update(extra)
    return {
        "schema": "uprising.radar.telemetry.v1",
        "source_time": source_time,
        "side": side,
        "vision": {"camera_ready": True},
        "robots": robots,
    }


def feed_gt(ev, positions_cm, now, reads=2, dt=0.1):
    """用 GetEntityState 读回的方式写入真值（cm → world m）。"""
    for i in range(reads):
        for target, (x_cm, y_cm) in positions_cm.items():
            ev.record_gt_readback(
                MODEL_BY_TARGET[target],
                success=True,
                x_m=x_cm / 100.0 - 14.0,
                y_m=y_cm / 100.0 - 7.5,
                z_m=0.0,
                stamp_sec=now + i * dt,
                received_at=now + i * dt,
                reference_frame="world",
            )
    return now + (reads - 1) * dt


def freeze_eval(**kw):
    return SimEvaluator(EvalConfig(mode="freeze", **kw))


def a1_entries():
    return {k: ("measured", v) for k, v in A1_TELEMETRY_CM.items()}


# --------------------------------------------------------------------------- #
# A1 固定数据
# --------------------------------------------------------------------------- #
def test_a1_fixed_sample_uses_actual_pose():
    ev = freeze_eval()
    t = feed_gt(ev, A1_ACTUAL_CM, now=100.0)
    res = ev.ingest_telemetry(make_payload(entries=a1_entries()), now=t)
    assert res.accepted
    f = res.frame
    assert f.status == "ok"
    assert f.valid_gt == 6
    assert f.measured == 2
    assert f.missing == 4
    assert f.hold == 0 and f.blind == 0 and f.invalid_data == 0 and f.no_gt == 0
    assert f.coverage == pytest.approx(2 / 6)
    assert f.errors["R4"] == pytest.approx(6.4031, abs=1e-3)
    assert f.errors["B4"] == pytest.approx(15.1327, abs=1e-3)
    assert abs(f.mean_cm - A1_EXPECTED_MEAN) < 0.01


def test_a1_legacy_route_start_truth_is_wrong():
    """说明旧评估器为何错误：冻结时以路线首点代替真值，均值为 66.63 cm。"""
    legacy_gt = {}
    for _m, (key, wps, speed) in PATROL_ROUTES.items():
        x, y, _z, _yaw = sample_closed_route(wps, speed, 0.0)
        legacy_gt[key] = world_to_referee_cm(x, y)
    errs = [
        math.hypot(v[0] - legacy_gt[k][0], v[1] - legacy_gt[k][1])
        for k, v in A1_TELEMETRY_CM.items()
    ]
    assert sum(errs) / len(errs) == pytest.approx(66.6318, abs=0.01)
    # 新评估器不会读取路线：没有 GetEntityState 读回就没有真值
    ev = freeze_eval()
    res = ev.ingest_telemetry(make_payload(entries=a1_entries()), now=1.0)
    assert res.frame.valid_gt == 0
    assert res.frame.status == "no_gt"
    assert res.frame.mean_cm is None


# --------------------------------------------------------------------------- #
# 坐标换算
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "world,expected",
    [
        ((0.0, 0.0), (1400.0, 750.0)),
        ((-14.0, -7.5), (0.0, 0.0)),
        ((14.0, -7.5), (2800.0, 0.0)),
        ((-14.0, 7.5), (0.0, 1500.0)),
        ((14.0, 7.5), (2800.0, 1500.0)),
    ],
)
def test_world_center_and_corners(world, expected):
    assert world_to_referee_cm(*world) == pytest.approx(expected)


def test_world_to_referee_rejects_non_finite():
    with pytest.raises(ValueError):
        world_to_referee_cm(float("nan"), 0.0)


@pytest.mark.parametrize("side", ["blue", "red"])
def test_blue_and_red_share_same_referee_truth(side):
    ev = SimEvaluator(EvalConfig(mode="freeze", expected_side=side))
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    res = ev.ingest_telemetry(make_payload(side=side, entries=a1_entries()), now=t)
    assert res.accepted
    for target, xy in A1_ACTUAL_CM.items():
        assert res.frame.per_robot[target].gt_xy == pytest.approx(xy)
    assert abs(res.frame.mean_cm - A1_EXPECTED_MEAN) < 0.01


# --------------------------------------------------------------------------- #
# 状态分类
# --------------------------------------------------------------------------- #
def test_hold_only_counts_separately():
    ev = freeze_eval()
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    entries = {"R4": ("occlusion_hold", (1184.0, 525.0)), "B4": ("occlusion_hold", (1635.0, 968.0))}
    f = ev.ingest_telemetry(make_payload(entries=entries), now=t).frame
    assert f.hold == 2 and f.measured == 0 and f.blind == 0
    assert f.mean_cm is None
    assert f.status == "no_measured"
    assert f.coverage == 0.0
    assert set(f.hold_errors) == {"R4", "B4"}


def test_blind_prediction_only_counts_separately():
    ev = freeze_eval()
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    entries = {"R1": ("blind_prediction", (1014.0, 375.0))}
    f = ev.ingest_telemetry(make_payload(entries=entries), now=t).frame
    assert f.blind == 1 and f.measured == 0 and f.hold == 0
    assert f.mean_cm is None
    assert f.status == "no_measured"


def test_all_missing_frame():
    ev = freeze_eval()
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    f = ev.ingest_telemetry(make_payload(entries={}), now=t).frame
    assert f.status == "all_missing"
    assert f.coverage == 0.0
    assert f.mean_cm is None
    assert f.missing == 6


def test_measured_without_gt_is_listed_separately():
    ev = freeze_eval()
    positions = {k: v for k, v in A1_ACTUAL_CM.items() if k != "R4"}
    t = feed_gt(ev, positions, now=10.0)
    f = ev.ingest_telemetry(make_payload(entries=a1_entries()), now=t).frame
    assert f.valid_gt == 5 and f.no_gt == 1
    assert f.measured == 1  # 仅 B4
    assert f.measured_no_gt == 1  # R4 没有真值，不计入误差
    assert "R4" not in f.errors
    assert f.coverage == pytest.approx(1 / 5)


def test_coverage_is_none_without_ground_truth():
    ev = freeze_eval()
    f = ev.ingest_telemetry(make_payload(entries=a1_entries()), now=1.0).frame
    assert f.coverage is None and f.mean_cm is None and f.status == "no_gt"


def test_unexpected_valid_id_is_reported_not_scored():
    ev = freeze_eval()
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    extra = {"R7": {"position_cm": {"x": 500, "y": 500}, "valid": True, "state": "measured"}}
    res = ev.ingest_telemetry(make_payload(entries=a1_entries(), extra=extra), now=t)
    assert res.frame.unexpected_valid_ids == ["R7"]
    assert res.frame.measured == 2  # R7 不影响评分


# --------------------------------------------------------------------------- #
# 动态模式：时间未对齐前不给精度结论
# --------------------------------------------------------------------------- #
def test_patrol_mode_is_unaligned_and_has_null_error():
    ev = SimEvaluator(EvalConfig(mode="patrol"))
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0, reads=1)
    res = ev.ingest_telemetry(make_payload(entries=a1_entries()), now=t)
    f = res.frame
    assert f.status == "unaligned"
    assert f.mean_cm is None and f.errors == {}
    assert f.measured == 2 and f.valid_gt == 6
    assert ev.window_mean_cm() is None
    line = ev.format_report(t, {"writes": 5, "control_fault": None, "gt_fault": None})
    assert "mode=patrol status=unaligned" in line and "mean_cm=null" in line
    assert "err=" not in line


def test_patrol_control_fault_is_reported():
    ev = SimEvaluator(EvalConfig(mode="patrol"))
    line = ev.format_report(1.0, {"control_fault": "service_unavailable", "gt_fault": None})
    assert "control=fault(service_unavailable)" in line
    assert "status=no_telemetry" in line


# --------------------------------------------------------------------------- #
# 服务请求跟踪
# --------------------------------------------------------------------------- #
def test_one_in_flight_per_model_and_busy_skip():
    tr = InFlightRequestTracker(timeout_s=1.0)
    g1 = tr.issue("rm_robot_r1", 0.0)
    assert g1 is not None
    assert tr.issue("rm_robot_r1", 0.1) is None
    assert tr.busy_skips == 1
    assert tr.issue("rm_robot_r3", 0.1) is not None  # 其他车不受阻塞


def test_single_robot_failure_does_not_block_others_and_recovers():
    tr = InFlightRequestTracker(timeout_s=1.0)
    gens = {m: tr.issue(m, 0.0) for m in EXPECTED_MODELS}
    assert tr.complete("rm_robot_r1", gens["rm_robot_r1"], success=False, error="boom", now=0.1)
    for m in EXPECTED_MODELS:
        if m != "rm_robot_r1":
            assert tr.complete(m, gens[m], success=True, now=0.1)
    assert tr.fault_summary() == "models=rm_robot_r1"
    g2 = tr.issue("rm_robot_r1", 0.2)
    assert g2 is not None
    assert tr.complete("rm_robot_r1", g2, success=True, now=0.3)
    assert tr.fault_summary() is None
    assert tr.recovery_count == 1


def test_exception_is_counted():
    tr = InFlightRequestTracker()
    g = tr.issue("rm_robot_b1", 0.0)
    tr.complete("rm_robot_b1", g, success=False, error="exception:X", now=0.1, exception=True)
    assert tr.exception_count == 1 and tr.failure_count == 1


def test_timeout_releases_slot_and_late_response_is_ignored():
    tr = InFlightRequestTracker(timeout_s=1.0)
    g1 = tr.issue("rm_robot_r4", 0.0)
    assert tr.expire_timeouts(0.5) == []
    assert tr.expire_timeouts(1.5) == ["rm_robot_r4"]
    assert tr.timeout_count == 1
    assert not tr.in_flight("rm_robot_r4")
    g2 = tr.issue("rm_robot_r4", 1.6)
    assert g2 is not None and g2 != g1
    # 迟到的旧响应不得改变当前轮状态
    assert tr.complete("rm_robot_r4", g1, success=True, now=1.7) is False
    assert tr.late_response_count == 1
    assert tr.in_flight("rm_robot_r4")
    assert tr.complete("rm_robot_r4", g2, success=True, now=1.8) is True
    assert tr.fault_summary() is None


def test_service_unavailable_then_recovered():
    tr = InFlightRequestTracker()
    tr.record_service_unavailable(0.0)
    tr.record_service_unavailable(0.1)
    assert tr.service_unavailable_count == 2
    assert tr.fault_summary() == "service_unavailable"
    tr.mark_service_available()
    assert tr.fault_summary() is None
    assert tr.recovery_count == 1


# --------------------------------------------------------------------------- #
# 真值存储
# --------------------------------------------------------------------------- #
def test_gt_tracker_rejects_bad_readbacks():
    gt = GroundTruthTracker()
    ok = dict(success=True, x_m=0.0, y_m=0.0, z_m=0.0, stamp_sec=1.0, received_at=1.0)
    assert gt.record_readback("rm_robot_r1", **ok)
    assert not gt.record_readback("rm_robot_xx", **ok)
    assert not gt.record_readback("rm_robot_r1", **{**ok, "success": False})
    assert not gt.record_readback("rm_robot_r1", **{**ok, "reference_frame": "odom"})
    assert not gt.record_readback("rm_robot_r1", **{**ok, "x_m": float("nan")})
    assert not gt.record_readback("rm_robot_r1", **{**ok, "y_m": float("inf")})
    assert not gt.record_readback("rm_robot_r1", **{**ok, "z_m": True})
    assert gt.rejected["unknown_model"] == 1
    assert gt.rejected["not_success"] == 1
    assert gt.rejected["bad_frame"] == 1
    assert gt.rejected["non_finite"] == 3


def test_gt_has_no_value_without_readback():
    gt = GroundTruthTracker()
    snap = gt.snapshot(10.0, "freeze")
    assert all(not s.valid and s.status == "no_gt" for s in snap.values())


def test_freeze_gt_needs_stable_reads_and_manual_move_invalidates():
    ev = freeze_eval()
    m = MODEL_BY_TARGET["R4"]

    def read(x_cm, y_cm, at):
        return ev.record_gt_readback(
            m, success=True, x_m=x_cm / 100 - 14, y_m=y_cm / 100 - 7.5, z_m=0.3,
            stamp_sec=at, received_at=at, reference_frame="world",
        )

    read(1180.0, 530.0, 1.0)
    assert ev.gt.snapshot(1.0, "freeze")["R4"].status == "unstable_gt"
    read(1180.2, 530.1, 1.2)
    assert ev.gt.snapshot(1.2, "freeze")["R4"].valid
    # 手动挪车 50 cm：旧真值失效，直到再次稳定
    read(1230.0, 530.0, 1.4)
    assert ev.gt.snapshot(1.4, "freeze")["R4"].status == "unstable_gt"
    assert ev.gt.manual_move_count == 1
    read(1230.0, 530.0, 1.6)
    snap = ev.gt.snapshot(1.6, "freeze")["R4"]
    assert snap.valid and snap.x_cm == pytest.approx(1230.0)
    assert snap.z_cm == pytest.approx(30.0)


def test_gt_expires_after_ttl():
    ev = freeze_eval(gt_ttl_s=2.0)
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    assert ev.gt.snapshot(t + 1.0, "freeze")["R1"].valid
    assert ev.gt.snapshot(t + 2.5, "freeze")["R1"].status == "no_gt"


# --------------------------------------------------------------------------- #
# 去重 / 乱序 / 只结算一次
# --------------------------------------------------------------------------- #
def test_duplicate_message_is_settled_once():
    ev = freeze_eval()
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    payload = make_payload(entries=a1_entries(), source_time=500.0)
    assert ev.ingest_telemetry(payload, now=t).accepted
    dup = ev.ingest_telemetry(payload, now=t + 0.01)
    assert not dup.accepted and dup.reason == "duplicate"
    assert ev.settled_count == 1
    assert ev.rejected["duplicate"] == 1


def test_timer_report_does_not_settle_again():
    ev = freeze_eval()
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    ev.ingest_telemetry(make_payload(entries=a1_entries()), now=t)
    before = (ev.settled_count, sum(ev.status_counts.values()), len(ev._window))
    for i in range(5):
        ev.format_report(t + 0.1 * i, {"writes": 0})
    assert (ev.settled_count, sum(ev.status_counts.values()), len(ev._window)) == before


def test_stationary_robots_with_new_frames_are_counted():
    ev = freeze_eval()
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    for i in range(3):
        res = ev.ingest_telemetry(
            make_payload(entries=a1_entries(), source_time=2000.0 + i * 0.05), now=t + 0.05 * i
        )
        assert res.accepted
    assert ev.settled_count == 3


def test_out_of_order_is_rejected_and_dedup_cache_bounded():
    ev = freeze_eval(dedup_cache_size=3)
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    for i in range(6):
        assert ev.ingest_telemetry(make_payload(source_time=100.0 + i), now=t).accepted
    assert len(ev._seen) == 3
    stale = ev.ingest_telemetry(make_payload(source_time=100.0), now=t)
    assert not stale.accepted and stale.reason == "out_of_order"
    assert ev.settled_count == 6


# --------------------------------------------------------------------------- #
# 非法输入：不崩溃、不污染统计、不刷新存活时间
# --------------------------------------------------------------------------- #
def _bad_payloads():
    good = make_payload(entries=a1_entries())
    return {
        "bad_json": "{not json",
        "not_object": "[1, 2, 3]",
        "bad_schema": json.dumps({**good, "schema": "other.v9"}),
        "wrong_side": json.dumps(make_payload(side="red", entries=a1_entries())),
        "bad_side": json.dumps({**good, "side": "green"}),
        "no_source_time": json.dumps({k: v for k, v in good.items() if k != "source_time"}),
        "nan_source_time": json.dumps({**good, "source_time": float("nan")}),
        "bool_source_time": json.dumps({**good, "source_time": True}),
        "bad_robots": json.dumps({**good, "robots": [1, 2]}),
        "bytes_garbage": b"\xff\xfe\x00",
        "none": None,
    }


@pytest.mark.parametrize("name", sorted(_bad_payloads()))
def test_bad_messages_do_not_pollute_or_refresh_liveness(name):
    ev = SimEvaluator(EvalConfig(mode="freeze", expected_side="blue"))
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    ev.ingest_telemetry(make_payload(entries=a1_entries(), source_time=10.0), now=t)
    settled, live = ev.settled_count, ev.last_valid_telemetry_time
    res = ev.ingest_telemetry(_bad_payloads()[name], now=t + 1.0)
    assert not res.accepted and res.reason
    assert ev.settled_count == settled
    assert ev.last_valid_telemetry_time == live
    # 下一条合法消息仍可处理
    ok = ev.ingest_telemetry(make_payload(entries=a1_entries(), source_time=11.0), now=t + 1.1)
    assert ok.accepted and ev.settled_count == settled + 1


@pytest.mark.parametrize(
    "entries",
    [
        {"R4": ("measured", (float("nan"), 500.0))},
        {"R4": ("measured", (float("inf"), 500.0))},
        {"R4": ("measured", (3000.0, 500.0))},
        {"R4": ("measured", (-5.0, 500.0))},
        {"R4": ("measured", (500.0, 1600.0))},
        {"R4": ("measured", (0, 0))},
        {"R4": ("measured", (True, 500.0))},
        {"R4": ("measured", ("1180", 500.0))},
    ],
)
def test_bad_entry_is_invalid_and_never_scored(entries):
    ev = freeze_eval()
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    payload = make_payload(entries=entries)
    # nan/inf 经 json 序列化后仍可被 json.loads 读回，验证严格校验
    res = ev.ingest_telemetry(json.dumps(payload), now=t)
    assert res.accepted
    assert res.frame.invalid_data == 1
    assert res.frame.measured == 0 and res.frame.missing == 5
    assert res.frame.per_robot["R4"].state == "invalid"
    assert res.frame.mean_cm is None


def test_entry_field_type_errors_are_invalid():
    good = make_payload(entries=a1_entries())
    bad_valid = json.loads(json.dumps(good))
    bad_valid["robots"]["R4"]["valid"] = "yes"
    bad_state = json.loads(json.dumps(good))
    bad_state["robots"]["R4"]["state"] = "teleported"
    mismatch = json.loads(json.dumps(good))
    mismatch["robots"]["R4"]["valid"] = False
    absent = json.loads(json.dumps(good))
    del absent["robots"]["R3"]
    not_obj = json.loads(json.dumps(good))
    not_obj["robots"]["R1"] = 5
    for payload, target in (
        (bad_valid, "R4"), (bad_state, "R4"), (mismatch, "R4"), (absent, "R3"), (not_obj, "R1"),
    ):
        p = parse_telemetry_payload(payload)
        assert p.ok and target in p.invalid_entries and target not in p.entries


# --------------------------------------------------------------------------- #
# F2：无服务时只注入一次遥测并推进时间
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", ["freeze", "patrol"])
def test_f2_no_service_single_injection_never_yields_fake_error(mode):
    ev = SimEvaluator(EvalConfig(mode=mode, telemetry_timeout_s=3.0))
    ev.ingest_telemetry(make_payload(entries={"R1": ("measured", (580.0, 570.0))}), now=0.0)
    reports = []
    for t in (0.0, 1.0, 2.0, 4.0, 8.0):
        reports.append(ev.format_report(t, {"writes": 0, "control_fault": "service_unavailable"}))
    for line in reports:
        assert "mean_cm=null" in line
        assert "err=" not in line
        assert "110" not in line.split("|")[0] and "220" not in line.split("|")[0]
    assert "status=no_gt" in reports[0]
    assert "status=stale_telemetry" in reports[3]
    assert ev.settled_count == 1  # 定时器多次触发也只结算一次


# --------------------------------------------------------------------------- #
# 窗口：按有效样本加权
# --------------------------------------------------------------------------- #
def test_window_mean_is_sample_weighted_not_mean_of_means():
    ev = freeze_eval(window_size=10)
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    # 帧 1：1 个实测，误差 10 cm
    ev.ingest_telemetry(make_payload(entries={"R4": ("measured", (1190.0, 530.0))}, source_time=1.0), now=t)
    # 帧 2：3 个实测，误差各 2 cm
    entries = {
        "R1": ("measured", (652.0, 590.0)),
        "R3": ("measured", (1082.0, 1010.0)),
        "B1": ("measured", (2022.0, 910.0)),
    }
    ev.ingest_telemetry(make_payload(entries=entries, source_time=2.0), now=t)
    assert ev.window_mean_cm() == pytest.approx((10 + 2 * 3) / 4)  # 不是 (10 + 2) / 2
    assert ev.window_coverage() == pytest.approx(4 / 12)


def test_window_is_bounded():
    ev = freeze_eval(window_size=3)
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    for i in range(8):
        ev.ingest_telemetry(make_payload(entries=a1_entries(), source_time=50.0 + i), now=t)
    assert len(ev._window) == 3


# --------------------------------------------------------------------------- #
# 报告格式与模块独立性
# --------------------------------------------------------------------------- #
def test_report_format_matches_spec_prefix():
    ev = freeze_eval()
    t = feed_gt(ev, A1_ACTUAL_CM, now=10.0)
    ev.ingest_telemetry(make_payload(entries=a1_entries()), now=t)
    line = ev.format_report(t, {"writes": 0})
    assert line.startswith(
        "[SimEval] mode=freeze status=ok expected=6 gt=6 measured=2 hold=0 blind=0 "
        "missing=4 no_gt=0 invalid=0 coverage=33.33% mean_cm=10.77"
    )
    assert "writes=0" in line


def test_expected_side_is_normalized():
    ev = SimEvaluator(EvalConfig(mode="freeze", expected_side="B"))
    assert ev.ingest_telemetry(make_payload(side="blue"), now=1.0).accepted
    assert ev.ingest_telemetry(make_payload(side="red", source_time=1001.0), now=1.0).reason == "wrong_side"


def test_sim_eval_import_has_no_ros_dependency():
    code = (
        "import sys; sys.path.insert(0, %r); import sim_eval;"
        "bad=[m for m in ('rclpy','gazebo_msgs','cv2','openvino') if m in sys.modules];"
        "assert not bad, bad"
    ) % str(SIM_SCRIPTS)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_u4_unrounded_80cm_160cm_boundary(tmp_path: Path):
    """Unrounded err_lt_80 / err_ge_160 flags must reflect raw distance, not 3-decimal rounded err_cm."""
    import analyze_sim_matrix as asm
    from sim_eval import StageBConfig, StageBEvaluator, StageBFrameResult, StageBRobotEval

    jl = tmp_path / "eval.jsonl"
    ev = StageBEvaluator(StageBConfig(mode="patrol", expected_side="B", jsonl_path=str(jl)))
    r_79 = StageBRobotEval(target="R1", gt_status="ok", gt_xy=(1000.0, 500.0), state="measured",
                           vis_xy=(1079.9996, 500.0), err_cm=79.9996)
    r_80 = StageBRobotEval(target="R3", gt_status="ok", gt_xy=(1000.0, 500.0), state="measured",
                           vis_xy=(1080.0000, 500.0), err_cm=80.0000)
    r_159 = StageBRobotEval(target="R4", gt_status="ok", gt_xy=(1000.0, 500.0), state="measured",
                            vis_xy=(1159.9996, 500.0), err_cm=159.9996)
    r_160 = StageBRobotEval(target="R7", gt_status="ok", gt_xy=(1000.0, 500.0), state="measured",
                            vis_xy=(1160.0000, 500.0), err_cm=160.0000)
    per = {
        "R1": r_79, "R3": r_80, "R4": r_159, "R7": r_160,
        "B1": StageBRobotEval(target="B1", gt_status="no_gt", state="missing"),
        "B3": StageBRobotEval(target="B3", gt_status="no_gt", state="missing"),
        "B4": StageBRobotEval(target="B4", gt_status="no_gt", state="missing"),
        "B7": StageBRobotEval(target="B7", gt_status="no_gt", state="missing"),
    }
    fr = StageBFrameResult(
        run_id="u4", side="B", mode="patrol", status="ok", sim_epoch=1,
        rx_seq=1, proc_seq=1, image_stamp_ns=1_000_000_000,
        motion_mode="discrete", motion_source="discrete_set_entity_state",
        pairing_policy="discrete_strict", received_mono_s=1.0, settled_mono_s=1.0,
        expected_samples=4, paired_samples=4, unpaired_measured=0, gt_valid_slots=4,
        gt_pair_rate=1.0, pair_rate=1.0, coverage=1.0,
        mean_cm=120.0, dt_mean_ms=0.0, per_robot=per,
    )
    ev._write_jsonl_frame(fr, 1.0)
    ev.close()
    row = json.loads(jl.read_text(encoding="utf-8").splitlines()[0])
    assert row["robots"]["R1"]["err_cm"] == 80.0
    assert row["robots"]["R1"]["err_lt_80"] is True
    assert row["robots"]["R3"]["err_lt_80"] is False
    assert row["robots"]["R4"]["err_ge_160"] is False
    assert row["robots"]["R7"]["err_ge_160"] is True
    res = asm.analyze_run_dir(tmp_path, cam_profile="rm27_s98_hd_offset",
                              robot_profile="shared_2026", side="B", compute_vis=False)
    assert res["enemy"]["K_lt80"] == 1
    assert res["enemy"]["ge_160"] == 1
