"""仿真评估核心（纯 Python，无 ROS / Gazebo / GPU / 显示依赖）。

本模块只负责：
  * 世界坐标 → 裁判系统坐标换算；
  * 巡逻期望轨迹采样（仅用于控制诊断，绝不作为真值）；
  * 异步服务请求状态跟踪（每车至多一条在途请求、超时、迟到响应、故障恢复）；
  * 实际位姿真值存储（只接受 GetEntityState 读回，冻结模式校验稳定性）；
  * 遥测 JSON 严格校验；
  * 评分与统计（每条合格遥测只结算一次）。

ROS 节点（sim_patrol_and_eval.py）只负责订阅、服务调用、时钟与日志。
"""
from __future__ import annotations

import bisect
import json
import math
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, TextIO, Tuple

import sim_scenes  # noqa: E402

SCHEMA_V1 = "uprising.radar.telemetry.v1"
SCHEMA_SIM_EVAL_V1 = "uprising.radar.sim_eval.v1"
VALID_STATES = ("measured", "occlusion_hold", "blind_prediction", "missing")

FIELD_MAX_X_CM = 2800.0
FIELD_MAX_Y_CM = 1500.0

# Gazebo 模型名 → 遥测目标 ID
EXPECTED_MODELS: Dict[str, str] = {
    "rm_robot_r1": "R1",
    "rm_robot_r3": "R3",
    "rm_robot_r4": "R4",
    "rm_robot_b1": "B1",
    "rm_robot_b3": "B3",
    "rm_robot_b4": "B4",
}
MODEL_BY_TARGET: Dict[str, str] = {v: k for k, v in EXPECTED_MODELS.items()}
TARGET_ORDER: Tuple[str, ...] = ("R1", "R3", "R4", "B1", "B3", "B4")


def canonical_target_sort_key(target: str) -> Tuple[int, int, str]:
    team_rank = {"R": 0, "B": 1}.get(target[:1], 2)
    num_rank = int(target[1:]) if target[1:].isdigit() else 999
    return (team_rank, num_rank, target)


def resolve_expected_models(
    expected_models: Optional[Mapping[str, str]] = None,
) -> Tuple[Dict[str, str], Dict[str, str], Tuple[str, ...]]:
    """Normalize {model_name: target} and derive inverse map + canonical target order."""
    raw = dict(EXPECTED_MODELS if expected_models is None else expected_models)
    ordered_pairs = sorted(raw.items(), key=lambda kv: canonical_target_sort_key(kv[1]))
    norm_models = {str(k): str(v) for k, v in ordered_pairs}
    model_by_target = {v: k for k, v in norm_models.items()}
    target_order = tuple(model_by_target.keys())
    return norm_models, model_by_target, target_order

Waypoint = Tuple[float, float, float]  # (x_m, y_m, z_m)

# 期望巡逻路线：仅用于控制与诊断，评分绝不读取。
# model_name: (telemetry_target_key, closed_loop_waypoints_m, speed_mps)
PATROL_ROUTES: Dict[str, Tuple[str, List[Waypoint], float]] = {
    "rm_robot_r1": (
        "R1",
        [(-8.2, -1.8, 0.0), (-6.0, -0.8, 0.0), (-5.5, 2.2, 0.0), (-7.8, 1.8, 0.0)],
        1.1,
    ),
    "rm_robot_r3": (
        "R3",
        [(-3.4, 2.5, 0.0), (-2.0, 4.2, 0.20), (-0.6, 3.8, 0.20), (-2.6, 2.0, 0.0)],
        1.2,
    ),
    "rm_robot_r4": (
        "R4",
        [(-2.5, -1.6, 0.30), (-1.4, -2.8, 0.30), (0.6, -2.8, 0.30), (-1.6, -2.0, 0.30)],
        1.0,
    ),
    "rm_robot_b1": (
        "B1",
        [(6.8, 1.8, 0.0), (5.2, 0.6, 0.0), (4.6, -2.0, 0.0), (6.5, -1.5, 0.0)],
        1.1,
    ),
    "rm_robot_b3": (
        "B3",
        [(3.4, -2.5, 0.0), (2.0, -4.2, 0.20), (0.6, -3.8, 0.20), (2.6, -2.0, 0.0)],
        1.2,
    ),
    "rm_robot_b4": (
        "B4",
        [(2.5, 1.6, 0.30), (1.4, 2.8, 0.30), (-0.6, 2.8, 0.30), (1.6, 2.0, 0.30)],
        1.0,
    ),
}


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def world_to_referee_cm(wx_m: float, wy_m: float) -> Tuple[float, float]:
    """Gazebo 世界坐标(m) → 裁判系统坐标(cm)。红蓝相机共用同一坐标系，不做 Y 翻转。"""
    if not (is_finite_number(wx_m) and is_finite_number(wy_m)):
        raise ValueError("world coordinates must be finite numbers")
    return (wx_m + 14.0) * 100.0, (wy_m + 7.5) * 100.0


def sample_closed_route(
    waypoints: List[Waypoint], speed: float, elapsed: float
) -> Tuple[float, float, float, float]:
    """闭合路线采样，返回 (x, y, z, yaw)。仅用于期望轨迹。"""
    segs = []
    total_len = 0.0
    n = len(waypoints)
    for i in range(n):
        p0 = waypoints[i]
        p1 = waypoints[(i + 1) % n]
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        segs.append((p0, p1, max(dist, 1e-4)))
        total_len += max(dist, 1e-4)

    s = (elapsed * speed) % total_len
    for p0, p1, dist in segs:
        if s <= dist:
            t = s / dist
            x = p0[0] + t * (p1[0] - p0[0])
            y = p0[1] + t * (p1[1] - p0[1])
            z = p0[2] + t * (p1[2] - p0[2])
            yaw = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            return x, y, z, yaw
        s -= dist
    p0 = waypoints[0]
    p1 = waypoints[1]
    return p0[0], p0[1], p0[2], math.atan2(p1[1] - p0[1], p1[0] - p0[0])


def normalize_side(side: Optional[str]) -> Optional[str]:
    if side is None:
        return None
    s = str(side).strip().lower()
    if s in ("b", "blue"):
        return "blue"
    if s in ("r", "red"):
        return "red"
    return None


def _fmt_cm(value: Optional[float]) -> str:
    return "null" if value is None else f"{value:.2f}"


def _fmt_pct(value: Optional[float]) -> str:
    return "null" if value is None else f"{value * 100.0:.2f}%"


# --------------------------------------------------------------------------- #
# 异步服务请求跟踪
# --------------------------------------------------------------------------- #
class InFlightRequestTracker:
    """每个模型至多一条在途请求；检查返回值、异常、超时，并忽略迟到响应。"""

    def __init__(self, timeout_s: float = 1.0) -> None:
        self.timeout_s = float(timeout_s)
        self._inflight: Dict[str, Tuple[int, float, Any]] = {}
        self._generation: Dict[str, int] = {}
        self._model_fault: Dict[str, bool] = {}
        self.model_failures: Dict[str, int] = {}
        self.model_timeouts: Dict[str, int] = {}

        self.issued_count = 0
        self.success_count = 0
        self.failure_count = 0
        self.exception_count = 0
        self.timeout_count = 0
        self.late_response_count = 0
        self.busy_skips = 0
        self.service_unavailable_count = 0
        self.recovery_count = 0
        self.service_available: Optional[bool] = None
        self.last_error: Optional[str] = None

    def issue(self, model_name: str, now: float, handle: Any = None) -> Optional[int]:
        if model_name in self._inflight:
            self.busy_skips += 1
            return None
        generation = self._generation.get(model_name, 0) + 1
        self._generation[model_name] = generation
        self._inflight[model_name] = (generation, now, handle)
        self.issued_count += 1
        return generation

    def attach_handle(self, model_name: str, generation: int, handle: Any) -> None:
        current = self._inflight.get(model_name)
        if current is not None and current[0] == generation:
            self._inflight[model_name] = (current[0], current[1], handle)

    def in_flight(self, model_name: str) -> bool:
        return model_name in self._inflight

    def _expire_slot(self, model: str) -> Any:
        current = self._inflight.pop(model, None)
        self.timeout_count += 1
        self.model_timeouts[model] = self.model_timeouts.get(model, 0) + 1
        self._model_fault[model] = True
        self.last_error = f"timeout:{model}"
        return None if current is None else current[2]

    def expire_timeouts_with_handles(self, now: float) -> List[Tuple[str, Any]]:
        expired: List[Tuple[str, Any]] = []
        for model, (_gen, sent_at, _handle) in list(self._inflight.items()):
            if now - sent_at > self.timeout_s:
                handle = self._expire_slot(model)
                expired.append((model, handle))
        return expired

    def invalidate_all(self) -> List[Tuple[str, Any]]:
        """作废全部在途请求并递增代次，返回 (model_name, handle) 供锁外清理。"""
        cancelled: List[Tuple[str, Any]] = []
        for model in list(self._inflight.keys()):
            _gen, _sent_at, handle = self._inflight.pop(model)
            self._generation[model] = self._generation.get(model, 0) + 1
            cancelled.append((model, handle))
        for model in list(self._generation.keys()):
            if all(m != model for m, _ in cancelled):
                self._generation[model] += 1
        return cancelled

    def expire_timeouts(self, now: float) -> List[str]:
        return [model for model, _handle in self.expire_timeouts_with_handles(now)]

    def complete_with_rtt(
        self,
        model_name: str,
        generation: int,
        *,
        success: bool,
        error: Optional[str] = None,
        now: Optional[float] = None,
        exception: bool = False,
    ) -> Tuple[bool, Optional[float]]:
        """返回 (adopted, rtt_s)；迟到/过期/旧代次响应返回 (False, None)。"""
        current = self._inflight.get(model_name)
        if current is None or current[0] != generation:
            self.late_response_count += 1
            return False, None
        sent_at = current[1]
        if now is not None and now >= sent_at and (now - sent_at) > self.timeout_s:
            self._expire_slot(model_name)
            self.late_response_count += 1
            return False, None
        del self._inflight[model_name]
        rtt_s = (float(now) - sent_at) if (now is not None and now >= sent_at) else None
        if success:
            self.success_count += 1
            self.service_available = True
            if self._model_fault.get(model_name):
                self._model_fault[model_name] = False
                self.recovery_count += 1
        else:
            self.failure_count += 1
            if exception:
                self.exception_count += 1
            self.model_failures[model_name] = self.model_failures.get(model_name, 0) + 1
            self._model_fault[model_name] = True
            self.last_error = error or f"failure:{model_name}"
        return True, rtt_s

    def complete(
        self,
        model_name: str,
        generation: int,
        *,
        success: bool,
        error: Optional[str] = None,
        now: Optional[float] = None,
        exception: bool = False,
    ) -> bool:
        """返回 True 表示响应被采纳；迟到/过期响应返回 False 且不改变当前轮状态。"""
        adopted, _rtt = self.complete_with_rtt(
            model_name,
            generation,
            success=success,
            error=error,
            now=now,
            exception=exception,
        )
        return adopted

    def record_service_unavailable(self, now: float) -> None:
        self.service_unavailable_count += 1
        self.service_available = False
        self.last_error = "service_unavailable"

    def mark_service_available(self) -> None:
        if self.service_available is False:
            self.recovery_count += 1
        self.service_available = True

    def fault_summary(self) -> Optional[str]:
        parts: List[str] = []
        if self.service_available is False:
            parts.append("service_unavailable")
        faulty = sorted(m for m, f in self._model_fault.items() if f)
        if faulty:
            parts.append("models=" + ",".join(faulty))
        return "+".join(parts) if parts else None


# --------------------------------------------------------------------------- #
# 实际位姿真值
# --------------------------------------------------------------------------- #
@dataclass
class RobotGroundTruth:
    target: str
    model: str
    status: str  # ok / no_gt / unstable_gt
    x_cm: Optional[float] = None
    y_cm: Optional[float] = None
    z_cm: Optional[float] = None
    stamp_sec: Optional[float] = None
    age_s: Optional[float] = None

    @property
    def valid(self) -> bool:
        return self.status == "ok"


@dataclass
class _GtSample:
    x_cm: float
    y_cm: float
    z_cm: float
    stamp_sec: float
    stamp_ns: int
    received_at: float
    stable_count: int


@dataclass
class GtPoseSample:
    stamp_ns: int
    x_cm: float
    y_cm: float
    z_cm: float
    received_at: float
    stable_count: int = 1
    roll: Optional[float] = None
    pitch: Optional[float] = None
    yaw: Optional[float] = None


@dataclass
class GtQueryResult:
    valid: bool
    status: str
    reason: Optional[str] = None
    x_cm: Optional[float] = None
    y_cm: Optional[float] = None
    z_cm: Optional[float] = None
    dt_ns: Optional[int] = None
    dt_prev_ns: Optional[int] = None
    dt_next_ns: Optional[int] = None
    span_ns: Optional[int] = None
    gt_prev_stamp_ns: Optional[int] = None
    gt_prev_xy: Optional[Tuple[float, float]] = None
    gt_next_stamp_ns: Optional[int] = None
    gt_next_xy: Optional[Tuple[float, float]] = None
    selected_method: Optional[str] = None
    assumed_stationary_bracket: bool = False


def _percentile(values: List[float], pct: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


class GroundTruthTracker:
    """只接受 /gazebo/get_entity_state 读回，绝不使用路线采样或写入指令。"""

    def __init__(
        self,
        gt_ttl_s: float = 2.0,
        freeze_stable_tol_cm: float = 1.0,
        freeze_stable_reads: int = 2,
        history_maxlen: int = 400,
        expected_models: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.gt_ttl_s = float(gt_ttl_s)
        self.freeze_stable_tol_cm = float(freeze_stable_tol_cm)
        self.freeze_stable_reads = max(1, int(freeze_stable_reads))
        self.history_maxlen = max(10, int(history_maxlen))
        self.expected_models, self.model_by_target, self.target_order = resolve_expected_models(
            expected_models
        )
        self._samples: Dict[str, _GtSample] = {}
        self._history: Dict[str, Deque[GtPoseSample]] = {}
        self._history_stamps: Dict[str, Deque[int]] = {}
        self._last_received_at: Dict[str, float] = {}
        self.interval_samples_ms: Deque[float] = deque(maxlen=200)
        self.rtt_samples_ms: Deque[float] = deque(maxlen=200)
        self.accepted_count = 0
        self.rejected: Counter = Counter()
        self.manual_move_count = 0

    def reset(self) -> None:
        self._samples.clear()
        self._history.clear()
        self._history_stamps.clear()
        self._last_received_at.clear()

    def record_readback(
        self,
        model_name: str,
        *,
        success: bool,
        x_m: Any,
        y_m: Any,
        z_m: Any,
        stamp_sec: Any,
        received_at: float,
        reference_frame: str = "world",
        stamp_ns: Optional[int] = None,
        rtt_s: Optional[float] = None,
        roll_rad: Optional[float] = None,
        pitch_rad: Optional[float] = None,
        yaw_rad: Optional[float] = None,
    ) -> bool:
        target = self.expected_models.get(model_name)
        if target is None:
            self.rejected["unknown_model"] += 1
            return False
        if not success:
            self.rejected["not_success"] += 1
            return False
        if reference_frame not in ("", "world"):
            self.rejected["bad_frame"] += 1
            return False
        if not all(is_finite_number(v) for v in (x_m, y_m, z_m, stamp_sec)):
            self.rejected["non_finite"] += 1
            return False
        if stamp_ns is not None:
            if isinstance(stamp_ns, bool) or not isinstance(stamp_ns, int) or stamp_ns < 0:
                self.rejected["non_finite"] += 1
                return False
            stamp_ns_val = stamp_ns
        else:
            stamp_ns_val = int(round(float(stamp_sec) * 1_000_000_000))

        x_cm, y_cm = world_to_referee_cm(float(x_m), float(y_m))
        z_cm = float(z_m) * 100.0
        stamp_f = float(stamp_sec)
        prev = self._samples.get(target)
        stable = 1
        if prev is not None:
            if stamp_ns_val <= prev.stamp_ns:
                self.rejected["non_monotonic_stamp"] += 1
                return False
            moved = math.hypot(x_cm - prev.x_cm, y_cm - prev.y_cm)
            if (received_at - prev.received_at) > self.gt_ttl_s:
                stable = 1
                if moved > self.freeze_stable_tol_cm:
                    self.manual_move_count += 1
            elif moved <= self.freeze_stable_tol_cm:
                stable = min(prev.stable_count + 1, self.freeze_stable_reads)
            else:
                stable = 1
                self.manual_move_count += 1
        self._samples[target] = _GtSample(
            x_cm, y_cm, z_cm, stamp_f, stamp_ns_val, float(received_at), stable
        )
        hist = self._history.setdefault(target, deque(maxlen=self.history_maxlen))
        stamps = self._history_stamps.setdefault(target, deque(maxlen=self.history_maxlen))
        hist.append(
            GtPoseSample(
                stamp_ns_val,
                x_cm,
                y_cm,
                z_cm,
                float(received_at),
                stable,
                float(roll_rad) if is_finite_number(roll_rad) else None,
                float(pitch_rad) if is_finite_number(pitch_rad) else None,
                float(yaw_rad) if is_finite_number(yaw_rad) else None,
            )
        )
        stamps.append(stamp_ns_val)

        if target in self._last_received_at:
            dt_ms = (float(received_at) - self._last_received_at[target]) * 1000.0
            if dt_ms >= 0.0:
                self.interval_samples_ms.append(dt_ms)
        self._last_received_at[target] = float(received_at)
        if rtt_s is not None and is_finite_number(rtt_s) and float(rtt_s) >= 0.0:
            self.rtt_samples_ms.append(float(rtt_s) * 1000.0)

        self.accepted_count += 1
        return True

    def latest_sample(self, target: str) -> Optional[GtPoseSample]:
        hist = self._history.get(target)
        return hist[-1] if hist else None

    def record_cm_sample(
        self,
        target: str,
        *,
        stamp_ns: int,
        x_cm: float,
        y_cm: float,
        z_cm: float = 0.0,
        received_at: Optional[float] = None,
    ) -> bool:
        """Record a pre-converted referee-cm GT sample directly (used for offline replay)."""
        if target not in self.model_by_target:
            return False
        if isinstance(stamp_ns, bool) or not isinstance(stamp_ns, int) or stamp_ns < 0:
            return False
        if not all(is_finite_number(v) for v in (x_cm, y_cm, z_cm)):
            return False
        fx, fy, fz = float(x_cm), float(y_cm), float(z_cm)
        rec_at = float(received_at) if received_at is not None else float(stamp_ns) * 1e-9
        stamp_f = float(stamp_ns) * 1e-9
        prev = self._samples.get(target)
        stable = 1
        if prev is not None:
            if stamp_ns <= prev.stamp_ns:
                return False
            moved = math.hypot(fx - prev.x_cm, fy - prev.y_cm)
            if (rec_at - prev.received_at) <= self.gt_ttl_s and moved <= self.freeze_stable_tol_cm:
                stable = min(prev.stable_count + 1, self.freeze_stable_reads)
        self._samples[target] = _GtSample(fx, fy, fz, stamp_f, stamp_ns, rec_at, stable)
        hist = self._history.setdefault(target, deque(maxlen=self.history_maxlen))
        stamps = self._history_stamps.setdefault(target, deque(maxlen=self.history_maxlen))
        hist.append(GtPoseSample(stamp_ns, fx, fy, fz, rec_at, stable))
        stamps.append(stamp_ns)
        self._last_received_at[target] = rec_at
        self.accepted_count += 1
        return True

    def gt_health_summary(self) -> Dict[str, Optional[float]]:
        iv = list(self.interval_samples_ms)
        rtt = list(self.rtt_samples_ms)
        return {
            "interval_median_ms": _percentile(iv, 50.0),
            "interval_p95_ms": _percentile(iv, 95.0),
            "interval_max_ms": max(iv) if iv else None,
            "rtt_p50_ms": _percentile(rtt, 50.0),
            "rtt_p95_ms": _percentile(rtt, 95.0),
        }

    def query_at(
        self,
        target: str,
        target_stamp_ns: int,
        *,
        mode: str = "patrol",
        motion_mode: str = "discrete",
        max_align_dt_ns: int = 80_000_000,
        stationary_tol_cm: float = 1.0,
        max_received_at: Optional[float] = None,
    ) -> GtQueryResult:
        raw_hist = self._history.get(target)
        raw_stamps = self._history_stamps.get(target)
        if not raw_hist or not raw_stamps:
            return GtQueryResult(valid=False, status="no_gt", reason="no_gt")

        if max_received_at is not None:
            hist = [s for s in raw_hist if s.received_at <= max_received_at]
            stamps = [s.stamp_ns for s in hist]
        else:
            hist = list(raw_hist)
            stamps = list(raw_stamps)

        if not hist or not stamps:
            return GtQueryResult(valid=False, status="no_gt", reason="no_gt")
        if target_stamp_ns < stamps[0]:
            return GtQueryResult(
                valid=False,
                status="future_gt_only",
                reason="future_gt_only",
                dt_ns=stamps[0] - target_stamp_ns,
                dt_next_ns=stamps[0] - target_stamp_ns,
                gt_next_stamp_ns=hist[0].stamp_ns,
                gt_next_xy=(hist[0].x_cm, hist[0].y_cm),
            )
        if target_stamp_ns > stamps[-1]:
            return GtQueryResult(
                valid=False,
                status="no_bracketing_future_gt",
                reason="no_bracketing_future_gt",
                dt_ns=target_stamp_ns - stamps[-1],
                dt_prev_ns=target_stamp_ns - stamps[-1],
                gt_prev_stamp_ns=hist[-1].stamp_ns,
                gt_prev_xy=(hist[-1].x_cm, hist[-1].y_cm),
            )

        idx = bisect.bisect_left(stamps, target_stamp_ns)
        if idx < len(stamps) and stamps[idx] == target_stamp_ns:
            s = hist[idx]
            if mode == "freeze" and s.stable_count < self.freeze_stable_reads:
                return GtQueryResult(
                    valid=False,
                    status="unstable_gt",
                    reason="unstable_gt",
                    dt_ns=0,
                    dt_prev_ns=0,
                    dt_next_ns=0,
                    span_ns=0,
                    gt_prev_stamp_ns=s.stamp_ns,
                    gt_prev_xy=(s.x_cm, s.y_cm),
                    gt_next_stamp_ns=s.stamp_ns,
                    gt_next_xy=(s.x_cm, s.y_cm),
                )
            return GtQueryResult(
                valid=True,
                status="ok",
                x_cm=s.x_cm,
                y_cm=s.y_cm,
                z_cm=s.z_cm,
                dt_ns=0,
                dt_prev_ns=0,
                dt_next_ns=0,
                span_ns=0,
                gt_prev_stamp_ns=s.stamp_ns,
                gt_prev_xy=(s.x_cm, s.y_cm),
                gt_next_stamp_ns=s.stamp_ns,
                gt_next_xy=(s.x_cm, s.y_cm),
                selected_method="exact",
                assumed_stationary_bracket=False,
            )

        lo = hist[idx - 1]
        hi = hist[idx]
        span_ns = hi.stamp_ns - lo.stamp_ns
        dt_prev = target_stamp_ns - lo.stamp_ns
        dt_next = hi.stamp_ns - target_stamp_ns
        worst_dt = max(dt_prev, dt_next)
        if dt_prev > max_align_dt_ns or dt_next > max_align_dt_ns:
            return GtQueryResult(
                valid=False,
                status="gt_gap_too_large",
                reason="gt_gap_too_large",
                dt_ns=worst_dt,
                dt_prev_ns=dt_prev,
                dt_next_ns=dt_next,
                span_ns=span_ns,
                gt_prev_stamp_ns=lo.stamp_ns,
                gt_prev_xy=(lo.x_cm, lo.y_cm),
                gt_next_stamp_ns=hi.stamp_ns,
                gt_next_xy=(hi.x_cm, hi.y_cm),
            )

        if mode == "freeze":
            moved_cm = math.hypot(hi.x_cm - lo.x_cm, hi.y_cm - lo.y_cm)
            if (
                lo.stable_count < self.freeze_stable_reads
                or hi.stable_count < self.freeze_stable_reads
                or (hi.received_at - lo.received_at) > self.gt_ttl_s
                or moved_cm > stationary_tol_cm
            ):
                return GtQueryResult(
                    valid=False,
                    status="unstable_gt",
                    reason="unstable_gt",
                    dt_ns=worst_dt,
                    dt_prev_ns=dt_prev,
                    dt_next_ns=dt_next,
                    span_ns=span_ns,
                    gt_prev_stamp_ns=lo.stamp_ns,
                    gt_prev_xy=(lo.x_cm, lo.y_cm),
                    gt_next_stamp_ns=hi.stamp_ns,
                    gt_next_xy=(hi.x_cm, hi.y_cm),
                )

        if motion_mode == "discrete":
            moved_cm = math.hypot(hi.x_cm - lo.x_cm, hi.y_cm - lo.y_cm)
            if moved_cm > stationary_tol_cm:
                return GtQueryResult(
                    valid=False,
                    status="discrete_jump_unproved",
                    reason="discrete_jump_unproved",
                    dt_ns=worst_dt,
                    dt_prev_ns=dt_prev,
                    dt_next_ns=dt_next,
                    span_ns=span_ns,
                    gt_prev_stamp_ns=lo.stamp_ns,
                    gt_prev_xy=(lo.x_cm, lo.y_cm),
                    gt_next_stamp_ns=hi.stamp_ns,
                    gt_next_xy=(hi.x_cm, hi.y_cm),
                )
            return GtQueryResult(
                valid=True,
                status="ok",
                x_cm=lo.x_cm,
                y_cm=lo.y_cm,
                z_cm=lo.z_cm,
                dt_ns=worst_dt,
                dt_prev_ns=dt_prev,
                dt_next_ns=dt_next,
                span_ns=span_ns,
                gt_prev_stamp_ns=lo.stamp_ns,
                gt_prev_xy=(lo.x_cm, lo.y_cm),
                gt_next_stamp_ns=hi.stamp_ns,
                gt_next_xy=(hi.x_cm, hi.y_cm),
                selected_method="discrete_stationary_hold",
                assumed_stationary_bracket=True,
            )

        alpha = dt_prev / float(span_ns)
        return GtQueryResult(
            valid=True,
            status="ok",
            x_cm=lo.x_cm + alpha * (hi.x_cm - lo.x_cm),
            y_cm=lo.y_cm + alpha * (hi.y_cm - lo.y_cm),
            z_cm=lo.z_cm + alpha * (hi.z_cm - lo.z_cm),
            dt_ns=worst_dt,
            dt_prev_ns=dt_prev,
            dt_next_ns=dt_next,
            span_ns=span_ns,
            gt_prev_stamp_ns=lo.stamp_ns,
            gt_prev_xy=(lo.x_cm, lo.y_cm),
            gt_next_stamp_ns=hi.stamp_ns,
            gt_next_xy=(hi.x_cm, hi.y_cm),
            selected_method="continuous_linear_interp",
            assumed_stationary_bracket=False,
        )

    def snapshot(self, now: float, mode: str) -> Dict[str, RobotGroundTruth]:
        out: Dict[str, RobotGroundTruth] = {}
        for target in self.target_order:
            model = self.model_by_target[target]
            s = self._samples.get(target)
            if s is None:
                out[target] = RobotGroundTruth(target, model, "no_gt")
                continue
            age = now - s.received_at
            if age > self.gt_ttl_s:
                out[target] = RobotGroundTruth(
                    target, model, "no_gt", s.x_cm, s.y_cm, s.z_cm, s.stamp_sec, age
                )
                continue
            status = "ok"
            if mode == "freeze" and s.stable_count < self.freeze_stable_reads:
                status = "unstable_gt"
            out[target] = RobotGroundTruth(
                target, model, status, s.x_cm, s.y_cm, s.z_cm, s.stamp_sec, age
            )
        return out


# --------------------------------------------------------------------------- #
# 遥测解析与校验
# --------------------------------------------------------------------------- #
@dataclass
class RobotEntry:
    target: str
    valid: bool
    state: str
    x_cm: Optional[float] = None
    y_cm: Optional[float] = None


@dataclass
class ParsedTelemetry:
    ok: bool
    reason: Optional[str] = None
    side: Optional[str] = None
    source_time: Optional[float] = None
    entries: Dict[str, RobotEntry] = field(default_factory=dict)
    invalid_entries: Dict[str, str] = field(default_factory=dict)
    unexpected_valid_ids: List[str] = field(default_factory=list)


def _parse_entry(target: str, raw: Any) -> Tuple[Optional[RobotEntry], Optional[str]]:
    if raw is None:
        return None, "absent"
    if not isinstance(raw, dict):
        return None, "not_object"
    valid = raw.get("valid")
    if not isinstance(valid, bool):
        return None, "bad_valid"
    state = raw.get("state")
    if not isinstance(state, str) or state not in VALID_STATES:
        return None, "bad_state"
    if not valid:
        if state != "missing":
            return None, "valid_state_mismatch"
        return RobotEntry(target, False, "missing"), None
    if state == "missing":
        return None, "valid_state_mismatch"

    pos = raw.get("position_cm")
    if isinstance(pos, dict):
        x, y = pos.get("x"), pos.get("y")
    elif "x_cm" in raw or "y_cm" in raw:
        x, y = raw.get("x_cm"), raw.get("y_cm")
    else:
        return None, "no_position"
    if not (is_finite_number(x) and is_finite_number(y)):
        return None, "bad_position"
    x, y = float(x), float(y)
    if x < 0.0 or x > FIELD_MAX_X_CM or y < 0.0 or y > FIELD_MAX_Y_CM:
        return None, "out_of_range"
    if x == 0.0 and y == 0.0:
        return None, "zero_position"
    return RobotEntry(target, True, state, x, y), None


def parse_telemetry_payload(
    raw: Any,
    expected_side: Optional[str] = None,
    target_order: Sequence[str] = TARGET_ORDER,
) -> ParsedTelemetry:
    """严格解析遥测，任何输入都不会抛异常。"""
    payload = raw
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            return ParsedTelemetry(False, "bad_json")
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except (ValueError, RecursionError):
            return ParsedTelemetry(False, "bad_json")
    if not isinstance(payload, dict):
        return ParsedTelemetry(False, "not_object")
    if payload.get("schema") != SCHEMA_V1:
        return ParsedTelemetry(False, "bad_schema")

    side = payload.get("side")
    if not isinstance(side, str) or side not in ("red", "blue"):
        return ParsedTelemetry(False, "bad_side")
    expected = normalize_side(expected_side) if expected_side else None
    if expected is not None and side != expected:
        return ParsedTelemetry(False, "wrong_side", side=side)

    source_time = payload.get("source_time")
    if not is_finite_number(source_time) or float(source_time) <= 0.0:
        return ParsedTelemetry(False, "bad_source_time", side=side)

    robots = payload.get("robots")
    if not isinstance(robots, dict):
        return ParsedTelemetry(False, "bad_robots", side=side)

    result = ParsedTelemetry(True, None, side, float(source_time))
    for target in target_order:
        entry, why = _parse_entry(target, robots.get(target))
        if entry is None:
            result.invalid_entries[target] = why or "invalid"
        else:
            result.entries[target] = entry
    for key, val in robots.items():
        if key not in target_order and isinstance(val, dict) and val.get("valid") is True:
            result.unexpected_valid_ids.append(str(key))
    result.unexpected_valid_ids.sort()
    return result


# --------------------------------------------------------------------------- #
# 评分
# --------------------------------------------------------------------------- #
@dataclass
class EvalConfig:
    mode: str = "patrol"  # freeze / patrol
    expected_side: Optional[str] = None  # None / blue / red
    telemetry_timeout_s: float = 3.0
    gt_ttl_s: float = 2.0
    freeze_stable_tol_cm: float = 1.0
    freeze_stable_reads: int = 2
    window_size: int = 100
    dedup_cache_size: int = 256
    run_id: str = "default"
    expected_models: Optional[Mapping[str, str]] = None


@dataclass
class RobotEval:
    target: str
    gt_status: str
    gt_xy: Optional[Tuple[float, float]] = None
    state: str = "missing"  # measured/occlusion_hold/blind_prediction/missing/invalid
    vis_xy: Optional[Tuple[float, float]] = None
    err_cm: Optional[float] = None


@dataclass
class FrameEvalResult:
    mode: str
    status: str
    source_time: float
    expected: int = len(TARGET_ORDER)
    valid_gt: int = 0
    no_gt: int = 0
    measured: int = 0
    measured_no_gt: int = 0
    hold: int = 0
    blind: int = 0
    missing: int = 0
    invalid_data: int = 0
    unexpected_valid_ids: List[str] = field(default_factory=list)
    coverage: Optional[float] = None
    mean_cm: Optional[float] = None
    errors: Dict[str, float] = field(default_factory=dict)
    hold_errors: Dict[str, float] = field(default_factory=dict)
    blind_errors: Dict[str, float] = field(default_factory=dict)
    per_robot: Dict[str, RobotEval] = field(default_factory=dict)


@dataclass
class IngestResult:
    accepted: bool
    reason: Optional[str]
    frame: Optional[FrameEvalResult] = None


class SimEvaluator:
    """每条合格遥测仅结算一次；定时报告只读展示。"""

    def __init__(self, config: Optional[EvalConfig] = None) -> None:
        self.cfg = config or EvalConfig()
        if self.cfg.mode not in ("freeze", "patrol"):
            raise ValueError("mode must be 'freeze' or 'patrol'")
        self.expected_models, self.model_by_target, self.target_order = resolve_expected_models(
            self.cfg.expected_models
        )
        self.gt = GroundTruthTracker(
            self.cfg.gt_ttl_s,
            self.cfg.freeze_stable_tol_cm,
            self.cfg.freeze_stable_reads,
            expected_models=self.expected_models,
        )
        self._seen: "OrderedDict[Tuple[str, str, str, float], None]" = OrderedDict()
        self._last_source_time: Dict[Tuple[str, str], float] = {}
        self.last_valid_telemetry_time: Optional[float] = None
        self.last_frame: Optional[FrameEvalResult] = None
        self.settled_count = 0
        self.status_counts: Counter = Counter()
        self.rejected: Counter = Counter()
        # (sum_err, n_err, valid_gt, measured)
        self._window: Deque[Tuple[float, int, int, int]] = deque(
            maxlen=max(1, int(self.cfg.window_size))
        )

    # ---- 输入 ----
    def record_gt_readback(self, model_name: str, **kwargs: Any) -> bool:
        return self.gt.record_readback(model_name, **kwargs)

    def ingest_telemetry(
        self, raw: Any, now: float, source_id: str = "telemetry"
    ) -> IngestResult:
        parsed = parse_telemetry_payload(
            raw, self.cfg.expected_side, target_order=self.target_order
        )
        if not parsed.ok:
            self.rejected[parsed.reason or "invalid"] += 1
            return IngestResult(False, parsed.reason)
        if not parsed.entries:
            self.rejected["all_invalid_robots"] += 1
            return IngestResult(False, "all_invalid_robots")

        key = (self.cfg.run_id, source_id, parsed.side or "", float(parsed.source_time))
        if key in self._seen:
            self.rejected["duplicate"] += 1
            return IngestResult(False, "duplicate")
        stream = (source_id, parsed.side or "")
        last = self._last_source_time.get(stream)
        if last is not None:
            if parsed.source_time < last:
                self.rejected["out_of_order"] += 1
                return IngestResult(False, "out_of_order")
            if parsed.source_time == last:
                self.rejected["duplicate"] += 1
                return IngestResult(False, "duplicate")

        self._seen[key] = None
        while len(self._seen) > max(1, int(self.cfg.dedup_cache_size)):
            self._seen.popitem(last=False)
        self._last_source_time[stream] = float(parsed.source_time)
        self.last_valid_telemetry_time = now

        frame = self._settle(parsed, now)
        self.last_frame = frame
        self.settled_count += 1
        self.status_counts[frame.status] += 1
        return IngestResult(True, None, frame)

    # ---- 结算 ----
    def _settle(self, parsed: ParsedTelemetry, now: float) -> FrameEvalResult:
        mode = self.cfg.mode
        gt = self.gt.snapshot(now, mode)
        frame = FrameEvalResult(
            mode=mode,
            status="ok",
            source_time=float(parsed.source_time),
            expected=len(self.target_order),
        )
        frame.unexpected_valid_ids = list(parsed.unexpected_valid_ids)
        frame.valid_gt = sum(1 for g in gt.values() if g.valid)
        frame.no_gt = frame.expected - frame.valid_gt

        for target in self.target_order:
            g = gt[target]
            gt_xy = (g.x_cm, g.y_cm) if g.valid else None
            rob = RobotEval(target, g.status, gt_xy)
            frame.per_robot[target] = rob

            if target in parsed.invalid_entries:
                frame.invalid_data += 1
                rob.state = "invalid"
                continue
            entry = parsed.entries[target]
            rob.state = entry.state
            if entry.state == "missing":
                frame.missing += 1
                continue
            rob.vis_xy = (entry.x_cm, entry.y_cm)
            err = None
            if g.valid:
                err = math.hypot(entry.x_cm - g.x_cm, entry.y_cm - g.y_cm)
            if entry.state == "measured":
                if g.valid:
                    frame.measured += 1
                    if mode == "freeze":
                        frame.errors[target] = err
                        rob.err_cm = err
                else:
                    frame.measured_no_gt += 1
            elif entry.state == "occlusion_hold":
                frame.hold += 1
                if g.valid and mode == "freeze":
                    frame.hold_errors[target] = err
            elif entry.state == "blind_prediction":
                frame.blind += 1
                if g.valid and mode == "freeze":
                    frame.blind_errors[target] = err

        frame.coverage = (frame.measured / frame.valid_gt) if frame.valid_gt > 0 else None
        if mode == "freeze" and frame.errors:
            frame.mean_cm = sum(frame.errors.values()) / len(frame.errors)

        if frame.valid_gt == 0:
            frame.status = "no_gt"
        elif mode == "patrol":
            frame.status = "unaligned"
        elif frame.missing == frame.expected:
            frame.status = "all_missing"
        elif frame.measured == 0:
            frame.status = "no_measured"
        else:
            frame.status = "ok"

        if mode == "freeze" and frame.valid_gt > 0:
            self._window.append(
                (sum(frame.errors.values()), len(frame.errors), frame.valid_gt, frame.measured)
            )
        return frame

    # ---- 窗口统计 ----
    def window_mean_cm(self) -> Optional[float]:
        if self.cfg.mode != "freeze":
            return None
        n = sum(w[1] for w in self._window)
        if n == 0:
            return None
        return sum(w[0] for w in self._window) / n

    def window_coverage(self) -> Optional[float]:
        if self.cfg.mode != "freeze":
            return None
        gt_total = sum(w[2] for w in self._window)
        if gt_total == 0:
            return None
        return sum(w[3] for w in self._window) / gt_total

    # ---- 只读展示 ----
    def get_status(self, now: float) -> str:
        if self.last_valid_telemetry_time is None or self.last_frame is None:
            return "no_telemetry"
        if now - self.last_valid_telemetry_time > self.cfg.telemetry_timeout_s:
            return "stale_telemetry"
        return self.last_frame.status

    def format_report(self, now: float, control: Optional[Mapping[str, Any]] = None) -> str:
        mode = self.cfg.mode
        status = self.get_status(now)
        control = control or {}
        suffix = self._control_suffix(control)
        rejected = sum(self.rejected.values())

        if status in ("no_telemetry", "stale_telemetry"):
            snap = self.gt.snapshot(now, mode)
            valid_gt = sum(1 for g in snap.values() if g.valid)
            age = (
                "null"
                if self.last_valid_telemetry_time is None
                else f"{now - self.last_valid_telemetry_time:.1f}s"
            )
            gt_txt = " ; ".join(
                f"{t}: GT=({g.x_cm:.1f},{g.y_cm:.1f})" if g.valid else f"{t}: GT=---({g.status})"
                for t, g in snap.items()
            )
            return (
                f"[SimEval] mode={mode} status={status} gt={valid_gt} mean_cm=null "
                f"telemetry_age={age} settled={self.settled_count} rejected={rejected}"
                f"{suffix} | {gt_txt}"
            )

        f = self.last_frame
        assert f is not None
        head = (
            f"[SimEval] mode={mode} status={status} expected={f.expected} gt={f.valid_gt} "
            f"measured={f.measured} hold={f.hold} blind={f.blind} missing={f.missing} "
            f"no_gt={f.no_gt} invalid={f.invalid_data} coverage={_fmt_pct(f.coverage)} "
            f"mean_cm={_fmt_cm(f.mean_cm)}"
        )
        if mode == "freeze":
            head += (
                f" win_mean_cm={_fmt_cm(self.window_mean_cm())}"
                f" win_cov={_fmt_pct(self.window_coverage())}"
            )
        if f.measured_no_gt:
            head += f" measured_no_gt={f.measured_no_gt}"
        if f.unexpected_valid_ids:
            head += " unexpected=" + ",".join(f.unexpected_valid_ids)
        head += f" settled={self.settled_count} rejected={rejected}{suffix}"

        parts = []
        for t in self.target_order:
            r = f.per_robot[t]
            gt_txt = f"GT=({r.gt_xy[0]:.1f},{r.gt_xy[1]:.1f})" if r.gt_xy else f"GT=---({r.gt_status})"
            vis_txt = f"Vis=({r.vis_xy[0]:.1f},{r.vis_xy[1]:.1f})" if r.vis_xy else "Vis=---"
            err_txt = f" err={r.err_cm:.1f}cm" if r.err_cm is not None else ""
            parts.append(f"{t}: {gt_txt} {vis_txt}{err_txt} [{r.state}]")
        return head + " | " + " ; ".join(parts)

    def _control_suffix(self, control: Mapping[str, Any]) -> str:
        if self.cfg.mode == "freeze":
            writes = control.get("writes", 0)
            gt_fault = control.get("gt_fault")
            gt_txt = f"gt_poll=fault({gt_fault})" if gt_fault else "gt_poll=ok"
            return f" writes={writes} {gt_txt}"
        fault = control.get("control_fault")
        gt_fault = control.get("gt_fault")
        ctl = f"control=fault({fault})" if fault else "control=ok"
        gt_txt = f"gt_poll=fault({gt_fault})" if gt_fault else "gt_poll=ok"
        return f" {ctl} {gt_txt}"


# --------------------------------------------------------------------------- #
# 阶段 B：图像采集时间戳对齐、仿真时钟管理与动态精度评估
# --------------------------------------------------------------------------- #
@dataclass
class SimClockUpdate:
    advanced_ns: int = 0
    rollback: bool = False
    duplicate: bool = False
    out_of_order: bool = False
    paused: bool = False
    sim_epoch: int = 1


class SimClockTracker:
    """跟踪 ROS /clock：推进巡逻仿真时间、检测暂停与回退（epoch++）。"""

    def __init__(self, rollback_threshold_ns: int = 500_000_000) -> None:
        self.rollback_threshold_ns = max(1, int(rollback_threshold_ns))
        self.sim_epoch = 1
        self.last_stamp_ns: Optional[int] = None
        self.last_wall_time: Optional[float] = None
        self.paused = False
        self.rollback_count = 0

    def update(self, stamp_ns: int, mono_now: float) -> SimClockUpdate:
        if stamp_ns < 0:
            return SimClockUpdate(paused=self.paused, sim_epoch=self.sim_epoch)
        self.last_wall_time = float(mono_now)
        if self.last_stamp_ns is None:
            self.last_stamp_ns = stamp_ns
            self.paused = False
            return SimClockUpdate(sim_epoch=self.sim_epoch)
        if stamp_ns == self.last_stamp_ns:
            self.paused = True
            return SimClockUpdate(duplicate=True, paused=True, sim_epoch=self.sim_epoch)
        if stamp_ns < self.last_stamp_ns - self.rollback_threshold_ns:
            self.sim_epoch += 1
            self.rollback_count += 1
            self.last_stamp_ns = stamp_ns
            self.paused = False
            return SimClockUpdate(rollback=True, paused=False, sim_epoch=self.sim_epoch)
        if stamp_ns < self.last_stamp_ns:
            return SimClockUpdate(out_of_order=True, paused=self.paused, sim_epoch=self.sim_epoch)
        dt = stamp_ns - self.last_stamp_ns
        self.last_stamp_ns = stamp_ns
        self.paused = False
        return SimClockUpdate(advanced_ns=dt, paused=False, sim_epoch=self.sim_epoch)

    def is_paused(self, mono_now: float, pause_timeout_s: float = 0.5) -> bool:
        if self.paused:
            return True
        if self.last_wall_time is not None and (mono_now - self.last_wall_time) > pause_timeout_s:
            return True
        return False


@dataclass
class ParsedSimEval:
    ok: bool
    reason: Optional[str] = None
    run_id: str = ""
    side: Optional[str] = None
    sim_epoch: int = 1
    rx_seq: int = 0
    proc_seq: int = 0
    image_stamp_ns: int = 0
    rx_mono_s: Optional[float] = None
    rx_sim_stamp_ns: Optional[int] = None
    proc_start_mono_s: Optional[float] = None
    proc_start_sim_stamp_ns: Optional[int] = None
    decode_wall_ms: Optional[float] = None
    diag_write_wall_ms: Optional[float] = None
    clock_hz_est: Optional[float] = None
    clock_msg_count: Optional[int] = None
    proc_done_mono_s: Optional[float] = None
    infer_ms: Optional[float] = None
    infer_unit: Optional[str] = None
    fps: Optional[float] = None
    source_time: Optional[float] = None
    avail_sim_stamp_ns: Optional[int] = None
    avail_sim_epoch: Optional[int] = None
    avail_time_source: Optional[str] = None
    entries: Dict[str, RobotEntry] = field(default_factory=dict)
    invalid_entries: Dict[str, str] = field(default_factory=dict)
    unexpected_valid_ids: List[str] = field(default_factory=list)


def parse_sim_eval_payload(
    raw: Any,
    expected_side: Optional[str] = None,
    expected_run_id: Optional[str] = None,
    target_order: Sequence[str] = TARGET_ORDER,
) -> ParsedSimEval:
    payload = raw
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            return ParsedSimEval(False, "bad_json")
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except (ValueError, RecursionError):
            return ParsedSimEval(False, "bad_json")
    if not isinstance(payload, dict):
        return ParsedSimEval(False, "not_object")
    if payload.get("schema") != SCHEMA_SIM_EVAL_V1:
        return ParsedSimEval(False, "bad_schema")

    run_id = payload.get("run_id")
    if not isinstance(run_id, str):
        return ParsedSimEval(False, "bad_run_id")
    if expected_run_id and run_id != expected_run_id:
        return ParsedSimEval(False, "wrong_run_id", run_id=run_id)

    side = payload.get("side")
    if not isinstance(side, str) or side not in ("red", "blue"):
        return ParsedSimEval(False, "bad_side", run_id=run_id)
    expected = normalize_side(expected_side) if expected_side else None
    if expected is not None and side != expected:
        return ParsedSimEval(False, "wrong_side", run_id=run_id, side=side)

    sim_epoch = payload.get("sim_epoch")
    rx_seq = payload.get("rx_seq")
    proc_seq = payload.get("proc_seq")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in (sim_epoch, rx_seq, proc_seq)):
        return ParsedSimEval(False, "bad_seq_or_epoch", run_id=run_id, side=side)

    if payload.get("has_image_stamp") is not True:
        return ParsedSimEval(False, "missing_image_stamp", run_id=run_id, side=side, sim_epoch=sim_epoch)
    image_stamp_ns = payload.get("image_stamp_ns")
    if isinstance(image_stamp_ns, bool) or not isinstance(image_stamp_ns, int) or image_stamp_ns < 0:
        return ParsedSimEval(False, "bad_image_stamp", run_id=run_id, side=side, sim_epoch=sim_epoch)

    robots = payload.get("robots")
    if not isinstance(robots, dict):
        return ParsedSimEval(False, "bad_robots", run_id=run_id, side=side, sim_epoch=sim_epoch)

    infer_ms = payload.get("infer_ms")
    infer_unit = payload.get("infer_unit")
    fps = payload.get("fps")
    source_time = payload.get("source_time")
    rx_mono_s = payload.get("rx_mono_s")
    rx_sim_stamp_ns = payload.get("rx_sim_stamp_ns")
    proc_start_mono_s = payload.get("proc_start_mono_s")
    proc_start_sim_stamp_ns = payload.get("proc_start_sim_stamp_ns")
    decode_wall_ms = payload.get("decode_wall_ms")
    diag_write_wall_ms = payload.get("diag_write_wall_ms")
    clock_hz_est = payload.get("clock_hz_est")
    clock_msg_count = payload.get("clock_msg_count")
    proc_done_mono_s = payload.get("proc_done_mono_s")
    avail_sim_stamp_ns = payload.get("avail_sim_stamp_ns")
    avail_sim_epoch = payload.get("avail_sim_epoch")
    avail_time_source = payload.get("avail_time_source")
    parsed_avail_ns = (
        avail_sim_stamp_ns
        if isinstance(avail_sim_stamp_ns, int)
        and not isinstance(avail_sim_stamp_ns, bool)
        and avail_sim_stamp_ns >= 0
        else None
    )
    parsed_avail_ep = (
        avail_sim_epoch
        if isinstance(avail_sim_epoch, int)
        and not isinstance(avail_sim_epoch, bool)
        and avail_sim_epoch >= 1
        else None
    )
    parsed = ParsedSimEval(
        ok=True,
        run_id=run_id,
        side=side,
        sim_epoch=sim_epoch,
        rx_seq=rx_seq,
        proc_seq=proc_seq,
        image_stamp_ns=image_stamp_ns,
        rx_mono_s=float(rx_mono_s) if is_finite_number(rx_mono_s) else None,
        rx_sim_stamp_ns=(
            rx_sim_stamp_ns
            if isinstance(rx_sim_stamp_ns, int) and not isinstance(rx_sim_stamp_ns, bool) and rx_sim_stamp_ns >= 0
            else None
        ),
        proc_start_mono_s=float(proc_start_mono_s) if is_finite_number(proc_start_mono_s) else None,
        proc_start_sim_stamp_ns=(
            proc_start_sim_stamp_ns
            if isinstance(proc_start_sim_stamp_ns, int) and not isinstance(proc_start_sim_stamp_ns, bool) and proc_start_sim_stamp_ns >= 0
            else None
        ),
        decode_wall_ms=float(decode_wall_ms) if is_finite_number(decode_wall_ms) else None,
        diag_write_wall_ms=float(diag_write_wall_ms) if is_finite_number(diag_write_wall_ms) else None,
        clock_hz_est=float(clock_hz_est) if is_finite_number(clock_hz_est) else None,
        clock_msg_count=(
            clock_msg_count
            if isinstance(clock_msg_count, int) and not isinstance(clock_msg_count, bool) and clock_msg_count >= 0
            else None
        ),
        proc_done_mono_s=float(proc_done_mono_s) if is_finite_number(proc_done_mono_s) else None,
        infer_ms=float(infer_ms) if is_finite_number(infer_ms) else None,
        infer_unit=str(infer_unit) if isinstance(infer_unit, str) and infer_unit else None,
        fps=float(fps) if is_finite_number(fps) else None,
        source_time=float(source_time) if is_finite_number(source_time) else None,
        avail_sim_stamp_ns=parsed_avail_ns,
        avail_sim_epoch=parsed_avail_ep,
        avail_time_source=str(avail_time_source) if isinstance(avail_time_source, str) else None,
    )
    for target in target_order:
        entry, why = _parse_entry(target, robots.get(target))
        if entry is None:
            parsed.invalid_entries[target] = why or "invalid"
        else:
            parsed.entries[target] = entry
    if not parsed.entries:
        return ParsedSimEval(False, "all_invalid_robots", run_id=run_id, side=side, sim_epoch=sim_epoch)

    for key, val in robots.items():
        if key not in target_order and isinstance(val, dict) and val.get("valid") is True:
            parsed.unexpected_valid_ids.append(str(key))
    parsed.unexpected_valid_ids.sort()
    return parsed


@dataclass
class StageBConfig:
    mode: str = "patrol"
    expected_side: Optional[str] = None
    expected_run_id: Optional[str] = None
    motion_mode: str = "discrete"  # discrete / continuous
    motion_source: Optional[str] = None  # freeze_static / discrete_set_entity_state / continuous_kinematic
    telemetry_timeout_s: float = 3.0
    gt_ttl_s: float = 2.0
    freeze_stable_tol_cm: float = 1.0
    freeze_stable_reads: int = 2
    max_align_dt_ms: float = 80.0
    pending_wait_s: float = 0.6
    pending_maxlen: int = 200
    window_size: int = 200
    jsonl_path: Optional[str] = None
    expected_models: Optional[Mapping[str, str]] = None
    gt_jsonl_path: Optional[str] = None


@dataclass
class StageBRobotEval:
    target: str
    gt_status: str
    gt_xy: Optional[Tuple[float, float]] = None
    state: str = "missing"
    vis_xy: Optional[Tuple[float, float]] = None
    err_cm: Optional[float] = None
    dt_ms: Optional[float] = None
    dt_prev_ms: Optional[float] = None
    dt_next_ms: Optional[float] = None
    span_ms: Optional[float] = None
    gt_prev_stamp_ns: Optional[int] = None
    gt_prev_xy: Optional[Tuple[float, float]] = None
    gt_next_stamp_ns: Optional[int] = None
    gt_next_xy: Optional[Tuple[float, float]] = None
    gt_selected_method: Optional[str] = None
    assumed_stationary_bracket: bool = False
    reject_reason: Optional[str] = None


@dataclass
class StageBFrameResult:
    mode: str
    motion_mode: str
    motion_source: str
    pairing_policy: str
    status: str
    run_id: str
    side: Optional[str]
    sim_epoch: int
    rx_seq: int
    proc_seq: int
    image_stamp_ns: int
    received_mono_s: float
    settled_mono_s: float
    rx_mono_s: Optional[float] = None
    rx_sim_stamp_ns: Optional[int] = None
    proc_start_mono_s: Optional[float] = None
    proc_start_sim_stamp_ns: Optional[int] = None
    decode_wall_ms: Optional[float] = None
    diag_write_wall_ms: Optional[float] = None
    clock_hz_est: Optional[float] = None
    clock_msg_count: Optional[int] = None
    proc_done_mono_s: Optional[float] = None
    infer_ms: Optional[float] = None
    infer_unit: Optional[str] = None
    fps: Optional[float] = None
    source_time: Optional[float] = None
    eval_rx_sim_stamp_ns: Optional[int] = None
    settled_sim_stamp_ns: Optional[int] = None
    avail_sim_stamp_ns: Optional[int] = None
    avail_sim_epoch: Optional[int] = None
    avail_time_source: str = "missing"
    expected_samples: int = 0
    paired_samples: int = 0
    unpaired_measured: int = 0
    gt_valid_slots: int = 0
    hold: int = 0
    blind: int = 0
    missing: int = 0
    invalid_data: int = 0
    assumed_stationary: int = 0
    exact_paired: int = 0
    stationary_paired: int = 0
    coverage: Optional[float] = None
    pair_rate: Optional[float] = None
    gt_pair_rate: Optional[float] = None
    mean_cm: Optional[float] = None
    dt_mean_ms: Optional[float] = None
    errors: Dict[str, float] = field(default_factory=dict)
    dt_ms_by_robot: Dict[str, float] = field(default_factory=dict)
    per_robot: Dict[str, StageBRobotEval] = field(default_factory=dict)
    unexpected_valid_ids: List[str] = field(default_factory=list)


@dataclass
class StageBIngestResult:
    accepted: bool
    reason: Optional[str]
    queued: bool = False
    settled: List[StageBFrameResult] = field(default_factory=list)


@dataclass
class _PendingFrame:
    parsed: ParsedSimEval
    received_at: float
    eval_rx_sim_stamp_ns: Optional[int] = None
    eval_rx_sim_epoch: Optional[int] = None


class _AggregateAccumulator:
    """不可变分桶累计器：分别维护当前 epoch 全量与全程累计统计。"""

    def __init__(self, n_targets: int = len(TARGET_ORDER)) -> None:
        self.n_targets = max(1, int(n_targets))
        self.reset()

    def reset(self) -> None:
        self.frames = 0
        self.all_missing_frames = 0
        self.expected_slots = 0  # N = frames * N_targets
        self.gt_valid_slots = 0  # G
        self.measured_total = 0  # M
        self.paired_samples = 0  # P
        self.unpaired_measured = 0
        self.hold_samples = 0
        self.blind_samples = 0
        self.missing_samples = 0
        self.invalid_samples = 0
        self.assumed_stationary_samples = 0
        self.exact_samples = 0
        self.paired_assumed_stationary_samples = 0
        self.errors: List[float] = []
        self.dts: List[float] = []
        self.robot_rejects: Counter = Counter()
        self.measured_rejects: Counter = Counter()
        self.unexpected_valid_counts: Counter = Counter()
        self.dropped_counts: Counter = Counter()

    def add_frame(self, res: StageBFrameResult) -> None:
        n_targets = len(res.per_robot) if res.per_robot else self.n_targets
        self.frames += 1
        if res.missing == n_targets:
            self.all_missing_frames += 1
        self.expected_slots += n_targets
        self.gt_valid_slots += res.gt_valid_slots
        self.measured_total += res.expected_samples
        self.paired_samples += res.paired_samples
        self.unpaired_measured += res.unpaired_measured
        self.hold_samples += res.hold
        self.blind_samples += res.blind
        self.missing_samples += res.missing
        self.invalid_samples += res.invalid_data
        self.assumed_stationary_samples += res.assumed_stationary
        self.exact_samples += res.exact_paired
        self.paired_assumed_stationary_samples += res.stationary_paired
        self.errors.extend(res.errors.values())
        self.dts.extend(res.dt_ms_by_robot.values())
        for uid in res.unexpected_valid_ids:
            self.unexpected_valid_counts[str(uid)] += 1
        for r in res.per_robot.values():
            if r.reject_reason:
                self.robot_rejects[r.reject_reason] += 1
                if r.state == "measured":
                    self.measured_rejects[r.reject_reason] += 1

    def to_dict(self) -> Dict[str, Any]:
        n_slots = self.expected_slots
        g_slots = self.gt_valid_slots
        m_meas = self.measured_total
        p_paired = self.paired_samples
        target_count = (n_slots // self.frames) if self.frames > 0 else self.n_targets
        out_of_roster = {
            "unexpected_valid_counts": dict(self.unexpected_valid_counts),
            "unexpected_valid_total": sum(self.unexpected_valid_counts.values()),
            "robot_rejects": dict(self.robot_rejects),
            "measured_rejects": dict(self.measured_rejects),
            "dropped": dict(self.dropped_counts),
        }
        return {
            "frames": self.frames,
            "target_count": target_count,
            "all_missing_frames": self.all_missing_frames,
            "N": n_slots,
            "G": g_slots,
            "M": m_meas,
            "P": p_paired,
            "P_pairs": p_paired,
            "expected_samples": m_meas,
            "paired_samples": p_paired,
            "unpaired_measured": self.unpaired_measured,
            "gt_pair_rate": (g_slots / n_slots) if n_slots > 0 else None,
            "measured_pair_rate": (p_paired / m_meas) if m_meas > 0 else None,
            "pair_rate": (p_paired / m_meas) if m_meas > 0 else None,
            "paired_slot_rate": (p_paired / n_slots) if n_slots > 0 else None,
            "measured": p_paired,
            "coverage": (p_paired / g_slots) if g_slots > 0 else None,
            "hold_samples": self.hold_samples,
            "blind_samples": self.blind_samples,
            "missing_samples": self.missing_samples,
            "invalid_samples": self.invalid_samples,
            "assumed_stationary_samples": self.assumed_stationary_samples,
            "exact_samples": self.exact_samples,
            "paired_assumed_stationary_samples": self.paired_assumed_stationary_samples,
            "mean_cm": (sum(self.errors) / len(self.errors)) if self.errors else None,
            "median_cm": _percentile(self.errors, 50.0),
            "p95_cm": _percentile(self.errors, 95.0),
            "max_cm": max(self.errors) if self.errors else None,
            "dt_p50_ms": _percentile(self.dts, 50.0),
            "dt_p95_ms": _percentile(self.dts, 95.0),
            "dt_max_ms": max(self.dts) if self.dts else None,
            "robot_rejects": dict(self.robot_rejects),
            "measured_rejects": dict(self.measured_rejects),
            "out_of_roster": out_of_roster,
        }


class StageBEvaluator:
    """阶段 B 动态/冻结统一评估器：严格按 image_stamp_ns 配对，支持延迟排队与时钟回退清理。"""

    def __init__(self, config: Optional[StageBConfig] = None) -> None:
        self.cfg = config or StageBConfig()
        if self.cfg.mode not in ("freeze", "patrol"):
            raise ValueError("mode must be 'freeze' or 'patrol'")
        if self.cfg.motion_mode not in ("discrete", "continuous"):
            raise ValueError("motion_mode must be 'discrete' or 'continuous'")
        self.motion_source = self.cfg.motion_source or (
            "freeze_static" if self.cfg.mode == "freeze" else "discrete_set_entity_state"
        )
        if self.cfg.motion_mode == "discrete":
            self.pairing_policy = "discrete_strict"
        elif self.motion_source == "continuous_kinematic":
            self.pairing_policy = "continuous_primary"
        else:
            self.pairing_policy = "continuous_diag_interp"

        self.expected_models, self.model_by_target, self.target_order = resolve_expected_models(
            self.cfg.expected_models
        )
        self.gt = GroundTruthTracker(
            gt_ttl_s=self.cfg.gt_ttl_s,
            freeze_stable_tol_cm=self.cfg.freeze_stable_tol_cm,
            freeze_stable_reads=self.cfg.freeze_stable_reads,
            expected_models=self.expected_models,
        )
        self.clock = SimClockTracker()
        self.current_epoch = 1
        self.last_image_stamp_ns: Optional[int] = None
        self.last_valid_eval_time: Optional[float] = None
        self.last_frame: Optional[StageBFrameResult] = None
        self.pending_frames: Deque[_PendingFrame] = deque()

        self.settled_count = 0
        self.total_settled_count = 0
        self.rejected: Counter = Counter()
        self.total_rejected: Counter = Counter()
        self.robot_rejects: Counter = Counter()
        self.measured_rejects: Counter = Counter()
        self.dropped_counts: Counter = Counter()

        self._window: Deque[StageBFrameResult] = deque(maxlen=max(1, int(self.cfg.window_size)))
        self._epoch_acc = _AggregateAccumulator(n_targets=len(self.target_order))
        self._total_acc = _AggregateAccumulator(n_targets=len(self.target_order))

        self._rx_hist: Deque[Tuple[float, int]] = deque(maxlen=120)
        self._proc_hist: Deque[Tuple[float, int]] = deque(maxlen=120)
        self._eval_hist: Deque[Tuple[float, int]] = deque(maxlen=120)

        self._jsonl_file: Optional[TextIO] = None
        self._drop_jsonl_file: Optional[TextIO] = None
        self._gt_jsonl_file: Optional[TextIO] = None
        if self.cfg.jsonl_path:
            path = Path(self.cfg.jsonl_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > 0:
                first_line = next(
                    (ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()),
                    "",
                )
                if first_line:
                    first = json.loads(first_line)
                    exp_side = normalize_side(self.cfg.expected_side) if self.cfg.expected_side else None
                    if (
                        (self.cfg.expected_run_id and first.get("run_id") != self.cfg.expected_run_id)
                        or (exp_side and first.get("side") != exp_side)
                    ):
                        raise ValueError(
                            f"Refusing to mix run_id/side into existing JSONL: {path}"
                        )
            self._jsonl_file = path.open("a", encoding="utf-8")
            drop_path = path.with_name(path.stem + ".drops.jsonl")
            self._drop_jsonl_file = drop_path.open("a", encoding="utf-8")
            gt_path = Path(self.cfg.gt_jsonl_path) if self.cfg.gt_jsonl_path else path.with_name(path.stem + ".gt.jsonl")
            gt_path.parent.mkdir(parents=True, exist_ok=True)
            self._gt_jsonl_file = gt_path.open("a", encoding="utf-8")
        elif self.cfg.gt_jsonl_path:
            gt_path = Path(self.cfg.gt_jsonl_path)
            gt_path.parent.mkdir(parents=True, exist_ok=True)
            self._gt_jsonl_file = gt_path.open("a", encoding="utf-8")

    def close(self, now: Optional[float] = None) -> None:
        if now is None and self.pending_frames:
            now = self.pending_frames[-1].received_at
        while self.pending_frames:
            item = self.pending_frames.popleft()
            self.dropped_counts["shutdown_dropped"] += 1
            self._record_dropped_jsonl(
                item.parsed, "shutdown_dropped", float(now or item.received_at), separate=True
            )
        if self._jsonl_file is not None:
            self._jsonl_file.flush()
            self._jsonl_file.close()
            self._jsonl_file = None
        if self._drop_jsonl_file is not None:
            self._drop_jsonl_file.flush()
            self._drop_jsonl_file.close()
            self._drop_jsonl_file = None
        if self._gt_jsonl_file is not None:
            self._gt_jsonl_file.flush()
            self._gt_jsonl_file.close()
            self._gt_jsonl_file = None

    def on_clock_msg(self, stamp_ns: int, mono_now: float) -> SimClockUpdate:
        upd = self.clock.update(stamp_ns, mono_now)
        if upd.rollback:
            self.on_clock_rollback(upd.sim_epoch, mono_now)
        return upd

    def on_clock_rollback(self, new_epoch: int, mono_now: float) -> None:
        while self.pending_frames:
            item = self.pending_frames.popleft()
            self.rejected["rollback_dropped"] += 1
            self.total_rejected["rollback_dropped"] += 1
            self.dropped_counts["rollback_dropped"] += 1
            self._record_dropped_jsonl(item.parsed, "rollback_dropped", mono_now, separate=False)
        self.gt.reset()
        self.last_image_stamp_ns = None
        self.last_valid_eval_time = None
        self.last_frame = None
        self.settled_count = 0
        self.rejected.clear()
        self.robot_rejects.clear()
        self.measured_rejects.clear()
        self._window.clear()
        self._epoch_acc.reset()
        self._rx_hist.clear()
        self._proc_hist.clear()
        self._eval_hist.clear()
        self.current_epoch = int(new_epoch)

    def record_gt_readback(self, model_name: str, **kwargs: Any) -> List[StageBFrameResult]:
        ok = self.gt.record_readback(model_name, **kwargs)
        if not ok:
            return []
        if self._gt_jsonl_file is not None:
            target = self.expected_models.get(model_name)
            sample = self.gt.latest_sample(target) if target else None
            if target and sample is not None:
                rec = {
                    "schema": "uprising.radar.sim_gt_sample.v1",
                    "run_id": self.cfg.expected_run_id or "default",
                    "side": normalize_side(self.cfg.expected_side) if self.cfg.expected_side else None,
                    "sim_epoch": self.current_epoch,
                    "model": model_name,
                    "target": target,
                    "stamp_ns": sample.stamp_ns,
                    "x_cm": round(sample.x_cm, 4),
                    "y_cm": round(sample.y_cm, 4),
                    "z_cm": round(sample.z_cm, 4),
                    "received_mono_s": round(sample.received_at, 6),
                }
                if sample.roll is not None and sample.pitch is not None and sample.yaw is not None:
                    rec["roll"] = round(sample.roll, 6)
                    rec["pitch"] = round(sample.pitch, 6)
                    rec["yaw"] = round(sample.yaw, 6)
                self._gt_jsonl_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                self._gt_jsonl_file.flush()
        now = float(kwargs.get("received_at", 0.0))
        return self.try_settle_pending(now)

    def ingest_eval_frame(
        self,
        raw: Any,
        now: float,
        *,
        eval_rx_sim_stamp_ns: Optional[int] = None,
        eval_rx_sim_epoch: Optional[int] = None,
    ) -> StageBIngestResult:
        parsed = parse_sim_eval_payload(
            raw,
            expected_side=self.cfg.expected_side,
            expected_run_id=self.cfg.expected_run_id,
            target_order=self.target_order,
        )
        if not parsed.ok:
            reason = parsed.reason or "invalid"
            self.rejected[reason] += 1
            self.total_rejected[reason] += 1
            return StageBIngestResult(False, reason)
        if parsed.sim_epoch != self.current_epoch:
            self.rejected["epoch_mismatch"] += 1
            self.total_rejected["epoch_mismatch"] += 1
            return StageBIngestResult(False, "epoch_mismatch")
        if self.last_image_stamp_ns is not None:
            if parsed.image_stamp_ns == self.last_image_stamp_ns:
                self.rejected["duplicate_stamp"] += 1
                self.total_rejected["duplicate_stamp"] += 1
                return StageBIngestResult(False, "duplicate_stamp")
            if parsed.image_stamp_ns < self.last_image_stamp_ns:
                self.rejected["out_of_order_stamp"] += 1
                self.total_rejected["out_of_order_stamp"] += 1
                return StageBIngestResult(False, "out_of_order_stamp")

        if eval_rx_sim_stamp_ns is None and self.clock.last_stamp_ns is not None:
            eval_rx_sim_stamp_ns = self.clock.last_stamp_ns
            eval_rx_sim_epoch = self.clock.sim_epoch

        self.last_image_stamp_ns = parsed.image_stamp_ns
        self.last_valid_eval_time = now
        self._rx_hist.append(
            (parsed.rx_mono_s if parsed.rx_mono_s is not None else now, parsed.rx_seq)
        )
        self._proc_hist.append(
            (parsed.proc_done_mono_s if parsed.proc_done_mono_s is not None else now, parsed.proc_seq)
        )

        if len(self.pending_frames) >= self.cfg.pending_maxlen:
            oldest = self.pending_frames.popleft()
            self.rejected["pending_overflow"] += 1
            self.total_rejected["pending_overflow"] += 1
            self.dropped_counts["pending_overflow"] += 1
            self._record_dropped_jsonl(oldest.parsed, "pending_overflow", now, separate=True)
            oldest_deadline = oldest.received_at + self.cfg.pending_wait_s
            self._finalize_frame(
                oldest.parsed,
                received_at=oldest.received_at,
                deadline=min(now, oldest_deadline),
                expired=True,
                now=now,
                eval_rx_sim_stamp_ns=oldest.eval_rx_sim_stamp_ns,
                eval_rx_sim_epoch=oldest.eval_rx_sim_epoch,
            )

        self.pending_frames.append(
            _PendingFrame(
                parsed=parsed,
                received_at=now,
                eval_rx_sim_stamp_ns=eval_rx_sim_stamp_ns,
                eval_rx_sim_epoch=eval_rx_sim_epoch,
            )
        )
        settled = self.try_settle_pending(now)
        return StageBIngestResult(
            accepted=True,
            reason=None,
            queued=len(self.pending_frames) > 0,
            settled=settled,
        )

    def try_settle_pending(self, now: float) -> List[StageBFrameResult]:
        settled: List[StageBFrameResult] = []
        max_align_dt_ns = int(round(self.cfg.max_align_dt_ms * 1_000_000.0))

        while self.pending_frames:
            head = self.pending_frames[0]
            deadline = head.received_at + self.cfg.pending_wait_s
            expired = now >= deadline
            waiting_for_gt = False
            for target in self.target_order:
                q = self.gt.query_at(
                    target,
                    head.parsed.image_stamp_ns,
                    mode=self.cfg.mode,
                    motion_mode=self.cfg.motion_mode,
                    max_align_dt_ns=max_align_dt_ns,
                    stationary_tol_cm=self.cfg.freeze_stable_tol_cm,
                    max_received_at=deadline,
                )
                if q.reason in ("no_gt", "no_bracketing_future_gt"):
                    waiting_for_gt = True
                    break
            if waiting_for_gt and not expired:
                break
            item = self.pending_frames.popleft()
            settled.append(
                self._finalize_frame(
                    item.parsed,
                    received_at=item.received_at,
                    deadline=deadline,
                    expired=expired,
                    now=now,
                    eval_rx_sim_stamp_ns=item.eval_rx_sim_stamp_ns,
                    eval_rx_sim_epoch=item.eval_rx_sim_epoch,
                )
            )
        return settled

    def _finalize_frame(
        self,
        parsed: ParsedSimEval,
        *,
        received_at: float,
        deadline: float,
        expired: bool,
        now: float,
        eval_rx_sim_stamp_ns: Optional[int] = None,
        eval_rx_sim_epoch: Optional[int] = None,
    ) -> StageBFrameResult:
        max_align_dt_ns = int(round(self.cfg.max_align_dt_ms * 1_000_000.0))
        settled_sim_stamp_ns = (
            self.clock.last_stamp_ns
            if (self.clock.last_stamp_ns is not None and self.clock.sim_epoch == parsed.sim_epoch)
            else None
        )
        avail_sim_stamp_ns: Optional[int] = None
        avail_sim_epoch: Optional[int] = None
        avail_time_source = "missing"
        if (
            parsed.avail_sim_stamp_ns is not None
            and parsed.avail_sim_epoch in (None, parsed.sim_epoch)
            and parsed.avail_sim_stamp_ns >= parsed.image_stamp_ns
        ):
            avail_sim_stamp_ns = parsed.avail_sim_stamp_ns
            avail_sim_epoch = parsed.avail_sim_epoch if parsed.avail_sim_epoch is not None else parsed.sim_epoch
            avail_time_source = parsed.avail_time_source or "ros_clock_proc_done"
        elif (
            eval_rx_sim_stamp_ns is not None
            and eval_rx_sim_epoch in (None, parsed.sim_epoch)
            and eval_rx_sim_stamp_ns >= parsed.image_stamp_ns
        ):
            avail_sim_stamp_ns = eval_rx_sim_stamp_ns
            avail_sim_epoch = eval_rx_sim_epoch if eval_rx_sim_epoch is not None else parsed.sim_epoch
            avail_time_source = "ros_clock_eval_rx"
        elif parsed.avail_time_source and parsed.avail_time_source != "none":
            avail_time_source = parsed.avail_time_source

        infer_unit = parsed.infer_unit or ("ms" if parsed.infer_ms is not None else None)
        res = StageBFrameResult(
            mode=self.cfg.mode,
            motion_mode=self.cfg.motion_mode,
            motion_source=self.motion_source,
            pairing_policy=self.pairing_policy,
            status="ok",
            run_id=parsed.run_id,
            side=parsed.side,
            sim_epoch=parsed.sim_epoch,
            rx_seq=parsed.rx_seq,
            proc_seq=parsed.proc_seq,
            image_stamp_ns=parsed.image_stamp_ns,
            received_mono_s=received_at,
            settled_mono_s=now,
            rx_mono_s=parsed.rx_mono_s,
            rx_sim_stamp_ns=parsed.rx_sim_stamp_ns,
            proc_start_mono_s=parsed.proc_start_mono_s,
            proc_start_sim_stamp_ns=parsed.proc_start_sim_stamp_ns,
            decode_wall_ms=parsed.decode_wall_ms,
            diag_write_wall_ms=parsed.diag_write_wall_ms,
            clock_hz_est=parsed.clock_hz_est,
            clock_msg_count=parsed.clock_msg_count,
            proc_done_mono_s=parsed.proc_done_mono_s,
            infer_ms=parsed.infer_ms,
            infer_unit=infer_unit,
            fps=parsed.fps,
            source_time=parsed.source_time,
            eval_rx_sim_stamp_ns=eval_rx_sim_stamp_ns if eval_rx_sim_epoch in (None, parsed.sim_epoch) else None,
            settled_sim_stamp_ns=settled_sim_stamp_ns,
            avail_sim_stamp_ns=avail_sim_stamp_ns,
            avail_sim_epoch=avail_sim_epoch,
            avail_time_source=avail_time_source,
            unexpected_valid_ids=list(parsed.unexpected_valid_ids),
        )

        for target in self.target_order:
            q = self.gt.query_at(
                target,
                parsed.image_stamp_ns,
                mode=self.cfg.mode,
                motion_mode=self.cfg.motion_mode,
                max_align_dt_ns=max_align_dt_ns,
                stationary_tol_cm=self.cfg.freeze_stable_tol_cm,
                max_received_at=deadline,
            )
            gt_status = q.status
            reject_reason = q.reason
            if q.reason in ("no_bracketing_future_gt", "no_gt") and expired:
                gt_status = "pending_expired"
                reject_reason = "pending_expired"

            gt_xy = (q.x_cm, q.y_cm) if q.valid and q.x_cm is not None and q.y_cm is not None else None
            if q.valid:
                res.gt_valid_slots += 1
                if q.assumed_stationary_bracket:
                    res.assumed_stationary += 1
            elif reject_reason:
                self.robot_rejects[reject_reason] += 1

            rob = StageBRobotEval(
                target=target,
                gt_status=gt_status,
                gt_xy=gt_xy,
                dt_ms=(q.dt_ns / 1e6) if q.dt_ns is not None else None,
                dt_prev_ms=(q.dt_prev_ns / 1e6) if q.dt_prev_ns is not None else None,
                dt_next_ms=(q.dt_next_ns / 1e6) if q.dt_next_ns is not None else None,
                span_ms=(q.span_ns / 1e6) if q.span_ns is not None else None,
                gt_prev_stamp_ns=q.gt_prev_stamp_ns,
                gt_prev_xy=q.gt_prev_xy,
                gt_next_stamp_ns=q.gt_next_stamp_ns,
                gt_next_xy=q.gt_next_xy,
                gt_selected_method=q.selected_method,
                assumed_stationary_bracket=q.assumed_stationary_bracket,
                reject_reason=reject_reason,
            )
            res.per_robot[target] = rob

            if target in parsed.invalid_entries:
                res.invalid_data += 1
                rob.state = "invalid"
                continue

            entry = parsed.entries[target]
            rob.state = entry.state
            if entry.state == "missing":
                res.missing += 1
                continue

            rob.vis_xy = (entry.x_cm, entry.y_cm)
            if entry.state == "measured":
                res.expected_samples += 1
                if q.valid and gt_xy is not None:
                    err = math.hypot(entry.x_cm - gt_xy[0], entry.y_cm - gt_xy[1])
                    res.paired_samples += 1
                    if q.selected_method == "exact":
                        res.exact_paired += 1
                    elif q.assumed_stationary_bracket:
                        res.stationary_paired += 1
                    res.errors[target] = err
                    rob.err_cm = err
                    if rob.dt_ms is not None:
                        res.dt_ms_by_robot[target] = rob.dt_ms
                else:
                    res.unpaired_measured += 1
                    if reject_reason:
                        self.measured_rejects[reject_reason] += 1
            elif entry.state == "occlusion_hold":
                res.hold += 1
                if q.valid and gt_xy is not None:
                    rob.err_cm = math.hypot(entry.x_cm - gt_xy[0], entry.y_cm - gt_xy[1])
            elif entry.state == "blind_prediction":
                res.blind += 1
                if q.valid and gt_xy is not None:
                    rob.err_cm = math.hypot(entry.x_cm - gt_xy[0], entry.y_cm - gt_xy[1])

        res.gt_pair_rate = res.gt_valid_slots / float(len(self.target_order))
        if res.gt_valid_slots > 0:
            res.coverage = res.paired_samples / res.gt_valid_slots
        if res.expected_samples > 0:
            res.pair_rate = res.paired_samples / res.expected_samples
        if res.errors:
            res.mean_cm = sum(res.errors.values()) / len(res.errors)
        if res.dt_ms_by_robot:
            res.dt_mean_ms = sum(res.dt_ms_by_robot.values()) / len(res.dt_ms_by_robot)

        if res.gt_valid_slots == 0:
            res.status = "pending_expired" if expired else "no_paired_gt"
        elif res.missing == len(self.target_order):
            res.status = "all_missing"
        elif res.paired_samples == 0 and res.expected_samples > 0:
            res.status = "unpaired"
        elif res.paired_samples == 0:
            res.status = "no_measured"
        else:
            res.status = "ok"

        self.settled_count += 1
        self.total_settled_count += 1
        self.last_frame = res
        self._window.append(res)
        self._epoch_acc.add_frame(res)
        self._total_acc.add_frame(res)
        self._eval_hist.append((now, self.settled_count))
        self._write_jsonl_frame(res, now)
        return res

    def _write_jsonl_frame(self, res: StageBFrameResult, now: float) -> None:
        if self._jsonl_file is None:
            return
        record = {
            "schema": "uprising.radar.sim_eval_record.v2",
            "run_id": res.run_id,
            "side": res.side,
            "wall_mono_s": round(now, 6),
            "received_mono_s": round(res.received_mono_s, 6),
            "eval_rx_mono_s": round(res.received_mono_s, 6),
            "settled_mono_s": round(res.settled_mono_s, 6),
            "rx_mono_s": round(res.rx_mono_s, 6) if res.rx_mono_s is not None else None,
            "rx_sim_stamp_ns": res.rx_sim_stamp_ns,
            "proc_start_mono_s": round(res.proc_start_mono_s, 6) if res.proc_start_mono_s is not None else None,
            "proc_start_sim_stamp_ns": res.proc_start_sim_stamp_ns,
            "decode_wall_ms": round(res.decode_wall_ms, 3) if res.decode_wall_ms is not None else None,
            "diag_write_wall_ms": round(res.diag_write_wall_ms, 3) if res.diag_write_wall_ms is not None else None,
            "clock_hz_est": round(res.clock_hz_est, 2) if res.clock_hz_est is not None else None,
            "clock_msg_count": res.clock_msg_count,
            "proc_done_mono_s": round(res.proc_done_mono_s, 6) if res.proc_done_mono_s is not None else None,
            "infer_ms": round(res.infer_ms, 3) if res.infer_ms is not None else None,
            "infer_unit": res.infer_unit,
            "fps": round(res.fps, 2) if res.fps is not None else None,
            "source_time": round(res.source_time, 6) if res.source_time is not None else None,
            "eval_rx_sim_stamp_ns": res.eval_rx_sim_stamp_ns,
            "settled_sim_stamp_ns": res.settled_sim_stamp_ns,
            "avail_sim_stamp_ns": res.avail_sim_stamp_ns,
            "avail_sim_epoch": res.avail_sim_epoch,
            "avail_time_source": res.avail_time_source,
            "mode": res.mode,
            "motion_mode": res.motion_mode,
            "motion_source": res.motion_source,
            "pairing_policy": res.pairing_policy,
            "status": res.status,
            "sim_epoch": res.sim_epoch,
            "rx_seq": res.rx_seq,
            "proc_seq": res.proc_seq,
            "image_stamp_ns": res.image_stamp_ns,
            "N": len(self.target_order),
            "N_expected": len(self.target_order),
            "G": res.gt_valid_slots,
            "M": res.expected_samples,
            "P": res.paired_samples,
            "P_pairs": res.paired_samples,
            "expected_samples": res.expected_samples,
            "paired_samples": res.paired_samples,
            "unpaired_measured": res.unpaired_measured,
            "gt_valid_slots": res.gt_valid_slots,
            "gt_pair_rate": res.gt_pair_rate,
            "measured_pair_rate": res.pair_rate,
            "pair_rate": res.pair_rate,
            "paired_slot_rate": (
                (res.paired_samples / float(len(self.target_order)))
                if self.target_order
                else None
            ),
            "coverage": res.coverage,
            "unexpected_valid_ids": res.unexpected_valid_ids,
            "assumed_stationary": res.assumed_stationary,
            "mean_cm": res.mean_cm,
            "dt_mean_ms": res.dt_mean_ms,
            "robots": {
                t: {
                    "gt_status": r.gt_status,
                    "gt_xy": list(r.gt_xy) if r.gt_xy else None,
                    "state": r.state,
                    "vis_xy": list(r.vis_xy) if r.vis_xy else None,
                    "err_cm": round(r.err_cm, 3) if r.err_cm is not None else None,
                    "err_lt_80": (r.err_cm < 80.0) if r.err_cm is not None else None,
                    "err_ge_160": (r.err_cm >= 160.0) if r.err_cm is not None else None,
                    "dt_ms": round(r.dt_ms, 3) if r.dt_ms is not None else None,
                    "dt_prev_ms": round(r.dt_prev_ms, 3) if r.dt_prev_ms is not None else None,
                    "dt_next_ms": round(r.dt_next_ms, 3) if r.dt_next_ms is not None else None,
                    "span_ms": round(r.span_ms, 3) if r.span_ms is not None else None,
                    "gt_prev_stamp_ns": r.gt_prev_stamp_ns,
                    "gt_prev_xy": list(r.gt_prev_xy) if r.gt_prev_xy else None,
                    "gt_next_stamp_ns": r.gt_next_stamp_ns,
                    "gt_next_xy": list(r.gt_next_xy) if r.gt_next_xy else None,
                    "gt_selected_method": r.gt_selected_method,
                    "assumed_stationary_bracket": r.assumed_stationary_bracket,
                    "reject_reason": r.reject_reason,
                }
                for t, r in res.per_robot.items()
            },
        }
        self._jsonl_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._jsonl_file.flush()

    def _record_dropped_jsonl(
        self, parsed: ParsedSimEval, reason: str, now: float, *, separate: bool = False
    ) -> None:
        target_file = self._drop_jsonl_file if separate else self._jsonl_file
        if target_file is None:
            return
        record = {
            "schema": "uprising.radar.sim_eval_drop.v2",
            "run_id": parsed.run_id,
            "side": parsed.side,
            "wall_mono_s": round(now, 6),
            "status": reason,
            "sim_epoch": parsed.sim_epoch,
            "rx_seq": parsed.rx_seq,
            "proc_seq": parsed.proc_seq,
            "image_stamp_ns": parsed.image_stamp_ns,
        }
        target_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        target_file.flush()

    @staticmethod
    def _seq_fps(hist: Deque[Tuple[float, int]]) -> Optional[float]:
        if len(hist) < 2:
            return None
        dt = hist[-1][0] - hist[0][0]
        dseq = hist[-1][1] - hist[0][1]
        if dt <= 1e-6 or dseq < 0:
            return None
        return dseq / dt

    def _window_to_dict(self, frames: List[StageBFrameResult]) -> Dict[str, Any]:
        acc = _AggregateAccumulator(n_targets=len(self.target_order))
        for f in frames:
            acc.add_frame(f)
        return acc.to_dict()

    def summary_metrics(self) -> Dict[str, Any]:
        win_summary = self._window_to_dict(list(self._window))
        epoch_summary = self._epoch_acc.to_dict()
        cumulative_summary = self._total_acc.to_dict()
        out = dict(win_summary)
        out.update(
            {
                "sim_epoch": self.current_epoch,
                "motion_source": self.motion_source,
                "pairing_policy": self.pairing_policy,
                "rx_fps": self._seq_fps(self._rx_hist),
                "proc_fps": self._seq_fps(self._proc_hist),
                "eval_fps": self._seq_fps(self._eval_hist),
                "pending": len(self.pending_frames),
                "frame_rejects": dict(self.rejected),
                "robot_rejects": dict(self.robot_rejects),
                "measured_rejects": dict(self.measured_rejects),
                "dropped": dict(self.dropped_counts),
                "gt_health": self.gt.gt_health_summary(),
                "window_summary": win_summary,
                "epoch_summary": epoch_summary,
                "cumulative_summary": cumulative_summary,
            }
        )
        return out

    def format_report(self, now: float, control: Optional[Mapping[str, Any]] = None) -> str:
        control = control or {}
        m = self.summary_metrics()
        gt_h = m["gt_health"]
        ctl_fault = control.get("control_fault")
        gt_fault = control.get("gt_fault")
        ctl_txt = f"control=fault({ctl_fault})" if ctl_fault else "control=ok"
        gt_txt = f"gt_poll=fault({gt_fault})" if gt_fault else "gt_poll=ok"
        if self.cfg.mode == "freeze":
            ctl_txt = f"writes={control.get('writes', 0)}"

        def _fmt_f(val: Optional[float], unit: str = "") -> str:
            return "null" if val is None else f"{val:.1f}{unit}"

        reject_summary = ",".join(
            f"{k}:{v}"
            for k, v in sorted({**self.rejected, **self.robot_rejects}.items())
            if v > 0
        ) or "none"

        status = "no_eval" if self.last_frame is None else self.last_frame.status
        if self.last_valid_eval_time is not None and (now - self.last_valid_eval_time) > self.cfg.telemetry_timeout_s:
            status = "stale_eval"

        ep = m["epoch_summary"]
        head = (
            f"[StageB] mode={self.cfg.mode} policy={self.pairing_policy} src={self.motion_source} status={status} "
            f"epoch={self.current_epoch} paused={self.clock.is_paused(now)} "
            f"win_frames={m['frames']} ep_frames={ep['frames']} "
            f"N={ep['N']} G={ep['G']} M={ep['M']} P={ep['P']} "
            f"gt_rate={_fmt_pct(ep['gt_pair_rate'])} pair_rate={_fmt_pct(m['pair_rate'])} cov={_fmt_pct(ep['coverage'])} "
            f"mean_cm={_fmt_cm(m['mean_cm'])} med_cm={_fmt_cm(m['median_cm'])} p95_cm={_fmt_cm(m['p95_cm'])} "
            f"hold={ep['hold_samples']} blind={ep['blind_samples']} miss={ep['missing_samples']} inv={ep['invalid_samples']} "
            f"exact={ep['exact_samples']} stat_hold={ep['paired_assumed_stationary_samples']} stat_br={ep['assumed_stationary_samples']} "
            f"dt_p50={_fmt_f(m['dt_p50_ms'], 'ms')} dt_p95={_fmt_f(m['dt_p95_ms'], 'ms')} "
            f"rx_fps={_fmt_f(m['rx_fps'])} proc_fps={_fmt_f(m['proc_fps'])} eval_fps={_fmt_f(m['eval_fps'])} "
            f"gt_iv_p95={_fmt_f(gt_h['interval_p95_ms'], 'ms')} gt_rtt_p95={_fmt_f(gt_h['rtt_p95_ms'], 'ms')} "
            f"pending={m['pending']} rejects={reject_summary} {ctl_txt} {gt_txt}"
        )

        if self.last_frame is None:
            return head
        parts = []
        for t in self.target_order:
            r = self.last_frame.per_robot[t]
            gt_p = f"GT=({r.gt_xy[0]:.1f},{r.gt_xy[1]:.1f})" if r.gt_xy else f"GT=---({r.gt_status})"
            vis_p = f"Vis=({r.vis_xy[0]:.1f},{r.vis_xy[1]:.1f})" if r.vis_xy else "Vis=---"
            err_p = f" err={r.err_cm:.1f}cm" if r.err_cm is not None else ""
            dt_p = f" dt={r.dt_ms:.1f}ms" if r.dt_ms is not None else ""
            parts.append(f"{t}: {gt_p} {vis_p}{err_p}{dt_p} [{r.state}]")
        return head + " | " + " ; ".join(parts)


def recompute_jsonl_summary(
    path: Path | str,
    *,
    epoch: Optional[int] = None,
    target_order: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """离线核验单运行/单 epoch JSONL，字段定义与在线 epoch_summary 严格对齐。"""
    p = Path(path)
    seen_stamps: set[int] = set()
    acc = _AggregateAccumulator()
    dropped: Counter = Counter()
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        if row.get("status") in ("rollback_dropped", "pending_overflow", "shutdown_dropped"):
            if epoch is None or row.get("sim_epoch") == epoch:
                dropped[row["status"]] += 1
            continue
        if epoch is not None and row.get("sim_epoch") != epoch:
            continue
        stamp = int(row["image_stamp_ns"])
        if stamp in seen_stamps:
            raise ValueError(f"{p}:{line_no} duplicate image_stamp_ns {stamp}")
        seen_stamps.add(stamp)
        robots = row["robots"]
        row_targets = (
            tuple(target_order)
            if target_order is not None
            else (
                tuple(sorted(robots.keys(), key=canonical_target_sort_key))
                if isinstance(robots, dict) and robots
                else TARGET_ORDER
            )
        )
        acc.frames += 1
        acc.expected_slots += len(row_targets)
        for uid in row.get("unexpected_valid_ids") or ():
            acc.unexpected_valid_counts[str(uid)] += 1
        all_missing = True
        for target in row_targets:
            slot = robots[target]
            state = slot["state"]
            gt_ok = slot["gt_status"] == "ok" and slot["gt_xy"] is not None
            if gt_ok:
                acc.gt_valid_slots += 1
                if slot.get("assumed_stationary_bracket"):
                    acc.assumed_stationary_samples += 1
            else:
                reason = slot.get("reject_reason") or slot.get("gt_status")
                if reason:
                    acc.robot_rejects[reason] += 1
                    if state == "measured":
                        acc.measured_rejects[reason] += 1

            if state != "missing":
                all_missing = False
            if state == "missing":
                acc.missing_samples += 1
            elif state == "occlusion_hold":
                acc.hold_samples += 1
            elif state == "blind_prediction":
                acc.blind_samples += 1
            elif state == "invalid":
                acc.invalid_samples += 1
            elif state == "measured":
                acc.measured_total += 1
                if gt_ok:
                    err = math.dist(slot["vis_xy"], slot["gt_xy"])
                    acc.paired_samples += 1
                    if slot.get("gt_selected_method") == "exact":
                        acc.exact_samples += 1
                    elif slot.get("assumed_stationary_bracket"):
                        acc.paired_assumed_stationary_samples += 1
                    acc.errors.append(err)
                    if slot.get("dt_ms") is not None:
                        acc.dts.append(float(slot["dt_ms"]))
                else:
                    acc.unpaired_measured += 1
        if all_missing:
            acc.all_missing_frames += 1
    acc.dropped_counts.update(dropped)
    out = acc.to_dict()
    out["dropped"] = dict(dropped)
    return out
