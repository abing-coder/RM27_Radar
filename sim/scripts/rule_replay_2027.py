#!/usr/bin/env python3
"""Pure-data RMUC 2027 radar mark progress, vulnerability, and referee link replay engine.

Implements RMUC 2027 V1.0.0 Tables 5-29 / 5-30 (Pages 113-115):
- Position error tiers:
  * < 80 cm (0.8 m): accurate, streak x = x + 1 (if x > 0 else 1)
  * [80, 160) cm ([0.8, 1.6) m): semi-accurate, streak x = x + 0.5 (if x > 0 else 0.5)
  * >= 160 cm (>= 1.6 m): error, penalty x = x - 0.8 (if x < 0 else -0.8)
  * Each 0.5 s without receiving valid coordinates: dropout penalty x = x - 0.8 (if x < 0 else -0.8)
  * Update x first, then P = clamp(P + x, 0.0, 150.0)
- Destruction / respawn: streak x resets to 0.0 while progress P is retained.
- Vulnerability / mark thresholds:
  * Opponent P >= 100 -> 15% vulnerable, P >= 120 -> 20% vulnerable
  * Ally P >= 50 -> ally extra mark state
  * Opponent union vulnerable duration (any opponent P >= 100): every 60 s grants 1
    double-vulnerability charge (max 2 triggers x 30 s each).

Stage E0 unification & timing separation:
- `vision_localization` uses capture-aligned GT and identical metric definitions as
  `sim_eval.py` (`target_count`, `frames`, `N`, `G`, `M`, `P_pairs`, `unpaired_measured`,
  `gt_pair_rate = G/N`, `coverage = P_pairs/G`, `pair_rate = P_pairs/M`,
  `paired_slot_rate = P_pairs/N`, `out_of_roster`).
- `rule_replay` evaluates at simulated referee reception time (`rx_t_s = tx_t_s + delay_s`)
  over fixed sim-clock TX ticks (<= 5.0 Hz for 0x0305), querying independent timestamped GT
  at `rx_t_s` and marking missing/discrete-jump intervals strictly as `unknown`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

_SIM_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SIM_SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SIM_SCRIPTS_DIR)

import sim_eval  # noqa: E402

ACCURATE_ERR_CM = 80.0
SEMI_ACCURATE_ERR_CM = 160.0
PROGRESS_MIN = 0.0
PROGRESS_MAX = 150.0
DROPOUT_INTERVAL_S = 0.5
ACC_STEP = 1.0
SEMI_ACC_STEP = 0.5
PENALTY_STEP = 0.8
MAX_0305_TX_RATE_HZ = 5.0

OPP_VULN_15_THRESHOLD = 100.0
OPP_VULN_20_THRESHOLD = 120.0
ALLY_MARKED_THRESHOLD = 50.0
DOUBLE_VULN_UNLOCK_S = 60.0
DOUBLE_VULN_DURATION_S = 30.0
MAX_DOUBLE_VULN_UNLOCKS = 2

_EPS = 1e-9


def _canonical_sort_key(target: str) -> Tuple[int, int, str]:
    team_rank = {"R": 0, "B": 1}.get(target[:1], 2)
    num_rank = int(target[1:]) if target[1:].isdigit() else 999
    return (team_rank, num_rank, target)


def _normalize_side_prefix(side: str) -> Tuple[str, str, str]:
    s = str(side or "").strip().upper()
    if s in ("B", "BLUE"):
        return "B", "R", "B"
    if s in ("R", "RED"):
        return "R", "B", "R"
    raise ValueError(f"Unsupported side value: {side!r}")


def _percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (pos - lo) * (s[hi] - s[lo]))


@dataclass
class RobotProgressState:
    P: float = 0.0
    x: float = 0.0
    P_lower: float = 0.0
    x_lower: float = 0.0
    P_upper: float = 0.0
    x_upper: float = 0.0
    dropouts: int = 0
    unknown_steps: int = 0
    max_P: float = 0.0
    max_P_lower: float = 0.0
    max_P_upper: float = 0.0
    last_tier: Optional[str] = None


def _apply_tier_step(P: float, x: float, tier: str) -> Tuple[float, float]:
    if tier == "accurate":
        new_x = (x + ACC_STEP) if x > 0.0 else ACC_STEP
    elif tier == "semi_accurate":
        new_x = (x + SEMI_ACC_STEP) if x > 0.0 else SEMI_ACC_STEP
    elif tier in ("error", "dropout"):
        new_x = (x - PENALTY_STEP) if x < 0.0 else -PENALTY_STEP
    else:
        raise ValueError(f"Unknown progress tier: {tier!r}")
    new_P = min(PROGRESS_MAX, max(PROGRESS_MIN, P + new_x))
    return round(new_P, 9), round(new_x, 9)


class RobotProgressTracker:
    """Single-target RMUC 2027 mark progress & uncertainty-interval state machine."""

    def __init__(
        self,
        target: str = "",
        *,
        is_opponent: bool = True,
        exact_boundary_mode: str = "arrival_beats_timeout",
    ) -> None:
        if exact_boundary_mode not in ("arrival_beats_timeout", "timeout_first", "timeout_beats_arrival"):
            raise ValueError(f"Invalid exact_boundary_mode: {exact_boundary_mode!r}")
        self.target = str(target)
        self.is_opponent = bool(is_opponent)
        self.exact_boundary_mode = exact_boundary_mode
        self._state = RobotProgressState()
        self._last_event_t_s: Optional[float] = None

    @property
    def state(self) -> RobotProgressState:
        return self._state

    @property
    def P(self) -> float:
        return self._state.P

    @property
    def x(self) -> float:
        return self._state.x

    @property
    def P_lower(self) -> float:
        return self._state.P_lower

    @property
    def P_upper(self) -> float:
        return self._state.P_upper

    @property
    def dropouts(self) -> int:
        return self._state.dropouts

    @property
    def unknown_steps(self) -> int:
        return self._state.unknown_steps

    @property
    def max_P(self) -> float:
        return self._state.max_P

    def anchor(self, t_s: float) -> None:
        """Anchor the RX/timeout clock if no event has occurred yet."""
        if self._last_event_t_s is None:
            self._last_event_t_s = float(t_s)

    def next_timeout_time(self) -> Optional[float]:
        """Return next scheduled 0.5 s timeout instant if anchored."""
        if self._last_event_t_s is None:
            return None
        return self._last_event_t_s + DROPOUT_INTERVAL_S

    def _apply_all_tiers(self, nom_tier: str, lo_tier: str, hi_tier: str) -> None:
        st = self._state
        st.P, st.x = _apply_tier_step(st.P, st.x, nom_tier)
        st.P_lower, st.x_lower = _apply_tier_step(st.P_lower, st.x_lower, lo_tier)
        st.P_upper, st.x_upper = _apply_tier_step(st.P_upper, st.x_upper, hi_tier)
        st.max_P = max(st.max_P, st.P)
        st.max_P_lower = max(st.max_P_lower, st.P_lower)
        st.max_P_upper = max(st.max_P_upper, st.P_upper)
        st.last_tier = nom_tier

    def _step_timeouts(self, t_s: float, *, include_exact_boundary: bool) -> None:
        t_val = float(t_s)
        if self._last_event_t_s is None:
            self._last_event_t_s = t_val
            return
        if t_val <= self._last_event_t_s:
            return
        eps = -_EPS if include_exact_boundary else _EPS
        while self._last_event_t_s + DROPOUT_INTERVAL_S + eps <= t_val:
            self._last_event_t_s += DROPOUT_INTERVAL_S
            self._state.dropouts += 1
            self._apply_all_tiers("dropout", "dropout", "dropout")

    def advance_to(self, t_s: float) -> RobotProgressState:
        """Advance time without receiving coordinates, triggering 0.5 s dropouts."""
        self._step_timeouts(float(t_s), include_exact_boundary=True)
        return self._state

    def apply_measurement(self, t_s: float, err_cm: float) -> RobotProgressState:
        """Apply a received coordinate packet with known localization error in cm."""
        t_val = float(t_s)
        err = float(err_cm)
        if math.isnan(err) or math.isinf(err) or err < 0.0:
            raise ValueError(f"err_cm must be finite non-negative, got {err_cm!r}")
        if self._last_event_t_s is None:
            self._last_event_t_s = t_val
        elif t_val < self._last_event_t_s - _EPS:
            raise ValueError(f"Non-monotonic timestamp {t_val} < {self._last_event_t_s}")
        else:
            self._step_timeouts(
                t_val,
                include_exact_boundary=(self.exact_boundary_mode in ("timeout_first", "timeout_beats_arrival")),
            )
            self._last_event_t_s = t_val

        if err < ACCURATE_ERR_CM:
            tier = "accurate"
        elif err < SEMI_ACCURATE_ERR_CM:
            tier = "semi_accurate"
        else:
            tier = "error"
        self._apply_all_tiers(tier, tier, tier)
        return self._state

    def apply_unknown(self, t_s: float) -> RobotProgressState:
        """Record an event with unknown GT: lower bound assumes error, upper assumes accurate."""
        t_val = float(t_s)
        if self._last_event_t_s is None:
            self._last_event_t_s = t_val
        elif t_val < self._last_event_t_s - _EPS:
            raise ValueError(f"Non-monotonic timestamp {t_val} < {self._last_event_t_s}")
        else:
            self._step_timeouts(
                t_val,
                include_exact_boundary=(self.exact_boundary_mode in ("timeout_first", "timeout_beats_arrival")),
            )
            self._last_event_t_s = t_val

        st = self._state
        st.unknown_steps += 1
        st.P_lower, st.x_lower = _apply_tier_step(st.P_lower, st.x_lower, "error")
        st.P_upper, st.x_upper = _apply_tier_step(st.P_upper, st.x_upper, "accurate")
        st.max_P_lower = max(st.max_P_lower, st.P_lower)
        st.max_P_upper = max(st.max_P_upper, st.P_upper)
        st.last_tier = "unknown"
        return st

    def on_respawn(self, t_s: float) -> RobotProgressState:
        """Handle destruction/respawn: reset streak x to 0 while retaining P."""
        t_val = float(t_s)
        st = self._state
        st.x = 0.0
        st.x_lower = 0.0
        st.x_upper = 0.0
        self._last_event_t_s = t_val
        return st

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self._state)


class MatchProgressReplayer:
    """Multi-target match replay tracking union opponent vulnerability & double-vuln unlocks."""

    def __init__(
        self,
        side: str = "B",
        targets: Sequence[str] = ("R1", "R3", "R4", "R7", "B1", "B3", "B4", "B7"),
        *,
        exact_boundary_mode: str = "arrival_beats_timeout",
    ) -> None:
        self.side, self.opp_prefix, self.ally_prefix = _normalize_side_prefix(side)
        ordered = tuple(sorted(set(targets), key=_canonical_sort_key))
        self.targets: Tuple[str, ...] = ordered
        self.exact_boundary_mode = exact_boundary_mode
        self.trackers: Dict[str, RobotProgressTracker] = {
            t: RobotProgressTracker(
                t,
                is_opponent=t.startswith(self.opp_prefix),
                exact_boundary_mode=exact_boundary_mode,
            )
            for t in ordered
        }
        self._start_t_s: Optional[float] = None
        self._prev_t_s: Optional[float] = None
        self.opponent_union_vulnerable_s: float = 0.0
        self.opponent_union_vulnerable_s_lower: float = 0.0
        self.opponent_union_vulnerable_s_upper: float = 0.0

    def reset_for_new_segment(self, t_s: Optional[float] = None) -> None:
        """Clear timeout clocks & active streaks on epoch rollback while retaining accumulated totals."""
        for tr in self.trackers.values():
            tr.on_respawn(float(t_s) if t_s is not None else 0.0)
            if t_s is None:
                tr._last_event_t_s = None
        self._prev_t_s = float(t_s) if t_s is not None else None

    def _any_opponent_vuln(self, attr: str = "P") -> bool:
        return any(
            getattr(tr, attr) >= OPP_VULN_15_THRESHOLD - _EPS
            for tr in self.trackers.values()
            if tr.is_opponent
        )

    def _accumulate_union_duration(self, dt_s: float) -> None:
        if dt_s <= 0.0:
            return
        if self._any_opponent_vuln("P"):
            self.opponent_union_vulnerable_s += dt_s
        if self._any_opponent_vuln("P_lower"):
            self.opponent_union_vulnerable_s_lower += dt_s
        if self._any_opponent_vuln("P_upper"):
            self.opponent_union_vulnerable_s_upper += dt_s

    def step(
        self,
        t_s: float,
        errors_by_target: Mapping[str, Optional[float]],
        gt_known_by_target: Optional[Mapping[str, bool]] = None,
    ) -> None:
        t_val = float(t_s)
        if self._start_t_s is None:
            self._start_t_s = t_val
            self._prev_t_s = t_val
            for tr in self.trackers.values():
                tr.anchor(t_val)
        elif self._prev_t_s is None:
            self._prev_t_s = t_val
            for tr in self.trackers.values():
                tr.anchor(t_val)
        elif t_val < self._prev_t_s - _EPS:
            raise ValueError(f"Non-monotonic step timestamp {t_val} < {self._prev_t_s}")
        else:
            # Event-driven sub-interval integration: advance ALL due trackers at every
            # intermediate 0.5 s timeout boundary strictly before t_val, including trackers
            # that will later receive a coordinate packet at t_val.
            cur_t = self._prev_t_s
            while True:
                next_times = [
                    nt
                    for tr in self.trackers.values()
                    for nt in (tr.next_timeout_time(),)
                    if nt is not None and nt + _EPS < t_val
                ]
                if not next_times:
                    break
                next_to = min(next_times)
                if next_to <= cur_t + _EPS:
                    # Safety guard against float drift
                    for tr in self.trackers.values():
                        nt = tr.next_timeout_time()
                        if nt is not None and nt <= cur_t + _EPS:
                            tr.advance_to(cur_t)
                    continue
                self._accumulate_union_duration(next_to - cur_t)
                for tr in self.trackers.values():
                    nt = tr.next_timeout_time()
                    if nt is not None and nt <= next_to + _EPS:
                        tr.advance_to(next_to)
                cur_t = next_to
            self._accumulate_union_duration(max(0.0, t_val - cur_t))
            self._prev_t_s = t_val

        for target, tr in self.trackers.items():
            if target in errors_by_target:
                gt_known = True if gt_known_by_target is None else bool(gt_known_by_target.get(target, True))
                err = errors_by_target[target]
                if not gt_known or err is None:
                    tr.apply_unknown(t_val)
                else:
                    tr.apply_measurement(t_val, float(err))
            else:
                tr.advance_to(t_val)

    def finish(self, t_end_s: Optional[float] = None) -> None:
        if self._prev_t_s is None:
            return
        if t_end_s is not None and float(t_end_s) > self._prev_t_s:
            self.step(float(t_end_s), {})

    def summary(self) -> Dict[str, Any]:
        opp = [tr for tr in self.trackers.values() if tr.is_opponent]
        ally = [tr for tr in self.trackers.values() if not tr.is_opponent]
        unlocks = min(
            MAX_DOUBLE_VULN_UNLOCKS,
            int((self.opponent_union_vulnerable_s + _EPS) // DOUBLE_VULN_UNLOCK_S),
        )
        duration_s = (
            0.0
            if self._start_t_s is None or self._prev_t_s is None
            else max(0.0, self._prev_t_s - self._start_t_s)
        )
        return {
            "side": self.side,
            "targets": list(self.targets),
            "duration_s": round(duration_s, 6),
            "opponent_union_vulnerable_s": round(self.opponent_union_vulnerable_s, 6),
            "opponent_union_vulnerable_s_lower": round(self.opponent_union_vulnerable_s_lower, 6),
            "opponent_union_vulnerable_s_upper": round(self.opponent_union_vulnerable_s_upper, 6),
            "double_vulnerability_unlocks": unlocks,
            "double_vulnerability_duration_available_s": unlocks * DOUBLE_VULN_DURATION_S,
            "rule_thresholds": {
                "opp_vuln_15_reached": {tr.target: (tr.max_P >= OPP_VULN_15_THRESHOLD - _EPS) for tr in opp},
                "opp_vuln_20_reached": {tr.target: (tr.max_P >= OPP_VULN_20_THRESHOLD - _EPS) for tr in opp},
                "ally_marked_reached": {tr.target: (tr.max_P >= ALLY_MARKED_THRESHOLD - _EPS) for tr in ally},
            },
            "per_target": {t: tr.to_dict() for t, tr in self.trackers.items()},
        }


def _collect_gt_samples_for_segment(
    seg_rows: Sequence[Mapping[str, Any]],
    external_gt_rows: Sequence[Mapping[str, Any]],
    *,
    run_id: str,
    sim_epoch: int,
    side: str,
    targets: Sequence[str],
    stationary_tol_cm: float,
) -> sim_eval.GroundTruthTracker:
    """Build an offline GroundTruthTracker sorted by stamp_ns from .gt.jsonl and embedded brackets."""
    samples_by_target: Dict[str, Dict[int, Tuple[float, float, float]]] = {t: {} for t in targets}

    norm_seg_side = sim_eval.normalize_side(side) if side else None
    for g in external_gt_rows:
        g_run = str(g.get("run_id") or "")
        if g_run and run_id and g_run != run_id:
            continue
        g_epoch = g.get("sim_epoch")
        if g_epoch is not None and int(g_epoch) != sim_epoch:
            continue
        g_side = g.get("side")
        if g_side and norm_seg_side and sim_eval.normalize_side(str(g_side)) != norm_seg_side:
            continue
        t = str(g.get("target") or "")
        if t not in samples_by_target:
            continue
        sn = g.get("stamp_ns")
        if isinstance(sn, bool) or not isinstance(sn, int) or sn < 0:
            continue
        x_cm, y_cm = g.get("x_cm"), g.get("y_cm")
        z_cm = g.get("z_cm", 0.0)
        if all(sim_eval.is_finite_number(v) for v in (x_cm, y_cm, z_cm)):
            samples_by_target[t][sn] = (float(x_cm), float(y_cm), float(z_cm))

    for row in seg_rows:
        img_ns = row.get("image_stamp_ns")
        robots = row.get("robots") if isinstance(row.get("robots"), dict) else {}
        for t in targets:
            info = robots.get(t) if isinstance(robots.get(t), dict) else None
            if not info:
                continue
            for stamp_key, xy_key in (
                ("gt_prev_stamp_ns", "gt_prev_xy"),
                ("gt_next_stamp_ns", "gt_next_xy"),
            ):
                sn = info.get(stamp_key)
                xy = info.get(xy_key)
                if (
                    isinstance(sn, int)
                    and not isinstance(sn, bool)
                    and sn >= 0
                    and isinstance(xy, (list, tuple))
                    and len(xy) >= 2
                    and sim_eval.is_finite_number(xy[0])
                    and sim_eval.is_finite_number(xy[1])
                ):
                    samples_by_target[t].setdefault(sn, (float(xy[0]), float(xy[1]), 0.0))

            if (
                isinstance(img_ns, int)
                and not isinstance(img_ns, bool)
                and img_ns >= 0
                and info.get("gt_status") == "ok"
                and info.get("gt_selected_method") == "exact"
                and isinstance(info.get("gt_xy"), (list, tuple))
                and len(info["gt_xy"]) >= 2
            ):
                xy = info["gt_xy"]
                if sim_eval.is_finite_number(xy[0]) and sim_eval.is_finite_number(xy[1]):
                    samples_by_target[t].setdefault(img_ns, (float(xy[0]), float(xy[1]), 0.0))

    max_len = max([2000] + [len(d) + 32 for d in samples_by_target.values()])
    expected_models = {f"offline_{t.lower()}": t for t in targets}
    tracker = sim_eval.GroundTruthTracker(
        gt_ttl_s=1e6,
        freeze_stable_tol_cm=stationary_tol_cm,
        freeze_stable_reads=2,
        history_maxlen=max_len,
        expected_models=expected_models,
    )
    for t, pts in samples_by_target.items():
        for sn in sorted(pts):
            x_cm, y_cm, z_cm = pts[sn]
            tracker.record_cm_sample(
                t,
                stamp_ns=sn,
                x_cm=x_cm,
                y_cm=y_cm,
                z_cm=z_cm,
                received_at=float(sn) * 1e-9,
            )
    return tracker


def _compute_vision_localization(
    rows: Sequence[Mapping[str, Any]],
    dropped_counts: Optional[Counter] = None,
) -> Dict[str, Any]:
    target_set: set[str] = set()
    for row in rows:
        robots = row.get("robots")
        if isinstance(robots, dict):
            target_set.update(str(k) for k in robots.keys())
    targets = tuple(sorted(target_set, key=_canonical_sort_key))
    target_count = len(targets)
    n_frames = len(rows)

    all_errors: List[float] = []
    per_robot_errors: Dict[str, List[float]] = {t: [] for t in targets}
    per_robot_measured_unpaired: Dict[str, int] = {t: 0 for t in targets}
    per_robot_hold: Dict[str, int] = {t: 0 for t in targets}
    per_robot_blind: Dict[str, int] = {t: 0 for t in targets}
    per_robot_missing: Dict[str, int] = {t: 0 for t in targets}
    robot_rejects: Counter = Counter()
    measured_rejects: Counter = Counter()
    unexpected_valid_counts: Counter = Counter()
    total_paired = 0
    total_expected = 0
    total_gt_valid = 0
    total_measured = 0
    rosters_seen: set[Tuple[str, ...]] = set()

    for row in rows:
        for uid in row.get("unexpected_valid_ids") or ():
            unexpected_valid_counts[str(uid)] += 1
        robots = row.get("robots") if isinstance(row.get("robots"), dict) else {}
        row_targets = tuple(sorted(robots.keys(), key=_canonical_sort_key)) if robots else targets
        rosters_seen.add(row_targets)
        total_expected += len(row_targets)
        for t in row_targets:
            info = robots.get(t) if isinstance(robots.get(t), dict) else {}
            state = info.get("state", "missing")
            err = info.get("err_cm")
            gt_ok = info.get("gt_status") == "ok" and info.get("gt_xy") is not None
            if gt_ok:
                total_gt_valid += 1
            else:
                reason = info.get("reject_reason") or info.get("gt_status")
                if reason:
                    robot_rejects[str(reason)] += 1
                    if state == "measured":
                        measured_rejects[str(reason)] += 1

            if state == "measured":
                total_measured += 1
                if gt_ok and isinstance(err, (int, float)) and not isinstance(err, bool):
                    total_paired += 1
                    ferr = float(err)
                    all_errors.append(ferr)
                    per_robot_errors[t].append(ferr)
                else:
                    per_robot_measured_unpaired[t] += 1
            elif state == "occlusion_hold":
                per_robot_hold[t] += 1
            elif state == "blind_prediction":
                per_robot_blind[t] += 1
            else:
                per_robot_missing[t] += 1

    unpaired_measured = total_measured - total_paired
    effective_target_count: Optional[int] = (
        len(next(iter(rosters_seen))) if len(rosters_seen) == 1 else (target_count if n_frames == 0 else None)
    )
    return {
        "frames": n_frames,
        "target_count": effective_target_count if effective_target_count is not None else target_count,
        "homogeneous_roster": len(rosters_seen) <= 1,
        "N": total_expected,
        "G": total_gt_valid,
        "M": total_measured,
        "P": total_paired,
        "P_pairs": total_paired,
        "targets": list(targets),
        "expected_slots": total_expected,
        "gt_valid_slots": total_gt_valid,
        "measured_total": total_measured,
        "paired_samples": total_paired,
        "unpaired_measured": unpaired_measured,
        "gt_pair_rate": (total_gt_valid / float(total_expected)) if total_expected > 0 else None,
        "coverage": (total_paired / float(total_gt_valid)) if total_gt_valid > 0 else None,
        "pair_rate": (total_paired / float(total_measured)) if total_measured > 0 else None,
        "paired_slot_rate": (total_paired / float(total_expected)) if total_expected > 0 else None,
        "mean_cm": (sum(all_errors) / len(all_errors)) if all_errors else None,
        "p50_cm": _percentile(all_errors, 50.0),
        "p95_cm": _percentile(all_errors, 95.0),
        "out_of_roster": {
            "unexpected_valid_counts": dict(unexpected_valid_counts),
            "unexpected_valid_total": sum(unexpected_valid_counts.values()),
            "robot_rejects": dict(robot_rejects),
            "measured_rejects": dict(measured_rejects),
            "dropped": dict(dropped_counts or {}),
        },
        "by_robot": {
            t: {
                "pairs": len(per_robot_errors[t]),
                "measured_unpaired": per_robot_measured_unpaired[t],
                "hold": per_robot_hold[t],
                "blind": per_robot_blind[t],
                "missing": per_robot_missing[t],
                "mean_cm": (sum(per_robot_errors[t]) / len(per_robot_errors[t]))
                if per_robot_errors[t]
                else None,
                "p50_cm": _percentile(per_robot_errors[t], 50.0),
                "p95_cm": _percentile(per_robot_errors[t], 95.0),
            }
            for t in targets
        },
    }


def _segment_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    default_side: str,
) -> List[Dict[str, Any]]:
    """Split contiguous log rows into strictly isolated run/epoch/side/roster/clock segments."""
    segments: List[Dict[str, Any]] = []
    prev_key: Optional[Tuple[str, int, str, Tuple[str, ...]]] = None
    prev_stamp_ns: Optional[int] = None

    for row in rows:
        raw_side = row.get("side") or default_side
        seg_side, _, _ = _normalize_side_prefix(raw_side)
        robots = row.get("robots") if isinstance(row.get("robots"), dict) else {}
        roster = tuple(sorted((str(k) for k in robots.keys()), key=_canonical_sort_key))
        key = (
            str(row.get("run_id") or "default"),
            int(row.get("sim_epoch") or 1),
            seg_side,
            roster,
        )
        sn = row.get("image_stamp_ns")
        stamp_ns = sn if (isinstance(sn, int) and not isinstance(sn, bool) and sn >= 0) else None

        reasons: List[str] = []
        if prev_key is None:
            reasons.append("initial")
        else:
            if key[0] != prev_key[0]:
                reasons.append("run_id_changed")
            if key[1] != prev_key[1]:
                reasons.append("sim_epoch_changed")
            if key[2] != prev_key[2]:
                reasons.append("side_changed")
            if key[3] != prev_key[3]:
                reasons.append("target_roster_changed")
            if stamp_ns is not None and prev_stamp_ns is not None and stamp_ns <= prev_stamp_ns:
                reasons.append("timestamp_rollback_or_duplicate")

        if prev_key is None or reasons:
            segments.append(
                {
                    "segment_index": len(segments),
                    "run_id": key[0],
                    "sim_epoch": key[1],
                    "side": key[2],
                    "targets": key[3],
                    "split_reason": "+".join(reasons),
                    "rows": [row],
                }
            )
        else:
            segments[-1]["rows"].append(row)

        prev_key = key
        if stamp_ns is not None:
            prev_stamp_ns = stamp_ns

    return segments


def _replay_single_segment(
    seg: Mapping[str, Any],
    external_gt_rows: Sequence[Mapping[str, Any]],
    *,
    effective_tx_rate_hz: float,
    requested_tx_rate_hz: float,
    tx_rate_clamped: bool,
    link_delay_ms: float,
    packet_loss_rate: float,
    seed: int,
    publish_policy: str,
    exact_boundary_mode: str,
    motion_mode: Optional[str],
    max_align_dt_ms: float,
    stationary_tol_cm: float,
    max_frame_age_s: float,
    availability_mode: str,
) -> Dict[str, Any]:
    seg_rows: List[Dict[str, Any]] = list(seg["rows"])
    seg_run_id = str(seg["run_id"])
    seg_epoch = int(seg["sim_epoch"])
    seg_side = str(seg["side"])
    targets: Tuple[str, ...] = tuple(seg["targets"])

    vis_book = _compute_vision_localization(seg_rows)

    seg_gt = _collect_gt_samples_for_segment(
        seg_rows,
        external_gt_rows,
        run_id=seg_run_id,
        sim_epoch=seg_epoch,
        side=seg_side,
        targets=targets,
        stationary_tol_cm=stationary_tol_cm,
    )
    replayer = MatchProgressReplayer(
        seg_side,
        targets,
        exact_boundary_mode=exact_boundary_mode,
    )
    rng = random.Random(int(seed))
    tx_period_s = 1.0 / effective_tx_rate_hz
    delay_s = float(link_delay_ms) / 1000.0
    max_align_dt_ns = int(round(float(max_align_dt_ms) * 1_000_000.0))

    seg_mode = str(seg_rows[0].get("mode") or "patrol") if seg_rows else "patrol"
    seg_motion_mode = motion_mode or (str(seg_rows[0].get("motion_mode") or "discrete") if seg_rows else "discrete")
    allowed_states = (
        {"measured"}
        if publish_policy == "fresh_measured_only"
        else {"measured", "occlusion_hold"}
        if publish_policy == "all_active"
        else {"measured", "occlusion_hold", "blind_prediction"}
    )

    timeline: List[Tuple[float, float, int, Dict[str, Any]]] = []
    avail_sources_seen: Counter = Counter()
    missing_avail_time_frames = 0
    missing_infer_ms_frames = 0
    valid_stamp_frames = 0

    for idx, row in enumerate(seg_rows):
        sn = row.get("image_stamp_ns")
        if not isinstance(sn, int) or isinstance(sn, bool) or sn < 0:
            continue
        valid_stamp_frames += 1
        cap_t_s = float(sn) * 1e-9
        proc_seq = int(row.get("proc_seq") or (idx + 1))

        inf_ms = row.get("infer_ms")
        has_infer_ms = sim_eval.is_finite_number(inf_ms) and float(inf_ms) >= 0.0
        if not has_infer_ms:
            missing_infer_ms_frames += 1

        avail_t_s: Optional[float] = None
        if availability_mode == "measured_sim_clock":
            av_ns = row.get("avail_sim_stamp_ns")
            av_ep = row.get("avail_sim_epoch")
            if (
                isinstance(av_ns, int)
                and not isinstance(av_ns, bool)
                and av_ns >= sn
                and (av_ep is None or int(av_ep) == seg_epoch)
            ):
                avail_t_s = float(av_ns) * 1e-9
                avail_sources_seen[str(row.get("avail_time_source") or "measured_sim_clock")] += 1
            else:
                missing_avail_time_frames += 1
                continue
        elif availability_mode == "ideal_zero_latency":
            avail_t_s = cap_t_s
            avail_sources_seen["ideal_zero_latency"] += 1
        elif availability_mode == "wall_infer_approx":
            inf_s = float(inf_ms) * 1e-3 if has_infer_ms else 0.0
            avail_t_s = cap_t_s + inf_s
            avail_sources_seen["wall_infer_approx" if has_infer_ms else "wall_infer_missing_zero"] += 1

        if avail_t_s is not None:
            timeline.append((avail_t_s, cap_t_s, proc_seq, row))

    if availability_mode == "measured_sim_clock":
        if not timeline:
            availability_source = "missing"
            availability_assumption = "no_measured_sim_clock_avail_time"
        elif missing_avail_time_frames > 0:
            availability_source = "partial_measured_sim_clock"
            availability_assumption = "frames_without_sim_clock_excluded_unknown"
        elif len(avail_sources_seen) == 1:
            availability_source = next(iter(avail_sources_seen.keys()))
            availability_assumption = "measured_sim_clock_no_wall_fabrication"
        else:
            availability_source = "mixed_sim_clock"
            availability_assumption = "measured_sim_clock_no_wall_fabrication"
    elif availability_mode == "ideal_zero_latency":
        availability_source = "ideal_zero_latency"
        availability_assumption = "capture_equals_available_zero_latency"
    else:
        availability_source = "wall_infer_approx"
        availability_assumption = "approx_cap_plus_infer_ms"

    scheduled_ticks = 0
    no_avail_ticks = 0
    stale_skipped_ticks = 0
    tx_sent = 0
    tx_delivered = 0
    tx_dropped = 0
    rx_gt_known_samples = 0
    rx_gt_unknown_samples = 0
    duration_s = 0.0

    if timeline:
        # Sort by simulated available time so late earlier frames never block newer available frames.
        timeline.sort(key=lambda item: (item[0], item[1], item[2]))
        t_start_s = timeline[0][0]
        t_end_s = max(max(item[0], item[1]) for item in timeline)
        n_ticks = max(1, int(math.floor((t_end_s - t_start_s + _EPS) / tx_period_s)) + 1)

        f_ptr = 0
        latest_avail: Optional[Tuple[float, float, int, Dict[str, Any]]] = None
        latest_cap_key: Optional[Tuple[float, int]] = None
        last_seg_rx_t_s: Optional[float] = None

        for tick_idx in range(n_ticks):
            tx_t_s = t_start_s + tick_idx * tx_period_s
            if tx_t_s > t_end_s + _EPS:
                break
            while f_ptr < len(timeline) and timeline[f_ptr][0] <= tx_t_s + _EPS:
                cand = timeline[f_ptr]
                cand_key = (cand[1], cand[2])  # (cap_t_s, proc_seq)
                if latest_cap_key is None or cand_key > latest_cap_key:
                    latest_avail = cand
                    latest_cap_key = cand_key
                f_ptr += 1

            rx_t_s = tx_t_s + delay_s
            last_seg_rx_t_s = rx_t_s
            scheduled_ticks += 1
            drop_draw = rng.random()

            if latest_avail is None:
                no_avail_ticks += 1
                replayer.step(rx_t_s, {})
                continue

            if (tx_t_s - latest_avail[1]) > max_frame_age_s + _EPS:
                stale_skipped_ticks += 1
                replayer.step(rx_t_s, {})
                continue

            tx_sent += 1
            if packet_loss_rate > 0.0 and drop_draw < packet_loss_rate:
                tx_dropped += 1
                replayer.step(rx_t_s, {})
                continue

            tx_delivered += 1
            sel_row = latest_avail[3]
            robots = sel_row.get("robots") if isinstance(sel_row.get("robots"), dict) else {}
            rx_stamp_ns = int(round(rx_t_s * 1_000_000_000))
            errors_by_target: Dict[str, Optional[float]] = {}
            gt_known_by_target: Dict[str, bool] = {}

            for t in targets:
                info = robots.get(t) if isinstance(robots.get(t), dict) else None
                if not info:
                    continue
                if info.get("state", "missing") not in allowed_states:
                    continue
                vis_xy = info.get("vis_xy")
                if (
                    not isinstance(vis_xy, (list, tuple))
                    or len(vis_xy) < 2
                    or not sim_eval.is_finite_number(vis_xy[0])
                    or not sim_eval.is_finite_number(vis_xy[1])
                ):
                    continue

                q = seg_gt.query_at(
                    t,
                    rx_stamp_ns,
                    mode=seg_mode,
                    motion_mode=seg_motion_mode,
                    max_align_dt_ns=max_align_dt_ns,
                    stationary_tol_cm=stationary_tol_cm,
                    max_received_at=None,
                )
                if q.valid and q.x_cm is not None and q.y_cm is not None:
                    rx_gt_known_samples += 1
                    errors_by_target[t] = math.hypot(float(vis_xy[0]) - q.x_cm, float(vis_xy[1]) - q.y_cm)
                    gt_known_by_target[t] = True
                else:
                    rx_gt_unknown_samples += 1
                    errors_by_target[t] = None
                    gt_known_by_target[t] = False

            replayer.step(rx_t_s, errors_by_target, gt_known_by_target)

        if last_seg_rx_t_s is not None:
            replayer.finish(last_seg_rx_t_s)
            duration_s = max(0.0, last_seg_rx_t_s - t_start_s)

    rule_book = replayer.summary()
    total_rx_samples = rx_gt_known_samples + rx_gt_unknown_samples
    rx_gt_unknown_rate = (rx_gt_unknown_samples / float(total_rx_samples)) if total_rx_samples > 0 else None
    avail_missing_rate = (
        missing_avail_time_frames / float(valid_stamp_frames) if valid_stamp_frames > 0 else None
    )
    infer_missing_rate = (
        missing_infer_ms_frames / float(valid_stamp_frames) if valid_stamp_frames > 0 else None
    )
    empirical_loss_rate = (tx_dropped / float(tx_sent)) if tx_sent > 0 else None

    link_info = {
        "tx_rate_hz": effective_tx_rate_hz,
        "requested_tx_rate_hz": float(requested_tx_rate_hz),
        "tx_rate_clamped": tx_rate_clamped,
        "link_delay_ms": float(link_delay_ms),
        "packet_loss_rate": float(packet_loss_rate),
        "empirical_loss_rate": empirical_loss_rate,
        "seed": int(seed),
        "publish_policy": publish_policy,
        "exact_boundary_mode": exact_boundary_mode,
        "timing_mode": "simulated_tx_rx",
        "availability_mode": availability_mode,
        "availability_source": availability_source,
        "availability_assumption": availability_assumption,
        "availability_sources_counts": dict(avail_sources_seen),
        "missing_avail_time_frames": missing_avail_time_frames,
        "avail_time_missing_rate": avail_missing_rate,
        "missing_infer_ms_frames": missing_infer_ms_frames,
        "infer_ms_missing_rate": infer_missing_rate,
        "scheduled_ticks": scheduled_ticks,
        "no_avail_ticks": no_avail_ticks,
        "stale_skipped_ticks": stale_skipped_ticks,
        "stale_ticks": stale_skipped_ticks,
        "tx_sent": tx_sent,
        "tx_attempts": tx_sent,
        "tx_delivered": tx_delivered,
        "tx_dropped": tx_dropped,
        "rx_gt_known_samples": rx_gt_known_samples,
        "rx_gt_unknown_samples": rx_gt_unknown_samples,
        "rx_gt_unknown_rate": rx_gt_unknown_rate,
    }
    rule_book["is_mixed_segments"] = False
    rule_book["aggregated_progress_valid"] = True
    rule_book["split_reason"] = str(seg.get("split_reason") or "initial")
    rule_book["run_id"] = seg_run_id
    rule_book["sim_epoch"] = seg_epoch
    rule_book["frames"] = len(seg_rows)
    rule_book["duration_s"] = round(duration_s, 6)
    rule_book.update(link_info)
    rule_book["link"] = link_info
    return {
        "segment_index": int(seg["segment_index"]),
        "split_reason": str(seg.get("split_reason") or "initial"),
        "run_id": seg_run_id,
        "sim_epoch": seg_epoch,
        "side": seg_side,
        "targets": list(targets),
        "frames": len(seg_rows),
        "vision_localization": vis_book,
        "rule_replay": rule_book,
    }


def replay_stage_b_jsonl(
    jsonl_path: Path | str,
    *,
    gt_jsonl_path: Optional[Path | str] = None,
    tx_rate_hz: float = 4.8,
    link_delay_ms: float = 0.0,
    packet_loss_rate: float = 0.0,
    seed: int = 42,
    publish_policy: str = "fresh_measured_only",
    side: Optional[str] = None,
    exact_boundary_mode: str = "arrival_beats_timeout",
    motion_mode: Optional[str] = None,
    max_align_dt_ms: float = 80.0,
    stationary_tol_cm: float = 1.0,
    max_frame_age_s: float = 0.5,
    availability_mode: str = "measured_sim_clock",
    multi_segment_policy: str = "report_per_segment",
) -> Dict[str, Any]:
    """Replay a Stage B JSONL into two separate books: vision_localization vs rule_replay."""
    if publish_policy not in ("fresh_measured_only", "all_active", "all_tracked"):
        raise ValueError(f"Unsupported publish_policy: {publish_policy!r}")
    if tx_rate_hz <= 0.0:
        raise ValueError(f"tx_rate_hz must be > 0, got {tx_rate_hz!r}")
    if not (0.0 <= packet_loss_rate <= 1.0):
        raise ValueError(f"packet_loss_rate must be in [0, 1], got {packet_loss_rate!r}")
    if availability_mode not in ("measured_sim_clock", "ideal_zero_latency", "wall_infer_approx"):
        raise ValueError(f"Unsupported availability_mode: {availability_mode!r}")
    if multi_segment_policy not in ("report_per_segment", "raise"):
        raise ValueError(f"Unsupported multi_segment_policy: {multi_segment_policy!r}")

    effective_tx_rate_hz = min(float(tx_rate_hz), MAX_0305_TX_RATE_HZ)
    tx_rate_clamped = float(tx_rate_hz) > MAX_0305_TX_RATE_HZ + _EPS

    p = Path(jsonl_path)
    rows: List[Dict[str, Any]] = []
    dropped_counts: Counter = Counter()
    with p.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            if obj.get("status") in ("rollback_dropped", "pending_overflow", "shutdown_dropped"):
                dropped_counts[str(obj["status"])] += 1
                continue
            if obj.get("schema") != "uprising.radar.sim_eval_record.v2":
                continue
            rows.append(obj)

    drop_sibling = p.with_name(p.stem + ".drops.jsonl")
    if drop_sibling.is_file():
        with drop_sibling.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict) and obj.get("status"):
                    dropped_counts[str(obj["status"])] += 1

    gt_path = Path(gt_jsonl_path) if gt_jsonl_path is not None else p.with_name(p.stem + ".gt.jsonl")
    external_gt_rows: List[Dict[str, Any]] = []
    if gt_path.is_file():
        with gt_path.open("r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    external_gt_rows.append(obj)

    default_side = side if side is not None else "B"
    segments = _segment_rows(rows, default_side=default_side)
    if multi_segment_policy == "raise" and len(segments) > 1:
        raise ValueError(
            f"Refusing mixed-segment replay ({len(segments)} segments in {p}): "
            f"{[(s['run_id'], s['sim_epoch'], s['side'], s['split_reason']) for s in segments]}"
        )

    vision_book = _compute_vision_localization(rows, dropped_counts=dropped_counts)

    seg_reports: List[Dict[str, Any]] = [
        _replay_single_segment(
            seg,
            external_gt_rows,
            effective_tx_rate_hz=effective_tx_rate_hz,
            requested_tx_rate_hz=float(tx_rate_hz),
            tx_rate_clamped=tx_rate_clamped,
            link_delay_ms=link_delay_ms,
            packet_loss_rate=packet_loss_rate,
            seed=seed,
            publish_policy=publish_policy,
            exact_boundary_mode=exact_boundary_mode,
            motion_mode=motion_mode,
            max_align_dt_ms=max_align_dt_ms,
            stationary_tol_cm=stationary_tol_cm,
            max_frame_age_s=max_frame_age_s,
            availability_mode=availability_mode,
        )
        for seg in segments
    ]

    is_mixed = len(seg_reports) > 1
    vision_book["is_mixed_segments"] = is_mixed
    vision_book["segment_count"] = len(seg_reports)

    if not seg_reports:
        empty_side, _, _ = _normalize_side_prefix(default_side)
        empty_seg = _replay_single_segment(
            {"segment_index": 0, "run_id": "default", "sim_epoch": 1, "side": empty_side, "targets": (), "rows": []},
            external_gt_rows,
            effective_tx_rate_hz=effective_tx_rate_hz,
            requested_tx_rate_hz=float(tx_rate_hz),
            tx_rate_clamped=tx_rate_clamped,
            link_delay_ms=link_delay_ms,
            packet_loss_rate=packet_loss_rate,
            seed=seed,
            publish_policy=publish_policy,
            exact_boundary_mode=exact_boundary_mode,
            motion_mode=motion_mode,
            max_align_dt_ms=max_align_dt_ms,
            stationary_tol_cm=stationary_tol_cm,
            max_frame_age_s=max_frame_age_s,
            availability_mode=availability_mode,
        )
        rule_book = empty_seg["rule_replay"]
        rule_book["segments"] = []
    elif len(seg_reports) == 1:
        rule_book = dict(seg_reports[0]["rule_replay"])
        rule_book["segments"] = [
            {
                "segment_index": 0,
                "split_reason": seg_reports[0]["split_reason"],
                "run_id": seg_reports[0]["run_id"],
                "sim_epoch": seg_reports[0]["sim_epoch"],
                "side": seg_reports[0]["side"],
                "targets": seg_reports[0]["targets"],
                "frames": seg_reports[0]["frames"],
            }
        ]
    else:
        sides_seen = sorted({s["side"] for s in seg_reports})
        summary_side = sides_seen[0] if len(sides_seen) == 1 else "mixed"
        sum_sched = sum(s["rule_replay"]["link"]["scheduled_ticks"] for s in seg_reports)
        sum_no_avail = sum(s["rule_replay"]["link"]["no_avail_ticks"] for s in seg_reports)
        sum_stale = sum(s["rule_replay"]["link"]["stale_skipped_ticks"] for s in seg_reports)
        sum_sent = sum(s["rule_replay"]["link"]["tx_sent"] for s in seg_reports)
        sum_deliv = sum(s["rule_replay"]["link"]["tx_delivered"] for s in seg_reports)
        sum_drop = sum(s["rule_replay"]["link"]["tx_dropped"] for s in seg_reports)
        sum_rx_k = sum(s["rule_replay"]["link"]["rx_gt_known_samples"] for s in seg_reports)
        sum_rx_u = sum(s["rule_replay"]["link"]["rx_gt_unknown_samples"] for s in seg_reports)
        tot_rx = sum_rx_k + sum_rx_u
        sum_miss_av = sum(s["rule_replay"]["link"]["missing_avail_time_frames"] for s in seg_reports)
        sum_miss_inf = sum(s["rule_replay"]["link"]["missing_infer_ms_frames"] for s in seg_reports)
        agg_link = {
            "tx_rate_hz": effective_tx_rate_hz,
            "requested_tx_rate_hz": float(tx_rate_hz),
            "tx_rate_clamped": tx_rate_clamped,
            "link_delay_ms": float(link_delay_ms),
            "packet_loss_rate": float(packet_loss_rate),
            "empirical_loss_rate": (sum_drop / float(sum_sent)) if sum_sent > 0 else None,
            "seed": int(seed),
            "publish_policy": publish_policy,
            "exact_boundary_mode": exact_boundary_mode,
            "timing_mode": "simulated_tx_rx",
            "availability_mode": availability_mode,
            "availability_source": (
                seg_reports[0]["rule_replay"]["link"]["availability_source"]
                if len({s["rule_replay"]["link"]["availability_source"] for s in seg_reports}) == 1
                else "mixed"
            ),
            "missing_avail_time_frames": sum_miss_av,
            "missing_infer_ms_frames": sum_miss_inf,
            "scheduled_ticks": sum_sched,
            "no_avail_ticks": sum_no_avail,
            "stale_skipped_ticks": sum_stale,
            "stale_ticks": sum_stale,
            "tx_sent": sum_sent,
            "tx_attempts": sum_sent,
            "tx_delivered": sum_deliv,
            "tx_dropped": sum_drop,
            "rx_gt_known_samples": sum_rx_k,
            "rx_gt_unknown_samples": sum_rx_u,
            "rx_gt_unknown_rate": (sum_rx_u / float(tot_rx)) if tot_rx > 0 else None,
        }
        rule_book = {
            "is_mixed_segments": True,
            "aggregated_progress_valid": False,
            "side": summary_side,
            "segment_count": len(seg_reports),
            "duration_s": round(sum(s["rule_replay"]["duration_s"] for s in seg_reports), 6),
            "opponent_union_vulnerable_s": None,
            "opponent_union_vulnerable_s_lower": None,
            "opponent_union_vulnerable_s_upper": None,
            "double_vulnerability_unlocks": None,
            "double_vulnerability_duration_available_s": None,
            "per_target": None,
            "segments": [s["rule_replay"] for s in seg_reports],
            "link": agg_link,
        }
        rule_book.update(agg_link)

    return {
        "schema": "uprising.radar.rule_replay_2027.v3",
        "jsonl_path": str(p),
        "gt_jsonl_path": str(gt_path) if gt_path.is_file() else None,
        "is_mixed_segments": is_mixed,
        "segment_count": len(seg_reports),
        "segments": seg_reports,
        "vision_localization": vision_book,
        "rule_replay": rule_book,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="RMUC 2027 radar mark progress & vulnerability replay engine")
    ap.add_argument("jsonl", type=Path, help="Stage B per-frame JSONL log path")
    ap.add_argument("--gt-jsonl", type=Path, default=None, help="Optional .gt.jsonl dense GT sample path")
    ap.add_argument("--side", default=None, help="Override team side B/R (default from JSONL)")
    ap.add_argument("--tx-rate", type=float, default=4.8, help="Referee TX pacing Hz (default 4.8, max 5.0)")
    ap.add_argument("--link-delay-ms", type=float, default=0.0, help="Link latency ms (e.g. 0, 130, 200)")
    ap.add_argument("--loss", type=float, default=0.0, help="Deterministic packet loss probability [0,1]")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for packet loss replay")
    ap.add_argument(
        "--policy",
        default="fresh_measured_only",
        choices=("fresh_measured_only", "all_active", "all_tracked"),
        help="Target publish policy",
    )
    ap.add_argument(
        "--boundary",
        default="arrival_beats_timeout",
        choices=("arrival_beats_timeout", "timeout_first", "timeout_beats_arrival"),
        help="Exact 0.5s tie-break rule",
    )
    ap.add_argument(
        "--availability-mode",
        default="measured_sim_clock",
        choices=("measured_sim_clock", "ideal_zero_latency", "wall_infer_approx"),
        help="Frame availability timestamp policy",
    )
    ap.add_argument(
        "--multi-segment-policy",
        default="report_per_segment",
        choices=("report_per_segment", "raise"),
        help="How to handle concatenated multi-segment JSONL inputs",
    )
    ap.add_argument("--json-out", type=Path, default=None, help="Optional output JSON report path")
    args = ap.parse_args()

    res = replay_stage_b_jsonl(
        args.jsonl,
        gt_jsonl_path=args.gt_jsonl,
        tx_rate_hz=args.tx_rate,
        link_delay_ms=args.link_delay_ms,
        packet_loss_rate=args.loss,
        seed=args.seed,
        publish_policy=args.policy,
        side=args.side,
        exact_boundary_mode=args.boundary,
        availability_mode=args.availability_mode,
        multi_segment_policy=args.multi_segment_policy,
    )
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
