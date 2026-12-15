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
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

ACCURATE_ERR_CM = 80.0
SEMI_ACCURATE_ERR_CM = 160.0
PROGRESS_MIN = 0.0
PROGRESS_MAX = 150.0
DROPOUT_INTERVAL_S = 0.5
ACC_STEP = 1.0
SEMI_ACC_STEP = 0.5
PENALTY_STEP = 0.8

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
        elif t_val < self._prev_t_s - _EPS:
            raise ValueError(f"Non-monotonic step timestamp {t_val} < {self._prev_t_s}")
        else:
            # Sub-step intermediate 0.5 s boundaries before t_val so dropout decay mid-gap updates union state accurately
            cur_t = self._prev_t_s
            while True:
                next_to = cur_t + DROPOUT_INTERVAL_S
                if next_to + _EPS >= t_val:
                    break
                self._accumulate_union_duration(next_to - cur_t)
                for target, tr in self.trackers.items():
                    if target not in errors_by_target:
                        tr.advance_to(next_to)
                cur_t = next_to
            self._accumulate_union_duration(t_val - cur_t)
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


def _extract_frame_time_s(row: Mapping[str, Any], fallback_idx: int) -> float:
    stamp_ns = row.get("image_stamp_ns")
    if isinstance(stamp_ns, (int, float)) and stamp_ns > 0:
        return float(stamp_ns) * 1e-9
    wall = row.get("wall_mono_s")
    if isinstance(wall, (int, float)):
        return float(wall)
    return float(fallback_idx) * 0.05


def replay_stage_b_jsonl(
    jsonl_path: Path | str,
    *,
    tx_rate_hz: float = 4.8,
    link_delay_ms: float = 0.0,
    packet_loss_rate: float = 0.0,
    seed: int = 42,
    publish_policy: str = "fresh_measured_only",
    side: Optional[str] = None,
    exact_boundary_mode: str = "arrival_beats_timeout",
) -> Dict[str, Any]:
    """Replay a Stage B JSONL into two separate books: vision_localization vs rule_replay."""
    if publish_policy not in ("fresh_measured_only", "all_active", "all_tracked"):
        raise ValueError(f"Unsupported publish_policy: {publish_policy!r}")
    if tx_rate_hz <= 0.0:
        raise ValueError(f"tx_rate_hz must be > 0, got {tx_rate_hz!r}")
    if not (0.0 <= packet_loss_rate <= 1.0):
        raise ValueError(f"packet_loss_rate must be in [0, 1], got {packet_loss_rate!r}")

    p = Path(jsonl_path)
    rows: List[Dict[str, Any]] = []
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
            if obj.get("schema") != "uprising.radar.sim_eval_record.v2":
                continue
            rows.append(obj)

    target_set = set()
    inferred_side = side
    for row in rows:
        if inferred_side is None and isinstance(row.get("side"), str):
            inferred_side = row["side"]
        robots = row.get("robots")
        if isinstance(robots, dict):
            target_set.update(str(k) for k in robots.keys())
    if inferred_side is None:
        inferred_side = "B"
    targets = tuple(sorted(target_set, key=_canonical_sort_key))

    # Book 1: pure vision_localization metrics directly from Stage B frames
    n_targets = len(targets)
    all_errors: List[float] = []
    per_robot_errors: Dict[str, List[float]] = {t: [] for t in targets}
    per_robot_measured_unpaired: Dict[str, int] = {t: 0 for t in targets}
    per_robot_hold: Dict[str, int] = {t: 0 for t in targets}
    per_robot_blind: Dict[str, int] = {t: 0 for t in targets}
    per_robot_missing: Dict[str, int] = {t: 0 for t in targets}
    total_paired = 0
    total_expected = 0
    total_gt_valid = 0

    for row in rows:
        robots = row.get("robots") if isinstance(row.get("robots"), dict) else {}
        total_expected += n_targets
        for t in targets:
            info = robots.get(t) if isinstance(robots.get(t), dict) else {}
            gt_status = info.get("gt_status")
            state = info.get("state", "missing")
            err = info.get("err_cm")
            gt_ok = info.get("gt_status") == "ok" and info.get("gt_xy") is not None
            if gt_ok:
                total_gt_valid += 1
            if state == "measured":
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

    vision_book = {
        "frames": len(rows),
        "N": n_targets,
        "targets": list(targets),
        "expected_slots": total_expected,
        "paired_samples": total_paired,
        "P": total_paired,
        "P_pairs": total_paired,
        "coverage": (total_paired / float(total_expected)) if total_expected > 0 else 0.0,
        "gt_valid_slots": total_gt_valid,
        "pair_rate": (total_paired / float(total_gt_valid)) if total_gt_valid > 0 else None,
        "mean_cm": (sum(all_errors) / len(all_errors)) if all_errors else None,
        "p50_cm": _percentile(all_errors, 50.0),
        "p95_cm": _percentile(all_errors, 95.0),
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

    # Book 2: deterministic referee link + 2027 mark progress rule_replay
    rng = random.Random(int(seed))
    replayer = MatchProgressReplayer(
        inferred_side,
        targets,
        exact_boundary_mode=exact_boundary_mode,
    )
    tx_period_s = 1.0 / float(tx_rate_hz)
    delay_s = float(link_delay_ms) / 1000.0
    last_tx_t_s: Optional[float] = None
    tx_attempts = 0
    tx_delivered = 0
    tx_dropped = 0
    last_rx_t_s: Optional[float] = None

    allowed_states = (
        {"measured"}
        if publish_policy == "fresh_measured_only"
        else {"measured", "occlusion_hold"}
        if publish_policy == "all_active"
        else {"measured", "occlusion_hold", "blind_prediction"}
    )

    for idx, row in enumerate(rows):
        t_frame_s = _extract_frame_time_s(row, idx)
        if last_tx_t_s is not None and (t_frame_s - last_tx_t_s) < tx_period_s - _EPS:
            continue
        last_tx_t_s = t_frame_s
        rx_t_s = t_frame_s + delay_s
        last_rx_t_s = rx_t_s
        tx_attempts += 1

        robots = row.get("robots") if isinstance(row.get("robots"), dict) else {}
        candidates: Dict[str, Tuple[Optional[float], bool]] = {}
        for t in targets:
            info = robots.get(t) if isinstance(robots.get(t), dict) else None
            if not info:
                continue
            state = info.get("state", "missing")
            if state not in allowed_states:
                continue
            err = info.get("err_cm")
            gt_known = (
                info.get("gt_status") == "ok"
                and info.get("gt_xy") is not None
                and isinstance(err, (int, float))
                and not isinstance(err, bool)
            )
            candidates[t] = (float(err) if gt_known else None, gt_known)

        if packet_loss_rate > 0.0 and rng.random() < packet_loss_rate:
            tx_dropped += 1
            replayer.step(rx_t_s, {})
            continue

        tx_delivered += 1
        errors_by_target = {t: val[0] for t, val in candidates.items()}
        gt_known_by_target = {t: val[1] for t, val in candidates.items()}
        replayer.step(rx_t_s, errors_by_target, gt_known_by_target)

    if last_rx_t_s is not None:
        replayer.finish(last_rx_t_s)

    rule_book = replayer.summary()
    link_info = {
        "tx_rate_hz": float(tx_rate_hz),
        "link_delay_ms": float(link_delay_ms),
        "packet_loss_rate": float(packet_loss_rate),
        "seed": int(seed),
        "publish_policy": publish_policy,
        "exact_boundary_mode": exact_boundary_mode,
        "tx_attempts": tx_attempts,
        "tx_delivered": tx_delivered,
        "tx_dropped": tx_dropped,
    }
    rule_book.update(link_info)
    rule_book["link"] = link_info

    return {
        "schema": "uprising.radar.rule_replay_2027.v1",
        "jsonl_path": str(p),
        "vision_localization": vision_book,
        "rule_replay": rule_book,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="RMUC 2027 radar mark progress & vulnerability replay engine")
    ap.add_argument("jsonl", type=Path, help="Stage B per-frame JSONL log path")
    ap.add_argument("--side", default=None, help="Override team side B/R (default from JSONL)")
    ap.add_argument("--tx-rate", type=float, default=4.8, help="Referee TX pacing Hz (default 4.8)")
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
    ap.add_argument("--json-out", type=Path, default=None, help="Optional output JSON report path")
    args = ap.parse_args()

    res = replay_stage_b_jsonl(
        args.jsonl,
        tx_rate_hz=args.tx_rate,
        link_delay_ms=args.link_delay_ms,
        packet_loss_rate=args.loss,
        seed=args.seed,
        publish_policy=args.policy,
        side=args.side,
        exact_boundary_mode=args.boundary,
    )
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
