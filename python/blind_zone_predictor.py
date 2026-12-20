"""Blind-zone prediction helpers matching cpp/src/blind_zone.cpp (M3: B0/B1/B2)."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

Point = Tuple[float, float]


@dataclass(frozen=True)
class BlindZoneRoute:
    name: str
    path_cm: Tuple[Point, ...]
    entry_radius_cm: float = 120.0
    min_speed_cm_s: float = 20.0
    min_heading_cos: float = 0.8
    max_duration_s: float = 6.0


@dataclass
class BlindZoneConfig:
    enabled: bool = False
    mode: str = "legacy"
    roles: Tuple[int, ...] = (1, 7)
    base_time: float = 3.0
    offset_time: float = 1.7
    max_blind_seconds: float = 6.0
    min_speed_cm_s: float = 20.0
    min_heading_cos: float = 0.5
    points: Dict[str, List[Point]] = field(default_factory=dict)
    interior_routes: Dict[str, List[BlindZoneRoute]] = field(default_factory=dict)


@dataclass
class BlindZoneTrackCache:
    guess_index: Optional[int] = None
    guess_started_at: Optional[float] = None
    active_route_name: str = ""
    active_route_start_s: float = 0.0
    active_route_start_along_cm: float = 0.0
    active_route_speed_cm_s: float = 0.0
    last_progress: float = 0.0

    def clear(self) -> None:
        self.guess_index = None
        self.guess_started_at = None
        self.active_route_name = ""
        self.active_route_start_s = 0.0
        self.active_route_start_along_cm = 0.0
        self.active_route_speed_cm_s = 0.0
        self.last_progress = 0.0


@dataclass(frozen=True)
class BlindZonePrediction:
    point_cm: Optional[Point]
    mode_used: str
    stop_reason: str = ""
    route_name: str = ""


def normalize_blind_zone_mode(raw: str) -> str:
    s = str(raw or "").strip().lower()
    if not s or s in ("legacy", "b0"):
        return "legacy"
    if s in ("pnx_fixed", "fixed", "b1"):
        return "pnx_fixed"
    if s in ("route_2027", "route", "b2"):
        return "route_2027"
    raise ValueError(f"unknown blind_zone.mode: {raw!r}")


def _route_length(path: Sequence[Point]) -> float:
    return sum(math.dist(path[i - 1], path[i]) for i in range(1, len(path)))


def _sample_polyline(path: Sequence[Point], dist_cm: float) -> Optional[Point]:
    if len(path) < 2 or not math.isfinite(dist_cm) or dist_cm < 0.0:
        return None
    rem = dist_cm
    for i in range(1, len(path)):
        seg = math.dist(path[i - 1], path[i])
        if seg < 1e-6:
            continue
        if rem <= seg:
            t = rem / seg
            return (
                path[i - 1][0] + t * (path[i][0] - path[i - 1][0]),
                path[i - 1][1] + t * (path[i][1] - path[i - 1][1]),
            )
        rem -= seg
    return None


def predict_blind_zone(
    role_name: str,
    own_side: str,
    cfg: BlindZoneConfig,
    last_pos_cm: Point,
    last_vel_cm_s: Point,
    last_measured_time_s: float,
    current_time_s: float,
    marker_progress: float,
    cache: BlindZoneTrackCache,
) -> BlindZonePrediction:
    mode = normalize_blind_zone_mode(cfg.mode)
    if not cfg.enabled:
        return BlindZonePrediction(None, mode, "disabled")
    if (
        len(role_name) != 2
        or role_name[0] not in ("R", "B")
        or role_name[0] == own_side
        or not role_name[1].isdigit()
        or int(role_name[1]) not in cfg.roles
    ):
        return BlindZonePrediction(None, mode, "role_not_allowed")
    if not all(
        math.isfinite(v)
        for v in (*last_pos_cm, *last_vel_cm_s, last_measured_time_s, current_time_s)
    ):
        return BlindZonePrediction(None, mode, "non_finite_input")

    blind_age = current_time_s - last_measured_time_s
    if blind_age < 0.0:
        cache.clear()
        return BlindZonePrediction(None, mode, "clock_backwards")

    if mode == "legacy":
        pts = cfg.points.get(role_name, [])
        if not pts:
            return BlindZonePrediction(None, mode, "missing_map")
        if marker_progress < cache.last_progress:
            cache.guess_index = None
            cache.guess_started_at = None
            cache.last_progress = marker_progress
        elif marker_progress > cache.last_progress:
            cache.guess_started_at = current_time_s
            cache.last_progress = marker_progress
        base_time = max(0.1, cfg.base_time + cfg.offset_time)
        if cache.guess_index is not None and cache.guess_started_at is not None:
            if (current_time_s - cache.guess_started_at) < base_time:
                return BlindZonePrediction(pts[cache.guess_index], mode)
        speed = math.hypot(*last_vel_cm_s)
        scored = []
        for idx, pt in enumerate(pts):
            dx, dy = pt[0] - last_pos_cm[0], pt[1] - last_pos_cm[1]
            dist = math.hypot(dx, dy)
            direction = (
                (last_vel_cm_s[0] * dx + last_vel_cm_s[1] * dy) / (speed * dist)
                if speed > 1.0 and dist > 1.0
                else 0.0
            )
            score = 0.6 * math.exp(-dist / 400.0) + 0.4 * (direction + 1.0) * 0.5
            if idx == cache.guess_index and len(pts) > 1:
                score -= 0.25
            scored.append((score, idx))
        best_idx = max(scored)[1]
        cache.guess_index = best_idx
        cache.guess_started_at = current_time_s
        cache.last_progress = marker_progress
        return BlindZonePrediction(pts[best_idx], mode)

    if cfg.max_blind_seconds > 0.0 and blind_age > cfg.max_blind_seconds:
        cache.clear()
        return BlindZonePrediction(None, mode, "timeout")

    speed = math.hypot(*last_vel_cm_s)
    if mode == "pnx_fixed":
        pts = cfg.points.get(role_name, [])
        if not pts:
            return BlindZonePrediction(None, mode, "missing_map")
        if speed < cfg.min_speed_cm_s:
            return BlindZonePrediction(None, mode, "low_speed")
        if cache.guess_index is not None and 0 <= cache.guess_index < len(pts):
            return BlindZonePrediction(pts[cache.guess_index], mode)
        best_idx = -1
        best_score = -1e18
        for idx, pt in enumerate(pts):
            dx, dy = pt[0] - last_pos_cm[0], pt[1] - last_pos_cm[1]
            dist = math.hypot(dx, dy)
            if dist < 1e-6:
                continue
            hcos = (last_vel_cm_s[0] * dx + last_vel_cm_s[1] * dy) / (speed * dist)
            if hcos < cfg.min_heading_cos:
                continue
            score = 0.6 * math.exp(-dist / 450.0) + 0.4 * hcos
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx < 0:
            return BlindZonePrediction(None, mode, "reverse_direction")
        cache.guess_index = best_idx
        cache.guess_started_at = current_time_s
        return BlindZonePrediction(pts[best_idx], mode)

    routes = cfg.interior_routes.get(role_name, [])
    if not routes:
        return BlindZonePrediction(None, mode, "missing_map")
    if cache.active_route_name:
        for r in routes:
            if r.name != cache.active_route_name:
                continue
            elapsed = current_time_s - cache.active_route_start_s
            if r.max_duration_s > 0.0 and elapsed > r.max_duration_s:
                cache.clear()
                return BlindZonePrediction(None, mode, "timeout")
            along = cache.active_route_start_along_cm + cache.active_route_speed_cm_s * elapsed
            if along > _route_length(r.path_cm):
                cache.clear()
                return BlindZonePrediction(None, mode, "route_finished")
            pt = _sample_polyline(r.path_cm, max(0.0, along))
            if pt is None:
                cache.clear()
                return BlindZonePrediction(None, mode, "route_finished")
            return BlindZonePrediction(pt, mode, "", r.name)
        cache.clear()
        return BlindZonePrediction(None, mode, "missing_map")

    if speed < cfg.min_speed_cm_s:
        return BlindZonePrediction(None, mode, "low_speed")

    matches = []
    wrong_dir = False
    for r in routes:
        if len(r.path_cm) < 2 or speed < r.min_speed_cm_s:
            continue
        entry, second = r.path_cm[0], r.path_cm[1]
        if math.dist(last_pos_cm, entry) > r.entry_radius_cm:
            continue
        seg = math.dist(entry, second)
        if seg < 1e-6:
            continue
        ux, uy = (second[0] - entry[0]) / seg, (second[1] - entry[1]) / seg
        along_speed = last_vel_cm_s[0] * ux + last_vel_cm_s[1] * uy
        if along_speed < r.min_heading_cos * speed:
            wrong_dir = True
            continue
        along_pos = max(0.0, (last_pos_cm[0] - entry[0]) * ux + (last_pos_cm[1] - entry[1]) * uy)
        matches.append((r, along_pos, along_speed))

    if len(matches) > 1:
        return BlindZonePrediction(None, mode, "ambiguous_entry")
    if not matches:
        return BlindZonePrediction(None, mode, "reverse_direction" if wrong_dir else "no_matching_entry")
    r, along_pos, along_speed = matches[0]
    cache.active_route_name = r.name
    cache.active_route_start_s = current_time_s
    cache.active_route_start_along_cm = along_pos
    cache.active_route_speed_cm_s = along_speed
    pt = _sample_polyline(r.path_cm, along_pos)
    if pt is None:
        cache.clear()
        return BlindZonePrediction(None, mode, "route_finished")
    return BlindZonePrediction(pt, mode, "", r.name)
