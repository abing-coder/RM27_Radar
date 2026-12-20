"""Shared 6-DOF robot scene & patrol route definitions for RMUC 2027 radar simulation.

Both world generation (generate_sim_assets.py), simulation runtime
(sim_patrol_and_eval.py / scripts/sim_radar.sh), and 3D CAD terrain audit
(audit_field_terrain.py) consume the exact same scene specification here so
world spawns and closed patrol loops cannot drift apart.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

Waypoint3D = Tuple[float, float, float]
Pose6D = Tuple[float, float, float, float, float, float]  # (x, y, z, roll, pitch, yaw)

CROWN_SLOPE_RAD = math.radians(1.50)
GROUND_Z0_M = -0.001
ELEVATED_Z0_M = 0.299

LEGACY_ROBOT_SPECS: List[Tuple[str, str, str, Tuple[float, float, float, float]]] = [
    ("r1", "red", "1", (-7.5, -1.6, 0.0, 0.15)),
    ("r3", "red", "3", (-3.2, 2.6, 0.0, -0.35)),
    ("r4", "red", "4", (-2.2, -2.2, 0.30, 0.20)),
    ("b1", "blue", "1", (6.2, 1.6, 0.0, math.pi - 0.15)),
    ("b3", "blue", "3", (3.2, -2.6, 0.0, math.pi + 0.35)),
    ("b4", "blue", "4", (2.2, 2.2, 0.30, math.pi + 0.20)),
]

LEGACY_PATROL_ROUTES: Dict[str, Tuple[str, List[Waypoint3D], float]] = {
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


@dataclass(frozen=True)
class RobotRouteSpec:
    code: str          # r1, r3, r4, b1, b3, b4
    model_name: str    # rm_robot_r1, ...
    team: str          # red / blue
    number: str        # 1 / 3 / 4
    target: str        # R1, R3, R4, B1, B3, B4
    spawn_pose: Pose6D # (x, y, z, roll, pitch, yaw)
    waypoints: List[Pose6D]  # per-vertex 6-DOF poses (incoming corner attitude, segment uses outgoing yaw + segment surface attitude)
    speed_mps: float
    support_zone: str  # "cad_0" or "cad_8"
    notes: str = ""
    leg_seconds: Tuple[float, ...] = ()
    hold_seconds: Tuple[float, ...] = ()

    def __post_init__(self):
        if not (self.leg_seconds or self.hold_seconds):
            return
        if (len(self.waypoints) != len(self.leg_seconds) or len(self.leg_seconds) != len(self.hold_seconds)
                or any(not math.isfinite(t) or t <= 0 for t in self.leg_seconds)
                or any(not math.isfinite(t) or t < 0 for t in self.hold_seconds)
                or self.support_zone not in ("cad_0", "cad_8")):
            raise ValueError("Timed patrol requires one positive leg and nonnegative hold per crowned waypoint")


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> List[List[float]]:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    """Convert RPY (extrinsic XYZ) to normalized quaternion (x, y, z, w)."""
    hr, hp, hy = 0.5 * roll, 0.5 * pitch, 0.5 * yaw
    cr, sr = math.cos(hr), math.sin(hr)
    cp, sp = math.cos(hp), math.sin(hp)
    cy, sy = math.cos(hy), math.sin(hy)
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    qw = cr * cp * cy + sr * sp * sy
    norm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if norm <= 0.0:
        return (0.0, 0.0, 0.0, 1.0)
    return (qx / norm, qy / norm, qz / norm, qw / norm)


def surface_normal_for_crown(y_m: float, slope_rad: float = CROWN_SLOPE_RAD) -> Tuple[float, float, float]:
    """Official cad_0/cad_8 slabs crown along |y| away from y=0 with 1.50 deg slope."""
    if y_m > 0.0:
        return (0.0, math.sin(slope_rad), math.cos(slope_rad))
    if y_m < 0.0:
        return (0.0, -math.sin(slope_rad), math.cos(slope_rad))
    return (0.0, 0.0, 1.0)


def surface_z_for_zone(y_m: float, zone: str) -> float:
    z0 = GROUND_Z0_M if zone == "cad_0" else ELEVATED_Z0_M
    return round(z0 - abs(y_m) * math.tan(CROWN_SLOPE_RAD), 6)


def surface_aligned_rpy(heading_yaw: float, normal: Tuple[float, float, float]) -> Tuple[float, float, float]:
    """Compute (roll, pitch, yaw) so local +Z == normal and local +X aligns along heading_yaw."""
    nx, ny, nz = normal
    n_norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / n_norm, ny / n_norm, nz / n_norm

    hx, hy = math.cos(heading_yaw), math.sin(heading_yaw)
    # y_b = normalize(z_b x h)
    yx = ny * 0.0 - nz * hy
    yy = nz * hx - nx * 0.0
    yz = nx * hy - ny * hx
    yn = math.sqrt(yx * yx + yy * yy + yz * yz)
    if yn < 1e-9:
        yx, yy, yz = 0.0, 1.0, 0.0
    else:
        yx, yy, yz = yx / yn, yy / yn, yz / yn

    # x_b = y_b x z_b
    xx = yy * nz - yz * ny
    xy = yz * nx - yx * nz
    xz = yx * ny - yy * nx

    pitch = math.atan2(-xz, math.hypot(yz, nz))
    roll = math.atan2(yz, nz)
    yaw = math.atan2(xy, xx)
    return (roll, pitch, yaw)


def sample_closed_route_6dof(
    waypoints: List[Pose6D], speed: float, elapsed: float
) -> Pose6D:
    """Sample a closed 6-DOF route at arc distance (elapsed * speed) mod L."""
    n = len(waypoints)
    segs = []
    total_len = 0.0
    for i in range(n):
        p0 = waypoints[i]
        p1 = waypoints[(i + 1) % n]
        dist = max(math.hypot(p1[0] - p0[0], p1[1] - p0[1]), 1e-4)
        segs.append((p0, p1, dist))
        total_len += dist

    eps = 1e-12
    s = (elapsed * speed) % total_len
    if s >= total_len - eps:
        s = 0.0
    for p0, p1, dist in segs:
        if s < dist - eps:
            t = max(0.0, s / dist)
            x = p0[0] + t * (p1[0] - p0[0])
            y = p0[1] + t * (p1[1] - p0[1])
            z = p0[2] + t * (p1[2] - p0[2])
            heading = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            # Interpolate surface normal between endpoints if z0/slope unchanged, or from crown side
            # When segment preserves normal side (same half-plane), align strictly to segment normal
            r0, pi0, _ = p0[3], p0[4], p0[5]
            if abs(r0) < 1e-9 and abs(pi0) < 1e-9 and abs(p1[3]) < 1e-9 and abs(p1[4]) < 1e-9:
                return (x, y, z, 0.0, 0.0, heading)
            # Reconstruct exact plane normal via p0's column 2 of rotation matrix, lerp & renormalize
            m0 = rpy_to_matrix(p0[3], p0[4], p0[5])
            m1 = rpy_to_matrix(p1[3], p1[4], p1[5])
            nx = (1.0 - t) * m0[0][2] + t * m1[0][2]
            ny = (1.0 - t) * m0[1][2] + t * m1[1][2]
            nz = (1.0 - t) * m0[2][2] + t * m1[2][2]
            roll, pitch, yaw = surface_aligned_rpy(heading, (nx, ny, nz))
            return (x, y, z, roll, pitch, yaw)
        s -= dist
    p = waypoints[0]
    heading = math.atan2(waypoints[1][1] - p[1], waypoints[1][0] - p[0])
    if abs(p[3]) < 1e-9 and abs(p[4]) < 1e-9 and abs(waypoints[1][3]) < 1e-9 and abs(waypoints[1][4]) < 1e-9:
        return (p[0], p[1], p[2], 0.0, 0.0, heading)
    m0 = rpy_to_matrix(p[3], p[4], p[5])
    roll, pitch, yaw = surface_aligned_rpy(heading, (m0[0][2], m0[1][2], m0[2][2]))
    return (p[0], p[1], p[2], roll, pitch, yaw)


def _build_legacy_scene() -> Dict[str, RobotRouteSpec]:
    out: Dict[str, RobotRouteSpec] = {}
    for code, team, number, (sx, sy, sz, syaw) in LEGACY_ROBOT_SPECS:
        model_name = f"rm_robot_{code}"
        target, wps3, speed = LEGACY_PATROL_ROUTES[model_name]
        wps6 = [(wx, wy, wz, 0.0, 0.0, 0.0) for wx, wy, wz in wps3]
        out[model_name] = RobotRouteSpec(
            code=code,
            model_name=model_name,
            team=team,
            number=number,
            target=target,
            spawn_pose=(sx, sy, sz, 0.0, 0.0, syaw),
            waypoints=wps6,
            speed_mps=speed,
            support_zone="legacy_mixed",
            notes="Original Stage A/B/C legacy scene",
        )
    return out


def _make_crowned_wps(xy_list: List[Tuple[float, float]], zone: str) -> List[Pose6D]:
    n = len(xy_list)
    out: List[Pose6D] = []
    for i, (x, y) in enumerate(xy_list):
        nx, ny = xy_list[(i + 1) % n]
        heading = math.atan2(ny - y, nx - x)
        z = surface_z_for_zone(y, zone)
        normal = surface_normal_for_crown(y)
        r, p, yaw = surface_aligned_rpy(heading, normal)
        out.append((x, y, z, r, p, yaw))
    return out


def _build_candidate_c2_scene() -> Dict[str, RobotRouteSpec]:
    # Clean planar half-plane routes strictly inside cad_0 or cad_8 with >=0.45m radial clearance
    # from platform edges, cad_69/70 mounds, cad_10 center structures, and y=0 crown fold.
    specs = [
        ("r1", "red", "1", "R1", "cad_0", [(-8.2, -2.6), (-5.2, -2.6), (-5.2, -1.7), (-8.2, -1.7)], 1.1,
         "Flat crowned cad_0 red south open lane (avoids cad_69 mound y in [-1.19,1.19] & y=0 crown ridge)"),
        ("b1", "blue", "1", "B1", "cad_0", [(8.2, 2.6), (5.2, 2.6), (5.2, 1.7), (8.2, 1.7)], 1.1,
         "Flat crowned cad_0 blue north open lane (mirrors R1, avoids cad_70 mound & y=0 ridge)"),
        ("r3", "red", "3", "R3", "cad_8", [(-2.3, 2.7), (-0.7, 2.7), (-0.7, 3.8), (-1.7, 3.6)], 1.2,
         "Elevated cad_8 northwest deck (removes solid cad_8 burial, cad_10 clash & edge overhang)"),
        ("b3", "blue", "3", "B3", "cad_8", [(2.3, -2.7), (0.7, -2.7), (0.7, -3.8), (1.7, -3.6)], 1.2,
         "Elevated cad_8 southeast deck (mirrors R3, removes solid cad_8 burial & edge overhang)"),
        ("r4", "red", "4", "R4", "cad_8", [(-2.4, -2.1), (-0.7, -2.6), (-0.7, -3.6), (-2.4, -3.1)], 1.0,
         "Elevated cad_8 southwest deck (crown-aligned roll/pitch eliminates hover delta)"),
        ("b4", "blue", "4", "B4", "cad_8", [(2.4, 2.1), (0.7, 2.6), (0.7, 3.6), (2.4, 3.1)], 1.0,
         "Elevated cad_8 northeast deck (mirrors R4 with crown-aligned roll/pitch)"),
    ]
    out: Dict[str, RobotRouteSpec] = {}
    for code, team, number, target, zone, xy_list, speed, notes in specs:
        model_name = f"rm_robot_{code}"
        wps = _make_crowned_wps(xy_list, zone)
        out[model_name] = RobotRouteSpec(
            code=code,
            model_name=model_name,
            team=team,
            number=number,
            target=target,
            spawn_pose=wps[0],  # Exact match to wp0 with outgoing heading and surface RPY
            waypoints=wps,
            speed_mps=speed,
            support_zone=zone,
            notes=notes,
        )
    return out


def _build_rules_2027_8car_scene() -> Dict[str, RobotRouteSpec]:
    """Build 8-car scene extending candidate_c2 with R7 and B7 sentries on flat crowned cad_0."""
    out = dict(_build_candidate_c2_scene())
    extra_specs = [
        (
            "r7",
            "red",
            "7",
            "R7",
            "cad_0",
            [(-8.2, 2.2), (-5.2, 2.2), (-5.2, 1.6), (-8.2, 1.6)],
            1.1,
            "Flat crowned cad_0 red north open lane for R7 sentry (avoids cad_69 mound & cad_21 skirt at y>=2.9)",
        ),
        (
            "b7",
            "blue",
            "7",
            "B7",
            "cad_0",
            [(8.2, -2.2), (5.2, -2.2), (5.2, -1.6), (8.2, -1.6)],
            1.1,
            "Flat crowned cad_0 blue south open lane for B7 sentry (avoids cad_70 mound & cad_22 skirt at y<=-2.9)",
        ),
    ]
    for code, team, number, target, zone, xy_list, speed, notes in extra_specs:
        model_name = f"rm_robot_{code}"
        wps = _make_crowned_wps(xy_list, zone)
        out[model_name] = RobotRouteSpec(
            code=code,
            model_name=model_name,
            team=team,
            number=number,
            target=target,
            spawn_pose=wps[0],
            waypoints=wps,
            speed_mps=speed,
            support_zone=zone,
            notes=notes,
        )
    return out


def _crowned_pose(x: float, y: float, yaw: float, zone: str) -> Pose6D:
    # Rotate the surface normal into the chosen yaw frame, then solve for
    # roll and pitch. Projecting the heading again would shift yaw at stops.
    _, ny, nz = surface_normal_for_crown(y)
    roll = -math.asin(ny * math.cos(yaw))
    pitch = math.atan2(ny * math.sin(yaw), nz)
    return x, y, surface_z_for_zone(y, zone), roll, pitch, math.remainder(yaw, 2 * math.pi)


def _build_match_scene() -> Dict[str, RobotRouteSpec]:
    """Scripted mid-game. Each row is (arrival s, departure s, x, y, heading deg).

    Opposing infantry share a lane but alternate incursions. The mirrored team
    uses a half-turn in world coordinates. Neither controller reads vision.
    """
    plays = {
        "1": ("cad_0", "Hero: approach, peek, relocate and pull back", [
            (0, 1.3, -9.6, -2.45, 8), (4.9, 6.8, -5.35, -2.18, 15),
            (8.1, 9.4, -5.26, -3.12, 4), (11.4, 12.1, -6.5, -2.05, 13),
            (14.7, 16.0, -8.65, -1.85, -5), (19.2, 20.6, -5.45, -2.36, 6),
            (22.1, 24.8, -5.72, -3.03, 18), (27.3, 29, -7.58, -2.06, 2),
        ]),
        "3": ("cad_8", "Infantry: first push across mid, strafe, then yield", [
            (0, .4, -2.45, 2.76, 0), (2.6, 3.3, -.28, 2.89, -18),
            (4.9, 6.1, .72, 3.04, -6), (7.5, 8.3, .64, 4.01, -32),
            (10.0, 10.5, -.75, 3.44, -8), (12.6, 14.8, -2.41, 2.8, 5),
            (16.1, 17.2, -2.09, 3.49, -16), (18.7, 22.7, -2.46, 2.76, 4),
            (24.4, 25.6, -2.05, 3.53, -22), (27.6, 28.8, -.86, 3.88, -9),
        ]),
        "4": ("cad_8", "Infantry: screen, counter-push and disengage", [
            (0, .9, -2.38, -2.04, 12), (2.6, 3.6, -1.89, -2.89, 24),
            (5.1, 8.1, -2.50, -2.11, -5), (9.7, 10.4, -2.12, -3.05, 18),
            (12.5, 13.0, -.64, -3.8, 27), (14.8, 16.6, .45, -3.10, 0),
            (18.0, 19.4, .1, -4.03, 18), (21.1, 22.4, .65, -3.04, 7),
            (24.8, 25.6, -1.22, -2.88, 20), (27.6, 29.6, -2.20, -3.14, 5),
        ]),
        "7": ("cad_0", "Sentry: cover home lane, intercept and recover", [
            (0, .3, -8.83, 1.85, -12), (2.5, 3.0, -6.73, 2.28, 1),
            (4.9, 5.6, -5.34, 1.88, -25), (7.3, 8.8, -5.8, 2.38, 4),
            (12, 13, -9.05, 1.76, -15), (14.6, 16.5, -9.83, 2.24, 2),
            (19, 20.3, -7.62, 1.92, -22), (22.8, 23.6, -5.5, 2.18, -4),
            (25.4, 26, -6.61, 1.82, -17), (28.1, 30.1, -8.42, 2.34, 5),
        ]),
    }
    specs = {}
    for side, sign in (("red", 1), ("blue", -1)):
        for number, (zone, notes, rows) in plays.items():
            code = side[0] + number
            model = "rm_robot_" + code
            wps, holds, legs = [], [], []
            for i, (arrival, departure, x, y, degrees) in enumerate(rows):
                yaw = math.radians(degrees) + (math.pi if sign < 0 else 0)
                wps.append(_crowned_pose(sign * x, sign * y, yaw, zone))
                holds.append(departure - arrival)
                legs.append((rows[i+1][0] if i+1 < len(rows) else 32.) - departure)
            # Stagger the teams. Keep the two high-ground pushes coordinated
            # across cycles, while home lanes operate on independent clocks.
            if side == "blue":
                if number == "1":
                    for i in (1, 3, 4, 6):
                        holds[i] += 1.
                elif number == "7":
                    holds[0] += 1.
                    holds[4] += 1.5
                elif number == "3":
                    holds[0] += .8
                    holds[6] -= .8
                elif number == "4":
                    holds[0] -= .5
                    holds[2] += .5
            peak = max(math.pi / 2 * math.dist(p[:2], wps[(i+1) % len(wps)][:2]) / legs[i]
                       for i, p in enumerate(wps))
            specs[model] = RobotRouteSpec(code, model, side, number, code.upper(), wps[0],
                                          wps, peak, zone, notes, tuple(legs), tuple(holds))
    return specs


def match_leg_pose(spec: RobotRouteSpec, index: int, fraction: float) -> Pose6D:
    """Spatial interpolation along a crowned lane, facing independently of travel."""
    a, b = spec.waypoints[index], spec.waypoints[(index + 1) % len(spec.waypoints)]
    x = a[0] + fraction * (b[0] - a[0])
    y = a[1] + fraction * (b[1] - a[1])
    yaw = a[5] + fraction * math.remainder(b[5] - a[5], 2 * math.pi)
    return _crowned_pose(x, y, yaw, spec.support_zone)


def sample_robot_pose(spec: RobotRouteSpec, elapsed: float) -> Pose6D:
    if not spec.leg_seconds:
        return sample_closed_route_6dof(spec.waypoints, spec.speed_mps, elapsed)
    phase = elapsed % (sum(spec.leg_seconds) + sum(spec.hold_seconds))
    for i, (hold, duration) in enumerate(zip(spec.hold_seconds, spec.leg_seconds)):
        if phase < hold:
            return spec.waypoints[i]
        phase -= hold
        if phase < duration:
            # Cosine easing stops at each cover point without snapping direction.
            return match_leg_pose(spec, i, .5 - .5 * math.cos(math.pi * phase / duration))
        phase -= duration
    return spec.spawn_pose


_CANONICAL_TARGET_RANK: Dict[str, Tuple[int, int, str]] = {
    "R1": (0, 1, "R1"),
    "R2": (0, 2, "R2"),
    "R3": (0, 3, "R3"),
    "R4": (0, 4, "R4"),
    "R5": (0, 5, "R5"),
    "R7": (0, 7, "R7"),
    "B1": (1, 1, "B1"),
    "B2": (1, 2, "B2"),
    "B3": (1, 3, "B3"),
    "B4": (1, 4, "B4"),
    "B5": (1, 5, "B5"),
    "B7": (1, 7, "B7"),
}


def scene_expected_models(specs: Dict[str, RobotRouteSpec]) -> Dict[str, str]:
    """Return ordered {gazebo_model_name: target_id} mapping for a scene spec dict."""
    return {
        model_name: spec.target
        for model_name, spec in sorted(
            specs.items(),
            key=lambda kv: _CANONICAL_TARGET_RANK.get(kv[1].target, (2, 999, kv[1].target)),
        )
    }


def scene_target_order(specs: Dict[str, RobotRouteSpec]) -> Tuple[str, ...]:
    """Return canonical ordered target tuple (Red then Blue) for a scene spec dict."""
    return tuple(scene_expected_models(specs).values())


BUILTIN_SCENES: Dict[str, Dict[str, RobotRouteSpec]] = {
    "legacy": _build_legacy_scene(),
    "match_2027": _build_match_scene(),
    "candidate_c2": _build_candidate_c2_scene(),
    "rules_2027_8car": _build_rules_2027_8car_scene(),
}


def get_scene(scene_name: str = "legacy", scene_file: Optional[Path | str] = None) -> Dict[str, RobotRouteSpec]:
    if scene_file is not None:
        return load_scene_json(Path(scene_file))
    if scene_name not in BUILTIN_SCENES:
        raise ValueError(f"Unknown scene {scene_name!r}; expected one of {sorted(BUILTIN_SCENES)}")
    return BUILTIN_SCENES[scene_name]


def scene_to_dict(scene_name: str, specs: Dict[str, RobotRouteSpec]) -> Dict[str, Any]:
    return {
        "schema": "uprising.radar.sim_scene.v1",
        "scene": scene_name,
        "robots": {
            model_name: {
                "code": s.code,
                "target": s.target,
                "team": s.team,
                "number": s.number,
                "support_zone": s.support_zone,
                "speed_mps": s.speed_mps,
                "spawn_pose": list(s.spawn_pose),
                "waypoints": [list(wp) for wp in s.waypoints],
                "notes": s.notes,
                **({"hold_seconds": list(s.hold_seconds), "leg_seconds": list(s.leg_seconds)}
                   if s.leg_seconds else {}),
            }
            for model_name, s in specs.items()
        },
    }


def save_scene_json(path: Path, scene_name: str, specs: Dict[str, RobotRouteSpec]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scene_to_dict(scene_name, specs), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_scene_json(path: Path) -> Dict[str, RobotRouteSpec]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, RobotRouteSpec] = {}
    for model_name, r in data["robots"].items():
        sp = tuple(float(v) for v in r["spawn_pose"])
        wps = [tuple(float(v) for v in wp) for wp in r["waypoints"]]
        out[model_name] = RobotRouteSpec(
            code=str(r["code"]),
            model_name=model_name,
            team=str(r["team"]),
            number=str(r["number"]),
            target=str(r["target"]),
            spawn_pose=sp,  # type: ignore[arg-type]
            waypoints=wps,  # type: ignore[arg-type]
            speed_mps=float(r["speed_mps"]),
            support_zone=str(r.get("support_zone", "custom")),
            notes=str(r.get("notes", "")),
            leg_seconds=tuple(map(float, r.get("leg_seconds", ()))),
            hold_seconds=tuple(map(float, r.get("hold_seconds", ()))),
        )
    return out
