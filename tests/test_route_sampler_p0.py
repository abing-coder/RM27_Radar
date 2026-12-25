from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Tuple

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "sim" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import sim_scenes  # noqa: E402


Pose6D = Tuple[float, float, float, float, float, float]


def _independent_cum_lengths(wps: List[Pose6D]) -> Tuple[List[float], List[float]]:
    seg_lens: List[float] = []
    cum_ends: List[float] = []
    acc = 0.0
    n = len(wps)
    for i in range(n):
        a = wps[i]
        b = wps[(i + 1) % n]
        d = max(math.hypot(b[0] - a[0], b[1] - a[1]), 1e-4)
        seg_lens.append(d)
        acc += d
        cum_ends.append(acc)
    return seg_lens, cum_ends


def _independent_sample(wps: List[Pose6D], speed: float, elapsed: float) -> Tuple[float, float, float, float, Tuple[float, float, float]]:
    """Return independent (x, y, z, outgoing_heading, normal_xyz) using cumulative arc length."""
    seg_lens, cum_ends = _independent_cum_lengths(wps)
    total = cum_ends[-1]
    s = (elapsed * speed) % total
    n = len(wps)
    seg_idx = n - 1
    seg_start = 0.0
    for i, end in enumerate(cum_ends):
        if s < end:
            seg_idx = i
            seg_start = 0.0 if i == 0 else cum_ends[i - 1]
            break
    dist = seg_lens[seg_idx]
    t = (s - seg_start) / dist
    p0 = wps[seg_idx]
    p1 = wps[(seg_idx + 1) % n]
    x = p0[0] + t * (p1[0] - p0[0])
    y = p0[1] + t * (p1[1] - p0[1])
    z = p0[2] + t * (p1[2] - p0[2])
    heading = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    m0 = sim_scenes.rpy_to_matrix(p0[3], p0[4], p0[5])
    m1 = sim_scenes.rpy_to_matrix(p1[3], p1[4], p1[5])
    nx = (1.0 - t) * m0[0][2] + t * m1[0][2]
    ny = (1.0 - t) * m0[1][2] + t * m1[1][2]
    nz = (1.0 - t) * m0[2][2] + t * m1[2][2]
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    return x, y, z, heading, (nx / norm, ny / norm, nz / norm)


def _angle_diff(a: float, b: float) -> float:
    return (a - b + math.pi) % (2.0 * math.pi) - math.pi


def _inline_crowned_8car_fixture() -> dict[str, sim_scenes.RobotRouteSpec]:
    def make_loop(xys: list[tuple[float, float]], zone: str) -> list[Pose6D]:
        wps: list[Pose6D] = []
        n = len(xys)
        for i in range(n):
            x, y = xys[i]
            nx, ny = xys[(i + 1) % n]
            yaw = math.atan2(ny - y, nx - x)
            r, p, yy = sim_scenes.surface_aligned_rpy(yaw, sim_scenes.surface_normal_for_crown(y))
            wps.append((x, y, sim_scenes.surface_z_for_zone(y, zone), r, p, yy))
        return wps

    defs = {
        "R1": ("cad_0", 1.1, [(-8.2, -2.6), (-5.2, -2.6), (-5.2, -1.6), (-8.2, -1.6)]),
        "R3": ("cad_8", 1.2, [(-2.6, 2.2), (-0.8, 2.2), (-0.8, 3.2), (-2.6, 3.2)]),
        "R4": ("cad_8", 1.2, [(-2.6, -3.2), (-0.8, -3.2), (-0.8, -2.2), (-2.6, -2.2)]),
        "R7": ("cad_0", 1.0, [(-9.0, 1.5), (-6.0, 1.5), (-6.0, 2.5), (-9.0, 2.5)]),
        "B1": ("cad_0", 1.1, [(8.2, 2.6), (5.2, 2.6), (5.2, 1.6), (8.2, 1.6)]),
        "B3": ("cad_8", 1.2, [(2.6, -2.2), (0.8, -2.2), (0.8, -3.2), (2.6, -3.2)]),
        "B4": ("cad_8", 1.2, [(2.6, 3.2), (0.8, 3.2), (0.8, 2.2), (2.6, 2.2)]),
        "B7": ("cad_0", 1.0, [(9.0, -1.5), (6.0, -1.5), (6.0, -2.5), (9.0, -2.5)]),
    }
    specs = {}
    for tgt, (zone, speed, xys) in defs.items():
        wps = make_loop(xys, zone)
        specs[tgt] = sim_scenes.RobotRouteSpec(
            tgt.lower(), f"rm_robot_{tgt.lower()}", "red" if tgt[0] == "R" else "blue", tgt[1], tgt, wps[0], wps, speed, zone
        )
    return specs


def test_p0_r1_hand_computed_3s_point() -> None:
    specs = _inline_crowned_8car_fixture()
    r1 = specs["R1"]
    # Hand calculation: R1 spawns at (-8.2, -2.6), wp1=(-5.2, -2.6) (+3.0m along +X), wp2=(-5.2, -1.6) (+Y).
    # speed = 1.1 m/s => t=3.0s travels 3.3 m => 0.3 m past wp1 along +Y => (-5.2, -2.3).
    got = sim_scenes.sample_closed_route_6dof(r1.waypoints, r1.speed_mps, 3.0)
    assert math.isclose(got[0], -5.2, abs_tol=1e-6), f"expected x=-5.2, got {got}"
    assert math.isclose(got[1], -2.3, abs_tol=1e-6), f"expected y=-2.3, got {got}"


def test_p0_all_8car_32_segment_midpoints_and_normals() -> None:
    specs = _inline_crowned_8car_fixture()
    assert len(specs) == 8
    mismatches = []
    for name, spec in specs.items():
        seg_lens, cum_ends = _independent_cum_lengths(spec.waypoints)
        for i, end in enumerate(cum_ends):
            start = 0.0 if i == 0 else cum_ends[i - 1]
            t = (start + 0.5 * seg_lens[i]) / spec.speed_mps
            ex, ey, ez, eh, en = _independent_sample(spec.waypoints, spec.speed_mps, t)
            got = sim_scenes.sample_closed_route_6dof(spec.waypoints, spec.speed_mps, t)
            pos_err = math.sqrt((got[0] - ex) ** 2 + (got[1] - ey) ** 2 + (got[2] - ez) ** 2)
            if pos_err > 1e-6:
                mismatches.append((name, i + 1, (ex, ey, ez), got[:3], pos_err))
            else:
                mat = sim_scenes.rpy_to_matrix(got[3], got[4], got[5])
                dot_n = mat[0][2] * en[0] + mat[1][2] * en[1] + mat[2][2] * en[2]
                assert dot_n > 1.0 - 1e-9, f"{name} seg {i+1} normal mismatch dot={dot_n}"
                fx, fy = math.cos(eh), math.sin(eh)
                assert mat[0][0] * fx + mat[1][0] * fy > 0.999, f"{name} seg {i+1} heading mismatch"
    assert not mismatches, f"{len(mismatches)}/32 midpoints wrong: {mismatches[:6]}"


@pytest.mark.parametrize("scene_name", ["inline_8car", "match_2027"])
def test_p0_scene_continuity_corners_wrap_and_periodicity(scene_name: str) -> None:
    specs = _inline_crowned_8car_fixture() if scene_name == "inline_8car" else sim_scenes.get_scene(scene_name)
    eps_s = 1e-4
    for model_name, spec in specs.items():
        seg_lens, cum_ends = _independent_cum_lengths(spec.waypoints)
        total = cum_ends[-1]
        period = total / spec.speed_mps

        # 1. Before, exact vertex, and after every corner (outgoing heading convention at exact vertex)
        n = len(spec.waypoints)
        for i in range(n):
            s_vert = 0.0 if i == 0 else cum_ends[i - 1]
            p_vert = spec.waypoints[i]
            p_next = spec.waypoints[(i + 1) % n]
            out_heading = math.atan2(p_next[1] - p_vert[1], p_next[0] - p_vert[0])

            got_at = sim_scenes.sample_closed_route_6dof(spec.waypoints, spec.speed_mps, s_vert / spec.speed_mps)
            assert math.dist(got_at[:3], p_vert[:3]) < 1e-6, f"{scene_name}/{model_name} vertex {i} pos mismatch"
            assert abs(_angle_diff(got_at[5], out_heading)) < 1e-3, (
                f"{scene_name}/{model_name} vertex {i} heading expected outgoing {out_heading}, got {got_at[5]}"
            )

            s_before = (s_vert - eps_s) % total
            s_after = (s_vert + eps_s) % total
            got_b = sim_scenes.sample_closed_route_6dof(spec.waypoints, spec.speed_mps, s_before / spec.speed_mps)
            got_a = sim_scenes.sample_closed_route_6dof(spec.waypoints, spec.speed_mps, s_after / spec.speed_mps)
            assert math.dist(got_b[:3], p_vert[:3]) < 5e-4
            assert math.dist(got_a[:3], p_vert[:3]) < 5e-4

        # 2. Periodic repetition (t, t+T, t+2T)
        for frac in (0.13, 0.37, 0.61, 0.89):
            t0 = frac * period
            g0 = sim_scenes.sample_closed_route_6dof(spec.waypoints, spec.speed_mps, t0)
            g1 = sim_scenes.sample_closed_route_6dof(spec.waypoints, spec.speed_mps, t0 + period)
            g2 = sim_scenes.sample_closed_route_6dof(spec.waypoints, spec.speed_mps, t0 + 2.0 * period)
            assert math.dist(g0[:3], g1[:3]) < 1e-6
            assert math.dist(g0[:3], g2[:3]) < 1e-6

        # 3. Fine time-step continuity & planar step bound (<= speed * dt + tol)
        dt = 0.05
        steps = int(math.ceil((2.0 * period) / dt))
        prev = sim_scenes.sample_closed_route_6dof(spec.waypoints, spec.speed_mps, 0.0)
        for k in range(1, steps + 1):
            cur = sim_scenes.sample_closed_route_6dof(spec.waypoints, spec.speed_mps, k * dt)
            dxy = math.hypot(cur[0] - prev[0], cur[1] - prev[1])
            assert dxy <= spec.speed_mps * dt + 1e-6, (
                f"{scene_name}/{model_name} jump at t={k*dt:.2f}s: dxy={dxy:.4f} > {spec.speed_mps*dt:.4f}"
            )
            assert math.dist(cur[:3], prev[:3]) <= spec.speed_mps * dt + 0.05
            prev = cur


def test_p0_custom_unequal_route_later_segment_longer_than_first() -> None:
    # Edge 0: length 1.0 (+X), Edge 1: length 5.0 (+Y), Edge 2: length 2.0 (-X), Edge 3: diagonal return
    wps: List[Pose6D] = [
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (1.0, 5.0, 0.0, 0.0, 0.0, 0.0),
        (-1.0, 5.0, 0.0, 0.0, 0.0, 0.0),
    ]
    speed = 1.0
    # t=3.5s => s=3.5 => 2.5m along Edge 1 => (1.0, 2.5) heading +pi/2
    g1 = sim_scenes.sample_closed_route_6dof(wps, speed, 3.5)
    assert math.isclose(g1[0], 1.0, abs_tol=1e-6)
    assert math.isclose(g1[1], 2.5, abs_tol=1e-6)
    assert abs(_angle_diff(g1[5], math.pi / 2.0)) < 1e-6
    # t=7.0s => s=7.0 => 1.0m along Edge 2 => (0.0, 5.0) heading pi
    g2 = sim_scenes.sample_closed_route_6dof(wps, speed, 7.0)
    assert math.isclose(g2[0], 0.0, abs_tol=1e-6)
    assert math.isclose(g2[1], 5.0, abs_tol=1e-6)
    assert abs(_angle_diff(g2[5], math.pi)) < 1e-6
    # Last segment midpoint returning to (0,0)
    last_len = math.hypot(1.0, 5.0)
    t_last_mid = (1.0 + 5.0 + 2.0 + 0.5 * last_len) / speed
    g3 = sim_scenes.sample_closed_route_6dof(wps, speed, t_last_mid)
    assert math.isclose(g3[0], -0.5, abs_tol=1e-6)
    assert math.isclose(g3[1], 2.5, abs_tol=1e-6)
