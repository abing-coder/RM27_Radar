#!/usr/bin/env python3
"""RMUC 2027 3D Ray-Mesh Projection vs 2-Layer Homography & Local Planes Benchmark (E2).

Implements and benchmarks three geometry projectors strictly on official RMUC 2027
assets (NEVER 2025 PLYs or GT leaked to runtime vision):
  * G0: 2-layer homography (arrays_sim_{blue,red}.npy + assets/maps/2027/map_mask27.png)
  * G1: 2027 partitioned local terrain planes (crowned cad_0 / cad_8 + CAD ramp planes)
  * G2: Open3D RaycastingScene 3D ray-triangle intersection over rmuc2027_official STLs
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import tracemalloc
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_field_terrain as aft  # noqa: E402
import generate_sim_assets as gsa  # noqa: E402
import sim_scenes  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]
MASK_2027_PATH = REPO_ROOT / "assets" / "maps" / "2027" / "map_mask27.png"
DEFAULT_OUTPUT_DIR = Path(
    "/home/abing/.gemini/antigravity/brain/e5bdb089-7557-4fba-a15c-fe723cc02851/scratch/stage_e2_logs"
)
E1A_ROOT = Path(
    "/home/abing/.gemini/antigravity/brain/e5bdb089-7557-4fba-a15c-fe723cc02851/scratch/stage_e1a_logs"
)


@dataclass(frozen=True)
class ProjectionResult:
    ok: bool
    referee_xy_cm: Optional[Tuple[float, float]]
    world_xyz_m: Optional[Tuple[float, float, float]]
    surface_type: str
    invalid_reason: str
    clamped: bool = False


@dataclass
class PinholeCameraModel:
    side: str
    width: int
    height: int
    K: np.ndarray
    R_ow: np.ndarray  # world -> optical rotation (3x3)
    t_ow: np.ndarray  # world -> optical translation (3,)
    dist_coeffs: np.ndarray

    @property
    def R_wo(self) -> np.ndarray:
        return self.R_ow.T

    @property
    def origin_world(self) -> np.ndarray:
        return -self.R_ow.T @ self.t_ow

    @classmethod
    def from_gazebo_side(
        cls,
        side: str,
        *,
        cx: float = gsa.CAM_WIDTH / 2.0,
        cy: float = gsa.CAM_HEIGHT / 2.0,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> "PinholeCameraModel":
        side_u = side.upper()
        key = "blue" if side_u == "B" else "red"
        pose = gsa.CAMERA_POSES[key]
        cam_x, cam_y, cam_z, roll, pitch, yaw = pose
        fx = (gsa.CAM_WIDTH / 2.0) / math.tan(gsa.CAM_HFOV / 2.0)
        K = np.array([[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        r_wc = aft.rpy_to_matrix(roll, pitch, yaw)
        r_opt_cam = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        r_ow = r_opt_cam @ r_wc.T
        t_ow = -r_ow @ np.array([cam_x, cam_y, cam_z], dtype=np.float64)
        dc = np.zeros(5, dtype=np.float64) if dist_coeffs is None else np.array(dist_coeffs, dtype=np.float64)
        return cls(side=side_u, width=gsa.CAM_WIDTH, height=gsa.CAM_HEIGHT, K=K, R_ow=r_ow, t_ow=t_ow, dist_coeffs=dc)

    @classmethod
    def from_pnp(
        cls,
        side: str,
        K: np.ndarray,
        rvec: np.ndarray,
        tvec: np.ndarray,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> "PinholeCameraModel":
        r_ow, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64))
        t_ow = np.asarray(tvec, dtype=np.float64).reshape(3)
        dc = np.zeros(5, dtype=np.float64) if dist_coeffs is None else np.array(dist_coeffs, dtype=np.float64)
        return cls(
            side=side.upper(),
            width=gsa.CAM_WIDTH,
            height=gsa.CAM_HEIGHT,
            K=np.asarray(K, dtype=np.float64),
            R_ow=r_ow,
            t_ow=t_ow,
            dist_coeffs=dc,
        )

    def project_world(self, wx: float, wy: float, wz: float) -> Optional[Tuple[float, float]]:
        p_o = self.R_ow @ np.array([wx, wy, wz], dtype=np.float64) + self.t_ow
        if p_o[2] <= 0.1:
            return None
        if np.any(self.dist_coeffs != 0):
            pts, _ = cv2.projectPoints(
                np.array([[wx, wy, wz]], dtype=np.float64),
                cv2.Rodrigues(self.R_ow)[0],
                self.t_ow.reshape(3, 1),
                self.K,
                self.dist_coeffs,
            )
            u, v = float(pts[0, 0, 0]), float(pts[0, 0, 1])
        else:
            uv = self.K @ p_o
            u, v = float(uv[0] / uv[2]), float(uv[1] / uv[2])
        if u < 0.0 or u >= float(self.width) or v < 0.0 or v >= float(self.height):
            return None
        return (u, v)

    def pixel_to_world_ray(self, u: float, v: float) -> Tuple[np.ndarray, np.ndarray]:
        if np.any(self.dist_coeffs != 0):
            und = cv2.undistortPoints(
                np.array([[[u, v]]], dtype=np.float64),
                self.K,
                self.dist_coeffs,
                P=self.K,
            )
            u_c, v_c = float(und[0, 0, 0]), float(und[0, 0, 1])
        else:
            u_c, v_c = float(u), float(v)
        p_hom = np.array([u_c, v_c, 1.0], dtype=np.float64)
        cam_dir = np.linalg.inv(self.K) @ p_hom
        world_dir = self.R_wo @ cam_dir
        world_dir = world_dir / max(float(np.linalg.norm(world_dir)), 1e-12)
        return self.origin_world, world_dir


def world_xy_to_referee_cm(wx: float, wy: float) -> Tuple[float, float]:
    return ((wx + 14.0) * 100.0, (wy + 7.5) * 100.0)


def referee_cm_to_world_xy(rx_cm: float, ry_cm: float) -> Tuple[float, float]:
    return (rx_cm / 100.0 - 14.0, ry_cm / 100.0 - 7.5)


def vertical_map_to_referee_cm(mx: float, my: float, side: str) -> Tuple[float, float]:
    if side.upper() == "B":
        return (my, mx)
    return (2800.0 - my, 1500.0 - mx)


class Homography2LayerProjector:
    """G0: Exact 2-layer homography + map_mask27 matching C++ FieldProjector."""

    name = "G0_homography_2layer"

    def __init__(
        self,
        side: str,
        *,
        h_pair: Optional[np.ndarray] = None,
        mask_img: Optional[np.ndarray] = None,
    ) -> None:
        self.side = side.upper()
        if h_pair is None:
            calib_name = "arrays_sim_blue.npy" if self.side == "B" else "arrays_sim_red.npy"
            h_pair = np.load(REPO_ROOT / "sim" / "calibration" / calib_name)
        self.H_ground = np.asarray(h_pair[0], dtype=np.float64)
        self.H_elevated = np.asarray(h_pair[1], dtype=np.float64)
        if mask_img is None:
            mask_img = cv2.imread(str(MASK_2027_PATH), cv2.IMREAD_COLOR)
            if mask_img is None:
                raise FileNotFoundError(f"Failed to load mask image: {MASK_2027_PATH}")
        self.mask_img = mask_img
        self.mask_h, self.mask_w = self.mask_img.shape[:2]

    @staticmethod
    def _apply_h(H: np.ndarray, u: float, v: float) -> Optional[Tuple[float, float]]:
        vec = H @ np.array([u, v, 1.0], dtype=np.float64)
        if abs(vec[2]) < 1e-12:
            return None
        return (float(vec[0] / vec[2]), float(vec[1] / vec[2]))

    def project(self, u: float, v: float, *, allow_oob_raw: bool = True) -> ProjectionResult:
        g_pt = self._apply_h(self.H_ground, u, v)
        if g_pt is None:
            return ProjectionResult(False, None, None, "void", "homography_singular")
        gx, gy = g_pt
        ix = min(max(int(gx), 0), self.mask_w - 1)
        iy = min(max(int(gy), 0), self.mask_h - 1)
        bgr = self.mask_img[iy, ix]
        is_ground = (int(bgr[0]) == 0 and int(bgr[1]) == 0 and int(bgr[2]) == 0)

        if is_ground:
            mx, my = gx, gy
            surface = "ground"
            z_nom = 0.0
        else:
            e_pt = self._apply_h(self.H_elevated, u, v)
            if e_pt is None:
                return ProjectionResult(False, None, None, "void", "homography_singular")
            mx, my = e_pt
            surface = "elevated"
            z_nom = 0.30

        clamped = (mx < 0.0 or mx > float(self.mask_w - 1) or my < 0.0 or my > float(self.mask_h - 1))
        if not allow_oob_raw and clamped:
            return ProjectionResult(False, None, None, "out_of_map", "out_of_map", clamped=True)
        cx_m = min(max(mx, 0.0), float(self.mask_w - 1))
        cy_m = min(max(my, 0.0), float(self.mask_h - 1))
        rx, ry = vertical_map_to_referee_cm(cx_m, cy_m, self.side)
        wx, wy = referee_cm_to_world_xy(rx, ry)
        return ProjectionResult(True, (rx, ry), (wx, wy, z_nom), surface, "", clamped=clamped)


@dataclass
class LocalPlanePatch:
    name: str
    surface_type: str
    origin: np.ndarray
    normal: np.ndarray
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    use_elevated_mask: Optional[bool] = None


class LocalTerrainPlanesProjector:
    """G1: 2027 terrain-partitioned local planes (crowned cad_0 / cad_8 + CAD ramp patches)."""

    name = "G1_local_planes"

    def __init__(
        self,
        cam: PinholeCameraModel,
        audit: Optional[aft.FieldCollisionAudit] = None,
        mask_img: Optional[np.ndarray] = None,
    ) -> None:
        self.cam = cam
        self.side = cam.side
        if mask_img is None:
            mask_img = cv2.imread(str(MASK_2027_PATH), cv2.IMREAD_COLOR)
        self.mask_img = mask_img
        self.patches = self._build_patches(audit)

    @staticmethod
    def _build_patches(audit: Optional[aft.FieldCollisionAudit]) -> List[LocalPlanePatch]:
        patches: List[LocalPlanePatch] = []
        s = math.sin(sim_scenes.CROWN_SLOPE_RAD)
        c = math.cos(sim_scenes.CROWN_SLOPE_RAD)
        # Central elevated cad_8 roof (~|x|<=3.7, |y|<=4.3, crowned away from y=0)
        patches.append(
            LocalPlanePatch(
                name="cad_8_north",
                surface_type="elevated",
                origin=np.array([0.0, 0.0, sim_scenes.ELEVATED_Z0_M]),
                normal=np.array([0.0, s, c]),
                xmin=-4.0,
                xmax=4.0,
                ymin=0.0,
                ymax=5.5,
                use_elevated_mask=True,
            )
        )
        patches.append(
            LocalPlanePatch(
                name="cad_8_south",
                surface_type="elevated",
                origin=np.array([0.0, 0.0, sim_scenes.ELEVATED_Z0_M]),
                normal=np.array([0.0, -s, c]),
                xmin=-4.0,
                xmax=4.0,
                ymin=-5.5,
                ymax=0.0,
                use_elevated_mask=True,
            )
        )
        # Crowned cad_0 ground
        patches.append(
            LocalPlanePatch(
                name="cad_0_north",
                surface_type="ground",
                origin=np.array([0.0, 0.0, sim_scenes.GROUND_Z0_M]),
                normal=np.array([0.0, s, c]),
                xmin=-14.0,
                xmax=14.0,
                ymin=0.0,
                ymax=7.5,
                use_elevated_mask=False,
            )
        )
        patches.append(
            LocalPlanePatch(
                name="cad_0_south",
                surface_type="ground",
                origin=np.array([0.0, 0.0, sim_scenes.GROUND_Z0_M]),
                normal=np.array([0.0, -s, c]),
                xmin=-14.0,
                xmax=14.0,
                ymin=-7.5,
                ymax=0.0,
                use_elevated_mask=False,
            )
        )

        # Fit planar patches from actual CAD ramp triangles (5 deg < slope <= 25 deg, z > 0.02)
        if audit is not None:
            for entry in audit.meshes:
                tris = entry["tris"]
                v0, v1, v2 = tris[:, 0, :], tris[:, 1, :], tris[:, 2, :]
                cross = np.cross(v1 - v0, v2 - v0)
                norms = np.linalg.norm(cross, axis=1)
                good = norms > 1e-12
                if not np.any(good):
                    continue
                unit_n = cross[good] / norms[good, None]
                centroids = tris[good].mean(axis=1)
                ramp_mask = (
                    (unit_n[:, 2] > math.cos(math.radians(25.0)))
                    & (unit_n[:, 2] < math.cos(math.radians(5.0)))
                    & (centroids[:, 2] > 0.02)
                    & (centroids[:, 2] < 0.35)
                )
                if np.sum(ramp_mask) < 2:
                    continue
                # Split by quadrant signs (x, y) to keep opposing left/right ramps separate
                rc = centroids[ramp_mask]
                rn = unit_n[ramp_mask]
                rt = tris[good][ramp_mask]
                for sx in (-1, 1):
                    for sy in (-1, 1):
                        qmask = ((rc[:, 0] >= 0) == (sx > 0)) & ((rc[:, 1] >= 0) == (sy > 0))
                        if np.sum(qmask) < 2:
                            continue
                        q_tris = rt[qmask]
                        pts = q_tris.reshape(-1, 3)
                        mean_p = pts.mean(axis=0)
                        mean_n = rn[qmask].mean(axis=0)
                        mean_n = mean_n / max(float(np.linalg.norm(mean_n)), 1e-12)
                        patches.append(
                            LocalPlanePatch(
                                name=f"{entry['mesh']}_q{sx}_{sy}",
                                surface_type="ramp",
                                origin=mean_p,
                                normal=mean_n,
                                xmin=float(pts[:, 0].min()) - 0.15,
                                xmax=float(pts[:, 0].max()) + 0.15,
                                ymin=float(pts[:, 1].min()) - 0.15,
                                ymax=float(pts[:, 1].max()) + 0.15,
                            )
                        )
        return patches

    def _is_mask_elevated(self, wx: float, wy: float) -> Optional[bool]:
        if self.mask_img is None:
            return None
        rx, ry = world_xy_to_referee_cm(wx, wy)
        if self.side == "B":
            mx, my = ry, rx
        else:
            mx, my = 1500.0 - ry, 2800.0 - rx
        ix = min(max(int(round(mx)), 0), self.mask_img.shape[1] - 1)
        iy = min(max(int(round(my)), 0), self.mask_img.shape[0] - 1)
        bgr = self.mask_img[iy, ix]
        return not (int(bgr[0]) == 0 and int(bgr[1]) == 0 and int(bgr[2]) == 0)

    def project(self, u: float, v: float) -> ProjectionResult:
        origin, ray_dir = self.cam.pixel_to_world_ray(u, v)
        best_t = float("inf")
        best_hit: Optional[np.ndarray] = None
        best_surface = "void"

        for p in self.patches:
            denom = float(np.dot(ray_dir, p.normal))
            if abs(denom) < 1e-6 or denom > 0.0:
                continue
            t = float(np.dot(p.origin - origin, p.normal) / denom)
            if t <= 0.1:
                continue
            hit = origin + t * ray_dir
            hx, hy = float(hit[0]), float(hit[1])
            if not (p.xmin <= hx <= p.xmax and p.ymin <= hy <= p.ymax):
                continue
            if p.use_elevated_mask is not None:
                elev = self._is_mask_elevated(hx, hy)
                if elev is not None and elev != p.use_elevated_mask:
                    continue
            if t < best_t:
                best_t = t
                best_hit = hit
                best_surface = p.surface_type

        if best_hit is None:
            return ProjectionResult(False, None, None, "void", "no_hit")
        hx, hy, hz = float(best_hit[0]), float(best_hit[1]), float(best_hit[2])
        rx, ry = world_xy_to_referee_cm(hx, hy)
        if rx < 0.0 or rx > 2800.0 or ry < 0.0 or ry > 1500.0:
            return ProjectionResult(False, None, (hx, hy, hz), "out_of_map", "out_of_map")
        return ProjectionResult(True, (rx, ry), (hx, hy, hz), best_surface, "")


class RayMeshOpen3DProjector:
    """G2: Camera ray intersection with official RMUC 2027 3D CAD collision mesh."""

    name = "G2_open3d_raycast"

    def __init__(
        self,
        cam: PinholeCameraModel,
        scene_bundle: Tuple[Any, np.ndarray, Dict[str, Any]],
        *,
        max_drivable_slope_deg: float = aft.MAX_DRIVABLE_SLOPE_DEG,
    ) -> None:
        self.cam = cam
        self.scene, self.tri_normals, self.mesh_stats = scene_bundle
        self.max_drivable_slope_deg = float(max_drivable_slope_deg)

    @staticmethod
    def build_scene_from_audit(audit: aft.FieldCollisionAudit) -> Tuple[Any, np.ndarray, Dict[str, Any]]:
        import open3d as o3d

        tracemalloc.start()
        t0 = time.perf_counter()
        all_tris = np.concatenate([m["tris"] for m in audit.meshes], axis=0)
        all_nz = np.concatenate([m["nz"] for m in audit.meshes], axis=0)
        v0, v1, v2 = all_tris[:, 0, :], all_tris[:, 1, :], all_tris[:, 2, :]
        cross = np.cross(v1 - v0, v2 - v0)
        norms = np.linalg.norm(cross, axis=1)
        valid = norms > 1e-12
        all_tris = all_tris[valid]
        tri_normals = cross[valid] / norms[valid, None]
        # Keep sign consistent with audit nz
        tri_normals[all_nz[valid] * tri_normals[:, 2] < 0] *= -1.0

        n_tri = int(all_tris.shape[0])
        verts = all_tris.reshape(-1, 3).astype(np.float32)
        indices = np.arange(n_tri * 3, dtype=np.uint32).reshape(n_tri, 3)

        tmesh = o3d.t.geometry.TriangleMesh(
            o3d.core.Tensor(verts, dtype=o3d.core.Dtype.Float32),
            o3d.core.Tensor(indices, dtype=o3d.core.Dtype.UInt32),
        )
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(tmesh)
        build_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        array_bytes = verts.nbytes + indices.nbytes + tri_normals.nbytes
        stats = {
            "mesh_parts": len(audit.meshes),
            "triangle_count": n_tri,
            "array_memory_mb": round(array_bytes / (1024.0 * 1024.0), 3),
            "python_peak_alloc_mb": round(peak_bytes / (1024.0 * 1024.0), 3),
            "bvh_build_ms": round(build_ms, 2),
        }
        return scene, tri_normals, stats

    def project(self, u: float, v: float) -> ProjectionResult:
        import open3d as o3d

        origin, ray_dir = self.cam.pixel_to_world_ray(u, v)
        ray = o3d.core.Tensor(
            [[origin[0], origin[1], origin[2], ray_dir[0], ray_dir[1], ray_dir[2]]],
            dtype=o3d.core.Dtype.Float32,
        )
        res = self.scene.cast_rays(ray)
        t_hit = float(res["t_hit"].numpy()[0])
        prim_id = int(res["primitive_ids"].numpy()[0])
        if not math.isfinite(t_hit) or t_hit <= 0.1 or prim_id < 0 or prim_id >= len(self.tri_normals):
            return ProjectionResult(False, None, None, "void", "no_hit")

        hit = origin + t_hit * ray_dir
        hx, hy, hz = float(hit[0]), float(hit[1]), float(hit[2])
        rx, ry = world_xy_to_referee_cm(hx, hy)
        if rx < 0.0 or rx > 2800.0 or ry < 0.0 or ry > 1500.0:
            return ProjectionResult(False, None, (hx, hy, hz), "out_of_map", "out_of_map")

        nz = float(self.tri_normals[prim_id, 2])
        slope_deg = math.degrees(math.acos(min(1.0, abs(nz))))
        if nz <= 0.0 or slope_deg > self.max_drivable_slope_deg:
            return ProjectionResult(
                False, None, (hx, hy, hz), "steep_wall_or_obstacle", "steep_wall_or_obstacle"
            )

        surf = aft.classify_surface_z(hz, slope_deg)
        if surf == "ground_0m":
            surf = "ground"
        elif surf in ("high_30cm", "mid_20cm"):
            surf = "elevated"
        return ProjectionResult(True, (rx, ry), (hx, hy, hz), surf, "")


def _classify_zone(wx: float, wy: float, wz: float, surface_str: str, cam_x: float) -> List[str]:
    zones: List[str] = ["overall"]
    if surface_str == "ramp":
        zones.append("ramp")
    elif surface_str in ("elevated", "high_30cm", "mid_20cm"):
        zones.append("elevated")
    else:
        zones.append("ground")

    # Near / far relative to camera distance along field X
    dist_m = math.hypot(wx - cam_x, wy)
    if dist_m <= 11.0:
        zones.append("near")
    elif dist_m >= 18.0:
        zones.append("far")

    # Edge points near elevated highland drop-off (|x| ~ 2.9..3.8, |y| ~ 3.5..4.6) or arena sidelines (|y| >= 5.5)
    if (2.9 <= abs(wx) <= 4.1 and abs(wy) <= 4.8) or abs(wy) >= 5.5 or abs(wx) >= 10.5:
        zones.append("edge")
    return zones


def _summarize_errors(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_zone_err: Dict[str, List[float]] = {}
    by_zone_total: Counter[str] = Counter()
    by_zone_invalid: Counter[str] = Counter()
    invalid_reasons: Counter[str] = Counter()

    for it in items:
        for z in it["zones"]:
            by_zone_total[z] += 1
            if not it["ok"]:
                by_zone_invalid[z] += 1
            else:
                by_zone_err.setdefault(z, []).append(float(it["err_cm"]))
        if not it["ok"]:
            invalid_reasons[str(it["invalid_reason"])] += 1

    out_zones: Dict[str, Any] = {}
    for z in ("overall", "ground", "elevated", "ramp", "edge", "near", "far"):
        tot = by_zone_total.get(z, 0)
        if tot == 0:
            continue
        errs = sorted(by_zone_err.get(z, []))
        inv = by_zone_invalid.get(z, 0)
        if errs:
            p50 = float(np.percentile(errs, 50))
            p95 = float(np.percentile(errs, 95))
            mean_v = float(sum(errs) / len(errs))
            max_v = float(max(errs))
            ge160 = int(sum(1 for e in errs if e >= 160.0))
        else:
            p50 = p95 = mean_v = max_v = None
            ge160 = 0
        out_zones[z] = {
            "total": tot,
            "valid": len(errs),
            "invalid": inv,
            "invalid_rate": round(inv / tot, 4),
            "mean_cm": round(mean_v, 3) if mean_v is not None else None,
            "p50_cm": round(p50, 3) if p50 is not None else None,
            "p95_cm": round(p95, 3) if p95 is not None else None,
            "max_cm": round(max_v, 3) if max_v is not None else None,
            "ge_160_count": ge160,
        }
    return {"zones": out_zones, "invalid_reasons": dict(invalid_reasons)}


def sample_ideal_field_control_points(
    audit: aft.FieldCollisionAudit,
    cam: PinholeCameraModel,
) -> List[Dict[str, Any]]:
    """Sample verified CAD drivable points visible from ``cam`` across ground, elevated, ramp, edge, near, far."""
    # Dense XY grid covering drivable RMUC 2027 arena + explicit ramp bands
    xs = list(np.linspace(-11.5, 11.5, 24))
    ys = list(np.linspace(-6.0, 6.0, 13))
    ramp_xy = [
        (-4.5, 2.2), (-4.2, 2.2), (-4.8, 2.2), (-4.5, -2.2), (-4.2, -2.2),
        (4.5, 2.2), (4.2, 2.2), (4.8, 2.2), (4.5, -2.2), (4.2, -2.2),
        (-2.2, 4.9), (-2.2, 5.2), (2.2, -4.9), (2.2, -5.2),
    ]
    pts_xy = [(float(x), float(y)) for x in xs for y in ys] + ramp_xy

    cam_x = float(cam.origin_world[0])
    out: List[Dict[str, Any]] = []
    seen = set()
    for wx, wy in pts_xy:
        key = (round(wx, 2), round(wy, 2))
        if key in seen:
            continue
        seen.add(key)
        hits = audit.vertical_hits(wx, wy, min_abs_nz=0.7)
        top_drive = None
        for h in hits:
            if h["normal_z"] > 0 and h["slope_deg"] <= aft.MAX_DRIVABLE_SLOPE_DEG and h["z_m"] < 0.6:
                top_drive = h
                break
        if top_drive is None:
            continue
        wz = float(top_drive["z_m"])
        uv = cam.project_world(wx, wy, wz)
        if uv is None:
            continue
        raw_surf = str(top_drive["surface"])
        if raw_surf == "ground_0m":
            norm_surf = "ground"
        elif raw_surf in ("high_30cm", "mid_20cm"):
            norm_surf = "elevated"
        elif raw_surf == "ramp":
            norm_surf = "ramp"
        else:
            norm_surf = "elevated" if wz > 0.15 else "ground"
        # Only verify non-occluded points where ray hit is actually this surface (check camera visibility)
        out.append(
            {
                "wx": wx,
                "wy": wy,
                "wz": wz,
                "ref_xy": world_xy_to_referee_cm(wx, wy),
                "u": uv[0],
                "v": uv[1],
                "surface": norm_surf,
                "zones": _classify_zone(wx, wy, wz, norm_surf, cam_x),
            }
        )
    return out


def _eval_projector_on_points(proj: Any, pts: Sequence[Dict[str, Any]], ray_proj_for_occ: Optional[RayMeshOpen3DProjector] = None) -> Dict[str, Any]:
    rows = []
    for p in pts:
        # Optional occlusion filter on candidate 3D points so invisible points behind walls don't count as geometric failures of a visible test point
        if ray_proj_for_occ is not None:
            oc = ray_proj_for_occ.project(p["u"], p["v"])
            if oc.world_xyz_m is not None:
                dist3 = math.sqrt(
                    (oc.world_xyz_m[0] - p["wx"]) ** 2
                    + (oc.world_xyz_m[1] - p["wy"]) ** 2
                    + (oc.world_xyz_m[2] - p["wz"]) ** 2
                )
                if dist3 > 0.25:
                    continue
        r = proj.project(p["u"], p["v"])
        if r.ok and r.referee_xy_cm is not None:
            err = math.hypot(r.referee_xy_cm[0] - p["ref_xy"][0], r.referee_xy_cm[1] - p["ref_xy"][1])
            rows.append({"ok": True, "err_cm": err, "zones": p["zones"], "invalid_reason": ""})
        else:
            rows.append({"ok": False, "err_cm": None, "zones": p["zones"], "invalid_reason": r.invalid_reason})
    return _summarize_errors(rows)


def filter_unoccluded_points(pts: Sequence[Dict[str, Any]], ray_proj: RayMeshOpen3DProjector) -> List[Dict[str, Any]]:
    visible: List[Dict[str, Any]] = []
    for p in pts:
        r = ray_proj.project(p["u"], p["v"])
        if r.ok and r.world_xyz_m is not None:
            dist3 = math.sqrt(
                (r.world_xyz_m[0] - p["wx"]) ** 2
                + (r.world_xyz_m[1] - p["wy"]) ** 2
                + (r.world_xyz_m[2] - p["wz"]) ** 2
            )
            if dist3 <= 0.15:
                visible.append(p)
    return visible


def benchmark_recorded_boxes(
    side: str,
    g0: Homography2LayerProjector,
    g1: LocalTerrainPlanesProjector,
    g2: RayMeshOpen3DProjector,
) -> Dict[str, Any]:
    """Level 4/5/6: Evaluate G0/G1/G2 on exact recorded E1a & patrol diag_frames pixels vs GT."""
    if not E1A_ROOT.is_dir():
        return {"samples_092": 0, "note": "e1a_logs_not_found"}

    # Gather verified samples from isolated 1-car runs (GT target is unambiguous!) + ID-correct patrol samples
    isolated_map = {
        "blue_B1_only": "B1",
        "blue_B7_only": "B7",
        "red_R1_only": "R1",
        "red_R7_only": "R7",
        "red_R3_only": "R3",
    }

    samples: List[Dict[str, Any]] = []
    for scen_name, true_tgt in isolated_map.items():
        scen_dir = E1A_ROOT / scen_name
        diag_path = scen_dir / "diag" / "diag_frames.jsonl"
        eval_path = scen_dir / "eval.jsonl"
        if not diag_path.is_file() or not eval_path.is_file():
            continue
        rec_side = "B" if scen_name.startswith("blue_") else "R"
        if rec_side != side:
            continue
        eval_by_seq = {}
        for ln in eval_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            ej = json.loads(ln)
            gt_xy = ((ej.get("robots") or {}).get(true_tgt) or {}).get("gt_xy")
            if gt_xy:
                eval_by_seq[int(ej.get("proc_seq", -1))] = (float(gt_xy[0]), float(gt_xy[1]))

        for ln in diag_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            dj = json.loads(ln)
            seq = int(dj.get("proc_seq", -1))
            if seq not in eval_by_seq:
                continue
            gx, gy = eval_by_seq[seq]
            tracks = [t for t in (dj.get("tracks") or []) if t.get("observed")]
            if len(tracks) != 1:
                continue
            tr = tracks[0]
            p092 = tr.get("proj_input_px")
            p100 = tr.get("box_bottom_foot_px")
            if not (isinstance(p092, list) and len(p092) == 2 and isinstance(p100, list) and len(p100) == 2):
                continue
            samples.append(
                {
                    "tag": f"{scen_name}:{true_tgt}",
                    "gt_xy": (gx, gy),
                    "p092": (float(p092[0]), float(p092[1])),
                    "p100": (float(p100[0]), float(p100[1])),
                    "raw_092_cpp": tr.get("raw_proj_referee_xy"),
                    "filtered_cpp": tr.get("filtered_referee_xy"),
                }
            )

    # Also add ID-correct R1/R4 frames from 8car_red_patrol_40hz for Red camera
    if side == "R":
        rdiag = E1A_ROOT / "red_patrol_40hz_diag" / "diag_frames.jsonl"
        reval = E1A_ROOT / "8car_red_patrol_40hz.jsonl"
        if rdiag.is_file() and reval.is_file():
            eval_by_seq = {}
            for ln in reval.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    ej = json.loads(ln)
                    eval_by_seq[int(ej.get("proc_seq", -1))] = ej
            for ln in rdiag.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                dj = json.loads(ln)
                seq = int(dj.get("proc_seq", -1))
                ej = eval_by_seq.get(seq)
                if not ej:
                    continue
                for tr in dj.get("tracks") or []:
                    ft = str(tr.get("final_target") or "")
                    if ft not in ("R1", "R4") or tr.get("final_state") != "measured":
                        continue
                    rob = (ej.get("robots") or {}).get(ft) or {}
                    gt_xy = rob.get("gt_xy")
                    err_cpp = rob.get("err_cm")
                    if not gt_xy or err_cpp is None or float(err_cpp) >= 160.0:
                        continue
                    p092 = tr.get("proj_input_px")
                    p100 = tr.get("box_bottom_foot_px")
                    if not (isinstance(p092, list) and len(p092) == 2 and isinstance(p100, list) and len(p100) == 2):
                        continue
                    samples.append(
                        {
                            "tag": f"red_patrol:{ft}",
                            "gt_xy": (float(gt_xy[0]), float(gt_xy[1])),
                            "p092": (float(p092[0]), float(p092[1])),
                            "p100": (float(p100[0]), float(p100[1])),
                            "raw_092_cpp": tr.get("raw_proj_referee_xy"),
                            "filtered_cpp": tr.get("filtered_referee_xy"),
                        }
                    )

    if not samples:
        return {"samples": 0}

    def eval_px_set(proj_obj: Any, px_key: str) -> Dict[str, Any]:
        errs = []
        inv = 0
        reasons: Counter[str] = Counter()
        for s in samples:
            u, v = s[px_key]
            r = proj_obj.project(u, v)
            if r.ok and r.referee_xy_cm is not None:
                errs.append(math.hypot(r.referee_xy_cm[0] - s["gt_xy"][0], r.referee_xy_cm[1] - s["gt_xy"][1]))
            else:
                inv += 1
                reasons[r.invalid_reason] += 1
        return {
            "total": len(samples),
            "valid": len(errs),
            "invalid": inv,
            "invalid_rate": round(inv / len(samples), 4),
            "invalid_reasons": dict(reasons),
            "mean_cm": round(float(sum(errs) / len(errs)), 2) if errs else None,
            "p50_cm": round(float(np.percentile(errs, 50)), 2) if errs else None,
            "p95_cm": round(float(np.percentile(errs, 95)), 2) if errs else None,
            "ge_160_count": int(sum(1 for e in errs if e >= 160.0)),
        }

    raw_errs = []
    filt_errs = []
    for s in samples:
        if isinstance(s["raw_092_cpp"], list) and len(s["raw_092_cpp"]) == 2:
            raw_errs.append(math.hypot(s["raw_092_cpp"][0] - s["gt_xy"][0], s["raw_092_cpp"][1] - s["gt_xy"][1]))
        if isinstance(s["filtered_cpp"], list) and len(s["filtered_cpp"]) == 2:
            filt_errs.append(math.hypot(s["filtered_cpp"][0] - s["gt_xy"][0], s["filtered_cpp"][1] - s["gt_xy"][1]))

    return {
        "samples": len(samples),
        "level4_same_px_092": {
            "G0": eval_px_set(g0, "p092"),
            "G1": eval_px_set(g1, "p092"),
            "G2": eval_px_set(g2, "p092"),
        },
        "level5_fixed_proj_092_vs_100": {
            "G0_092": eval_px_set(g0, "p092"),
            "G0_100": eval_px_set(g0, "p100"),
            "G2_092": eval_px_set(g2, "p092"),
            "G2_100": eval_px_set(g2, "p100"),
        },
        "level6_pre_vs_post_filter": {
            "raw_count": len(raw_errs),
            "raw_mean_cm": round(float(sum(raw_errs) / len(raw_errs)), 2) if raw_errs else None,
            "filtered_count": len(filt_errs),
            "filtered_mean_cm": round(float(sum(filt_errs) / len(filt_errs)), 2) if filt_errs else None,
        },
    }


def benchmark_e2_all(out_dir: Path = DEFAULT_OUTPUT_DIR) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    audit = aft.FieldCollisionAudit(aft.OFFICIAL_MODEL_DIR, aft.BLUE_WORLD_PATH)
    mask_img = cv2.imread(str(MASK_2027_PATH), cv2.IMREAD_COLOR)
    scene_bundle = RayMeshOpen3DProjector.build_scene_from_audit(audit)

    sides_report: Dict[str, Any] = {}
    rng = np.random.default_rng(42)

    for side in ("B", "R"):
        cam = PinholeCameraModel.from_gazebo_side(side)
        g0 = Homography2LayerProjector(side, mask_img=mask_img)
        g1 = LocalTerrainPlanesProjector(cam, audit=audit, mask_img=mask_img)
        g2 = RayMeshOpen3DProjector(cam, scene_bundle)

        # Level 1: Ideal unoccluded CAD surface control points
        raw_pts = sample_ideal_field_control_points(audit, cam)
        visible_pts = filter_unoccluded_points(raw_pts, g2)

        level1 = {
            "visible_points": len(visible_pts),
            "G0": _eval_projector_on_points(g0, visible_pts),
            "G1": _eval_projector_on_points(g1, visible_pts),
            "G2": _eval_projector_on_points(g2, visible_pts),
        }

        # Negative geometry checks (sky/OOB + steep wall rays)
        sky_res = g2.project(float(cam.width // 2), 10.0)
        # Find at least one steep wall hit from known obstacle coordinates (base/outpost pillars)
        wall_res_list = []
        for wx, wy, wz in ((0.0, 0.0, 1.4), (-3.1, -3.9, 1.3), (3.1, 3.9, 1.3)):
            uv_w = cam.project_world(wx, wy, wz)
            if uv_w is not None:
                wr = g2.project(*uv_w)
                wall_res_list.append({"ok": wr.ok, "surface": wr.surface_type, "reason": wr.invalid_reason})

        # Level 2: Held-out calibration points (solvePnP & homography fit with 0.35 px jitter)
        g_pts = [p for p in visible_pts if p["surface"] == "ground"]
        e_pts = [p for p in visible_pts if p["surface"] == "elevated"]
        if len(g_pts) < 4 or len(e_pts) < 4:
            raise RuntimeError(f"Insufficient surface control points for side={side}: ground={len(g_pts)} elev={len(e_pts)}")
        calib_g = g_pts[:: max(1, len(g_pts) // 16)][:16]
        calib_e = e_pts[:: max(1, len(e_pts) // 10)][:10]
        calib_all = calib_g + calib_e
        calib_set = {(p["wx"], p["wy"]) for p in calib_all}
        heldout_pts = [p for p in visible_pts if (p["wx"], p["wy"]) not in calib_set]

        def jitter_uv(pts: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
            uv = np.array([[p["u"], p["v"]] for p in pts], dtype=np.float64)
            uv = uv + rng.normal(0.0, 0.35, size=uv.shape)
            obj = np.array([[p["wx"], p["wy"], p["wz"]] for p in pts], dtype=np.float64)
            return uv, obj

        uv_g, _ = jitter_uv(calib_g)
        map_g = np.array(
            [
                gsa.world_to_vertical_map_cm(p["wx"], p["wy"], side)
                for p in calib_g
            ],
            dtype=np.float64,
        )
        H_g_fit, _ = cv2.findHomography(uv_g, map_g, 0)

        uv_e, _ = jitter_uv(calib_e)
        map_e = np.array(
            [
                gsa.world_to_vertical_map_cm(p["wx"], p["wy"], side)
                for p in calib_e
            ],
            dtype=np.float64,
        )
        H_e_fit, _ = cv2.findHomography(uv_e, map_e, 0)

        uv_all, obj_all = jitter_uv(calib_all)
        ok_pnp, rvec_fit, tvec_fit = cv2.solvePnP(obj_all, uv_all, cam.K, cam.dist_coeffs)
        assert ok_pnp
        cam_fit = PinholeCameraModel.from_pnp(side, cam.K, rvec_fit, tvec_fit, cam.dist_coeffs)
        g0_fit = Homography2LayerProjector(side, h_pair=np.stack([H_g_fit, H_e_fit], axis=0), mask_img=mask_img)
        g1_fit = LocalTerrainPlanesProjector(cam_fit, audit=audit, mask_img=mask_img)
        g2_fit = RayMeshOpen3DProjector(cam_fit, scene_bundle)
        level2 = {
            "calib_count": len(calib_all),
            "heldout_count": len(heldout_pts),
            "G0": _eval_projector_on_points(g0_fit, heldout_pts),
            "G1": _eval_projector_on_points(g1_fit, heldout_pts),
            "G2": _eval_projector_on_points(g2_fit, heldout_pts),
        }

        # Level 3: 8-car route & wheel contact ground points
        scene8 = sim_scenes.get_scene("rules_2027_8car")
        route_pts: List[Dict[str, Any]] = []
        for model_name, rspec in scene8.items():
            for sample_s in np.linspace(0.0, 12.0, 20):
                wx, wy, wz, _, _, _ = sim_scenes.sample_closed_route_6dof(rspec.waypoints, rspec.speed_mps, float(sample_s))
                uv = cam.project_world(wx, wy, wz)
                if uv is None:
                    continue
                surf = "elevated" if wz > 0.15 else "ground"
                route_pts.append(
                    {
                        "wx": wx,
                        "wy": wy,
                        "wz": wz,
                        "ref_xy": world_xy_to_referee_cm(wx, wy),
                        "u": uv[0],
                        "v": uv[1],
                        "surface": surf,
                        "zones": _classify_zone(wx, wy, wz, surf, float(cam.origin_world[0])),
                    }
                )
        route_vis = filter_unoccluded_points(route_pts, g2)
        level3 = {
            "route_visible_points": len(route_vis),
            "G0": _eval_projector_on_points(g0, route_vis),
            "G1": _eval_projector_on_points(g1, route_vis),
            "G2": _eval_projector_on_points(g2, route_vis),
        }

        # Level 4/5/6: Recorded E1a & patrol boxes
        level456 = benchmark_recorded_boxes(side, g0, g1, g2)

        # Level 7: Latency & FPS impact (500 single queries)
        bench_pts = [(p["u"], p["v"]) for p in visible_pts[:50]]
        if not bench_pts:
            bench_pts = [(800.0, 600.0)]
        latencies: Dict[str, Any] = {}
        for label, pobj in (("G0", g0), ("G1", g1), ("G2", g2)):
            for u, v in bench_pts[:5]:
                pobj.project(u, v)
            ts = []
            for idx in range(500):
                u, v = bench_pts[idx % len(bench_pts)]
                t0 = time.perf_counter()
                pobj.project(u, v)
                ts.append((time.perf_counter() - t0) * 1000.0)
            mean_ms = float(sum(ts) / len(ts))
            p95_ms = float(np.percentile(ts, 95))
            # Observed C++ car+armor+post baseline ~ 58ms (4 tracks average)
            est_total_ms = 58.0 + 4.0 * mean_ms
            latencies[label] = {
                "single_query_mean_ms": round(mean_ms, 4),
                "single_query_p95_ms": round(p95_ms, 4),
                "est_pipeline_fps_4cars": round(1000.0 / est_total_ms, 2),
            }

        sides_report[side] = {
            "level1_ideal_control": level1,
            "negative_ray_checks": {
                "sky_ray": {"ok": sky_res.ok, "reason": sky_res.invalid_reason},
                "obstacle_rays": wall_res_list,
            },
            "level2_heldout_calib": level2,
            "level3_8car_routes": level3,
            "level456_recorded_boxes": level456,
            "level7_latency_and_fps": latencies,
        }

    report = {
        "schema": "uprising.radar.e2_projection_benchmark.v1",
        "mesh_source": str(aft.OFFICIAL_MODEL_DIR),
        "mesh_stats": scene_bundle[2],
        "sides": sides_report,
    }
    json_path = out_dir / "e2_projection_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = format_e2_markdown(report)
    md_path = out_dir / "e2_projection_report.md"
    md_path.write_text(md, encoding="utf-8")
    return report


def format_e2_markdown(report: Dict[str, Any]) -> str:
    ms = report["mesh_stats"]
    lines = [
        "# Stage 3 E2 RMUC 2027 Projection Benchmark (G0 vs G1 vs G2)",
        "",
        f"- Official 2027 Mesh Source: `{report['mesh_source']}` ({ms['mesh_parts']} parts, {ms['triangle_count']} triangles, {ms['array_memory_mb']} MB arrays, peak build alloc {ms['python_peak_alloc_mb']} MB, BVH build {ms['bvh_build_ms']} ms)",
        "",
    ]
    for side in ("B", "R"):
        s = report["sides"][side]
        lines.append(f"## Side {side}")
        lines.append("\n### Level 1 (Ideal 3D Control) & Level 2 (Held-out SolvePnP) & Level 3 (8-Car Routes)")
        lines.append("| Benchmark | Projector | Valid/Total | Invalid Rate | Mean (cm) | P50 (cm) | P95 (cm) | >=160cm |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for bname, bkey in (
            ("L1 Ideal Overall", "level1_ideal_control"),
            ("L2 Held-out Overall", "level2_heldout_calib"),
            ("L3 8-Car Routes", "level3_8car_routes"),
        ):
            bdata = s[bkey]
            for pk in ("G0", "G1", "G2"):
                ov = bdata[pk]["zones"]["overall"]
                lines.append(
                    f"| {bname} | {pk} | {ov['valid']}/{ov['total']} | {ov['invalid_rate']:.4f} | "
                    f"{ov['mean_cm']} | {ov['p50_cm']} | {ov['p95_cm']} | {ov['ge_160_count']} |"
                )
        lines.append("\n### Level 1 Zone Breakdown (Ground / Elevated / Ramp / Edge / Near / Far)")
        lines.append("| Zone | Projector | Valid/Total | Mean (cm) | P95 (cm) |")
        lines.append("|---|---|---:|---:|---:|")
        l1 = s["level1_ideal_control"]
        for z in ("ground", "elevated", "ramp", "edge", "near", "far"):
            for pk in ("G0", "G1", "G2"):
                zd = l1[pk]["zones"].get(z)
                if zd:
                    lines.append(f"| {z} | {pk} | {zd['valid']}/{zd['total']} | {zd['mean_cm']} | {zd['p95_cm']} |")
        l4 = s["level456_recorded_boxes"]
        if l4.get("samples", 0) > 0:
            lines.append(f"\n### Level 4/5/6 Recorded Gazebo Boxes ({l4['samples']} verified samples)")
            for pk in ("G0", "G1", "G2"):
                d = l4["level4_same_px_092"][pk]
                lines.append(f"- L4 `{pk}` (0.92 px): valid={d['valid']}/{d['total']}, invalid_rate={d['invalid_rate']}, mean={d['mean_cm']}cm, p95={d['p95_cm']}cm, >=160={d['ge_160_count']}, reasons={d['invalid_reasons']}")
            l5 = l4["level5_fixed_proj_092_vs_100"]
            lines.append(f"- L5 `G0` 0.92 vs 1.00: mean {l5['G0_092']['mean_cm']}cm vs {l5['G0_100']['mean_cm']}cm")
            lines.append(f"- L5 `G2` 0.92 vs 1.00: mean {l5['G2_092']['mean_cm']}cm (inv={l5['G2_092']['invalid']}) vs {l5['G2_100']['mean_cm']}cm (inv={l5['G2_100']['invalid']})")
            lines.append(f"- L6 pre vs post filter: raw={l4['level6_pre_vs_post_filter']['raw_mean_cm']}cm vs filtered={l4['level6_pre_vs_post_filter']['filtered_mean_cm']}cm")
        lines.append("\n### Level 7 Single-Point Latency & Pipeline FPS Impact")
        for pk, ld in s["level7_latency_and_fps"].items():
            lines.append(
                f"- `{pk}`: mean={ld['single_query_mean_ms']}ms, p95={ld['single_query_p95_ms']}ms, est_4car_fps={ld['est_pipeline_fps_4cars']}"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark RMUC 2027 G0 vs G1 vs G2 projection")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    report = benchmark_e2_all(args.out_dir)
    print(format_e2_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
