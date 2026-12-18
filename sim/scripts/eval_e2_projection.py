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
import sim_camera_profiles as scp  # noqa: E402
import sim_eval  # noqa: E402
import sim_scenes  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]
MASK_2027_PATH = REPO_ROOT / "assets" / "maps" / "2027" / "map_mask27.png"


def normalize_cam_side(side: str) -> str:
    norm = sim_eval.normalize_side(side)
    if norm == "blue":
        return "B"
    if norm == "red":
        return "R"
    raise ValueError(f"Unsupported camera side {side!r}; expected B/blue or R/red")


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
        side_u = normalize_cam_side(side)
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
    def from_profile(
        cls,
        profile_name: str,
        side: str,
        *,
        cx: Optional[float] = None,
        cy: Optional[float] = None,
        dist_coeffs: Optional[Sequence[float]] = None,
    ) -> "PinholeCameraModel":
        side_u = normalize_cam_side(side)
        prof = scp.get_camera_profile(profile_name)
        K, r_ow, t_ow, _ = scp.camera_matrices_from_profile(
            prof, side_u, cx_override=cx, cy_override=cy
        )
        dc = (
            np.array(prof.dist_coeffs, dtype=np.float64)
            if dist_coeffs is None
            else np.array(dist_coeffs, dtype=np.float64)
        )
        return cls(side=side_u, width=prof.width, height=prof.height, K=K, R_ow=r_ow, t_ow=t_ow, dist_coeffs=dc)

    @classmethod
    def from_camera_profile(
        cls,
        side: str,
        profile_name: str = "legacy_4p3m",
        camera_profile_json: Optional[Path] = None,
    ) -> "PinholeCameraModel":
        if camera_profile_json is not None and Path(camera_profile_json).is_file():
            meta = json.loads(Path(camera_profile_json).read_text(encoding="utf-8"))
            profile_name = str(meta.get("profile") or profile_name)
        return cls.from_profile(profile_name, side)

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
            side=normalize_cam_side(side),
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
    if normalize_cam_side(side) == "B":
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
        self.side = normalize_cam_side(side)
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


def frame_join_key_5tuple(row: Dict[str, Any]) -> Tuple[str, int, int, int, int]:
    """Return canonical 5-tuple join key (run_id, sim_epoch, proc_seq, rx_seq, image_stamp_ns)."""
    run_id = str(row.get("run_id") or "")
    sim_epoch = int(row["sim_epoch"]) if row.get("sim_epoch") is not None else -1
    proc_seq = int(row["proc_seq"]) if row.get("proc_seq") is not None else -1
    rx_seq = int(row["rx_seq"]) if row.get("rx_seq") is not None else -1
    stamp_ns = int(row["image_stamp_ns"]) if row.get("image_stamp_ns") is not None else -1
    return (run_id, sim_epoch, proc_seq, rx_seq, stamp_ns)


def _has_complete_5tuple(key: Tuple[str, int, int, int, int]) -> bool:
    return bool(key[0]) and key[1] >= 0 and key[2] >= 0 and key[3] >= 0 and key[4] >= 0


def index_eval_rows_5tuple(eval_path: Path) -> Dict[Tuple[str, int, int, int, int], Dict[str, Any]]:
    """Index eval.jsonl rows strictly by 5-tuple (run_id, sim_epoch, proc_seq, rx_seq, image_stamp_ns)."""
    idx: Dict[Tuple[str, int, int, int, int], Dict[str, Any]] = {}
    with eval_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            ej = json.loads(line)
            idx[frame_join_key_5tuple(ej)] = ej
    return idx


def _summarize_err_list(
    errs: Sequence[float],
    total: int,
    invalid: int,
    reasons: Optional[Counter[str]] = None,
) -> Dict[str, Any]:
    return {
        "total": int(total),
        "valid": len(errs),
        "invalid": int(invalid),
        "invalid_rate": round(float(invalid) / float(total), 4) if total > 0 else None,
        "invalid_reasons": dict(reasons or {}),
        "mean_cm": round(float(sum(errs) / len(errs)), 2) if errs else None,
        "p50_cm": round(float(np.percentile(errs, 50)), 2) if errs else None,
        "p95_cm": round(float(np.percentile(errs, 95)), 2) if errs else None,
        "ge_160_count": int(sum(1 for e in errs if e >= 160.0)),
    }


def _compute_sample_gt_meta(cam: PinholeCameraModel, x_cm: float, y_cm: float, z_cm: float) -> Dict[str, Any]:
    wx, wy = referee_cm_to_world_xy(x_cm, y_cm)
    wz = float(z_cm) / 100.0
    p_gt_foot = cam.project_world(wx, wy, wz)
    cam_pos = cam.origin_world
    dist_m = math.sqrt((wx - float(cam_pos[0])) ** 2 + (wy - float(cam_pos[1])) ** 2 + (wz - float(cam_pos[2])) ** 2)
    surf = "elevated" if wz > 0.15 else "ground"
    dist_zone = "near" if dist_m < 14.0 else "far"
    return {
        "p_gt_foot": p_gt_foot,
        "zones": [surf, dist_zone],
        "dist_m": dist_m,
    }


def _eval_samples_on_projector(proj_obj: Any, samples: Sequence[Dict[str, Any]], px_key: str) -> Dict[str, Any]:
    errs: List[float] = []
    inv = 0
    reasons: Counter[str] = Counter()
    per_sample: List[Optional[float]] = []
    for s in samples:
        px = s.get(px_key)
        if px is None:
            inv += 1
            reasons["missing_px"] += 1
            per_sample.append(None)
            continue
        r = proj_obj.project(float(px[0]), float(px[1]))
        if r.ok and r.referee_xy_cm is not None:
            err = math.hypot(r.referee_xy_cm[0] - s["gt_xy"][0], r.referee_xy_cm[1] - s["gt_xy"][1])
            errs.append(err)
            per_sample.append(err)
        else:
            inv += 1
            reasons[r.invalid_reason or "invalid"] += 1
            per_sample.append(None)
    summary = _summarize_err_list(errs, len(samples), inv, reasons)
    summary["_per_sample_err"] = per_sample
    return summary


def _audit_excluded_samples(
    side_u: str,
    cam: PinholeCameraModel,
    g0: Homography2LayerProjector,
    g1: LocalTerrainPlanesProjector,
    g2: RayMeshOpen3DProjector,
    audit_runs: Sequence[Tuple[str, Path, Path, Path]],
) -> List[Dict[str, Any]]:
    from label_patrol_tracks_independent import label_frame_tracks_independent, load_gt_series, lookup_frame_gt

    reports: List[Dict[str, Any]] = []
    for run_side, diag_path, eval_path, gt_path in audit_runs:
        if normalize_cam_side(run_side) != side_u:
            continue
        if not (diag_path.is_file() and eval_path.is_file() and gt_path.is_file()):
            raise FileNotFoundError(f"Missing audit input for side={run_side}: {diag_path}, {eval_path}, {gt_path}")

        gt_series = load_gt_series(gt_path)
        diag_by_5t: Dict[Tuple[str, int, int, int, int], Dict[str, Any]] = {}
        diag_by_seq_stamp: Dict[Tuple[int, int], Dict[str, Any]] = {}
        diag_by_seq: Dict[int, Dict[str, Any]] = {}
        for ln in diag_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            dj = json.loads(ln)
            k5 = frame_join_key_5tuple(dj)
            if _has_complete_5tuple(k5):
                diag_by_5t[k5] = dj
            pseq = int(dj.get("proc_seq", -1))
            sn = int(dj.get("image_stamp_ns", -1))
            if pseq >= 0 and sn >= 0:
                diag_by_seq_stamp[(pseq, sn)] = dj
            if pseq >= 0:
                diag_by_seq[pseq] = dj

        counts: Counter[str] = Counter()
        fallback_join_used = 0
        true_gt_errs: Dict[str, List[float]] = {"G0": [], "G1": [], "G2": []}
        samples_detail: List[Dict[str, Any]] = []
        eval_excluded_total = 0

        for ln in eval_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            ej = json.loads(ln)
            robots = ej.get("robots") or {}
            k5 = frame_join_key_5tuple(ej)
            dj = diag_by_5t.get(k5) if _has_complete_5tuple(k5) else None
            used_fb = False
            if dj is None:
                pseq = int(ej.get("proc_seq", -1))
                sn = int(ej.get("image_stamp_ns", -1))
                dj = diag_by_seq_stamp.get((pseq, sn)) or diag_by_seq.get(pseq)
                used_fb = dj is not None

            for tgt, rob in robots.items():
                if rob.get("state") != "measured" or rob.get("err_cm") is None or float(rob["err_cm"]) < 160.0:
                    continue
                eval_excluded_total += 1
                if dj is None:
                    counts["missing_diag_frame"] += 1
                    continue
                if used_fb:
                    fallback_join_used += 1
                frame_gt = lookup_frame_gt(gt_series, int(dj.get("image_stamp_ns", 0)), max_dt_ns=120_000_000)
                obs_tracks = [
                    {"track_id": t["track_id"], "car_box": t.get("car_box"), "observed": t.get("observed", True)}
                    for t in (dj.get("tracks") or [])
                    if t.get("track_id") is not None and t.get("observed", True)
                ]
                labs, _ = label_frame_tracks_independent(cam, obs_tracks, frame_gt)

                matched_tr = None
                for t in dj.get("tracks") or []:
                    if t.get("observed", True) and t.get("final_state") == "measured" and t.get("final_target") == tgt:
                        matched_tr = t
                        break
                if matched_tr is None:
                    counts["missing_diag_track"] += 1
                    continue
                lab = labs.get(str(int(matched_tr["track_id"])), {})
                if lab.get("unjudgeable"):
                    counts["unjudgeable_overlap"] += 1
                    cat = "unjudgeable_overlap"
                    true_t = ""
                elif lab.get("true_label") == "reject":
                    counts["reject_spurious"] += 1
                    cat = "reject_spurious"
                    true_t = "reject"
                elif lab.get("true_label") == tgt:
                    counts["true_geometry_outlier"] += 1
                    cat = "true_geometry_outlier"
                    true_t = tgt
                else:
                    counts["id_mismatch"] += 1
                    cat = "id_mismatch"
                    true_t = str(lab.get("true_label") or "")

                p092 = matched_tr.get("proj_input_px")
                true_gt = frame_gt.get(true_t) if true_t and true_t != "reject" else None
                if true_gt and isinstance(p092, list) and len(p092) == 2:
                    tx, ty = float(true_gt["x_cm"]), float(true_gt["y_cm"])
                    for pk, pobj in (("G0", g0), ("G1", g1), ("G2", g2)):
                        res = pobj.project(float(p092[0]), float(p092[1]))
                        if res.ok and res.referee_xy_cm is not None:
                            true_gt_errs[pk].append(math.hypot(res.referee_xy_cm[0] - tx, res.referee_xy_cm[1] - ty))
                samples_detail.append(
                    {
                        "proc_seq": int(dj.get("proc_seq", -1)),
                        "reported_target": tgt,
                        "reported_err_cm": round(float(rob["err_cm"]), 2),
                        "true_label": true_t,
                        "category": cat,
                    }
                )

        reports.append(
            {
                "eval_path": str(eval_path),
                "excluded_ge160_total": eval_excluded_total,
                "legacy_seq_fallback_joins": fallback_join_used,
                "category_counts": dict(counts),
                "true_target_geometry_err": {
                    pk: _summarize_err_list(vals, len(vals), 0) for pk, vals in true_gt_errs.items()
                },
                "sample_preview": samples_detail[:10],
            }
        )
    return reports


def benchmark_recorded_boxes(
    side: str,
    g0: Homography2LayerProjector,
    g1: LocalTerrainPlanesProjector,
    g2: RayMeshOpen3DProjector,
    *,
    e1a_root: Optional[Path] = None,
    patrol_runs: Sequence[Tuple[str, Path, Optional[Path], Path]] = (),
    audit_legacy_runs: Sequence[Tuple[str, Path, Path, Path]] = (),
) -> Dict[str, Any]:
    """Level 4/5/6: Unbiased G0/G1/G2 comparison on independently verified recorded boxes."""
    from label_patrol_tracks_independent import (
        label_frame_tracks_independent,
        load_gt_series,
        lookup_frame_gt,
    )

    side_u = normalize_cam_side(side)
    cam = g1.cam
    matching_patrols = [r for r in patrol_runs if normalize_cam_side(r[0]) == side_u]
    has_e1a_dir = e1a_root is not None and e1a_root.is_dir()

    if not has_e1a_dir and not matching_patrols:
        reason = f"missing_e1a_root:{e1a_root}" if e1a_root is not None else "no_recorded_inputs_supplied"
        return {"status": "not_run_missing_input", "samples": 0, "reason": reason}

    # A. Collect isolated 1-car runs (deduplicated per unique GT coordinate; zero err_cm filtering)
    isolated_raw_count = 0
    isolated_dedup_samples: List[Dict[str, Any]] = []
    seen_iso_keys = set()
    isolated_5tuple_matched = 0
    isolated_5tuple_total = 0

    if has_e1a_dir and e1a_root is not None:
        isolated_map = (
            {
                "blue_B1_only": "B1",
                "blue_B3_only": "B3",
                "blue_B4_only": "B4",
                "blue_B7_only": "B7",
            }
            if side_u == "B"
            else {
                "red_R1_only": "R1",
                "red_R3_only": "R3",
                "red_R4_only": "R4",
                "red_R7_only": "R7",
            }
        )
        for scen_name, true_tgt in isolated_map.items():
            scen_dir = e1a_root / scen_name
            diag_path = scen_dir / "diag" / "diag_frames.jsonl"
            eval_path = scen_dir / "eval.jsonl"
            gt_path = scen_dir / "eval.gt.jsonl"
            if not diag_path.is_file():
                continue
            gt_series = load_gt_series(gt_path) if gt_path.is_file() else None
            eval_idx = index_eval_rows_5tuple(eval_path) if eval_path.is_file() else {}
            eval_by_seq = {}
            if eval_path.is_file():
                for ln in eval_path.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        ej = json.loads(ln)
                        eval_by_seq[int(ej.get("proc_seq", -1))] = ej

            for ln in diag_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                dj = json.loads(ln)
                k5 = frame_join_key_5tuple(dj)
                if _has_complete_5tuple(k5) and eval_idx:
                    isolated_5tuple_total += 1
                    if k5 in eval_idx:
                        isolated_5tuple_matched += 1
                gx: Optional[float] = None
                gy: Optional[float] = None
                gz = 0.0
                if gt_series is not None and dj.get("image_stamp_ns") is not None:
                    fgt = lookup_frame_gt(gt_series, int(dj["image_stamp_ns"]), max_dt_ns=120_000_000)
                    if true_tgt in fgt:
                        gx = float(fgt[true_tgt]["x_cm"])
                        gy = float(fgt[true_tgt]["y_cm"])
                        gz = float(fgt[true_tgt].get("z_cm", 0.0))
                if gx is None:
                    ej = eval_idx.get(k5) if _has_complete_5tuple(k5) else eval_by_seq.get(int(dj.get("proc_seq", -1)))
                    gxy = (((ej or {}).get("robots") or {}).get(true_tgt) or {}).get("gt_xy")
                    if gxy:
                        gx, gy = float(gxy[0]), float(gxy[1])
                if gx is None or gy is None:
                    continue

                obs = [t for t in (dj.get("tracks") or []) if t.get("observed", True)]
                if len(obs) != 1:
                    continue
                tr = obs[0]
                p092 = tr.get("proj_input_px")
                p100 = tr.get("box_bottom_foot_px")
                if not (isinstance(p092, list) and len(p092) == 2 and isinstance(p100, list) and len(p100) == 2):
                    continue
                isolated_raw_count += 1
                dkey = (scen_name, true_tgt, round(gx, 1), round(gy, 1), round(gz, 1))
                if dkey in seen_iso_keys:
                    continue
                seen_iso_keys.add(dkey)
                meta = _compute_sample_gt_meta(cam, gx, gy, gz)
                isolated_dedup_samples.append(
                    {
                        "tag": f"{scen_name}:{true_tgt}",
                        "target": true_tgt,
                        "gt_xy": (gx, gy),
                        "z_cm": gz,
                        "p092": (float(p092[0]), float(p092[1])),
                        "p100": (float(p100[0]), float(p100[1])),
                        "p_gt_foot": meta["p_gt_foot"],
                        "zones": meta["zones"],
                        "raw_092_cpp": tr.get("raw_proj_referee_xy"),
                        "filtered_cpp": tr.get("filtered_referee_xy"),
                        "id_correct": tr.get("final_state") == "measured" and tr.get("final_target") == true_tgt,
                    }
                )

    # B. Collect unbiased patrol samples verified strictly by independent GT-to-box projection
    patrol_samples: List[Dict[str, Any]] = []
    patrol_join_stats: Dict[str, Any] = {
        "runs": len(matching_patrols),
        "diag_frames": 0,
        "eval_5tuple_matched": 0,
        "eval_5tuple_unmatched": 0,
        "observed_tracks": 0,
        "verified_samples": 0,
        "skipped_unjudgeable_overlap": 0,
        "skipped_reject_spurious": 0,
        "whole_chain_measured_tracks": 0,
        "whole_chain_id_correct": 0,
        "whole_chain_id_wrong": 0,
    }
    whole_chain_raw_errs: List[float] = []
    whole_chain_filt_errs: List[float] = []

    for run_side, diag_path, eval_path, gt_path in matching_patrols:
        if not diag_path.is_file():
            raise FileNotFoundError(f"Missing patrol diag file: {diag_path}")
        if not gt_path.is_file():
            raise FileNotFoundError(f"Missing patrol GT file: {gt_path}")
        gt_series = load_gt_series(gt_path)
        eval_idx: Dict[Tuple[str, int, int, int, int], Dict[str, Any]] = {}
        if eval_path is not None:
            if not eval_path.is_file():
                raise FileNotFoundError(f"Missing patrol eval file: {eval_path}")
            eval_idx = index_eval_rows_5tuple(eval_path)

        for ln in diag_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            dj = json.loads(ln)
            patrol_join_stats["diag_frames"] += 1
            if eval_path is not None:
                k5 = frame_join_key_5tuple(dj)
                if k5 in eval_idx:
                    patrol_join_stats["eval_5tuple_matched"] += 1
                else:
                    patrol_join_stats["eval_5tuple_unmatched"] += 1

            stamp_ns = int(dj.get("image_stamp_ns", 0))
            frame_gt = lookup_frame_gt(gt_series, stamp_ns, max_dt_ns=120_000_000)

            obs_raw = [t for t in (dj.get("tracks") or []) if t.get("observed", True) and t.get("track_id") is not None]
            sanitized = [
                {"track_id": t["track_id"], "car_box": t.get("car_box"), "observed": True}
                for t in obs_raw
            ]
            labs, _ = label_frame_tracks_independent(cam, sanitized, frame_gt)

            for tr in obs_raw:
                patrol_join_stats["observed_tracks"] += 1
                tid = str(int(tr["track_id"]))
                lab = labs.get(tid, {})
                ft = str(tr.get("final_target") or "")
                fstate = str(tr.get("final_state") or "")
                # Whole-chain E2E diagnostic over all measured tracks paired to reported slot GT
                if fstate == "measured" and ft in frame_gt:
                    rgt = frame_gt[ft]
                    gx_rep, gy_rep = float(rgt["x_cm"]), float(rgt["y_cm"])
                    rxy = tr.get("raw_proj_referee_xy")
                    fxy = tr.get("filtered_referee_xy")
                    if isinstance(rxy, list) and len(rxy) == 2:
                        whole_chain_raw_errs.append(math.hypot(float(rxy[0]) - gx_rep, float(rxy[1]) - gy_rep))
                    if isinstance(fxy, list) and len(fxy) == 2:
                        whole_chain_filt_errs.append(math.hypot(float(fxy[0]) - gx_rep, float(fxy[1]) - gy_rep))
                    patrol_join_stats["whole_chain_measured_tracks"] += 1
                    if not lab.get("unjudgeable") and lab.get("true_label"):
                        if ft == lab["true_label"]:
                            patrol_join_stats["whole_chain_id_correct"] += 1
                        else:
                            patrol_join_stats["whole_chain_id_wrong"] += 1

                if lab.get("unjudgeable"):
                    patrol_join_stats["skipped_unjudgeable_overlap"] += 1
                    continue
                true_tgt = str(lab.get("true_label") or "")
                if true_tgt == "reject":
                    patrol_join_stats["skipped_reject_spurious"] += 1
                    continue
                if true_tgt not in frame_gt:
                    continue

                p092 = tr.get("proj_input_px")
                p100 = tr.get("box_bottom_foot_px")
                if not (isinstance(p092, list) and len(p092) == 2 and isinstance(p100, list) and len(p100) == 2):
                    continue
                gt = frame_gt[true_tgt]
                gx, gy, gz = float(gt["x_cm"]), float(gt["y_cm"]), float(gt.get("z_cm", 0.0))
                meta = _compute_sample_gt_meta(cam, gx, gy, gz)
                patrol_join_stats["verified_samples"] += 1
                patrol_samples.append(
                    {
                        "tag": f"{diag_path.parent.parent.name}:{true_tgt}",
                        "target": true_tgt,
                        "gt_xy": (gx, gy),
                        "z_cm": gz,
                        "p092": (float(p092[0]), float(p092[1])),
                        "p100": (float(p100[0]), float(p100[1])),
                        "p_gt_foot": meta["p_gt_foot"],
                        "zones": meta["zones"],
                        "raw_092_cpp": tr.get("raw_proj_referee_xy"),
                        "filtered_cpp": tr.get("filtered_referee_xy"),
                        "id_correct": fstate == "measured" and ft == true_tgt,
                    }
                )

    samples = patrol_samples if patrol_samples else isolated_dedup_samples
    sample_source = "independent_patrol" if patrol_samples else "isolated_dedup_fallback"

    audit_58 = _audit_excluded_samples(side_u, cam, g0, g1, g2, audit_legacy_runs) if audit_legacy_runs else []

    if not samples:
        return {
            "status": "not_run_missing_input",
            "samples": 0,
            "sample_source": sample_source,
            "patrol_join_stats": patrol_join_stats,
            "isolated_raw_frames": isolated_raw_count,
            "isolated_dedup_samples": len(isolated_dedup_samples),
            "audit_58_excluded": audit_58,
        }

    eval_g0_092 = _eval_samples_on_projector(g0, samples, "p092")
    eval_g1_092 = _eval_samples_on_projector(g1, samples, "p092")
    eval_g2_092 = _eval_samples_on_projector(g2, samples, "p092")

    # Common-valid intersection where G0, G1, AND G2 are all valid simultaneously
    common_idx = [
        i
        for i in range(len(samples))
        if eval_g0_092["_per_sample_err"][i] is not None
        and eval_g1_092["_per_sample_err"][i] is not None
        and eval_g2_092["_per_sample_err"][i] is not None
    ]
    common_valid_092 = {
        "common_valid_count": len(common_idx),
        "total_samples": len(samples),
        "G0": _summarize_err_list([eval_g0_092["_per_sample_err"][i] for i in common_idx], len(common_idx), 0),
        "G1": _summarize_err_list([eval_g1_092["_per_sample_err"][i] for i in common_idx], len(common_idx), 0),
        "G2": _summarize_err_list([eval_g2_092["_per_sample_err"][i] for i in common_idx], len(common_idx), 0),
    }

    # Per-zone breakdown on full & common-valid sets
    zone_breakdown_092: Dict[str, Any] = {}
    for zname in ("ground", "elevated", "near", "far"):
        z_indices = [i for i, s in enumerate(samples) if zname in s.get("zones", ())]
        if not z_indices:
            continue
        z_sub = [samples[i] for i in z_indices]
        z_common = [i for i in common_idx if zname in samples[i].get("zones", ())]
        zone_breakdown_092[zname] = {
            "total": len(z_sub),
            "common_valid": len(z_common),
            "G0_full": {k: v for k, v in _eval_samples_on_projector(g0, z_sub, "p092").items() if k != "_per_sample_err"},
            "G1_full": {k: v for k, v in _eval_samples_on_projector(g1, z_sub, "p092").items() if k != "_per_sample_err"},
            "G2_full": {k: v for k, v in _eval_samples_on_projector(g2, z_sub, "p092").items() if k != "_per_sample_err"},
            "G0_common": _summarize_err_list([eval_g0_092["_per_sample_err"][i] for i in z_common], len(z_common), 0),
            "G1_common": _summarize_err_list([eval_g1_092["_per_sample_err"][i] for i in z_common], len(z_common), 0),
            "G2_common": _summarize_err_list([eval_g2_092["_per_sample_err"][i] for i in z_common], len(z_common), 0),
        }

    def _strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "_per_sample_err"}

    # Pre-Kalman vs Post-Kalman error strictly on ID-correct subset (plus whole-chain separate)
    clean_raw_errs: List[float] = []
    clean_filt_errs: List[float] = []
    all_obs_true_gt_raw_errs: List[float] = []
    for s in samples:
        if isinstance(s.get("raw_092_cpp"), list) and len(s["raw_092_cpp"]) == 2:
            raw_e = math.hypot(float(s["raw_092_cpp"][0]) - s["gt_xy"][0], float(s["raw_092_cpp"][1]) - s["gt_xy"][1])
            all_obs_true_gt_raw_errs.append(raw_e)
            if s.get("id_correct"):
                clean_raw_errs.append(raw_e)
                if isinstance(s.get("filtered_cpp"), list) and len(s["filtered_cpp"]) == 2:
                    clean_filt_errs.append(
                        math.hypot(float(s["filtered_cpp"][0]) - s["gt_xy"][0], float(s["filtered_cpp"][1]) - s["gt_xy"][1])
                    )

    iso_summary = None
    if isolated_dedup_samples:
        iso_summary = {
            "raw_frames": isolated_raw_count,
            "dedup_unique_checkpoints": len(isolated_dedup_samples),
            "five_tuple_join": {"matched": isolated_5tuple_matched, "total": isolated_5tuple_total},
            "G0_092": _strip(_eval_samples_on_projector(g0, isolated_dedup_samples, "p092")),
            "G1_092": _strip(_eval_samples_on_projector(g1, isolated_dedup_samples, "p092")),
            "G2_092": _strip(_eval_samples_on_projector(g2, isolated_dedup_samples, "p092")),
        }

    return {
        "status": "ok",
        "sample_source": sample_source,
        "samples": len(samples),
        "patrol_join_stats": patrol_join_stats,
        "isolated_dedup_summary": iso_summary,
        "level4_same_px_092": {
            "G0": _strip(eval_g0_092),
            "G1": _strip(eval_g1_092),
            "G2": _strip(eval_g2_092),
        },
        "common_valid_092": common_valid_092,
        "zone_breakdown_092": zone_breakdown_092,
        "level5_fixed_proj_092_vs_100": {
            "G0_092": _strip(eval_g0_092),
            "G0_100": _strip(_eval_samples_on_projector(g0, samples, "p100")),
            "G0_gt_foot": _strip(_eval_samples_on_projector(g0, samples, "p_gt_foot")),
            "G1_092": _strip(eval_g1_092),
            "G1_100": _strip(_eval_samples_on_projector(g1, samples, "p100")),
            "G1_gt_foot": _strip(_eval_samples_on_projector(g1, samples, "p_gt_foot")),
            "G2_092": _strip(eval_g2_092),
            "G2_100": _strip(_eval_samples_on_projector(g2, samples, "p100")),
            "G2_gt_foot": _strip(_eval_samples_on_projector(g2, samples, "p_gt_foot")),
        },
        "level6_pre_vs_post_filter": {
            "all_verified_boxes_raw_cpp": _summarize_err_list(all_obs_true_gt_raw_errs, len(all_obs_true_gt_raw_errs), 0),
            "id_correct_raw_cpp": _summarize_err_list(clean_raw_errs, len(clean_raw_errs), 0),
            "id_correct_filtered_cpp": _summarize_err_list(clean_filt_errs, len(clean_filt_errs), 0),
            "whole_chain_measured_all_ids_raw_cpp": _summarize_err_list(whole_chain_raw_errs, len(whole_chain_raw_errs), 0),
            "whole_chain_measured_all_ids_filtered_cpp": _summarize_err_list(whole_chain_filt_errs, len(whole_chain_filt_errs), 0),
            # Backwards-compatible convenience fields
            "raw_count": len(clean_raw_errs),
            "raw_mean_cm": _summarize_err_list(clean_raw_errs, len(clean_raw_errs), 0)["mean_cm"],
            "filtered_count": len(clean_filt_errs),
            "filtered_mean_cm": _summarize_err_list(clean_filt_errs, len(clean_filt_errs), 0)["mean_cm"],
        },
        "audit_58_excluded": audit_58,
    }


def benchmark_e2_all(
    out_dir: Path,
    *,
    e1a_root: Optional[Path] = None,
    patrol_runs: Sequence[Tuple[str, Path, Optional[Path], Path]] = (),
    audit_legacy_runs: Sequence[Tuple[str, Path, Path, Path]] = (),
) -> Dict[str, Any]:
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
        map_g = np.array([gsa.world_to_vertical_map_cm(p["wx"], p["wy"], side) for p in calib_g], dtype=np.float64)
        H_g_fit, _ = cv2.findHomography(uv_g, map_g, 0)

        uv_e, _ = jitter_uv(calib_e)
        map_e = np.array([gsa.world_to_vertical_map_cm(p["wx"], p["wy"], side) for p in calib_e], dtype=np.float64)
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

        # Level 4/5/6: Unbiased recorded Gazebo boxes
        level456 = benchmark_recorded_boxes(
            side,
            g0,
            g1,
            g2,
            e1a_root=e1a_root,
            patrol_runs=patrol_runs,
            audit_legacy_runs=audit_legacy_runs,
        )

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
        "schema": "uprising.radar.e2_projection_benchmark.v2",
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
        "# Stage 3 E2 RMUC 2027 Unbiased Projection Benchmark (G0 vs G1 vs G2)",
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
        lines.append(f"\n### Level 4/5/6 Unbiased Recorded Gazebo Boxes (status={l4.get('status')}, source={l4.get('sample_source')}, samples={l4.get('samples', 0)})")
        if l4.get("status") == "ok" and l4.get("samples", 0) > 0:
            pjs = l4.get("patrol_join_stats", {})
            if pjs.get("runs", 0) > 0:
                lines.append(
                    f"- Patrol 5-tuple join: diag_frames={pjs['diag_frames']}, eval_5tuple_matched={pjs['eval_5tuple_matched']}, "
                    f"eval_5tuple_unmatched={pjs['eval_5tuple_unmatched']}, observed={pjs['observed_tracks']}, verified={pjs['verified_samples']}, "
                    f"skipped_overlap={pjs['skipped_unjudgeable_overlap']}, whole_chain_measured={pjs['whole_chain_measured_tracks']} "
                    f"(id_ok={pjs['whole_chain_id_correct']}, id_wrong={pjs['whole_chain_id_wrong']})"
                )
            lines.append("\n| Mode / Set | Projector | Valid/Total | Invalid Rate | Mean (cm) | P50 (cm) | P95 (cm) | >=160cm |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
            for pk in ("G0", "G1", "G2"):
                d = l4["level4_same_px_092"][pk]
                lines.append(
                    f"| Full (0.92 px) | {pk} | {d['valid']}/{d['total']} | {d['invalid_rate']:.4f} | "
                    f"{d['mean_cm']} | {d['p50_cm']} | {d['p95_cm']} | {d['ge_160_count']} |"
                )
            cvd = l4["common_valid_092"]
            for pk in ("G0", "G1", "G2"):
                d = cvd[pk]
                lines.append(
                    f"| Common-Valid (0.92 px, N={cvd['common_valid_count']}) | {pk} | {d['valid']}/{d['total']} | 0.0000 | "
                    f"{d['mean_cm']} | {d['p50_cm']} | {d['p95_cm']} | {d['ge_160_count']} |"
                )
            for l5_key, label in (
                ("G0_100", "Box bottom 1.00 px | G0"),
                ("G0_gt_foot", "Ideal GT foot px | G0"),
                ("G1_100", "Box bottom 1.00 px | G1"),
                ("G1_gt_foot", "Ideal GT foot px | G1"),
                ("G2_100", "Box bottom 1.00 px | G2"),
                ("G2_gt_foot", "Ideal GT foot px | G2"),
            ):
                d = l4["level5_fixed_proj_092_vs_100"][l5_key]
                mode_col, proj_col = label.split(" | ")
                lines.append(
                    f"| {mode_col} | {proj_col} | {d['valid']}/{d['total']} | {d['invalid_rate']:.4f} | "
                    f"{d['mean_cm']} | {d['p50_cm']} | {d['p95_cm']} | {d['ge_160_count']} |"
                )
            l6 = l4["level6_pre_vs_post_filter"]
            lines.append(
                f"\n- Pre/Post Filter Decomposition: "
                f"verified_all_raw={l6['all_verified_boxes_raw_cpp']['mean_cm']}cm (P95={l6['all_verified_boxes_raw_cpp']['p95_cm']}cm); "
                f"ID-correct raw={l6['id_correct_raw_cpp']['mean_cm']}cm -> filtered={l6['id_correct_filtered_cpp']['mean_cm']}cm (N={l6['raw_count']}); "
                f"whole-chain measured all-IDs raw={l6['whole_chain_measured_all_ids_raw_cpp']['mean_cm']}cm -> filtered={l6['whole_chain_measured_all_ids_filtered_cpp']['mean_cm']}cm"
            )
            if l4.get("isolated_dedup_summary"):
                iso = l4["isolated_dedup_summary"]
                lines.append(
                    f"- Isolated 1-car dedup checkpoints: raw_frames={iso['raw_frames']} -> unique={iso['dedup_unique_checkpoints']} "
                    f"(G0 mean={iso['G0_092']['mean_cm']}cm, G1 mean={iso['G1_092']['mean_cm']}cm, G2 mean={iso['G2_092']['mean_cm']}cm)"
                )
        for aud in l4.get("audit_58_excluded") or []:
            lines.append(
                f"- Historical >=160cm Exclusion Audit ({Path(aud['eval_path']).name}): excluded={aud['excluded_ge160_total']}, "
                f"categories={aud['category_counts']}, legacy_seq_fallback_joins={aud['legacy_seq_fallback_joins']}, "
                f"true_target_G0={aud['true_target_geometry_err']['G0']['mean_cm']}cm, G2={aud['true_target_geometry_err']['G2']['mean_cm']}cm"
            )
        lines.append("\n### Level 7 Single-Point Latency & Pipeline FPS Impact")
        for pk, ld in s["level7_latency_and_fps"].items():
            lines.append(
                f"- `{pk}`: mean={ld['single_query_mean_ms']}ms, p95={ld['single_query_p95_ms']}ms, est_4car_fps={ld['est_pipeline_fps_4cars']}"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def _parse_run_arg(spec: str, expected_parts: int) -> Tuple[str, Path, Optional[Path], Path]:
    parts = spec.split(":")
    if len(parts) != expected_parts:
        raise ValueError(f"Expected {expected_parts} colon-separated parts in {spec!r}")
    side = normalize_cam_side(parts[0])
    diag_p = Path(parts[1])
    eval_p = Path(parts[2]) if parts[2] else None
    gt_p = Path(parts[3])
    for p in (diag_p, gt_p):
        if not p.is_file():
            raise FileNotFoundError(f"Missing required input file: {p}")
    if eval_p is not None and not eval_p.is_file():
        raise FileNotFoundError(f"Missing required eval file: {eval_p}")
    return (side, diag_p, eval_p, gt_p)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark RMUC 2027 G0 vs G1 vs G2 projection without selection bias")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--e1a-root", type=Path, default=None)
    parser.add_argument(
        "--patrol-run",
        action="append",
        default=[],
        help="Patrol tuple SIDE:DIAG_JSONL:EVAL_JSONL:GT_JSONL (EVAL_JSONL optional empty between colons)",
    )
    parser.add_argument(
        "--audit-legacy-red-patrol",
        action="append",
        default=[],
        help="Historical legacy tuple SIDE:DIAG_JSONL:EVAL_JSONL:GT_JSONL for >=160cm exclusion audit",
    )
    args = parser.parse_args(argv)

    if args.e1a_root is not None and not args.e1a_root.is_dir():
        raise FileNotFoundError(f"--e1a-root directory does not exist: {args.e1a_root}")
    patrol_runs = [_parse_run_arg(s, 4) for s in args.patrol_run]
    audit_runs = [_parse_run_arg(s, 4) for s in args.audit_legacy_red_patrol]

    report = benchmark_e2_all(
        args.out_dir,
        e1a_root=args.e1a_root,
        patrol_runs=patrol_runs,
        audit_legacy_runs=audit_runs,
    )
    print(format_e2_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
