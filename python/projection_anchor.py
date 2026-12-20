"""Shared localization anchor selector matching cpp/src/projection_anchor.cpp (M2)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple

Box = Tuple[float, float, float, float]
Point = Tuple[float, float]


@dataclass(frozen=True)
class AnchorConfig:
    point_source: str = "car_bottom"
    car_x_ratio: float = 0.5
    car_y_ratio: float = 0.92
    armor_x_ratio: float = 0.5
    armor_y_ratio: float = 1.5
    min_armor_width_px: float = 6.0
    min_armor_height_px: float = 5.0
    min_armor_aspect: float = 0.6
    max_armor_aspect: float = 5.0
    joint_armor_weight: float = 0.5


@dataclass(frozen=True)
class AnchorSelection:
    px: Point
    source_used: str
    fallback_reason: str = ""
    used_fallback: bool = False
    edge_clipped: bool = False


def normalize_point_source(raw: str, *, allow_sim_modes: bool = False) -> str:
    norm = str(raw or "").strip().lower()
    if not norm or norm in ("car_bottom", "car"):
        return "car_bottom"
    if norm in ("armor_bottom", "armor"):
        return "armor_bottom"
    if norm in ("joint_armor_car", "joint"):
        return "joint_armor_car"
    if allow_sim_modes and norm in ("shared_crown", "shared_fused"):
        return norm
    raise ValueError(f"unknown projection.point_source: {raw!r}")


def unmap_roi_box_to_image(
    tile_box: Box,
    crop_x: float,
    crop_y: float,
    scale: float,
    pad_x: float,
    pad_y: float,
    img_w: int = 0,
    img_h: int = 0,
) -> Box:
    s = scale if (math.isfinite(scale) and scale > 1e-9) else 1.0
    x1 = (tile_box[0] - pad_x) / s + crop_x
    y1 = (tile_box[1] - pad_y) / s + crop_y
    x2 = (tile_box[2] - pad_x) / s + crop_x
    y2 = (tile_box[3] - pad_y) / s + crop_y
    if img_w > 0:
        x1 = min(max(x1, 0.0), float(img_w))
        x2 = min(max(x2, 0.0), float(img_w))
    if img_h > 0:
        y1 = min(max(y1, 0.0), float(img_h))
        y2 = min(max(y2, 0.0), float(img_h))
    return (x1, y1, x2, y2)


def _valid_box(box: Box) -> bool:
    x1, y1, x2, y2 = box
    return all(math.isfinite(v) for v in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1


def _clip_point(px: Point, img_w: int, img_h: int) -> Tuple[Point, bool]:
    x, y = px
    clipped = False
    if img_w > 0:
        nx = min(max(x, 0.0), float(img_w))
        if nx != x:
            clipped = True
        x = nx
    if img_h > 0:
        ny = min(max(y, 0.0), float(img_h))
        if ny != y:
            clipped = True
        y = ny
    return (x, y), clipped


def _check_armor_quality(car_box: Box, armor_box: Box, cfg: AnchorConfig) -> str:
    if not _valid_box(armor_box):
        return "invalid_armor_box"
    ax1, ay1, ax2, ay2 = armor_box
    aw, ah = ax2 - ax1, ay2 - ay1
    if aw < cfg.min_armor_width_px or ah < cfg.min_armor_height_px:
        return "armor_too_small"
    aspect = aw / ah
    if aspect < cfg.min_armor_aspect or aspect > cfg.max_armor_aspect:
        return "armor_aspect_invalid"
    cx1, cy1, cx2, cy2 = car_box
    mx = (cx2 - cx1) * 0.15
    my = (cy2 - cy1) * 0.15
    acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
    if acx < cx1 - mx or acx > cx2 + mx or acy < cy1 - my or acy > cy2 + my:
        return "armor_outside_car"
    return ""


def select_best_same_frame_armor(
    same_frame_armors: Sequence[Tuple[Box, float]],
) -> Optional[Box]:
    best_box: Optional[Box] = None
    best_key: Optional[Tuple[float, float, float, float]] = None
    for box, conf in same_frame_armors:
        if not _valid_box(box):
            continue
        area = (box[2] - box[0]) * (box[3] - box[1])
        key = (round(float(conf), 6), round(float(area), 6), -float(box[0]), -float(box[1]))
        if best_key is None or key > best_key:
            best_key = key
            best_box = box
    return best_box


def select_projection_anchor(
    car_box: Box,
    same_frame_armor_box: Optional[Box],
    cfg: AnchorConfig,
    img_w: int = 0,
    img_h: int = 0,
) -> AnchorSelection:
    mode = normalize_point_source(cfg.point_source, allow_sim_modes=True)
    x1, y1, x2, y2 = car_box
    car_pt = (x1 + (x2 - x1) * cfg.car_x_ratio, y1 + (y2 - y1) * cfg.car_y_ratio)

    if mode in ("car_bottom", "shared_crown", "shared_fused"):
        px, clipped = _clip_point(car_pt, img_w, img_h)
        return AnchorSelection(px=px, source_used="car_bottom", edge_clipped=clipped)

    if same_frame_armor_box is None:
        px, clipped = _clip_point(car_pt, img_w, img_h)
        return AnchorSelection(
            px=px,
            source_used="car_bottom",
            fallback_reason="no_same_frame_armor",
            used_fallback=True,
            edge_clipped=clipped,
        )

    err = _check_armor_quality(car_box, same_frame_armor_box, cfg)
    if err:
        px, clipped = _clip_point(car_pt, img_w, img_h)
        return AnchorSelection(
            px=px,
            source_used="car_bottom",
            fallback_reason=err,
            used_fallback=True,
            edge_clipped=clipped,
        )

    ax1, ay1, ax2, ay2 = same_frame_armor_box
    armor_pt = (
        ax1 + (ax2 - ax1) * cfg.armor_x_ratio,
        ay1 + (ay2 - ay1) * cfg.armor_y_ratio,
    )
    if mode == "armor_bottom":
        px, clipped = _clip_point(armor_pt, img_w, img_h)
        return AnchorSelection(px=px, source_used="armor_bottom", edge_clipped=clipped)

    w = min(max(cfg.joint_armor_weight, 0.0), 1.0)
    joint_pt = (
        w * armor_pt[0] + (1.0 - w) * car_pt[0],
        w * armor_pt[1] + (1.0 - w) * car_pt[1],
    )
    px, clipped = _clip_point(joint_pt, img_w, img_h)
    return AnchorSelection(px=px, source_used="joint_armor_car", edge_clipped=clipped)
