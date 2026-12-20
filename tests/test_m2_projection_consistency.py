"""Tests for M2 anchor selection parity between Python and C++, and config parsing consistency."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from projection_anchor import (
    AnchorConfig,
    normalize_point_source,
    select_best_same_frame_armor,
    select_projection_anchor,
    unmap_roi_box_to_image,
)


def test_m2_anchor_exact_reference_cases():
    car = (100.0, 100.0, 300.0, 350.0)
    armor = (150.0, 250.0, 190.0, 270.0)

    a0 = select_projection_anchor(car, armor, AnchorConfig(point_source="car_bottom"), 1600, 1000)
    assert a0.source_used == "car_bottom" and not a0.used_fallback
    assert a0.px == pytest.approx((200.0, 330.0))

    ax = select_projection_anchor(car, armor, AnchorConfig(point_source="car", car_x_ratio=0.25), 1600, 1000)
    assert ax.source_used == "car_bottom"
    assert ax.px == pytest.approx((150.0, 330.0))

    a1 = select_projection_anchor(car, armor, AnchorConfig(point_source="car_bottom", car_y_ratio=1.0), 1600, 1000)
    assert a1.px == pytest.approx((200.0, 350.0))

    a2 = select_projection_anchor(car, armor, AnchorConfig(point_source="armor"), 1600, 1000)
    assert a2.source_used == "armor_bottom" and not a2.used_fallback
    assert a2.px == pytest.approx((170.0, 280.0))

    a3 = select_projection_anchor(car, armor, AnchorConfig(point_source="joint_armor_car"), 1600, 1000)
    assert a3.source_used == "joint_armor_car" and not a3.used_fallback
    assert a3.px == pytest.approx((185.0, 305.0))


def test_m2_roi_unmap_edge_clip_and_fallbacks():
    mapped = unmap_roi_box_to_image((40.0, 60.0, 120.0, 100.0), 100.0, 120.0, 2.0, 10.0, 20.0, 1600, 1000)
    assert mapped == pytest.approx((115.0, 140.0, 155.0, 160.0))

    clipped = select_projection_anchor(
        (100.0, 880.0, 300.0, 1000.0),
        (180.0, 970.0, 220.0, 998.0),
        AnchorConfig(point_source="armor_bottom"),
        1600,
        1000,
    )
    assert clipped.edge_clipped is True
    assert clipped.px[1] == pytest.approx(1000.0)

    fb = select_projection_anchor((100.0, 100.0, 300.0, 350.0), None, AnchorConfig(point_source="armor_bottom"))
    assert fb.used_fallback is True and fb.fallback_reason == "no_same_frame_armor"
    assert fb.source_used == "car_bottom"

    fb_small = select_projection_anchor(
        (100.0, 100.0, 300.0, 350.0),
        (150.0, 250.0, 153.0, 253.0),
        AnchorConfig(point_source="joint_armor_car"),
    )
    assert fb_small.used_fallback is True and fb_small.fallback_reason == "armor_too_small"

    best = select_best_same_frame_armor([
        ((150.0, 250.0, 190.0, 270.0), 0.80),
        ((160.0, 250.0, 210.0, 275.0), 0.80),
    ])
    assert best == (160.0, 250.0, 210.0, 275.0)


def test_m2_unknown_point_source_and_python_main_default():
    with pytest.raises(ValueError, match="unknown projection.point_source"):
        normalize_point_source("bogus")
    with pytest.raises(ValueError, match="unknown projection.point_source"):
        normalize_point_source("shared_fused", allow_sim_modes=False)
    assert normalize_point_source("shared_fused", allow_sim_modes=True) == "shared_fused"

    # python/main.py default car_y_ratio must align with C++ (0.92).
    main_text = (ROOT / "python" / "main.py").read_text(encoding="utf-8")
    assert "projection_cfg.get('car_y_ratio', 0.92)" in main_text
