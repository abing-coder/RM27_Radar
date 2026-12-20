"""Tests for M3 Python blind-zone predictor parity (B0/B1/B2) and stop/safety guards."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from blind_zone_predictor import (
    BlindZoneConfig,
    BlindZoneRoute,
    BlindZoneTrackCache,
    normalize_blind_zone_mode,
    predict_blind_zone,
)


def test_m3_blind_zone_b0_b1_b2_and_guards():
    assert normalize_blind_zone_mode("b0") == "legacy"
    assert normalize_blind_zone_mode("b1") == "pnx_fixed"
    assert normalize_blind_zone_mode("b2") == "route_2027"
    with pytest.raises(ValueError, match="unknown blind_zone.mode"):
        normalize_blind_zone_mode("telepathy")

    cfg_b1 = BlindZoneConfig(
        enabled=True,
        mode="pnx_fixed",
        roles=(1, 7),
        max_blind_seconds=3.0,
        min_speed_cm_s=20.0,
        min_heading_cos=0.5,
        points={"R1": [(500.0, 500.0), (100.0, 500.0)]},
    )
    cache = BlindZoneTrackCache()
    assert predict_blind_zone("B1", "B", cfg_b1, (300, 500), (100, 0), 1.0, 1.5, 0.0, cache).stop_reason == "role_not_allowed"
    assert predict_blind_zone("R1", "B", cfg_b1, (300, 500), (5, 0), 1.0, 1.5, 0.0, cache).stop_reason == "low_speed"
    ok = predict_blind_zone("R1", "B", cfg_b1, (300, 500), (100, 0), 1.0, 1.5, 0.0, cache)
    assert ok.point_cm == (500.0, 500.0)
    assert predict_blind_zone("R1", "B", cfg_b1, (300, 500), (100, 0), 1.0, 5.0, 0.0, cache).stop_reason == "timeout"

    cache.clear()
    assert predict_blind_zone("R1", "B", cfg_b1, (300, 500), (0, 100), 1.0, 1.5, 0.0, cache).stop_reason == "reverse_direction"

    rt1 = BlindZoneRoute("corridor_a", ((100.0, 100.0), (500.0, 100.0)), 80.0, 20.0, 0.8, 5.0)
    cfg_b2 = BlindZoneConfig(enabled=True, mode="route_2027", roles=(1, 7), interior_routes={"R1": [rt1]})
    cache.clear()
    assert predict_blind_zone("R7", "B", cfg_b2, (100, 100), (100, 0), 1.0, 1.5, 0.0, cache).stop_reason == "missing_map"
    assert predict_blind_zone("R1", "B", cfg_b2, (100, 100), (-100, 0), 1.0, 1.5, 0.0, cache).stop_reason == "reverse_direction"
    p1 = predict_blind_zone("R1", "B", cfg_b2, (100, 100), (100, 0), 1.0, 1.0, 0.0, cache)
    p2 = predict_blind_zone("R1", "B", cfg_b2, (100, 100), (100, 0), 1.0, 2.5, 0.0, cache)
    assert p1.point_cm == pytest.approx((100.0, 100.0))
    assert p2.point_cm == pytest.approx((250.0, 100.0))
    assert predict_blind_zone("R1", "B", cfg_b2, (100, 100), (100, 0), 1.0, 5.5, 0.0, cache).stop_reason == "route_finished"

    rt2 = BlindZoneRoute("corridor_b", ((110.0, 100.0), (510.0, 100.0)), 80.0, 20.0, 0.8, 5.0)
    cfg_b2.interior_routes["R1"] = [rt1, rt2]
    cache.clear()
    assert predict_blind_zone("R1", "B", cfg_b2, (105, 100), (100, 0), 1.0, 1.5, 0.0, cache).stop_reason == "ambiguous_entry"
