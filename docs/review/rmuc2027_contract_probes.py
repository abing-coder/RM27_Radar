"""Offline RMUC 2027 wire-layout probes. No camera, serial port or ROS access.

Set RM27_SOURCE_ROOT to a clean export of main to avoid importing the sim branch.
These probes exercise the legacy encoder only. A separate capture is required for radio_ros.
"""
import importlib.util
import os
from pathlib import Path
import struct

import pytest

ROOT = Path(os.environ.get("RM27_SOURCE_ROOT", Path(__file__).resolve().parents[2]))
SPEC = importlib.util.spec_from_file_location(
    "rm27_review_serial", ROOT / "python/RM_serial_py/ser_api.py"
)
serial_api = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(serial_api)


@pytest.mark.parametrize("side,opponent", [("R", "B"), ("B", "R")])
def test_map_layout_and_zero_axis(side, opponent):
    # Table 1-36. Build expected values by explicit byte offsets.
    samples = {
        opponent + "1": (0, 100), opponent + "3": (333, 0),
        opponent + "4": (444, 400), opponent + "7": (777, 700),
        side + "1": (101, 102), side + "3": (301, 302),
        side + "4": (401, 402), side + "7": (701, 702),
    }
    expected = bytearray(48)
    for offset, name in zip((0, 8, 12, 20, 24, 32, 36, 44), samples):
        struct.pack_into("<HH", expected, offset, *samples[name])
    assert serial_api.build_data_radar_all(samples, side) == expected
    assert serial_api.build_data_radar_all({}, side) == bytes(48)


@pytest.mark.parametrize("side", ["R", "B"])
def test_unused_slots_never_carry_coordinates(side):
    # Zeroing reserved fields is our deterministic serialization policy.
    samples = {team + role: (123, 456) for team in "RB" for role in "256"}
    payload = serial_api.build_data_radar_all(samples, side)
    assert len(payload) == 48
    assert [struct.unpack_from("<HH", payload, i) for i in (4, 16, 28, 40)] == [(0, 0)] * 4


@pytest.mark.parametrize("side", ["R", "B"])
def test_decision_content_size(side):
    # Offline, all-zero request. Table 1-34 excludes the 6-byte interaction header.
    payload = serial_api.build_data_decision(0, side)
    assert len(payload[6:]) == 13
