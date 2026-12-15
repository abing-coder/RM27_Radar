import math
import struct
import unittest

import pytest

import vision_telemetry
from RM_serial_py import ser_api


def _pack_frame(cmd_id_u16: int, payload: bytes, seq: int = 1) -> bytes:
    header = bytearray([0xA5])
    header.extend(struct.pack("<H", len(payload)))
    header.append(seq & 0xFF)
    header.append(ser_api.Get_CRC8_Check_Sum(header, 4))
    cmd_bytes = struct.pack("<H", cmd_id_u16)
    body = bytes(header) + cmd_bytes + payload
    crc16 = ser_api.Get_CRC16_Check_Sum(body, len(body))
    return body + struct.pack("<H", crc16)


@pytest.mark.parametrize("side,opponent", [("R", "B"), ("B", "R")])
def test_0305_table_1_36_layout_and_zero_axis(side, opponent):
    samples = {
        opponent + "1": (0, 100),
        opponent + "3": (333, 0),
        opponent + "4": (444, 400),
        opponent + "7": (777, 700),
        side + "1": (101, 102),
        side + "3": (301, 302),
        side + "4": (401, 402),
        side + "7": (701, 702),
    }
    expected = bytearray(48)
    for offset, name in zip((0, 8, 12, 20, 24, 32, 36, 44), samples):
        struct.pack_into("<HH", expected, offset, *samples[name])
    assert ser_api.build_data_radar_all(samples, side) == expected
    assert ser_api.build_data_radar_all({}, side) == bytes(48)


@pytest.mark.parametrize("side", ["R", "B"])
def test_0305_reserved_slots_always_zero_and_sanitize_bad_coords(side):
    samples = {team + role: (123, 456) for team in "RB" for role in "256"}
    samples[side + "1"] = (float("nan"), 100)
    samples[side + "3"] = (9999, -5)
    samples[side + "4"] = (1500, 800)
    payload = ser_api.build_data_radar_all(samples, side)
    assert len(payload) == 48
    assert [struct.unpack_from("<HH", payload, i) for i in (4, 16, 28, 40)] == [(0, 0)] * 4
    # Out-of-range / NaN coords must become (0, 0), not crash or wrap uint16
    assert struct.unpack_from("<HH", payload, 24) == (0, 0)
    assert struct.unpack_from("<HH", payload, 32) == (0, 0)
    assert struct.unpack_from("<HH", payload, 36) == (1500, 800)


@pytest.mark.parametrize("side,sender_id", [("R", 9), ("B", 109)])
def test_0121_decision_packet_13b_content_and_guard(side, sender_id):
    payload = ser_api.build_data_decision(0, side)
    assert len(payload) == 19
    assert len(payload[6:]) == 13
    data_cmd_id, snd, rcv = struct.unpack_from("<HHH", payload, 0)
    assert (data_cmd_id, snd, rcv) == (0x0121, sender_id, 0x8080)
    assert payload[6:] == bytes(13)

    # Non-zero optional decision commands are rejected by default until enabled explicitly.
    with pytest.raises(RuntimeError):
        ser_api.build_data_decision(1, side)

    enabled = ser_api.build_data_decision(1, side, allow_nonzero=True)
    assert len(enabled[6:]) == 13
    assert enabled[6] == 1


def test_020c_parse_radar_mark_data_flags_without_magic_120():
    # Opponent: R/B 1(bit0), 3(bit2), 4(bit3), 7(bit5); Ally: 1(bit6), 3(bit8), 4(bit9), 7(bit11)
    # Include reserved bits 1, 4, 7, 10, 12 to make sure reserved bits are ignored.
    mask = (1 << 0) | (1 << 3) | (1 << 5) | (1 << 8) | (1 << 11) | (1 << 1) | (1 << 12)
    raw = struct.pack("<H", mask)
    parsed = ser_api.parse_radar_mark_data(raw, side="R")
    assert parsed["opponent"]["B1"] is True
    assert parsed["opponent"]["B3"] is False
    assert parsed["opponent"]["B4"] is True
    assert parsed["opponent"]["B7"] is True
    assert parsed["ally"]["R1"] is False
    assert parsed["ally"]["R3"] is True
    assert parsed["ally"]["R4"] is False
    assert parsed["ally"]["R7"] is True
    assert not any(v == 120 for v in parsed["flags_by_robot"].values())


def test_020e_parse_radar_info_8_bytes_mm():
    with pytest.raises(ValueError):
        ser_api.parse_radar_info(b"\x00" * 1)
    # byte0: chances=2 (0b10), opp_vuln=1 (bit2=4), enc=3 (0b11<<3=24), key_mod=1 (32) -> 2+4+24+32=62
    # byte1: fortify_active=1 (bit0=1), fortify_chances=2 (0b010<<1=4) -> 5
    # fortify center/radius in mm: (14000, 7500, 1200)
    raw = struct.pack("<BBHHH", 62, 5, 14000, 7500, 1200)
    info = ser_api.parse_radar_info(raw)
    assert info["double_vulnerability_chance"] == 2
    assert info["opponent_double_vulnerability"] == 1
    assert info["encryption_level"] == 3
    assert info["key_modifiable"] == 1
    assert info["fortify_active"] is True
    assert info["fortify_remaining_chances"] == 2
    assert info["fortify_center_mm"] == (14000, 7500)
    assert info["fortify_radius_mm"] == 1200


def test_0301_multi_robot_rx_filter_sentry_only():
    # Red radar (id 9) accepts only Red sentry (id 7) -> id 9
    assert ser_api.filter_multi_robot_rx(sender_id=7, receiver_id=9, side="R") is True
    assert ser_api.filter_multi_robot_rx(sender_id=1, receiver_id=9, side="R") is False
    assert ser_api.filter_multi_robot_rx(sender_id=107, receiver_id=9, side="R") is False
    assert ser_api.filter_multi_robot_rx(sender_id=7, receiver_id=109, side="R") is False
    # Blue radar (id 109) accepts only Blue sentry (id 107) -> id 109
    assert ser_api.filter_multi_robot_rx(sender_id=107, receiver_id=109, side="B") is True
    assert ser_api.filter_multi_robot_rx(sender_id=103, receiver_id=109, side="B") is False


def test_rate_limiter_4_8_hz_no_reconnect_burst_and_capture_validator():
    limiter = ser_api.RadarRateLimiter(rate_hz=4.8, max_rate_hz=5.0)
    assert limiter.allow(now_s=0.0, connected=True) is True
    assert limiter.allow(now_s=0.10, connected=True) is False
    assert limiter.allow(now_s=0.21, connected=True) is True
    # During link loss, calls are dropped without accruing credit; only 1 packet immediately allowed once >= min_interval
    assert limiter.allow(now_s=0.30, connected=False) is False
    assert limiter.allow(now_s=5.00, connected=True) is True
    assert limiter.allow(now_s=5.05, connected=True) is False

    # Validate captured 0x0305 stream
    good_payload = ser_api.build_data_radar_all({"B1": (1000, 500)}, "R")
    frames = [
        (0.0, _pack_frame(0x0305, good_payload, seq=1)),
        (0.25, _pack_frame(0x0305, good_payload, seq=2)),
        (0.50, _pack_frame(0x0305, good_payload, seq=3)),
    ]
    report = ser_api.validate_0305_capture(frames, max_rate_hz=5.0)
    assert report["ok"] is True

    bad_payload = bytearray(good_payload)
    struct.pack_into("<HH", bad_payload, 4, 123, 456)  # nonzero reserved slot
    bad_frames = [(0.0, _pack_frame(0x0305, bytes(bad_payload), seq=1))]
    bad_report = ser_api.validate_0305_capture(bad_frames, max_rate_hz=5.0)
    assert bad_report["ok"] is False


def test_vision_telemetry_class_mapping_reserved_roles_and_fresh_policy():
    assert vision_telemetry.VALID_2027_ROLES == ("1", "3", "4", "7")
    assert vision_telemetry.RESERVED_V1_ROLES == ("2", "6")
    assert vision_telemetry.map_model_class_name("B1").role_name == "B1"
    assert vision_telemetry.map_model_class_name("R7").role_name == "R7"
    assert vision_telemetry.map_model_class_name("B5").reason == "deprecated_role_5"
    assert vision_telemetry.map_model_class_name("R5").role_name is None  # never mapped to 6 or 7
    assert vision_telemetry.map_model_class_name("R2").reason == "reserved_role_2"

    tel = vision_telemetry.build_vision_telemetry(
        side="R",
        send_map={"B1": (1200, 650), "B2": (999, 999), "B6": (888, 888), "R3": (500, 400), "B5": (111, 222)},
        valid_names={"B1", "B2", "R3"},
        guess_list={"R3": True},
        occlusion_names={"R3"},
        camera_ready=True,
        fps=20.0,
        inference_ms=25.0,
        filter_type="cpp_tracker",
        source_time=100.0,
        observed_at_map={"B1": 100.0, "R3": 98.5},
        publish_policy="fresh_measured_only",
    )
    # 12 v1 keys preserved, reserved roles forced invalid & zero
    assert len(tel["robots"]) == 12
    assert "B5" not in tel["robots"]
    for reserved in ("R2", "R6", "B2", "B6"):
        assert tel["robots"][reserved]["position_cm"] == {"x": 0, "y": 0}
        assert tel["robots"][reserved]["valid"] is False
        assert tel["robots"][reserved]["state"] == "missing"

    # Fresh measured is valid=True with age_s=0.0; hold preserves original observed_at without resetting TTL
    assert tel["robots"]["B1"]["valid"] is True
    assert tel["robots"]["B1"]["state"] == "measured"
    assert tel["robots"]["B1"]["observed_at"] == 100.0
    assert tel["robots"]["B1"]["age_s"] == 0.0

    assert tel["robots"]["R3"]["state"] == "occlusion_hold"
    assert tel["robots"]["R3"]["valid"] is False  # fresh_measured_only default
    assert tel["robots"]["R3"]["observed_at"] == 98.5  # NOT overwritten by 100.0!
    assert tel["robots"]["R3"]["age_s"] == 1.5
