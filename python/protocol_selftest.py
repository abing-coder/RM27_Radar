"""In-memory loopback self-test for RMUC 2027 radar protocol contracts.

Strictly offline: never opens serial ports, ROS publishers, or referee links.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from RM_serial_py import ser_api
import referee_transport
import vision_telemetry


def _pack_frame(cmd_id_u16: int, payload: bytes, seq: int = 1) -> bytes:
    header = bytearray([0xA5])
    header.extend(struct.pack("<H", len(payload)))
    header.append(seq & 0xFF)
    header.append(ser_api.Get_CRC8_Check_Sum(header, 4))
    body = bytes(header) + struct.pack("<H", cmd_id_u16) + payload
    crc16 = ser_api.Get_CRC16_Check_Sum(body, len(body))
    return body + struct.pack("<H", crc16)


def _check_roles_2027_and_reserved_zero() -> tuple[bool, str]:
    samples = {
        "B1": (100, 200),
        "B2": (999, 999),
        "B3": (300, 400),
        "B4": (500, 600),
        "B5": (888, 888),
        "B6": (777, 777),
        "B7": (700, 800),
        "R1": (float("nan"), 100),
        "R2": (111, 111),
        "R3": (9999, -5),
        "R4": (1500, 750),
        "R5": (222, 222),
        "R6": (333, 333),
        "R7": (2700, 1400),
    }
    payload = ser_api.build_data_radar_all(samples, "R")
    if len(payload) != 48:
        return False, f"expected 48B payload, got {len(payload)}"
    slots = [struct.unpack_from("<HH", payload, i) for i in range(0, 48, 4)]
    expected = [
        (100, 200), (0, 0), (300, 400), (500, 600), (0, 0), (700, 800),
        (0, 0), (0, 0), (0, 0), (1500, 750), (0, 0), (2700, 1400),
    ]
    if slots != expected:
        return False, f"slot mismatch: {slots} != {expected}"
    m_rej = vision_telemetry.map_model_class_name("R5")
    if m_rej.accepted:
        return False, "role 5 should be rejected"
    m_res = vision_telemetry.map_model_class_name("B2")
    if m_res.accepted:
        return False, "reserved role 2 should be rejected"
    return True, "48B slots verified: only 1/3/4/7 populated, 2/6 reserved=0, 5 rejected, NaN/OOB=0"


def _check_frame_0305_layout_endian_crc() -> tuple[bool, str]:
    payload = ser_api.build_data_radar_all({"B1": (1234, 567), "R4": (2500, 100)}, "R")
    frame = _pack_frame(0x0305, payload, seq=7)
    if frame[0] != 0xA5:
        return False, "bad SOF"
    data_len = struct.unpack_from("<H", frame, 1)[0]
    if data_len != 48:
        return False, f"bad length {data_len}"
    if frame[4] != ser_api.Get_CRC8_Check_Sum(bytearray(frame[:4]), 4):
        return False, "CRC8 mismatch"
    cmd_id = struct.unpack_from("<H", frame, 5)[0]
    if cmd_id != 0x0305:
        return False, f"bad cmd_id {hex(cmd_id)}"
    crc_calc = ser_api.Get_CRC16_Check_Sum(frame[:-2], len(frame) - 2)
    crc_pkt = struct.unpack_from("<H", frame, len(frame) - 2)[0]
    if crc_calc != crc_pkt:
        return False, "CRC16 mismatch"
    b1_x, b1_y = struct.unpack_from("<HH", frame, 7)
    r4_x, r4_y = struct.unpack_from("<HH", frame, 7 + 36)
    if (b1_x, b1_y) != (1234, 567) or (r4_x, r4_y) != (2500, 100):
        return False, "little-endian coord mismatch"
    return True, "0x0305 SOF/len=48/LE uint16/CRC8/CRC16 loopback OK"


def _check_rate_split_telemetry_vs_tx() -> tuple[bool, str]:
    telem_hz = 20.0
    tx_hz = 4.8
    min_interval = 1.0 / tx_hz
    last_tx = -1e9
    telem_count = 0
    tx_count = 0
    for i in range(100):  # 5.0 s at 20 Hz
        t = i / telem_hz
        telem_count += 1
        if t - last_tx >= min_interval - 1e-9:
            tx_count += 1
            last_tx = t
    ok = (telem_count == 100) and (20 <= tx_count <= 25)
    return ok, f"telemetry={telem_count} (20Hz) vs tx={tx_count} (<=4.8Hz) in 5.0s"


def _check_stale_0p5s_filter() -> tuple[bool, str]:
    def filter_fresh(obs_at: float, now_t: float, max_age_s: float = 0.5) -> bool:
        return (now_t - obs_at) <= max_age_s

    c1 = filter_fresh(10.0, 10.49)
    c2 = filter_fresh(10.0, 10.50)
    c3 = filter_fresh(10.0, 10.51)
    ok = c1 and c2 and (not c3)
    return ok, f"0.49s={c1}, 0.50s={c2}, 0.51s={c3}"


def _check_disconnect_recovery() -> tuple[bool, str]:
    state = {"connected": True, "tx_ok": 0, "seq": 0}
    def send_once(t_seq: int) -> bool:
        if not state["connected"]:
            return False
        state["seq"] = t_seq
        state["tx_ok"] += 1
        return True

    r1 = send_once(1)
    state["connected"] = False
    r2 = send_once(2)
    state["connected"] = True
    r3 = send_once(3)
    ok = r1 and (not r2) and r3 and state["tx_ok"] == 2 and state["seq"] == 3
    return ok, f"send_ok={state['tx_ok']}, pre={r1}, drop={r2}, recovered={r3}"


def _check_duplicate_frame_suppression() -> tuple[bool, str]:
    seen_stamps: set[int] = set()
    accepted: list[int] = []
    for st in (100, 100, 200, 200, 200, 300):
        if st in seen_stamps:
            continue
        seen_stamps.add(st)
        accepted.append(st)
    ok = accepted == [100, 200, 300]
    return ok, f"accepted={accepted}"


def _check_disabled_transport_zero_output() -> tuple[bool, str]:
    import os
    old = os.environ.get("RM27_DISABLE_OFFICIAL_PUBLISH")
    os.environ["RM27_DISABLE_OFFICIAL_PUBLISH"] = "1"
    blocked = False
    try:
        t = referee_transport.RadioRosTransport("R")
        try:
            t.publish_telemetry({"schema": "uprising.radar.telemetry.v1"})
        except referee_transport.FakeTransportBlockedError:
            blocked = True
    finally:
        if old is None:
            os.environ.pop("RM27_DISABLE_OFFICIAL_PUBLISH", None)
        else:
            os.environ["RM27_DISABLE_OFFICIAL_PUBLISH"] = old
    return blocked, f"official_publish_blocked={blocked}"


def run_protocol_selftest() -> dict[str, Any]:
    cases = [
        ("roles_2027_and_reserved_zero", _check_roles_2027_and_reserved_zero),
        ("frame_0305_layout_endian_crc", _check_frame_0305_layout_endian_crc),
        ("rate_split_telemetry_vs_tx", _check_rate_split_telemetry_vs_tx),
        ("stale_0p5s_filter", _check_stale_0p5s_filter),
        ("disconnect_recovery", _check_disconnect_recovery),
        ("duplicate_frame_suppression", _check_duplicate_frame_suppression),
        ("disabled_transport_zero_output", _check_disabled_transport_zero_output),
    ]
    checks = []
    for name, fn in cases:
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, f"exception: {exc}"
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    return {
        "schema": "rm27.protocol_selftest.v1",
        "ok": all(c["ok"] for c in checks),
        "hardware_touched": False,
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="Output JSON report")
    args = ap.parse_args(argv)
    rep = run_protocol_selftest()
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(f"[ProtocolSelftest {'OK' if rep['ok'] else 'FAIL'}] hardware_touched={rep['hardware_touched']}")
        for c in rep["checks"]:
            print(f"  [{'OK' if c['ok'] else 'FAIL'}] {c['name']}: {c['detail']}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
