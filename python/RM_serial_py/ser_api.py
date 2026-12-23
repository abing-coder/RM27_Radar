import math
import random
import string
import struct

RADAR_VALID_ROLES = ("1", "3", "4", "7")
MAP_MAX_X_CM = 2800
MAP_MAX_Y_CM = 1500
# RMUC 2027 表 1-36: 48 字节固定偏移; 保留槽 4/6, 16/18, 28/30, 40/42 恒写 0
_TABLE_1_36_OPPONENT_OFFSETS = {"1": 0, "3": 8, "4": 12, "7": 20}
_TABLE_1_36_ALLY_OFFSETS = {"1": 24, "3": 32, "4": 36, "7": 44}
_TABLE_1_36_RESERVED_OFFSETS = (4, 16, 28, 40)

_MARK_OPPONENT_BITS = {"1": 0, "3": 2, "4": 3, "7": 5}
_MARK_ALLY_BITS = {"1": 6, "3": 8, "4": 9, "7": 11}

# CRC8校验表

mapping_table = {
    "R1": 1,
    "R2": 2,
    "R3": 3,
    "R4": 4,
    "R5": 5,
    "R6": 6,
    "R7": 7,
    "B1": 101,
    "B2": 102,
    "B3": 103,
    "B4": 104,
    "B5": 105,
    "B6": 106,
    "B7": 107
}
CRC8_INIT = 0xff
CRC8_TAB = [
    0x00, 0x5e, 0xbc, 0xe2, 0x61, 0x3f, 0xdd, 0x83, 0xc2, 0x9c, 0x7e, 0x20, 0xa3, 0xfd, 0x1f, 0x41,
    0x9d, 0xc3, 0x21, 0x7f, 0xfc, 0xa2, 0x40, 0x1e, 0x5f, 0x01, 0xe3, 0xbd, 0x3e, 0x60, 0x82, 0xdc, 0x23,
    0x7d, 0x9f, 0xc1, 0x42, 0x1c, 0xfe, 0xa0, 0xe1, 0xbf, 0x5d, 0x03, 0x80, 0xde, 0x3c, 0x62, 0xbe, 0xe0,
    0x02, 0x5c, 0xdf, 0x81, 0x63, 0x3d, 0x7c, 0x22, 0xc0, 0x9e, 0x1d, 0x43, 0xa1, 0xff, 0x46, 0x18, 0xfa,
    0xa4, 0x27, 0x79, 0x9b, 0xc5, 0x84, 0xda, 0x38, 0x66, 0xe5, 0xbb, 0x59, 0x07, 0xdb, 0x85, 0x67,
    0x39, 0xba, 0xe4, 0x06, 0x58, 0x19, 0x47, 0xa5, 0xfb, 0x78, 0x26, 0xc4, 0x9a, 0x65, 0x3b, 0xd9, 0x87,
    0x04, 0x5a, 0xb8, 0xe6, 0xa7, 0xf9, 0x1b, 0x45, 0xc6, 0x98, 0x7a, 0x24, 0xf8, 0xa6, 0x44, 0x1a, 0x99,
    0xc7, 0x25, 0x7b, 0x3a, 0x64, 0x86, 0xd8, 0x5b, 0x05, 0xe7, 0xb9,
    0x8c, 0xd2, 0x30, 0x6e, 0xed, 0xb3, 0x51, 0x0f, 0x4e, 0x10, 0xf2, 0xac, 0x2f, 0x71, 0x93, 0xcd, 0x11,
    0x4f, 0xad, 0xf3, 0x70, 0x2e, 0xcc, 0x92, 0xd3, 0x8d, 0x6f, 0x31, 0xb2, 0xec, 0x0e, 0x50, 0xaf, 0xf1,
    0x13, 0x4d, 0xce, 0x90, 0x72, 0x2c, 0x6d, 0x33, 0xd1, 0x8f, 0x0c, 0x52, 0xb0, 0xee, 0x32, 0x6c, 0x8e,
    0xd0, 0x53, 0x0d, 0xef, 0xb1, 0xf0, 0xae, 0x4c, 0x12, 0x91, 0xcf, 0x2d, 0x73, 0xca, 0x94, 0x76, 0x28,
    0xab, 0xf5, 0x17, 0x49, 0x08, 0x56, 0xb4, 0xea, 0x69, 0x37, 0xd5, 0x8b, 0x57, 0x09, 0xeb, 0xb5,
    0x36, 0x68, 0x8a, 0xd4, 0x95, 0xcb, 0x29, 0x77, 0xf4, 0xaa, 0x48, 0x16, 0xe9, 0xb7, 0x55, 0x0b, 0x88,
    0xd6, 0x34, 0x6a, 0x2b, 0x75, 0x97, 0xc9, 0x4a, 0x14, 0xf6, 0xa8,
    0x74, 0x2a, 0xc8, 0x96, 0x15, 0x4b, 0xa9, 0xf7, 0xb6, 0xe8, 0x0a, 0x54, 0xd7, 0x89, 0x6b, 0x35,
]

# CRC16校验表
CRC_INIT = 0xffff
wCRC_Table = [
    0x0000, 0x1189, 0x2312, 0x329b, 0x4624, 0x57ad, 0x6536, 0x74bf,
    0x8c48, 0x9dc1, 0xaf5a, 0xbed3, 0xca6c, 0xdbe5, 0xe97e, 0xf8f7,
    0x1081, 0x0108, 0x3393, 0x221a, 0x56a5, 0x472c, 0x75b7, 0x643e,
    0x9cc9, 0x8d40, 0xbfdb, 0xae52, 0xdaed, 0xcb64, 0xf9ff, 0xe876,
    0x2102, 0x308b, 0x0210, 0x1399, 0x6726, 0x76af, 0x4434, 0x55bd,
    0xad4a, 0xbcc3, 0x8e58, 0x9fd1, 0xeb6e, 0xfae7, 0xc87c, 0xd9f5,
    0x3183, 0x200a, 0x1291, 0x0318, 0x77a7, 0x662e, 0x54b5, 0x453c,
    0xbdcb, 0xac42, 0x9ed9, 0x8f50, 0xfbef, 0xea66, 0xd8fd, 0xc974,
    0x4204, 0x538d, 0x6116, 0x709f, 0x0420, 0x15a9, 0x2732, 0x36bb,
    0xce4c, 0xdfc5, 0xed5e, 0xfcd7, 0x8868, 0x99e1, 0xab7a, 0xbaf3,
    0x5285, 0x430c, 0x7197, 0x601e, 0x14a1, 0x0528, 0x37b3, 0x263a,
    0xdecd, 0xcf44, 0xfddf, 0xec56, 0x98e9, 0x8960, 0xbbfb, 0xaa72,
    0x6306, 0x728f, 0x4014, 0x519d, 0x2522, 0x34ab, 0x0630, 0x17b9,
    0xef4e, 0xfec7, 0xcc5c, 0xddd5, 0xa96a, 0xb8e3, 0x8a78, 0x9bf1,
    0x7387, 0x620e, 0x5095, 0x411c, 0x35a3, 0x242a, 0x16b1, 0x0738,
    0xffcf, 0xee46, 0xdcdd, 0xcd54, 0xb9eb, 0xa862, 0x9af9, 0x8b70,
    0x8408, 0x9581, 0xa71a, 0xb693, 0xc22c, 0xd3a5, 0xe13e, 0xf0b7,
    0x0840, 0x19c9, 0x2b52, 0x3adb, 0x4e64, 0x5fed, 0x6d76, 0x7cff,
    0x9489, 0x8500, 0xb79b, 0xa612, 0xd2ad, 0xc324, 0xf1bf, 0xe036,
    0x18c1, 0x0948, 0x3bd3, 0x2a5a, 0x5ee5, 0x4f6c, 0x7df7, 0x6c7e,
    0xa50a, 0xb483, 0x8618, 0x9791, 0xe32e, 0xf2a7, 0xc03c, 0xd1b5,
    0x2942, 0x38cb, 0x0a50, 0x1bd9, 0x6f66, 0x7eef, 0x4c74, 0x5dfd,
    0xb58b, 0xa402, 0x9699, 0x8710, 0xf3af, 0xe226, 0xd0bd, 0xc134,
    0x39c3, 0x284a, 0x1ad1, 0x0b58, 0x7fe7, 0x6e6e, 0x5cf5, 0x4d7c,
    0xc60c, 0xd785, 0xe51e, 0xf497, 0x8028, 0x91a1, 0xa33a, 0xb2b3,
    0x4a44, 0x5bcd, 0x6956, 0x78df, 0x0c60, 0x1de9, 0x2f72, 0x3efb,
    0xd68d, 0xc704, 0xf59f, 0xe416, 0x90a9, 0x8120, 0xb3bb, 0xa232,
    0x5ac5, 0x4b4c, 0x79d7, 0x685e, 0x1ce1, 0x0d68, 0x3ff3, 0x2e7a,
    0xe70e, 0xf687, 0xc41c, 0xd595, 0xa12a, 0xb0a3, 0x8238, 0x93b1,
    0x6b46, 0x7acf, 0x4854, 0x59dd, 0x2d62, 0x3ceb, 0x0e70, 0x1ff9,
    0xf78f, 0xe606, 0xd49d, 0xc514, 0xb1ab, 0xa022, 0x92b9, 0x8330,
    0x7bc7, 0x6a4e, 0x58d5, 0x495c, 0x3de3, 0x2c6a, 0x1ef1, 0x0f78
]


# CRC8校验
def Get_CRC8_Check_Sum(pchMessage, dwLength):
    ucCRC8 = CRC8_INIT
    for ch in pchMessage[:dwLength]:
        ucIndex = ucCRC8 ^ ch
        ucCRC8 = CRC8_TAB[ucIndex]
    return ucCRC8


# CRC16校验
def Get_CRC16_Check_Sum(pchMessage, dwLength):
    wCRC = CRC_INIT
    for ch in pchMessage[:dwLength]:
        wCRC = ((wCRC >> 8) & 0xFF) ^ wCRC_Table[(wCRC ^ ch) & 0xFF]
    return wCRC


# 雷达数据部分构建示例
def build_data_radar(target_robot_id, target_position_x, target_position_y):
    data = bytearray()
    data.extend(bytearray(struct.pack('H', target_robot_id)))  # 目标机器人ID (小端)
    data.extend(bytearray(struct.pack('f', target_position_x)))  # x坐标 (小端)
    data.extend(bytearray(struct.pack('f', target_position_y)))  # y坐标 (小端)
    return data


def _sanitize_coord_cm(raw_xy):
    """Validate and round an (x, y) tuple in cm; invalid values collapse to (0, 0)."""
    try:
        rx, ry = raw_xy[0], raw_xy[1]
        fx, fy = float(rx), float(ry)
    except (TypeError, ValueError, IndexError):
        return 0, 0
    if not (math.isfinite(fx) and math.isfinite(fy)):
        return 0, 0
    ix, iy = int(round(fx)), int(round(fy))
    if ix < 0 or ix > MAP_MAX_X_CM or iy < 0 or iy > MAP_MAX_Y_CM:
        return 0, 0
    return ix, iy


# 雷达数据部分构建 (RMUC 2027 表 1-36: 0x0305, 48B)
def build_data_radar_all(send_map, state):
    """
    构建 0x0305 的 map_robot_data_t 数据段（24 个 uint16_t，共 48 字节）：
    1) 对方 0..23B: 1号(0/2), 保留(4/6), 3号(8/10), 4号(12/14), 保留(16/18), 7号(20/22)
    2) 己方 24..47B: 1号(24/26), 保留(28/30), 3号(32/34), 4号(36/38), 保留(40/42), 7号(44/46)
    所有保留位强制清零，不承载任何 2/5/6 号坐标。
    """
    side = str(state or "").strip().upper()
    if side not in ("R", "B"):
        raise ValueError(f"Invalid radar side: {state!r}")
    opponent_prefix = "B" if side == "R" else "R"
    ally_prefix = side
    data = bytearray(48)
    safe_map = send_map or {}

    for role, offset in _TABLE_1_36_OPPONENT_OFFSETS.items():
        ix, iy = _sanitize_coord_cm(safe_map.get(f"{opponent_prefix}{role}", (0, 0)))
        struct.pack_into("<HH", data, offset, ix, iy)
    for role, offset in _TABLE_1_36_ALLY_OFFSETS.items():
        ix, iy = _sanitize_coord_cm(safe_map.get(f"{ally_prefix}{role}", (0, 0)))
        struct.pack_into("<HH", data, offset, ix, iy)
    return data



def generate_random_password():
    """生成6位随机密钥，每位为ASCII编码的字母或数字"""
    chars = string.ascii_letters + string.digits  # a-z A-Z 0-9
    password = [ord(random.choice(chars)) for _ in range(6)]
    return password


def build_data_decision(
    radar_cmd,
    state,
    password_cmd=0,
    password=None,
    *,
    fortify_cmd=0,
    fortify_x_mm=0,
    fortify_y_mm=0,
    extra_bytes=None,
    allow_nonzero=False,
):
    """
    构建 0x0301 内部子内容 0x0121 雷达自主决策数据包（6B 交互头 + 13B 内容 = 19B）：
    - 交互头: data_cmd_id=0x0121, sender_id=9(R)/109(B), receiver_id=0x8080
    - 内容 13B (表 1-34): radar_cmd(1B) + password_cmd(1B) + password(6B)
      + fortify_cmd(1B) + fortify_x_mm(uint16 LE) + fortify_y_mm(uint16 LE)
    默认仅放行全零离线模板；非零指令须显式传入 allow_nonzero=True。
    """
    side = str(state or "").strip().upper()
    if side not in ("R", "B"):
        raise ValueError(f"Invalid radar side: {state!r}")
    if password is None:
        pw_bytes = bytes(6)
    else:
        if len(password) != 6:
            raise ValueError("password must contain exactly 6 bytes")
        pw_bytes = bytes(int(b) & 0xFF for b in password)

    if extra_bytes is not None:
        ext = bytes(extra_bytes)
        if len(ext) != 5:
            raise ValueError("extra_bytes for 0x0121 must be exactly 5 bytes")
    else:
        ext = struct.pack("<BHH", int(fortify_cmd) & 0xFF, int(fortify_x_mm) & 0xFFFF, int(fortify_y_mm) & 0xFFFF)

    content = struct.pack("<BB", int(radar_cmd) & 0xFF, int(password_cmd) & 0xFF) + pw_bytes + ext
    assert len(content) == 13
    if not allow_nonzero and any(content):
        raise RuntimeError("Optional 0x0121 decision command is disabled by default; pass allow_nonzero=True explicitly")

    sender_id = 9 if side == "R" else 109
    header = struct.pack("<HHH", 0x0121, sender_id, 0x8080)
    return bytearray(header + content)


# 完整数据包构建
def build_send_packet(data, seq, cmd_id):
    data_length = len(data)
    frame_header = bytearray([0xA5])
    cmd_le = bytearray([cmd_id[1], cmd_id[0]])
    frame_header.extend(struct.pack("<H", data_length))
    frame_header.append(seq & 0xFF)
    frame_header.append(Get_CRC8_Check_Sum(frame_header, 4))
    body = frame_header + cmd_le + data
    crc16 = Get_CRC16_Check_Sum(body, len(body))
    return body + struct.pack("<H", crc16), (seq + 1) % 256


# 单个数据包的特定命令码解析
def receive_packet(serial_data, expected_cmd_id, info):
    # 定义常量

    FRAME_HEADER_LEN = 5  # 帧头长度（SOF + 数据长度 + 序列号 + CRC8校验码）
    FRAME_TAIL_LEN = 2  # 帧尾长度（CRC16校验码）

    # 检查串口数据是否足够包含一个完整的数据包

    # 查找帧头（SOF）
    sof_index = serial_data.find(b'\xA5')
    if sof_index == -1:
        if info:
            print('未找到SOF')
        return None  # 未找到SOF

    if sof_index + FRAME_HEADER_LEN > len(serial_data):
        if info:
            print("数据不足")
        return None
    header = serial_data[sof_index:sof_index + FRAME_HEADER_LEN]
    data_length = int.from_bytes(header[1:3], byteorder='little')
    total_len = FRAME_HEADER_LEN + 2 + data_length + FRAME_TAIL_LEN
    if sof_index + total_len > len(serial_data):
        if info:
            print("数据不足")
        return None
    seq = header[3]
    if Get_CRC8_Check_Sum(header[:-1], FRAME_HEADER_LEN - 1) != header[-1]:
        if info:
            print('CRC8校验失败')
        return None
    cmd_id_bytes = serial_data[sof_index + FRAME_HEADER_LEN:sof_index + FRAME_HEADER_LEN + 2]
    expected_cmd_le = bytes([expected_cmd_id[1], expected_cmd_id[0]])
    if cmd_id_bytes != expected_cmd_le:
        if info:
            print('命令ID不匹配')
        return None
    data_start_index = sof_index + FRAME_HEADER_LEN + 2
    data_end_index = data_start_index + data_length
    data = serial_data[data_start_index:data_end_index]
    frame_tail_bytes = serial_data[data_end_index:data_end_index + FRAME_TAIL_LEN]
    calculated_crc16 = Get_CRC16_Check_Sum(header + cmd_id_bytes + data, FRAME_HEADER_LEN + 2 + data_length)
    received_crc16 = int.from_bytes(frame_tail_bytes, byteorder='little')
    if calculated_crc16 != received_crc16:
        if info:
            print('CRC16校验失败')
        return None
    return cmd_id_bytes, data, seq


def Radar_decision(byte_data):
    # 确保输入是一个字节
    if not isinstance(byte_data, int) or byte_data < 0 or byte_data > 255:
        raise ValueError("输入必须是一个字节（0-255）")

    # 提取第 0-1 位的双倍易伤机会
    double_vulnerability_chance = byte_data & 0b00000011

    # 提取第 2 位的对方双倍易伤状态
    opponent_double_vulnerability = (byte_data & 0b00000100) >> 2

    # 第 3～4 位：己方加密等级（即对方干扰波难度等级），开局为 1，最高为 3；仅解析，主程序不入决策
    encryption_level = (byte_data & 0b00011000) >> 3

    # 提取第 5 位的密钥修改标志
    key_modifiable = (byte_data & 0b00100000) >> 5

    # 提取第 6-7 位（保留位，不使用）
    # reserved_bits = (byte_data & 0b11000000) >> 6

    # 打印结果
    # print(f"双倍易伤机会: {double_vulnerability_chance}")
    # print(f"对方正在被触发双倍易伤: {opponent_double_vulnerability}")
    # print(f"密钥是否可修改: {key_modifiable}")
    return double_vulnerability_chance, opponent_double_vulnerability, encryption_level, key_modifiable


def parse_radar_mark_data(data, side="R"):
    """解析 0x020C (2B uint16 mark_progress, 表 1-22)。保留位忽略，只返回布尔阈值标志。"""
    raw = bytes(data)
    if len(raw) != 2:
        raise ValueError(f"0x020C payload must be 2 bytes, got {len(raw)}")
    our_side = str(side or "R").strip().upper()
    if our_side not in ("R", "B"):
        raise ValueError(f"Invalid side: {side!r}")
    opp_prefix = "B" if our_side == "R" else "R"
    (mask,) = struct.unpack("<H", raw)
    opponent = {f"{opp_prefix}{r}": bool((mask >> bit) & 0x1) for r, bit in _MARK_OPPONENT_BITS.items()}
    ally = {f"{our_side}{r}": bool((mask >> bit) & 0x1) for r, bit in _MARK_ALLY_BITS.items()}
    flags = {}
    flags.update(opponent)
    flags.update(ally)
    return {
        "raw_mask": mask,
        "opponent": opponent,
        "ally": ally,
        "flags_by_robot": flags,
    }


def parse_radar_info(data):
    """解析 0x020E (8B radar_info_t, 表 1-24)，加固区域坐标单位严格保持 mm。"""
    raw = bytes(data)
    if len(raw) != 8:
        raise ValueError(f"0x020E payload must be 8 bytes, got {len(raw)}")
    b0, b1, cx_mm, cy_mm, radius_mm = struct.unpack("<BBHHH", raw)
    return {
        "double_vulnerability_chance": b0 & 0b11,
        "opponent_double_vulnerability": (b0 >> 2) & 0x1,
        "encryption_level": (b0 >> 3) & 0b11,
        "key_modifiable": (b0 >> 5) & 0x1,
        "fortify_active": bool(b1 & 0x1),
        "fortify_remaining_chances": (b1 >> 1) & 0b111,
        "fortify_center_mm": (cx_mm, cy_mm),
        "fortify_radius_mm": radius_mm,
        "unit": "mm",
    }


def filter_multi_robot_rx(sender_id, receiver_id, side):
    """规则表 3-10: 雷达仅接收己方哨兵发往己方雷达的多机通信。"""
    our_side = str(side or "").strip().upper()
    if our_side == "R":
        return int(sender_id) == 7 and int(receiver_id) == 9
    if our_side == "B":
        return int(sender_id) == 107 and int(receiver_id) == 109
    raise ValueError(f"Invalid side: {side!r}")


class RadarRateLimiter:
    """0x0305 上行发送限频器：固定周期、断流丢弃不补发积压。"""

    def __init__(self, rate_hz=4.8, max_rate_hz=5.0):
        self.rate_hz = float(rate_hz)
        self.max_rate_hz = float(max_rate_hz)
        if not (0.0 < self.rate_hz <= self.max_rate_hz <= 5.0):
            raise ValueError(f"Invalid 0x0305 rate_hz={rate_hz}, max_rate_hz={max_rate_hz}")
        self.min_interval_s = 1.0 / self.rate_hz
        self.last_sent_s = None

    def allow(self, now_s, connected=True):
        now_f = float(now_s)
        if not math.isfinite(now_f) or not connected:
            return False
        if self.last_sent_s is None or (now_f - self.last_sent_s) + 1e-9 >= self.min_interval_s:
            self.last_sent_s = now_f
            return True
        return False


def validate_0305_capture(frames, max_rate_hz=5.0):
    """离线核对已抓取的 0x0305 原始帧流：CRC8/CRC16、48B、保留位清零与频率上限。"""
    errors = []
    min_dt = (1.0 / float(max_rate_hz)) - 1e-6 if max_rate_hz > 0 else 0.0
    prev_t = None
    prev_seq = None
    for idx, (ts_s, pkt) in enumerate(frames):
        parsed = receive_packet(bytes(pkt), [0x03, 0x05], info=False)
        if parsed is None:
            errors.append(f"frame[{idx}]: invalid CRC or cmd_id != 0x0305")
            continue
        _, payload, seq = parsed
        if len(payload) != 48:
            errors.append(f"frame[{idx}]: payload len {len(payload)} != 48")
            continue
        for r_off in _TABLE_1_36_RESERVED_OFFSETS:
            rx, ry = struct.unpack_from("<HH", payload, r_off)
            if (rx, ry) != (0, 0):
                errors.append(f"frame[{idx}]: reserved offset {r_off} nonzero ({rx},{ry})")
        for r_off in list(_TABLE_1_36_OPPONENT_OFFSETS.values()) + list(_TABLE_1_36_ALLY_OFFSETS.values()):
            cx, cy = struct.unpack_from("<HH", payload, r_off)
            if cx > MAP_MAX_X_CM or cy > MAP_MAX_Y_CM:
                errors.append(f"frame[{idx}]: offset {r_off} out of bounds ({cx},{cy})")
        if prev_t is not None:
            dt = float(ts_s) - prev_t
            if dt < 0:
                errors.append(f"frame[{idx}]: timestamp went backward ({ts_s} < {prev_t})")
            elif min_dt > 0 and dt < min_dt:
                errors.append(f"frame[{idx}]: rate exceeded (dt={dt:.4f}s < {min_dt:.4f}s)")
        if prev_seq is not None and seq == prev_seq:
            errors.append(f"frame[{idx}]: duplicate seq {seq}")
        prev_t = float(ts_s)
        prev_seq = seq
    return {"ok": len(errors) == 0, "errors": errors, "frame_count": len(frames)}