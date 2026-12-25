"""
标定程序依赖 PyQt5 与 OpenCV。若先加载了用户目录里带 Qt 的 opencv-python，
其 cv2/qt/plugins 会抢占 xcb，导致 PyQt5 无法初始化。必须在 import cv2 之前
指定使用 PyQt5 自带的 Qt 平台插件目录。
"""
import importlib.util
import os
from pathlib import Path
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python"), str(PROJECT_ROOT / "third_party")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _force_pyqt5_qt_plugin_path():
    """将 QT_QPA_PLATFORM_PLUGIN_PATH 指向当前环境内 PyQt5/Qt5/plugins。"""
    spec = importlib.util.find_spec("PyQt5")
    if not spec or not spec.origin:
        return
    pyqt_dir = os.path.dirname(spec.origin)
    plugins = os.path.join(pyqt_dir, "Qt5", "plugins")
    if os.path.isdir(plugins):
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = plugins
    # 避免外部 QT_PLUGIN_PATH 指向 cv2 等错误插件集
    if "QT_PLUGIN_PATH" in os.environ:
        del os.environ["QT_PLUGIN_PATH"]


_force_pyqt5_qt_plugin_path()

import threading
import time

import cv2

# opencv-python（非 headless）在 import 时会改写 QT_QPA_PLATFORM_PLUGIN_PATH，需再次指回 PyQt5
_force_pyqt5_qt_plugin_path()

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QPixmap, QImage, QTextCursor
from PyQt5.QtWidgets import (
    QApplication, QButtonGroup, QGridLayout, QHBoxLayout, QInputDialog, QLabel,
    QMenu, QMessageBox, QPushButton, QRadioButton, QTextEdit, QVBoxLayout, QWidget,
)

from calibration_presets import (
    DEFAULT_PRESET_PATH,
    PRESET_ENVIRONMENT_VARIABLE,
    CalibrationPresetError,
    delete_preset,
    get_preset,
    list_presets,
    save_preset,
)
from calibration_solver import (
    CalibrationValidationError,
    build_calibration_metadata,
    save_calibration_bundle_atomic,
    solve_homography,
)

from launch_policy import CONTROLLED_YAML_RELPATHS, default_offline_config_path

import argparse
import yaml

PROTECTED_CALIB_PREFIXES = (
    "assets/calibration",
    "raw/ultra2025_radar_data/calibration",
)

CONFIG_PATH = None
config = {}
camera_image = None
camera_error = None
state = 'B'


def _default_config_path():
    env = os.environ.get("RADAR_CONFIG_PATH")
    if env:
        return env
    root_cfg = PROJECT_ROOT / "config.yaml"
    if root_cfg.is_file():
        return str(root_cfg)
    return str(default_offline_config_path(PROJECT_ROOT))


def _resolve_calib_target_from_config(cfg, side_key):
    paths_cfg = cfg.get('paths', {}) or {}
    season = str((cfg.get('global', {}) or {}).get('map_season', '') or '').strip()
    presets = {str(k): v for k, v in (paths_cfg.get('map_presets', {}) or {}).items() if isinstance(v, dict)}
    preset_key = 'calib_red' if side_key == 'red' else 'calib_blue'
    if season and season in presets and presets[season].get(preset_key):
        return str(presets[season][preset_key])
    return str((paths_cfg.get('calibration') or {}).get(side_key, '') or '')


def build_arg_parser():
    ap = argparse.ArgumentParser(description="RM27 雷达站两层单应性现场/仿真标定工具")
    ap.add_argument(
        "--config",
        default=_default_config_path(),
        help="YAML 配置文件路径（默认根目录 config.yaml）",
    )
    ap.add_argument("--output", default=None, help="可写标定输出 .npy 路径（禁止覆盖受保护的示例/正式资产）")
    ap.add_argument("--video", default=None, help="覆盖测试视频路径（仅 camera_mode=test）")
    ap.add_argument("--image", default=None, help="覆盖测试图片路径并清除遗留录像路径（仅 camera_mode=test）")
    ap.add_argument("--start-frame", type=int, default=None, help="覆盖视频起始帧号")
    ap.add_argument("--side", choices=("R", "B"), default=None, help="覆盖己方阵营 R/B")
    ap.add_argument("--first-frame-timeout", type=float, default=10.0, help="相机首帧等待超时时间（秒）")
    ap.add_argument("--no-update-config", action="store_true", help="保存标定或切换阵营时不写回 YAML")
    ap.add_argument("--check-input-only", action="store_true", help="仅校验输入源与输出路径后退出，不打开 Qt 窗口")
    return ap


def load_calibration_config(config_path):
    p = Path(config_path)
    if not p.is_file():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with open(p, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    if not isinstance(loaded, dict):
        raise ValueError(f"配置文件根节点必须是映射: {config_path}")
    return loaded


def is_protected_config_path(config_path, repo_root=PROJECT_ROOT):
    target = Path(config_path).resolve()
    root = Path(repo_root).resolve()
    protected = {(root / rel).resolve() for rel in CONTROLLED_YAML_RELPATHS}
    return target in protected


def is_protected_calibration_path(target_path, repo_root=PROJECT_ROOT):
    target = Path(target_path).resolve()
    root = Path(repo_root).resolve()
    if is_protected_config_path(target, repo_root=root):
        return True
    for prefix in PROTECTED_CALIB_PREFIXES:
        base = (root / prefix).resolve()
        try:
            target.relative_to(base)
            return True
        except ValueError:
            continue
    return False


def resolve_writable_calibration_path(target_path, *, side, repo_root=PROJECT_ROOT, output_override=None):
    chosen = output_override if output_override else target_path
    if not chosen:
        raise ValueError("标定输出路径为空")
    chosen_path = Path(chosen)
    resolved = chosen_path.resolve() if chosen_path.is_absolute() else (Path(repo_root).resolve() / chosen_path).resolve()
    if output_override and not chosen_path.is_absolute():
        resolved = chosen_path.resolve()
    if is_protected_calibration_path(resolved, repo_root=repo_root):
        suggestion = f".runtime/calibration/calib_{'red' if side == 'R' else 'blue'}.npy"
        raise ValueError(
            f"Refusing to overwrite protected calibration path: {resolved} "
            f"(请通过 --output {suggestion} 指定可写路径)"
        )
    return resolved


def wait_for_first_frame(get_frame, *, timeout_s=10.0, poll_s=0.05, error_getter=None):
    if timeout_s <= 0.0:
        raise ValueError(f"timeout_s 必须大于 0，实际为 {timeout_s}")
    deadline = time.monotonic() + float(timeout_s)
    while True:
        if error_getter is not None:
            err = error_getter()
            if err:
                raise RuntimeError(str(err))
        frame = get_frame()
        if frame is not None:
            return frame
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for first frame after {timeout_s:.1f}s")
        time.sleep(min(poll_s, max(0.005, deadline - time.monotonic())))


def update_config_state(selected_state, config_path=None):
    """Update global.state atomically while preserving the existing YAML comments."""
    if config_path is None:
        config_path = CONFIG_PATH
    if not config_path:
        raise ValueError("未指定配置文件路径")
    if is_protected_config_path(config_path, repo_root=PROJECT_ROOT):
        raise ValueError(f"Refusing to modify controlled YAML config: {Path(config_path).resolve()}")
    if selected_state not in ('R', 'B'):
        raise ValueError(f"无效的己方阵营: {selected_state}")

    with open(config_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    global_index = next(
        (index for index, line in enumerate(lines) if re.match(r'^global\s*:', line)),
        None,
    )
    if global_index is None:
        raise ValueError("config.yaml 中缺少 global 配置段")

    state_index = None
    for index in range(global_index + 1, len(lines)):
        line = lines[index]
        if line.strip() and not line.lstrip().startswith('#') and not line.startswith((' ', '\t')):
            break
        if re.match(r'^\s+state\s*:', line):
            state_index = index
            break
    if state_index is None:
        raise ValueError("config.yaml 的 global 配置段中缺少 state")

    original = lines[state_index].rstrip('\r\n')
    newline = '\r\n' if lines[state_index].endswith('\r\n') else '\n'
    indent = re.match(r'^(\s*)', original).group(1)
    comment_at = original.find('#')
    comment = original[comment_at:].strip() if comment_at >= 0 else ''
    lines[state_index] = f"{indent}state: '{selected_state}'"
    if comment:
        lines[state_index] += f"  {comment}"
    lines[state_index] += newline

    updated_text = ''.join(lines)
    parsed = yaml.safe_load(updated_text)
    if parsed.get('global', {}).get('state') != selected_state:
        raise ValueError("config.yaml 阵营配置校验失败")

    temporary_path = f"{config_path}.tmp"
    try:
        with open(temporary_path, "w", encoding="utf-8", newline='') as f:
            f.write(updated_text)
        os.replace(temporary_path, config_path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

    if isinstance(config, dict):
        config.setdefault('global', {})['state'] = selected_state


def _decode_image_file_strict(img_path):
    p = Path(img_path)
    if not p.is_file():
        raise FileNotFoundError(f"测试图片不存在或不是常规文件: {img_path}")
    data = p.read_bytes()
    if not data:
        raise ValueError(f"测试图片为空文件: {img_path}")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"测试图片解码失败: {img_path}")
    return image


def _load_hik_sdk():
    """Only load Hikvision SDK when hik camera mode is used."""
    from hik_camera import get_Value, hik_device_serial, image_control, select_hik_device_index, set_Value, \
        start_grab_and_get_data_size

    if sys.platform.startswith("win"):
        from MvImport import MvCameraControl_class as mv
    else:
        from MvImport_Linux import MvCameraControl_class as mv

    globals().update({
        'get_Value': get_Value,
        'hik_device_serial': hik_device_serial,
        'image_control': image_control,
        'select_hik_device_index': select_hik_device_index,
        'set_Value': set_Value,
        'start_grab_and_get_data_size': start_grab_and_get_data_size,
    })
    for name in (
        'MV_CC_DEVICE_INFO_LIST', 'MV_GIGE_DEVICE', 'MV_USB_DEVICE', 'MvCamera',
        'cast', 'POINTER', 'MV_CC_DEVICE_INFO', 'MV_ACCESS_Exclusive',
        'MVCC_INTVALUE_EX', 'memset', 'byref', 'sizeof', 'c_ubyte',
        'MV_FRAME_OUT_INFO_EX',
    ):
        globals()[name] = getattr(mv, name)


def read_test_calibration_image(cfg=None, *, video_override=None, image_override=None, start_frame_override=None):
    active_cfg = config if cfg is None else cfg
    if video_override is not None and image_override is not None:
        raise ValueError("--video 与 --image 互斥，不能同时指定")
    test_cfg = (active_cfg.get('global') or {}).get('test') or {}
    if not isinstance(test_cfg, dict):
        test_cfg = {}

    if image_override is not None:
        if not str(image_override).strip():
            raise ValueError("--image 不能为空")
        image = _decode_image_file_strict(image_override)
        print(f"标定使用显式静态图片: {image_override}, shape={image.shape}")
        return image

    if video_override is not None:
        if not str(video_override).strip():
            raise ValueError("--video 不能为空")
        video_path = str(video_override)
    else:
        video_path = str(test_cfg.get('video_path') or '')

    if video_path:
        vp = Path(video_path)
        if not vp.is_file():
            raise FileNotFoundError(f"测试视频不存在或不是常规文件: {video_path}")
        if vp.stat().st_size == 0:
            raise ValueError(f"测试视频为空文件: {video_path}")
        start_frame = int(start_frame_override) if start_frame_override is not None else int(test_cfg.get('start_frame', 0) or 0)
        if start_frame < 0:
            raise ValueError(f"start_frame 不能为负数: {start_frame}")
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开测试视频: {video_path}")
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                raise ValueError(f"测试视频无有效帧（可能损坏）: {video_path}")
            if start_frame >= total:
                raise ValueError(f"start_frame={start_frame} 越界（总帧数 {total}）: {video_path}")
            if start_frame > 0:
                seek_ok = cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
                actual = cap.get(cv2.CAP_PROP_POS_FRAMES)
                if not seek_ok or abs(actual - float(start_frame)) > 1.5:
                    raise RuntimeError(f"视频跳帧失败: requested={start_frame}, actual={actual}")
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                raise RuntimeError(f"读取测试视频帧失败: {video_path} frame={start_frame}")
            print(f"标定使用测试视频帧: {video_path}, start_frame={start_frame}, shape={frame.shape}")
            return frame
        finally:
            cap.release()

    test_img_path = str(((active_cfg.get('paths') or {}).get('test_img')) or '')
    if not test_img_path:
        raise ValueError("未配置 global.test.video_path 且 paths.test_img 为空")
    image = _decode_image_file_strict(test_img_path)
    print(f"标定使用静态图片: {test_img_path}, shape={image.shape}")
    return image


# 海康相机图像获取线程
def hik_camera_get():
    global camera_image, camera_error
    try:
        _load_hik_sdk()
        deviceList = MV_CC_DEVICE_INFO_LIST()
        tlayerType = MV_GIGE_DEVICE | MV_USB_DEVICE

        ret = MvCamera.MV_CC_EnumDevices(tlayerType, deviceList)
        if ret != 0:
            raise RuntimeError("enum devices fail! ret[0x%x]" % ret)
        if deviceList.nDeviceNum == 0:
            raise RuntimeError("find no hikvision device!")
        print("Find %d devices!" % deviceList.nDeviceNum)

        for i in range(0, deviceList.nDeviceNum):
            mvcc_dev_info = cast(deviceList.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
            if mvcc_dev_info.nTLayerType == MV_GIGE_DEVICE:
                strModeName = "".join(chr(per) for per in mvcc_dev_info.SpecialInfo.stGigEInfo.chModelName if per != 0)
                print(f"\ngige device: [{i}] {strModeName} serial={hik_device_serial(mvcc_dev_info)}")
            elif mvcc_dev_info.nTLayerType == MV_USB_DEVICE:
                strModeName = "".join(chr(per) for per in mvcc_dev_info.SpecialInfo.stUsb3VInfo.chModelName if per != 0)
                print(f"\nu3v device: [{i}] {strModeName} serial={hik_device_serial(mvcc_dev_info)}")

        serial_cfg = config.get('camera_params', {}).get('device_serial')
        allow_fallback = bool(config.get('runtime', {}).get('allow_serial_fallback', False))
        if serial_cfg and not allow_fallback:
            matched_idx = None
            for i in range(0, deviceList.nDeviceNum):
                info = cast(deviceList.pDeviceInfo[i], POINTER(MV_CC_DEVICE_INFO)).contents
                if hik_device_serial(info) == str(serial_cfg).strip():
                    matched_idx = i
                    break
            if matched_idx is None:
                raise RuntimeError(f"未找到指定序列号海康相机: {serial_cfg}")
            nConnectionNum = matched_idx
        else:
            nConnectionNum = select_hik_device_index(deviceList, serial_wanted=serial_cfg, default_index=0)

        cam = MvCamera()
        stDeviceList = cast(deviceList.pDeviceInfo[int(nConnectionNum)], POINTER(MV_CC_DEVICE_INFO)).contents
        ret = cam.MV_CC_CreateHandle(stDeviceList)
        if ret != 0:
            raise RuntimeError("create handle fail! ret[0x%x]" % ret)
        ret = cam.MV_CC_OpenDevice(MV_ACCESS_Exclusive, 0)
        if ret != 0:
            raise RuntimeError("open device fail! ret[0x%x]" % ret)

        print(get_Value(cam, param_type="float_value", node_name="ExposureTime"),
              get_Value(cam, param_type="float_value", node_name="Gain"),
              get_Value(cam, param_type="enum_value", node_name="TriggerMode"),
              get_Value(cam, param_type="float_value", node_name="AcquisitionFrameRate"))

        set_Value(cam, param_type="float_value", node_name="ExposureTime", node_value=config['camera_params']['exposure_time'])
        set_Value(cam, param_type="float_value", node_name="Gain", node_value=config['camera_params']['gain'])
        start_grab_and_get_data_size(cam)
        stParam = MVCC_INTVALUE_EX()
        memset(byref(stParam), 0, sizeof(MVCC_INTVALUE_EX))
        ret = cam.MV_CC_GetIntValueEx("PayloadSize", stParam)
        if ret != 0:
            raise RuntimeError("get payload size fail! ret[0x%x]" % ret)
        nDataSize = stParam.nCurValue
        pData = (c_ubyte * nDataSize)()
        stFrameInfo = MV_FRAME_OUT_INFO_EX()
        memset(byref(stFrameInfo), 0, sizeof(stFrameInfo))
        while True:
            ret = cam.MV_CC_GetOneFrameTimeout(pData, nDataSize, stFrameInfo, 1000)
            if ret == 0:
                image = np.asarray(pData)
                camera_image = image_control(data=image, stFrameInfo=stFrameInfo)
            else:
                print("no data[0x%x]" % ret)
    except Exception as exc:
        camera_error = str(exc)


def video_capture_get():
    global camera_image, camera_error
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        camera_error = "无法打开 USB 相机 index=0"
        return
    try:
        while True:
            ret, img = cam.read()
            if ret and img is not None:
                camera_image = img
                time.sleep(0.016)
    except Exception as exc:
        camera_error = str(exc)
    finally:
        cam.release()


def ros2_camera_get():
    global camera_image, camera_error
    node = None
    try:
        import rclpy
        from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
        from sensor_msgs.msg import Image

        topic = config.get('global', {}).get('ros2_image_topic', '/radar/camera/image_raw')
        if not rclpy.ok():
            rclpy.init()
        node = rclpy.create_node('uprising_radar_calibration_sub')
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        def _cb(msg: Image):
            global camera_image
            arr = np.frombuffer(msg.data, dtype=np.uint8)
            channels = 4 if msg.encoding in ('rgba8', 'bgra8') else (1 if msg.encoding == 'mono8' else 3)
            img = arr.reshape((msg.height, msg.step // channels, channels))[:, :msg.width]
            if msg.encoding == 'rgb8':
                camera_image = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif msg.encoding == 'bgr8':
                camera_image = img.copy()
            elif msg.encoding == 'rgba8':
                camera_image = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
            elif msg.encoding == 'bgra8':
                camera_image = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            elif msg.encoding == 'mono8':
                camera_image = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        node.create_subscription(Image, topic, _cb, qos)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
    except Exception as exc:
        camera_error = str(exc)
    finally:
        if node is not None:
            node.destroy_node()


color = [(255, 255, 255), (0, 255, 0), (0, 0, 255)]


class MyUI(QWidget):
    def __init__(self, *, output_override=None, config_path=None, update_config_enabled=True):
        super().__init__()
        self.capturing = True
        self.output_override = output_override
        self.config_path = config_path or CONFIG_PATH
        self.update_config_enabled = bool(update_config_enabled)
        self.points_per_layer = max(4, int(config.get('calibration', {}).get('points_per_layer', 4)))
        self.preset_path = DEFAULT_PRESET_PATH
        self.dragging_point = None
        self.initUI()
        requested_preset = os.environ.get(PRESET_ENVIRONMENT_VARIABLE, '').strip()
        if requested_preset:
            QTimer.singleShot(0, lambda: self.import_preset(requested_preset, confirm=False))

    def initUI(self):
        # 左上角部分
        self.state = state if state in ('R', 'B') else 'B'
        self.left_top_label = QLabel(self)
        self.left_top_label.setFixedSize(1350, 1000)
        self.left_top_label.setStyleSheet("border: 2px solid black;")
        self.left_top_label.mousePressEvent = self.left_top_clicked
        self.left_top_label.mouseMoveEvent = self.left_top_dragged
        self.left_top_label.mouseReleaseEvent = self.left_top_released
        self.image_points = [[None for _ in range(self.points_per_layer)] for _ in range(2)]
        self.map_points = [[None for _ in range(self.points_per_layer)] for _ in range(2)]
        self.image_counts = [0, 0]
        self.map_counts = [0, 0]
        self.click_history = []
        # 右上角部分
        self.right_top_label = QLabel(self)
        self.right_top_label.setFixedSize(550, 900)
        self.right_top_label.setStyleSheet("border: 2px solid black;")
        self.right_top_label.mousePressEvent = self.right_top_clicked
        self.right_top_label.mouseMoveEvent = self.right_top_dragged
        self.right_top_label.mouseReleaseEvent = self.right_top_released

        # 左下角部分
        self.left_bottom_text = QTextEdit(self)
        self.left_bottom_text.setFixedSize(300, 60)

        # 右下角部分
        self.button1 = QPushButton('开始标定', self)
        self.button1.setFixedSize(100, 30)
        self.button1.clicked.connect(self.button1_clicked)

        self.button2 = QPushButton('切换高度', self)
        self.button2.setFixedSize(100, 30)
        self.button2.clicked.connect(self.button2_clicked)

        self.button3 = QPushButton('地图预制', self)
        self.button3.setFixedSize(100, 30)
        self.preset_menu = QMenu(self.button3)
        self.import_preset_action = self.preset_menu.addAction('导入地图预制方案')
        self.save_preset_action = self.preset_menu.addAction('保存当前地图点为预制')
        self.delete_preset_action = self.preset_menu.addAction('删除地图预制方案')
        self.import_preset_action.triggered.connect(self.choose_and_import_preset)
        self.save_preset_action.triggered.connect(self.save_current_preset)
        self.delete_preset_action.triggered.connect(self.choose_and_delete_preset)
        self.button3.setMenu(self.preset_menu)

        self.button4 = QPushButton('保存计算', self)
        self.button4.setFixedSize(100, 30)
        self.button4.clicked.connect(self.button4_clicked)

        self.button5 = QPushButton('撤回', self)
        self.button5.setFixedSize(100, 30)
        self.button5.clicked.connect(self.undo_last_point)

        self.opponent_label = QLabel('对方', self)
        self.opponent_red = QRadioButton('红方', self)
        self.opponent_blue = QRadioButton('蓝方', self)
        self.opponent_group = QButtonGroup(self)
        self.opponent_group.addButton(self.opponent_red)
        self.opponent_group.addButton(self.opponent_blue)
        self.opponent_red.setChecked(self.state == 'B')
        self.opponent_blue.setChecked(self.state == 'R')
        self.opponent_red.clicked.connect(lambda: self.select_opponent('R'))
        self.opponent_blue.clicked.connect(lambda: self.select_opponent('B'))

        opponent_widget = QWidget(self)
        opponent_layout = QHBoxLayout(opponent_widget)
        opponent_layout.setContentsMargins(0, 0, 0, 0)
        opponent_layout.addWidget(self.opponent_label)
        opponent_layout.addWidget(self.opponent_red)
        opponent_layout.addWidget(self.opponent_blue)
        self.height = 0
        self.T = []

        # _,left_image = self.camera_capture.read()
        left_image = camera_image

        # 记录缩放比例
        self.left_scale_x = left_image.shape[1] / 1350.0
        self.left_scale_y = left_image.shape[0] / 1000.0

        left_image = cv2.cvtColor(left_image, cv2.COLOR_BGR2RGB)
        self.left_image = cv2.resize(left_image, (1350, 1000))
        self.left_base_image = self.left_image.copy()
        self.load_side_assets()
        # 缩放图像
        self.update_images()

        self.camera_timer = QTimer(self)
        self.camera_timer.timeout.connect(self.update_camera)
        self.camera_timer.start(50)  # 50毫秒更新一次相机
        # 设置按钮样式
        self.set_button_style(self.button1)
        self.set_button_style(self.button2)
        self.set_button_style(self.button3)
        self.set_button_style(self.button4)
        self.set_button_style(self.button5)
        self.opponent_label.setStyleSheet("font-size: 16px;")
        self.opponent_red.setStyleSheet("font-size: 16px;")
        self.opponent_blue.setStyleSheet("font-size: 16px;")

        grid_layout = QGridLayout()
        grid_layout.addWidget(self.button1, 0, 0)
        grid_layout.addWidget(self.button2, 0, 1)
        grid_layout.addWidget(self.button3, 1, 0)
        grid_layout.addWidget(self.button4, 1, 1)
        grid_layout.addWidget(self.button5, 2, 0)
        grid_layout.addWidget(opponent_widget, 2, 1)

        buttons_and_text_widget = QWidget()

        hbox_buttons_and_text = QHBoxLayout(buttons_and_text_widget)
        hbox_buttons_and_text.addLayout(grid_layout)
        hbox_buttons_and_text.addWidget(self.left_bottom_text)

        vbox_left = QVBoxLayout()
        vbox_left.addWidget(self.left_top_label)

        vbox_right = QVBoxLayout()
        vbox_right.addWidget(self.right_top_label)
        vbox_right.addWidget(buttons_and_text_widget)

        hbox = QHBoxLayout()
        hbox.addLayout(vbox_left)
        hbox.addLayout(vbox_right)

        self.setLayout(hbox)
        self.setGeometry(0, 0, 1900, 1000)
        self.setWindowTitle('Calibration UI')
        self.setWindowFlags(Qt.FramelessWindowHint)
        self.show()

    def load_side_assets(self):
        side_key = 'red' if self.state == 'R' else 'blue'
        raw_save = _resolve_calib_target_from_config(config, side_key)
        self.save_path = str(
            resolve_writable_calibration_path(
                raw_save, side=self.state, repo_root=PROJECT_ROOT, output_override=self.output_override
            )
        )
        paths_cfg = config.get('paths', {}) or {}
        resolved_maps = dict(paths_cfg.get('map_images', {}) or {})
        season = str((config.get('global', {}) or {}).get('map_season', '') or '').strip()
        presets = {str(k): v for k, v in (paths_cfg.get('map_presets', {}) or {}).items() if isinstance(v, dict)}
        if season and season in presets:
            resolved_maps.update(presets[season])
        right_image_path = resolved_maps[side_key]
        right_image = cv2.imread(right_image_path)
        if right_image is None:
            raise FileNotFoundError(f"无法读取标定地图: {right_image_path}")
        self.map_mask_path = resolved_maps.get('mask', '')
        self.map_season = season
        self.map_image_shape = (int(right_image.shape[1]), int(right_image.shape[0]))  # (width, height)

        self.right_scale_x = right_image.shape[1] / 550.0
        self.right_scale_y = right_image.shape[0] / 900.0
        right_image = cv2.cvtColor(right_image, cv2.COLOR_BGR2RGB)
        self.right_image = cv2.resize(right_image, (550, 900))
        self.right_base_image = self.right_image.copy()

    def select_opponent(self, opponent_state):
        selected_state = 'B' if opponent_state == 'R' else 'R'
        if not self.capturing:
            self.append_text('已开始标定，不能切换对方阵营')
            self.opponent_red.setChecked(self.state == 'B')
            self.opponent_blue.setChecked(self.state == 'R')
            return
        self.opponent_red.setChecked(opponent_state == 'R')
        self.opponent_blue.setChecked(opponent_state == 'B')
        if selected_state == self.state:
            return

        self.state = selected_state
        self.load_side_assets()
        if self.update_config_enabled and self.config_path and not is_protected_config_path(self.config_path, repo_root=PROJECT_ROOT):
            update_config_state(self.state, config_path=self.config_path)
        self.redraw_points()
        opponent_name = '红方' if opponent_state == 'R' else '蓝方'
        own_name = '蓝方' if self.state == 'B' else '红方'
        self.append_text(f'对方已选{opponent_name}，己方为{own_name}')

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.close()
        elif event.key() in (Qt.Key_Backspace, Qt.Key_Z) and not self.capturing:
            self.undo_last_point()
        elif event.key() == Qt.Key_Space and sys.platform.startswith("linux"):
            os.system("xdotool key Escape")

    def update_images(self):

        left_pixmap = self.convert_cvimage_to_pixmap(self.left_image)
        self.left_top_label.setPixmap(left_pixmap)


        right_pixmap = self.convert_cvimage_to_pixmap(self.right_image)
        self.right_top_label.setPixmap(right_pixmap)

    def update_camera(self):
        if self.capturing:
            img0 = camera_image
            left_image = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
            self.left_image = cv2.resize(left_image, (1350, 1000))
            self.left_base_image = self.left_image.copy()
            self.update_images()

    def redraw_points(self):
        self.left_image = self.left_base_image.copy()
        self.right_image = self.right_base_image.copy()
        for height in range(2):
            for index, point in enumerate(self.image_points[height]):
                if point is None:
                    continue
                x, y = point
                px = int(x / self.left_scale_x)
                py = int(y / self.left_scale_y)
                cv2.circle(self.left_image, (px, py), 4, color[height], -1)
                cv2.putText(self.left_image, str(index), (px, py), cv2.FONT_HERSHEY_SIMPLEX, 1, color[height], 3)
            for index, point in enumerate(self.map_points[height]):
                if point is None:
                    continue
                x, y = point
                px = int(x / self.right_scale_x)
                py = int(y / self.right_scale_y)
                cv2.circle(self.right_image, (px, py), 4, color[height], -1)
                cv2.putText(self.right_image, str(index), (px, py), cv2.FONT_HERSHEY_SIMPLEX, 1, color[height], 2)
        self.update_images()

    def _point_storage(self, kind):
        if kind == 'image':
            return self.image_points, self.image_counts
        return self.map_points, self.map_counts

    def _record_point(self, kind, height, index, point):
        points, counts = self._point_storage(kind)
        previous_point = points[height][index]
        points[height][index] = point
        if previous_point is None:
            counts[height] += 1
        self.click_history.append((kind, height, index, previous_point))
        return previous_point

    def _nearest_point_index(self, kind, height, display_x, display_y, threshold=20):
        points, _ = self._point_storage(kind)
        scale_x = self.left_scale_x if kind == 'image' else self.right_scale_x
        scale_y = self.left_scale_y if kind == 'image' else self.right_scale_y
        candidates = []
        for index, point in enumerate(points[height]):
            if point is None:
                continue
            point_x = point[0] / scale_x
            point_y = point[1] / scale_y
            distance_squared = (point_x - display_x) ** 2 + (point_y - display_y) ** 2
            candidates.append((distance_squared, index))
        if not candidates:
            return None
        distance_squared, index = min(candidates)
        return index if distance_squared <= threshold ** 2 else None

    def _begin_point_drag(self, kind, event):
        if self.capturing or event.button() != Qt.LeftButton:
            return False
        index = self._nearest_point_index(
            kind,
            self.height,
            event.pos().x(),
            event.pos().y(),
        )
        if index is None:
            return False
        points, _ = self._point_storage(kind)
        self.dragging_point = (
            kind,
            self.height,
            index,
            tuple(points[self.height][index]),
        )
        return True

    def _drag_point(self, kind, event):
        if self.dragging_point is None or self.dragging_point[0] != kind:
            return
        if hasattr(event, 'buttons') and not (event.buttons() & Qt.LeftButton):
            return
        _, height, index, _ = self.dragging_point
        scale_x = self.left_scale_x if kind == 'image' else self.right_scale_x
        scale_y = self.left_scale_y if kind == 'image' else self.right_scale_y
        label = self.left_top_label if kind == 'image' else self.right_top_label
        display_x = min(max(0, event.pos().x()), label.width() - 1)
        display_y = min(max(0, event.pos().y()), label.height() - 1)
        point = (
            int(display_x * scale_x),
            int(display_y * scale_y),
        )
        points, _ = self._point_storage(kind)
        points[height][index] = point
        self.redraw_points()

    def _finish_point_drag(self, kind, event):
        if self.dragging_point is None or self.dragging_point[0] != kind:
            return
        drag = self.dragging_point
        self._drag_point(kind, event)
        self.dragging_point = None
        _, height, index, original_point = drag
        points, _ = self._point_storage(kind)
        current_point = tuple(points[height][index])
        if current_point == original_point:
            return
        self.click_history.append((kind, height, index, original_point))
        point_name = '图像点' if kind == 'image' else '地图点'
        self.append_text(
            f'修改{point_name} {height}-{index}：'
            f'({current_point[0]}, {current_point[1]})'
        )

    def undo_last_point(self):
        if self.capturing:
            return
        if not self.click_history:
            self.append_text('没有可撤回的标定点')
            return
        kind, height, index, previous_point = self.click_history.pop()
        points, counts = self._point_storage(kind)
        if previous_point is None:
            points[height][index] = None
            counts[height] = max(0, counts[height] - 1)
        else:
            points[height][index] = previous_point
        point_name = '图像点' if kind == 'image' else '地图点'
        action_name = '撤回' if previous_point is None else '还原'
        self.append_text(f'{action_name}{point_name} {height}-{index}')
        self.height = height
        self.redraw_points()

    def left_top_clicked(self, event):
        # 图像点击事件
        if not self.capturing:
            if self._begin_point_drag('image', event):
                return
            if self.image_counts[self.height] >= self.points_per_layer:
                self.append_text('图像点已满；可拖动已有编号点进行修改')
                return
            x = int(event.pos().x() * self.left_scale_x)
            y = int(event.pos().y() * self.left_scale_y)
            index = self.image_points[self.height].index(None)
            self._record_point('image', self.height, index, (x, y))
            self.redraw_points()
            self.append_text(f'图像点 {self.height}-{index}：({x}, {y})')

    def left_top_dragged(self, event):
        self._drag_point('image', event)

    def left_top_released(self, event):
        self._finish_point_drag('image', event)

    def right_top_clicked(self, event):
        # 地图点击事件
        if not self.capturing:
            if self._begin_point_drag('map', event):
                return
            if self.map_counts[self.height] >= self.points_per_layer:
                self.append_text('地图点已满；可拖动已有编号点进行修改')
                return
            x = int(event.pos().x() * self.right_scale_x)
            y = int(event.pos().y() * self.right_scale_y)
            index = self.map_points[self.height].index(None)
            self._record_point('map', self.height, index, (x, y))
            self.redraw_points()
            self.append_text(f'地图点 {self.height}-{index}：({x}, {y})')

    def right_top_dragged(self, event):
        self._drag_point('map', event)

    def right_top_released(self, event):
        self._finish_point_drag('map', event)

    def button1_clicked(self):
        # 按钮1点击事件
        if not self.capturing:
            return
        self.append_text('开始标定')
        self.capturing = False
        self.button1.setEnabled(False)
        for button in self.opponent_group.buttons():
            button.setEnabled(False)

        print('开始标定')

    def button2_clicked(self):
        # 按钮2点击事件
        self.append_text('切换高度')
        self.height = (self.height + 1) % 2
        print('切换高度')

    def button3_clicked(self):
        self.choose_and_import_preset()

    def _matching_presets(self, require_current_point_count=True):
        point_count = self.points_per_layer if require_current_point_count else None
        return list_presets(
            self.preset_path,
            side=self.state,
            points_per_layer=point_count,
        )

    def _choose_preset(self, title, require_current_point_count=True):
        try:
            presets = self._matching_presets(require_current_point_count)
        except CalibrationPresetError as error:
            QMessageBox.critical(self, '地图预制方案读取失败', str(error))
            return None
        if not presets:
            own_name = '红方' if self.state == 'R' else '蓝方'
            count_hint = (
                f'、每层 {self.points_per_layer} 点'
                if require_current_point_count else ''
            )
            QMessageBox.information(
                self,
                title,
                f'暂无适用于己方{own_name}{count_hint}的地图预制方案。',
            )
            return None

        labels = [
            (
                preset['name']
                if require_current_point_count
                else f"{preset['name']}（{preset['points_per_layer']} 点/层）"
            )
            for preset in presets
        ]
        selected_label, accepted = QInputDialog.getItem(
            self,
            title,
            '选择方案：',
            labels,
            0,
            False,
        )
        if not accepted:
            return None
        return presets[labels.index(selected_label)]

    def choose_and_import_preset(self):
        preset = self._choose_preset('导入地图预制方案')
        if preset is not None:
            self.import_preset(preset['name'])

    def import_preset(self, name, confirm=True):
        try:
            preset = get_preset(name, self.state, self.preset_path)
        except CalibrationPresetError as error:
            QMessageBox.critical(self, '导入地图预制方案失败', str(error))
            self.append_text(f'导入地图预制方案失败：{error}')
            return False
        if preset['points_per_layer'] != self.points_per_layer:
            message = (
                f"方案“{preset['name']}”为每层 {preset['points_per_layer']} 点，"
                f'当前设置为每层 {self.points_per_layer} 点，不能导入。'
            )
            QMessageBox.warning(self, '导入地图预制方案失败', message)
            self.append_text(message)
            return False

        has_current_map_points = any(self.map_counts)
        if confirm and has_current_map_points:
            choice = QMessageBox.question(
                self,
                '替换当前地图点',
                f"导入“{preset['name']}”会替换当前已选地图点，是否继续？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if choice != QMessageBox.Yes:
                return False

        self.map_points = [
            [tuple(point) for point in layer]
            for layer in preset['map_points']
        ]
        self.map_counts = [len(layer) for layer in self.map_points]
        self.click_history = [
            action for action in self.click_history if action[0] != 'map'
        ]
        for height in range(2):
            for index in range(self.points_per_layer):
                self.click_history.append(('map', height, index, None))
        self.dragging_point = None
        self.height = 0
        if self.capturing:
            self.button1_clicked()
        self.redraw_points()
        message = (
            f"已导入地图预制方案“{preset['name']}”；"
            '图像点仍需手动标定，地图点可拖动修改或按原方式撤回重选'
        )
        self.append_text(message)
        print(message)
        return True

    def save_current_preset(self):
        for height in range(2):
            if self.map_counts[height] != self.points_per_layer:
                QMessageBox.warning(
                    self,
                    '无法保存地图预制方案',
                    (
                        '请先完成两个高度层的全部地图点。\n'
                        f'高度 {height}：地图点 '
                        f'{self.map_counts[height]}/{self.points_per_layer}'
                    ),
                )
                return

        name, accepted = QInputDialog.getText(
            self,
            '保存地图预制方案',
            '方案名称：',
        )
        if not accepted:
            return
        normalized_name = name.strip()
        try:
            existing_names = {
                preset['name']
                for preset in self._matching_presets(require_current_point_count=False)
            }
        except CalibrationPresetError as error:
            QMessageBox.critical(self, '地图预制方案读取失败', str(error))
            return

        overwrite = normalized_name in existing_names
        if overwrite:
            choice = QMessageBox.question(
                self,
                '覆盖地图预制方案',
                f'己方当前阵营已存在“{normalized_name}”，是否覆盖？',
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if choice != QMessageBox.Yes:
                return
        try:
            preset = save_preset(
                normalized_name,
                self.state,
                self.map_points,
                path=self.preset_path,
                overwrite=overwrite,
            )
        except (CalibrationPresetError, OSError) as error:
            QMessageBox.critical(self, '保存地图预制方案失败', str(error))
            return
        message = f"已保存地图预制方案“{preset['name']}”"
        self.append_text(message)
        QMessageBox.information(self, '地图预制方案已保存', message)

    def choose_and_delete_preset(self):
        preset = self._choose_preset(
            '删除地图预制方案',
            require_current_point_count=False,
        )
        if preset is None:
            return
        choice = QMessageBox.question(
            self,
            '删除地图预制方案',
            f"确定删除“{preset['name']}”吗？此操作无法撤回。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if choice != QMessageBox.Yes:
            return
        try:
            delete_preset(preset['name'], self.state, self.preset_path)
        except (CalibrationPresetError, OSError) as error:
            QMessageBox.critical(self, '删除地图预制方案失败', str(error))
            return
        self.append_text(f"已删除地图预制方案“{preset['name']}”")

    def button4_clicked(self):
        # 按钮4点击事件
        self.T = []
        print(self.image_points)
        print(self.map_points)
        matrices = []
        fits = []
        src_img_size = (
            int(round(1350.0 * self.left_scale_x)),
            int(round(1000.0 * self.left_scale_y)),
        )
        map_w, map_h = getattr(self, 'map_image_shape', (1500, 2800))
        calib_cfg = config.get('calibration', {}) or {}
        ransac_thresh = float(calib_cfg.get('ransac_reproj_thresh', 5.0))
        for i in range(0, 2):
            if self.image_counts[i] != self.points_per_layer or self.map_counts[i] != self.points_per_layer:
                msg = (
                    f"高度 {i} 点数不足：图像点 {self.image_counts[i]}/{self.points_per_layer}, "
                    f"地图点 {self.map_counts[i]}/{self.points_per_layer}"
                )
                self.append_text(msg)
                print(msg)
                return
            try:
                fit = solve_homography(
                    self.image_points[i],
                    self.map_points[i],
                    side=self.state,
                    img_size=src_img_size,
                    map_origin=(0.0, 0.0),
                    map_span=(float(map_w), float(map_h)),
                    ransac_reproj_thresh=ransac_thresh,
                    check_orientation=bool(calib_cfg.get('check_orientation', False)),
                )
            except CalibrationValidationError as exc:
                msg = f"高度 {i} 标定校验失败：{exc}"
                self.append_text(msg)
                print(msg)
                return
            self.T.append(fit.matrix)
            matrices.append(fit.matrix)
            fits.append(fit)
            mode_tag = "4pt-compat" if fit.is_four_point_compat else f"RANSAC+LS({int(fit.inlier_mask.sum())}/{fit.inlier_mask.size})"
            print(
                f"height={i} [{mode_tag}] reprojection error px: "
                f"mean={fit.reproj_mean_px:.2f}, p95={fit.reproj_p95_px:.2f}, max={fit.reproj_max_px:.2f}"
            )

        points_save_path = self.save_path.replace('.npy', '_points.npz')
        meta = build_calibration_metadata(
            side=self.state,
            map_season=getattr(self, 'map_season', ''),
            map_mask_path=getattr(self, 'map_mask_path', ''),
            image_width=src_img_size[0],
            image_height=src_img_size[1],
            origin_x=0.0,
            origin_y=0.0,
            span_x=float(map_w),
            span_y=float(map_h),
            unit='cm' if (map_w, map_h) == (1500, 2800) else 'map_px',
            intrinsics_source=str(calib_cfg.get('intrinsics_source', 'unknown')),
            distortion_source=str(calib_cfg.get('distortion_source', 'none')),
            undistorted=bool(calib_cfg.get('undistorted', False)),
            ground_fit=fits[0],
            elevated_fit=fits[1],
            ground_points_count=self.points_per_layer,
            elevated_points_count=self.points_per_layer,
        )
        try:
            safe_save = str(
                resolve_writable_calibration_path(
                    self.save_path, side=self.state, repo_root=PROJECT_ROOT, output_override=self.output_override
                )
            )
            points_save_path = safe_save.replace('.npy', '_points.npz')
            meta_path = save_calibration_bundle_atomic(
                safe_save,
                np.array(matrices, dtype=np.float64),
                meta,
                points_npz_path=points_save_path,
                points_payload={
                    'matrices': np.array(matrices, dtype=np.float64),
                    'image_points': np.array(self.image_points, dtype=np.float32),
                    'map_points': np.array(self.map_points, dtype=np.float32),
                },
            )
            if self.update_config_enabled and self.config_path and not is_protected_config_path(self.config_path, repo_root=PROJECT_ROOT):
                update_config_state(self.state, config_path=self.config_path)
        except Exception as exc:
            msg = f"保存标定失败（旧标定已保留）：{exc}"
            self.append_text(msg)
            print(msg)
            return

        self.append_text('保存计算')
        print('保存计算', self.save_path)
        print('保存元数据', meta_path)
        print('保存标定点', points_save_path)
        time.sleep(1)
        if bool(config.get('calibration', {}).get('run_after_save', False)):
            print('标定完成，自动启动 main.py')
            sys.stdout.flush()
            os.execv(sys.executable, [sys.executable, '-u', str(PROJECT_ROOT / 'python' / 'main.py')])
        sys.exit()

    def convert_cvimage_to_pixmap(self, cvimage):
        height, width, channel = cvimage.shape
        bytes_per_line = 3 * width
        qimage = QImage(cvimage.data, width, height, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage)
        return pixmap

    def set_button_style(self, button):
        button.setStyleSheet("QPushButton { font-size: 18px; }")

    def append_text(self, text):
        # 在文本组件中追加文本
        current_text = self.left_bottom_text.toPlainText()
        self.left_bottom_text.setPlainText(current_text + '\n' + text)
        # 自动向下滚动文本组件
        cursor = self.left_bottom_text.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.left_bottom_text.setTextCursor(cursor)


def main(argv=None):
    global CONFIG_PATH, config, camera_image, camera_error, state
    ap = build_arg_parser()
    args, qt_remaining = ap.parse_known_args(argv)
    CONFIG_PATH = args.config
    config = load_calibration_config(CONFIG_PATH)
    camera_image = None
    camera_error = None
    camera_mode = str((config.get('global') or {}).get('camera_mode') or 'test').strip().lower()
    state = str(args.side or (config.get('global') or {}).get('state') or 'B').strip().upper()
    if state not in ('R', 'B'):
        raise ValueError(f"无效阵营: {state}")

    side_key = 'red' if state == 'R' else 'blue'
    raw_calib_target = _resolve_calib_target_from_config(config, side_key)
    if args.output:
        resolved_out = resolve_writable_calibration_path(
            raw_calib_target, side=state, repo_root=PROJECT_ROOT, output_override=args.output
        )
    elif args.check_input_only:
        resolved_out = Path(raw_calib_target) if raw_calib_target else None
    else:
        resolved_out = resolve_writable_calibration_path(
            raw_calib_target, side=state, repo_root=PROJECT_ROOT, output_override=None
        )

    if camera_mode == 'test':
        camera_image = read_test_calibration_image(
            config,
            video_override=args.video,
            image_override=args.image,
            start_frame_override=args.start_frame,
        )
    elif camera_mode == 'hik':
        thread_camera = threading.Thread(target=hik_camera_get, daemon=True)
        thread_camera.start()
        camera_image = wait_for_first_frame(
            lambda: camera_image,
            timeout_s=args.first_frame_timeout,
            error_getter=lambda: camera_error,
        )
    elif camera_mode == 'video':
        thread_camera = threading.Thread(target=video_capture_get, daemon=True)
        thread_camera.start()
        camera_image = wait_for_first_frame(
            lambda: camera_image,
            timeout_s=args.first_frame_timeout,
            error_getter=lambda: camera_error,
        )
    elif camera_mode == 'ros2':
        thread_camera = threading.Thread(target=ros2_camera_get, daemon=True)
        thread_camera.start()
        camera_image = wait_for_first_frame(
            lambda: camera_image,
            timeout_s=args.first_frame_timeout,
            error_getter=lambda: camera_error,
        )
    else:
        raise ValueError(f"不支持的标定相机模式: {camera_mode}")

    if args.check_input_only:
        protected = (
            is_protected_calibration_path(resolved_out, repo_root=PROJECT_ROOT)
            if resolved_out is not None
            else False
        )
        print(
            f"[CalibrationCheck] OK config={CONFIG_PATH} mode={camera_mode} side={state} "
            f"shape={camera_image.shape[1]}x{camera_image.shape[0]} "
            f"target={resolved_out} target_protected={protected}"
        )
        return 0

    app = QApplication([sys.argv[0]] + qt_remaining)
    myui = MyUI(
        output_override=args.output,
        config_path=CONFIG_PATH,
        update_config_enabled=(not args.no_update_config),
    )
    return app.exec_()


if __name__ == '__main__':
    raise SystemExit(main())
