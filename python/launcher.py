from __future__ import annotations

import argparse
from datetime import datetime
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "python")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _force_pyqt5_qt_plugin_path() -> None:
    spec = importlib.util.find_spec("PyQt5")
    if not spec or not spec.origin:
        return
    pyqt_directory = Path(spec.origin).resolve().parent
    plugins = pyqt_directory / "Qt5" / "plugins"
    if plugins.is_dir():
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(plugins)
    os.environ.pop("QT_PLUGIN_PATH", None)


_force_pyqt5_qt_plugin_path()

from PyQt5.QtCore import QProcess, QProcessEnvironment, Qt, QTimer
from PyQt5.QtGui import QFont, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QDoubleSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from calibration_presets import (
    DEFAULT_PRESET_PATH,
    PRESET_ENVIRONMENT_VARIABLE,
    CalibrationPresetError,
    list_presets,
)
from calibration_solver import calibration_meta_path_for
from launch_policy import (
    build_readiness_status,
    default_offline_config_path,
    find_cpp_binary,
    resolve_vision_launch_command,
    video_profile,
    write_effective_config,
)
from preflight_check import run_preflight_check
import protocol_selftest
import session_report


ROLES_2027 = ("R1", "R3", "R4", "R7", "B1", "B3", "B4", "B7")
SESSIONS_ROOT = PROJECT_ROOT / ".runtime" / "sessions"
PRESETS_ROOT = PROJECT_ROOT / ".runtime" / "user_presets"
MVS_LIB_PATH = Path("/opt/MVS/lib/64/libMvCameraControl.so")


def _detect_git_branch() -> str:
    try:
        head = PROJECT_ROOT / ".git" / "HEAD"
        if head.is_file():
            txt = head.read_text(encoding="utf-8").strip()
            if txt.startswith("ref: refs/heads/"):
                return txt.removeprefix("ref: refs/heads/")
        out = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(PROJECT_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


APP_STYLE = """
QWidget {
    color: #17212b;
    font-family: "Noto Sans CJK SC", "Microsoft YaHei", sans-serif;
    font-size: 13px;
}
QMainWindow, QWidget#central {
    background: #f2f4f5;
}
QFrame#header {
    background: #182129;
}
QLabel#brand {
    color: #ffffff;
    font-size: 21px;
    font-weight: 700;
}
QLabel#subtitle, QLabel#clock {
    color: #aebbc5;
    font-size: 12px;
}
QLabel#branchBadge {
    color: #e9f5f2;
    background: #245c50;
    border: 1px solid #3c8f7d;
    border-radius: 4px;
    padding: 3px 9px;
    font-weight: 600;
    font-size: 12px;
}
QFrame#statusBand {
    background: #ffffff;
    border-bottom: 1px solid #d7dde1;
}
QFrame#statusItem {
    border-right: 1px solid #e1e5e8;
}
QLabel#statusTitle {
    color: #697781;
    font-size: 11px;
}
QLabel#statusValue {
    color: #17212b;
    font-size: 13px;
    font-weight: 600;
}
QFrame#section {
    background: #ffffff;
    border: 1px solid #d9dfe3;
    border-radius: 5px;
}
QLabel#sectionTitle {
    color: #34424d;
    font-size: 14px;
    font-weight: 700;
}
QLabel#previewBox {
    background: #11191f;
    color: #8b9aa5;
    border: 1px solid #2b3a44;
    border-radius: 4px;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    min-height: 29px;
    padding: 0 7px;
    background: #ffffff;
    border: 1px solid #bcc6cc;
    border-radius: 4px;
}
QPushButton {
    min-height: 31px;
    padding: 0 11px;
    border: 1px solid #aeb9bf;
    border-radius: 4px;
    background: #ffffff;
    font-weight: 600;
}
QPushButton:hover {
    background: #edf1f2;
}
QPushButton:disabled {
    color: #9ba5ab;
    background: #eef1f2;
}
QPushButton#redSide:checked {
    color: #ffffff;
    background: #c73b47;
    border-color: #9f2631;
}
QPushButton#blueSide:checked {
    color: #ffffff;
    background: #2877bd;
    border-color: #185b94;
}
QPushButton#startButton {
    color: #ffffff;
    background: #247f6b;
    border-color: #185f51;
    min-height: 38px;
    font-size: 14px;
}
QPushButton#stopButton {
    color: #a22530;
    border-color: #c85c65;
    min-height: 38px;
}
QPlainTextEdit {
    background: #11191f;
    color: #d6e0e5;
    border: 1px solid #26343d;
    border-radius: 4px;
    padding: 6px;
    font-family: "JetBrains Mono", "Noto Sans Mono CJK SC", monospace;
    font-size: 12px;
}
QTabWidget::pane {
    border: 1px solid #d7dde1;
    background: #f2f4f5;
}
QTabBar::tab {
    background: #e4e9ec;
    border: 1px solid #d0d7dc;
    border-bottom: 0;
    padding: 8px 16px;
    margin-right: 2px;
    font-weight: 600;
}
QTabBar::tab:selected {
    background: #ffffff;
    color: #185f51;
    border-top: 2px solid #247f6b;
}
QTableWidget {
    background: #ffffff;
    border: 1px solid #d0d7dc;
    gridline-color: #e4e9ec;
}
QHeaderView::section {
    background: #edf1f3;
    border: 0;
    border-bottom: 1px solid #d0d7dc;
    padding: 5px;
    font-weight: 600;
}
"""


class StatusIndicator(QFrame):
    COLORS = {
        "neutral": "#8b989f",
        "good": "#25866f",
        "warning": "#d08a22",
        "bad": "#c73b47",
        "blue": "#2877bd",
    }

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("statusItem")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumHeight(58)

        self.dot = QLabel()
        self.dot.setFixedSize(11, 11)
        title_label = QLabel(title)
        title_label.setObjectName("statusTitle")
        self.value_label = QLabel("未就绪")
        self.value_label.setObjectName("statusValue")

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(0, 0, 0, 0)
        text_layout.setSpacing(1)
        text_layout.addWidget(title_label)
        text_layout.addWidget(self.value_label)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 6, 14, 6)
        layout.setSpacing(9)
        layout.addWidget(self.dot)
        layout.addLayout(text_layout)
        self.set_status("未就绪", "neutral")

    def set_status(self, text: str, level: str = "neutral") -> None:
        color = self.COLORS.get(level, self.COLORS["neutral"])
        self.dot.setStyleSheet(f"background: {color}; border-radius: 5px;")
        self.value_label.setText(text)


class MatchLauncher(QMainWindow):
    def __init__(self, initial_tab: int = 0):
        super().__init__()
        self.git_branch = _detect_git_branch()
        self.is_sim_branch = (self.git_branch == "sim/gazebo")
        self.has_hik_sdk = MVS_LIB_PATH.is_file()
        self.base_template_path = default_offline_config_path(PROJECT_ROOT)
        self.base_cfg: dict[str, Any] = yaml.safe_load(
            self.base_template_path.read_text(encoding="utf-8")
        ) or {}

        self.process: QProcess | None = None
        self.process_kind: str | None = None
        self.aux_process: QProcess | None = None
        self.aux_kind: str | None = None
        self.run_started_mono: float | None = None
        self.active_session_dir: Path | None = None
        self.active_control_file: Path | None = None
        self.active_status_json: Path | None = None
        self.active_preview_dir: Path | None = None
        self.active_paused = False
        self.last_restart_args: tuple[str, list[str], dict[str, str]] | None = None

        self.setWindowTitle("Uprising 雷达站 V1.0 统一控制台")
        self.setMinimumSize(1180, 740)
        self.resize(1460, 880)
        self.setStyleSheet(APP_STYLE)

        self._build_ui()
        self._load_defaults()
        self._connect_signals()
        self._refresh_sessions_list()
        self._refresh_calibration_info()
        self.tabs.setCurrentIndex(max(0, min(self.tabs.count() - 1, initial_tab)))

        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self._poll_status)
        self.poll_timer.start(250)
        self.clock_timer = QTimer(self)
        self.clock_timer.timeout.connect(self._update_clock)
        self.clock_timer.start(1000)
        self._update_clock()
        self._poll_status()
        self._append_log(
            f"V1.0 控制台已就绪 | 分支={self.git_branch} | 默认模板={self.base_template_path.name} (受控 YAML 只读)"
        )

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        page = QVBoxLayout(central)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(0)

        # Header
        header = QFrame()
        header.setObjectName("header")
        header.setFixedHeight(66)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(20, 8, 20, 8)
        brand_col = QVBoxLayout()
        brand_col.setSpacing(1)
        brand = QLabel("Uprising 雷达站 V1.0 统一控制台")
        brand.setObjectName("brand")
        subtitle = QLabel("珠海科技学院 征途 Uprising 战队 · RoboMaster 2027 单目雷达站")
        subtitle.setObjectName("subtitle")
        brand_col.addWidget(brand)
        brand_col.addWidget(subtitle)
        hl.addLayout(brand_col)
        hl.addStretch()
        self.branch_badge = QLabel(f"分支: {self.git_branch}")
        self.branch_badge.setObjectName("branchBadge")
        hl.addWidget(self.branch_badge)
        hl.addSpacing(12)
        self.meta_label = QLabel("模式: offline | 时长: 0s | 丢帧: 0")
        self.meta_label.setObjectName("subtitle")
        hl.addWidget(self.meta_label)
        hl.addSpacing(14)
        self.clock_label = QLabel()
        self.clock_label.setObjectName("clock")
        self.clock_label.setFont(QFont(self.clock_label.font().family(), 12, QFont.DemiBold))
        hl.addWidget(self.clock_label)
        page.addWidget(header)

        # 4-state readiness bar
        band = QFrame()
        band.setObjectName("statusBand")
        bl = QHBoxLayout(band)
        bl.setContentsMargins(6, 0, 6, 0)
        bl.setSpacing(0)
        self.ind_process = StatusIndicator("进程运行")
        self.ind_telemetry = StatusIndicator("遥测就绪")
        self.ind_bridge = StatusIndicator("外部桥接")
        self.ind_referee = StatusIndicator("裁判确认")
        bl.addWidget(self.ind_process)
        bl.addWidget(self.ind_telemetry)
        bl.addWidget(self.ind_bridge)
        bl.addWidget(self.ind_referee)
        page.addWidget(band)

        # 5-tab workspace
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_tab_control(), "1. 运行总控与主视图")
        self.tabs.addTab(self._build_tab_diag(), "2. 一键自检与设备诊断")
        self.tabs.addTab(self._build_tab_calib(), "3. 单目标定")
        self.tabs.addTab(self._build_tab_sim(), "4. 仿真控制台")
        self.tabs.addTab(self._build_tab_replay(), "5. 会话回放与协议自测")
        page.addWidget(self.tabs, 1)

    def _make_section(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        sec = QFrame()
        sec.setObjectName("section")
        lay = QVBoxLayout(sec)
        lay.setContentsMargins(12, 9, 12, 10)
        lay.setSpacing(7)
        t = QLabel(title)
        t.setObjectName("sectionTitle")
        lay.addWidget(t)
        return sec, lay

    def _build_tab_control(self) -> QWidget:
        w = QWidget()
        outer = QHBoxLayout(w)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(12)

        # Left controls
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(400)
        scroll.setMaximumWidth(450)
        left_inner = QWidget()
        left_lay = QVBoxLayout(left_inner)
        left_lay.setContentsMargins(0, 0, 6, 0)
        left_lay.setSpacing(8)

        cfg_sec, cfg_v = self._make_section("输入与推理配置（仅写入会话 effective_config.yaml）")
        form = QFormLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(6)
        cfg_v.addLayout(form)

        side_row = QWidget()
        sl = QHBoxLayout(side_row)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(6)
        self.red_side = QPushButton("己方红方 (R)")
        self.red_side.setObjectName("redSide")
        self.red_side.setCheckable(True)
        self.blue_side = QPushButton("己方蓝方 (B)")
        self.blue_side.setObjectName("blueSide")
        self.blue_side.setCheckable(True)
        self.side_grp = QButtonGroup(self)
        self.side_grp.setExclusive(True)
        self.side_grp.addButton(self.red_side)
        self.side_grp.addButton(self.blue_side)
        sl.addWidget(self.red_side)
        sl.addWidget(self.blue_side)
        form.addRow("阵营", side_row)

        self.source_mode = QComboBox()
        self.source_mode.addItem("离线视频文件 (test)", "video")
        self.source_mode.addItem("静态测试图 (fallback)", "image")
        self.source_mode.addItem(
            "海康工业相机 (hik)" if self.has_hik_sdk else "海康工业相机 (未检测到 MVS SDK)",
            "hik",
        )
        if not self.has_hik_sdk:
            self.source_mode.model().item(2).setEnabled(False)
        self.source_mode.addItem(
            "Gazebo 仿真 (ros2)" if self.is_sim_branch else "Gazebo 仿真 (请切到 sim/gazebo)",
            "ros2",
        )
        if not self.is_sim_branch:
            self.source_mode.model().item(3).setEnabled(False)
        form.addRow("输入源", self.source_mode)

        self.video_path = QLineEdit()
        self.btn_browse_video = QPushButton("选…")
        self.btn_browse_video.setFixedWidth(48)
        vr = QHBoxLayout()
        vr.setContentsMargins(0, 0, 0, 0)
        vr.addWidget(self.video_path, 1)
        vr.addWidget(self.btn_browse_video)
        form.addRow("视频/图片", vr)

        self.start_frame = QSpinBox()
        self.start_frame.setRange(0, 500000)
        form.addRow("起始帧", self.start_frame)

        self.schedule_mode = QComboBox()
        self.schedule_mode.addItem("serial（默认基线）", "serial")
        self.schedule_mode.addItem("pipeline（跨帧并发）", "pipeline")
        form.addRow("调度模式", self.schedule_mode)

        self.car_device = QComboBox()
        self.car_device.addItems(["CPU", "GPU", "NPU"])
        self.armor_device = QComboBox()
        self.armor_device.addItems(["CPU", "GPU", "NPU"])
        dr = QHBoxLayout()
        dr.setContentsMargins(0, 0, 0, 0)
        dr.addWidget(QLabel("Car:"))
        dr.addWidget(self.car_device, 1)
        dr.addWidget(QLabel("Armor:"))
        dr.addWidget(self.armor_device, 1)
        form.addRow("推理设备", dr)

        self.strict_device = QCheckBox("strict_device（禁止静默回退到 CPU）")
        self.armor_pool_size = QSpinBox()
        self.armor_pool_size.setRange(0, 32)
        self.armor_pool_size.setSpecialValueText("0 (自动)")
        form.addRow("装甲池", self.armor_pool_size)
        form.addRow("设备策略", self.strict_device)

        rec_row = QHBoxLayout()
        rec_row.setContentsMargins(0, 0, 0, 0)
        self.chk_rec_overlay = QCheckBox("录叠加视频")
        self.chk_rec_raw = QCheckBox("录原图视频")
        rec_row.addWidget(self.chk_rec_overlay)
        rec_row.addWidget(self.chk_rec_raw)
        form.addRow("会话录制", rec_row)

        self.session_dir_edit = QLineEdit()
        self.session_dir_edit.setPlaceholderText("留空自动生成 .runtime/sessions/run_<时间戳>")
        form.addRow("会话目录", self.session_dir_edit)

        left_lay.addWidget(cfg_sec)

        act_sec, act_v = self._make_section("运行控制")
        row1 = QHBoxLayout()
        self.btn_start = QPushButton("启动")
        self.btn_start.setObjectName("startButton")
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setObjectName("stopButton")
        self.btn_stop.setEnabled(False)
        self.btn_restart = QPushButton("重启")
        self.btn_restart.setEnabled(False)
        row1.addWidget(self.btn_start, 2)
        row1.addWidget(self.btn_stop, 1)
        row1.addWidget(self.btn_restart, 1)
        act_v.addLayout(row1)

        row2 = QHBoxLayout()
        self.btn_restore_defaults = QPushButton("恢复默认")
        self.btn_save_preset = QPushButton("另存预设")
        row2.addWidget(self.btn_restore_defaults)
        row2.addWidget(self.btn_save_preset)
        act_v.addLayout(row2)
        left_lay.addWidget(act_sec)

        pb_sec, pb_v = self._make_section("回放与控制（暂停期间零重复发布）")
        pbr1 = QHBoxLayout()
        self.btn_pause = QPushButton("暂停")
        self.btn_step = QPushButton("单步")
        self.btn_snap = QPushButton("快照")
        self.chk_loop = QCheckBox("循环")
        pbr1.addWidget(self.btn_pause)
        pbr1.addWidget(self.btn_step)
        pbr1.addWidget(self.btn_snap)
        pbr1.addWidget(self.chk_loop)
        pb_v.addLayout(pbr1)

        pbr2 = QHBoxLayout()
        self.seek_spin = QSpinBox()
        self.seek_spin.setRange(0, 500000)
        self.btn_seek = QPushButton("跳转帧")
        self.speed_spin = QDoubleSpinBox()
        self.speed_spin.setRange(0.2, 8.0)
        self.speed_spin.setValue(1.0)
        self.speed_spin.setSingleStep(0.25)
        self.speed_spin.setSuffix("x")
        pbr2.addWidget(self.seek_spin, 1)
        pbr2.addWidget(self.btn_seek)
        pbr2.addWidget(self.speed_spin)
        pb_v.addLayout(pbr2)
        left_lay.addWidget(pb_sec)

        left_lay.addStretch()
        scroll.setWidget(left_inner)
        outer.addWidget(scroll)

        # Right live preview + 8-robot table + log
        right_split = QSplitter(Qt.Vertical)
        top_views = QWidget()
        tv_l = QHBoxLayout(top_views)
        tv_l.setContentsMargins(0, 0, 0, 0)
        tv_l.setSpacing(8)
        self.cam_preview = QLabel("等待相机/视频画面…\n(启动后实时刷新)")
        self.cam_preview.setObjectName("previewBox")
        self.cam_preview.setAlignment(Qt.AlignCenter)
        self.cam_preview.setMinimumSize(420, 260)
        self.map_preview = QLabel("等待 2D 战术地图…")
        self.map_preview.setObjectName("previewBox")
        self.map_preview.setAlignment(Qt.AlignCenter)
        self.map_preview.setMinimumSize(320, 260)
        tv_l.addWidget(self.cam_preview, 5)
        tv_l.addWidget(self.map_preview, 4)
        right_split.addWidget(top_views)

        mid_tbl = QWidget()
        mt_l = QVBoxLayout(mid_tbl)
        mt_l.setContentsMargins(0, 4, 0, 0)
        self.targets_table = QTableWidget(len(ROLES_2027), 7)
        self.targets_table.setHorizontalHeaderLabels(["角色", "状态", "X(cm)", "Y(cm)", "置信度", "龄期(s)", "误差"])
        self.targets_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.targets_table.verticalHeader().setVisible(False)
        self.targets_table.verticalHeader().setDefaultSectionSize(25)
        for idx, role in enumerate(ROLES_2027):
            self.targets_table.setItem(idx, 0, QTableWidgetItem(role))
            self.targets_table.setItem(idx, 1, QTableWidgetItem("missing"))
            self.targets_table.setItem(idx, 2, QTableWidgetItem("-"))
            self.targets_table.setItem(idx, 3, QTableWidgetItem("-"))
            self.targets_table.setItem(idx, 4, QTableWidgetItem("-"))
            self.targets_table.setItem(idx, 5, QTableWidgetItem("-"))
            self.targets_table.setItem(idx, 6, QTableWidgetItem("未提供（无真值）"))
        self.targets_table.setMinimumHeight(232)
        self.targets_table.setMaximumHeight(260)
        mt_l.addWidget(self.targets_table)
        right_split.addWidget(mid_tbl)

        log_box = QWidget()
        lb_l = QVBoxLayout(log_box)
        lb_l.setContentsMargins(0, 4, 0, 0)
        lbl = QLabel("运行日志")
        lbl.setObjectName("sectionTitle")
        self.log_output = QPlainTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setMaximumBlockCount(1500)
        self.log_output.setMinimumHeight(110)
        lb_l.addWidget(lbl)
        lb_l.addWidget(self.log_output)
        right_split.addWidget(log_box)
        right_split.setSizes([310, 250, 140])

        outer.addWidget(right_split, 1)
        return w

    def _build_tab_diag(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)
        bar = QHBoxLayout()
        self.btn_run_preflight = QPushButton("运行一键只读自检与 OpenVINO 探针")
        self.btn_run_bench = QPushButton("运行设备初筛 (40帧，仅初筛不改配置)")
        self.btn_copy_fix = QPushButton("复制选中修复命令")
        bar.addWidget(self.btn_run_preflight)
        bar.addWidget(self.btn_run_bench)
        bar.addWidget(self.btn_copy_fix)
        bar.addStretch()
        lay.addLayout(bar)

        self.diag_table = QTableWidget(0, 4)
        self.diag_table.setHorizontalHeaderLabels(["检查项", "级别", "详情", "修复命令"])
        self.diag_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.diag_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.diag_table.verticalHeader().setVisible(False)
        lay.addWidget(self.diag_table, 2)

        self.diag_output = QPlainTextEdit()
        self.diag_output.setReadOnly(True)
        self.diag_output.setPlaceholderText("此处显示设备探针 JSON 或基准测试摘要…")
        lay.addWidget(self.diag_output, 1)
        return w

    def _build_tab_calib(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(10)
        sec, v = self._make_section("单目标定与元数据校验")
        self.calib_info = QPlainTextEdit()
        self.calib_info.setReadOnly(True)
        self.calib_info.setMaximumHeight(200)
        v.addWidget(self.calib_info)

        row = QHBoxLayout()
        self.calib_preset = QComboBox()
        self.btn_refresh_calib = QPushButton("刷新标定信息")
        self.btn_start_calib = QPushButton("启动标定程序 (--config 会话副本)")
        self.btn_switch_demo = QPushButton("切到离线演示模式")
        row.addWidget(self.calib_preset, 1)
        row.addWidget(self.btn_refresh_calib)
        row.addWidget(self.btn_start_calib)
        row.addWidget(self.btn_switch_demo)
        v.addLayout(row)
        lay.addWidget(sec)
        lay.addStretch()
        return w

    def _check_sim_assets(self) -> dict[str, Any]:
        """Load sim/scripts/sim_assets.py dynamically on sim/gazebo only."""
        if not self.is_sim_branch:
            return {"ok": False, "missing": [], "errors": [], "hint": ""}
        mod_path = PROJECT_ROOT / "sim" / "scripts" / "sim_assets.py"
        if not mod_path.is_file():
            return {"ok": False, "missing": [str(mod_path)], "errors": [], "hint": "缺少 sim/scripts/sim_assets.py"}
        spec = importlib.util.spec_from_file_location("rm27_sim_assets", mod_path)
        if spec is None or spec.loader is None:
            return {"ok": False, "missing": [], "errors": [f"无法加载 {mod_path}"], "hint": ""}
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rep = mod.check_high_fidelity_assets()
        rep["formatted"] = mod.format_asset_failure(rep) if not rep["ok"] else "高真实度仿真资产已就绪（match_2027 · shared_2026 · realistic · shared_fused）"
        return rep

    def _build_tab_sim(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)
        sec, v = self._make_section("Gazebo 高真实度仿真控制台（仅 sim/gazebo 分支可用）")
        if not self.is_sim_branch:
            banner = QLabel(
                "当前位于赛场分支 main：仿真功能已禁用且不会自动切换分支。\n"
                "如需运行 Gazebo 仿真，请手动执行：git switch sim/gazebo"
            )
            banner.setStyleSheet("color: #9f2631; background: #fcecef; padding: 10px; border-radius: 4px;")
            v.addWidget(banner)
        else:
            mode_info = QLabel("固定高真实度配置：match_2027 八车路线 · shared_2026 CAD · realistic 光照 · shared_fused 投影（含遮挡感知）")
            mode_info.setWordWrap(True)
            mode_info.setStyleSheet("color: #3a4a5e;")
            v.addWidget(mode_info)

        row = QHBoxLayout()
        self.sim_side = QComboBox()
        self.sim_side.addItems(["B", "R"])
        self.sim_camera = QComboBox()
        self.sim_camera.addItems(["rm27_s98_hd_offset", "rm27_s98_hd"])
        self.sim_schedule = QComboBox()
        self.sim_schedule.addItems(["serial", "pipeline"])
        self.sim_frames = QSpinBox()
        self.sim_frames.setRange(0, 5000)
        self.sim_frames.setValue(0)
        self.sim_frames.setSpecialValueText("不限")
        self.sim_nogui = QCheckBox("无 Gazebo 窗口")
        self.sim_nogui.setChecked(True)
        self.btn_run_sim = QPushButton("启动仿真脚本")
        self.btn_run_sim.setEnabled(self.is_sim_branch)
        row.addWidget(QLabel("阵营:"))
        row.addWidget(self.sim_side)
        row.addWidget(QLabel("机位:"))
        row.addWidget(self.sim_camera)
        row.addWidget(QLabel("调度:"))
        row.addWidget(self.sim_schedule)
        row.addWidget(QLabel("帧数:"))
        row.addWidget(self.sim_frames)
        row.addWidget(self.sim_nogui)
        row.addWidget(self.btn_run_sim)
        v.addLayout(row)
        lay.addWidget(sec)

        options = QHBoxLayout()
        self.sim_freeze = QCheckBox("冻结")
        self.sim_identity = QCheckBox("换轨复核 cA_H1（实验）")
        self.sim_compare = QCheckBox("真值对照地图")
        self.sim_compare.setChecked(True)
        self.btn_stop_sim = QPushButton("停止仿真")
        self.btn_stop_sim.setEnabled(False)
        self.btn_stop_sim.clicked.connect(self._stop_simulation)
        for control in (self.sim_freeze, self.sim_identity, self.sim_compare, self.btn_stop_sim):
            options.addWidget(control)
        options.addStretch()
        lay.addLayout(options)

        self.sim_asset_hint = QLabel("")
        self.sim_asset_hint.setWordWrap(True)
        if self.is_sim_branch:
            rep = self._check_sim_assets()
            self.sim_asset_hint.setText(rep["formatted"])
            if rep["ok"]:
                self.sim_asset_hint.setStyleSheet("color: #216e39; padding: 6px 8px;")
                self.btn_run_sim.setEnabled(True)
            else:
                self.sim_asset_hint.setStyleSheet("color: #9f2631; background: #fcecef; padding: 8px; border-radius: 4px;")
                self.btn_run_sim.setEnabled(False)
            lay.addWidget(self.sim_asset_hint)
        else:
            sec.setEnabled(False)
            for control in (self.sim_freeze, self.sim_identity, self.sim_compare, self.btn_stop_sim):
                control.setEnabled(False)

        self.sim_output = QPlainTextEdit()
        self.sim_output.setReadOnly(True)
        self.sim_output.setPlaceholderText("仿真日志与指标摘要将显示在此处…")
        lay.addWidget(self.sim_output, 1)
        return w

    def build_sim_command(self) -> list[str]:
        cmd = [str(PROJECT_ROOT / "scripts" / "sim_radar.sh")]
        side = self.sim_side.currentText()
        if side != "B":
            cmd.extend(["--side", side])
        camera = self.sim_camera.currentText()
        if camera != "rm27_s98_hd_offset":
            cmd.extend(["--camera-profile", camera])
        schedule = self.sim_schedule.currentText()
        if schedule != "serial":
            cmd.extend(["--schedule", schedule])
        if self.sim_frames.value():
            cmd.extend(["--frames", str(self.sim_frames.value())])
        if self.sim_identity.isChecked():
            cmd.extend(["--identity-overlay-yaml", "configs/sim_identity_ca_h1.yaml"])
        if self.sim_freeze.isChecked():
            cmd.append("--freeze")
        if not self.sim_compare.isChecked():
            cmd.append("--no-compare-map")
        if self.sim_nogui.isChecked():
            cmd.append("--no-gazebo-gui")
        return cmd

    def _build_tab_replay(self) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(10)

        left = QVBoxLayout()
        lbl = QLabel("历史会话 (.runtime/sessions/)")
        lbl.setObjectName("sectionTitle")
        left.addWidget(lbl)
        self.session_list = QListWidget()
        self.session_list.setSelectionMode(QListWidget.ExtendedSelection)
        left.addWidget(self.session_list, 1)
        lr = QHBoxLayout()
        self.btn_refresh_sessions = QPushButton("刷新")
        self.btn_gen_report = QPushButton("生成并查看报告")
        self.btn_cmp_sessions = QPushButton("对比两项")
        lr.addWidget(self.btn_refresh_sessions)
        lr.addWidget(self.btn_gen_report)
        lr.addWidget(self.btn_cmp_sessions)
        left.addLayout(lr)
        lay.addLayout(left, 2)

        right = QVBoxLayout()
        pr = QHBoxLayout()
        self.btn_proto_selftest = QPushButton("运行 2027 协议内存回环自测（不触碰硬件）")
        pr.addWidget(self.btn_proto_selftest)
        pr.addStretch()
        right.addLayout(pr)

        self.proto_table = QTableWidget(0, 3)
        self.proto_table.setHorizontalHeaderLabels(["协议检查项", "状态", "详情"])
        self.proto_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.proto_table.verticalHeader().setVisible(False)
        self.proto_table.setMaximumHeight(230)
        right.addWidget(self.proto_table)

        self.replay_text = QPlainTextEdit()
        self.replay_text.setReadOnly(True)
        self.replay_text.setPlaceholderText("此处显示会话报告 (session_report.md) 或对比结果…")
        right.addWidget(self.replay_text, 1)
        lay.addLayout(right, 3)
        return w

    def _load_defaults(self) -> None:
        g = self.base_cfg.get("global") or {}
        side = str(g.get("state") or "B").upper()
        self.red_side.setChecked(side == "R")
        self.blue_side.setChecked(side != "R")
        t = g.get("test") or {}
        self.video_path.setText(str(t.get("video_path") or ""))
        self.start_frame.setValue(int(t.get("start_frame") or 0))
        self.chk_loop.setChecked(bool(t.get("loop", False)))
        self.schedule_mode.setCurrentIndex(0)
        self.car_device.setCurrentText("CPU")
        self.armor_device.setCurrentText("CPU")
        self.strict_device.setChecked(False)
        self.armor_pool_size.setValue(0)
        self.chk_rec_overlay.setChecked(False)
        self.chk_rec_raw.setChecked(False)
        self.source_mode.setCurrentIndex(0)

    def _connect_signals(self) -> None:
        self.btn_browse_video.clicked.connect(self._browse_video)
        self.btn_start.clicked.connect(self._start_vision)
        self.btn_stop.clicked.connect(self._stop_main_process)
        self.btn_restart.clicked.connect(self._restart_vision)
        self.btn_restore_defaults.clicked.connect(self._load_defaults)
        self.btn_save_preset.clicked.connect(self._save_user_preset)
        self.btn_pause.clicked.connect(self._toggle_pause)
        self.btn_step.clicked.connect(lambda: self._send_control({"action": "step"}))
        self.btn_snap.clicked.connect(lambda: self._send_control({"action": "snapshot", "tag": "gui"}))
        self.btn_seek.clicked.connect(lambda: self._send_control({"action": "seek", "frame": int(self.seek_spin.value())}))
        self.chk_loop.toggled.connect(lambda checked: self._send_control({"action": "set_loop", "loop": bool(checked)}))
        self.speed_spin.valueChanged.connect(lambda v: self._send_control({"action": "set_speed", "speed": float(v)}))

        self.btn_run_preflight.clicked.connect(self._run_preflight_ui)
        self.btn_run_bench.clicked.connect(self._run_benchmark_ui)
        self.btn_copy_fix.clicked.connect(self._copy_selected_fix)

        self.btn_refresh_calib.clicked.connect(self._refresh_calibration_info)
        self.btn_start_calib.clicked.connect(self._start_calibration)
        self.btn_switch_demo.clicked.connect(lambda: (self._load_defaults(), self.tabs.setCurrentIndex(0)))

        self.btn_run_sim.clicked.connect(self._run_simulation_ui)

        self.btn_refresh_sessions.clicked.connect(self._refresh_sessions_list)
        self.btn_gen_report.clicked.connect(self._view_selected_session_report)
        self.btn_cmp_sessions.clicked.connect(self._compare_selected_sessions)
        self.btn_proto_selftest.clicked.connect(self._run_protocol_selftest_ui)

    def _browse_video(self) -> None:
        fn, _ = QFileDialog.getOpenFileName(
            self, "选择测试视频或图片", str(PROJECT_ROOT),
            "媒体文件 (*.mp4 *.avi *.mkv *.jpg *.png);;所有文件 (*)"
        )
        if not fn:
            return
        p = Path(fn)
        try:
            p = p.relative_to(PROJECT_ROOT)
        except ValueError:
            pass
        self.video_path.setText(str(p))

    def _build_overrides(self) -> dict[str, Any]:
        src = str(self.source_mode.currentData())
        cam_mode = "test" if src in ("video", "image") else src
        vpath = "" if src == "image" else self.video_path.text().strip()
        return {
            "global": {
                "state": "R" if self.red_side.isChecked() else "B",
                "camera_mode": cam_mode,
                "test": {
                    "video_path": vpath,
                    "start_frame": int(self.start_frame.value()),
                    "loop": bool(self.chk_loop.isChecked()),
                    "playback_speed": float(self.speed_spin.value()),
                },
            },
            "inference": {
                "schedule_mode": str(self.schedule_mode.currentData()),
                "car_openvino_device": self.car_device.currentText(),
                "armor_openvino_device": self.armor_device.currentText(),
                "strict_device": bool(self.strict_device.isChecked()),
                "armor_pool_size": int(self.armor_pool_size.value()),
            },
            "referee": {"transport": "disabled"},
        }

    def _save_user_preset(self) -> None:
        PRESETS_ROOT.mkdir(parents=True, exist_ok=True)
        name = f"preset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml"
        out = write_effective_config(
            self.base_cfg, PRESETS_ROOT / name, self._build_overrides(), project_root=PROJECT_ROOT
        )
        self._append_log(f"已保存用户预设至 {out}（未修改受控 YAML）")

    def _make_session_dir(self) -> Path:
        raw = self.session_dir_edit.text().strip()
        if raw:
            p = Path(raw)
            return p if p.is_absolute() else (PROJECT_ROOT / p)
        return SESSIONS_ROOT / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"

    def _video_overrides(self) -> dict[str, Any] | None:
        overrides = self._build_overrides()
        overrides["runtime"] = self.base_cfg["runtime"]
        try:
            return video_profile(overrides, PROJECT_ROOT)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "视频标定", str(exc))
            return None

    def _start_vision(self) -> None:
        if self._is_running():
            QMessageBox.warning(self, "正在运行", "请先停止当前程序。")
            return
        cpp_bin = find_cpp_binary(PROJECT_ROOT)
        if cpp_bin is None:
            QMessageBox.critical(
                self, "未找到 C++ 可执行文件",
                "请先编译：bash scripts/build_v1.sh --ros2 off"
            )
            return

        sdir = self._make_session_dir()
        if any((sdir / f).exists() for f in ("effective_config.yaml", "frames.jsonl", "session_manifest.json")):
            sdir = sdir / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        sdir.mkdir(parents=True, exist_ok=True)
        overrides = self._video_overrides()
        if overrides is None:
            return
        eff_path = write_effective_config(
            self.base_cfg, sdir / "effective_config.yaml", overrides, project_root=PROJECT_ROOT
        )
        pf = run_preflight_check(eff_path, repo_root=PROJECT_ROOT, allow_sim_modes=self.is_sim_branch)
        if not pf["ok"]:
            errs = "\n".join(f"- {c['name']}: {c['detail']}" for c in pf["checks"] if c["level"] == "ERROR")
            QMessageBox.critical(self, "预检失败", errs)
            self._append_log(f"预检失败:\n{errs}")
            return

        self.active_session_dir = sdir
        self.active_control_file = sdir / "control.jsonl"
        self.active_control_file.write_text("", encoding="utf-8")
        self.active_status_json = sdir / "status.json"
        self.active_preview_dir = sdir / "preview"
        self.active_preview_dir.mkdir(parents=True, exist_ok=True)
        self.active_paused = False
        self.btn_pause.setText("暂停")

        args = [
            "--config", str(eff_path),
            "--headless",
            "--schedule", str(self.schedule_mode.currentData()),
            "--car-device", self.car_device.currentText(),
            "--armor-device", self.armor_device.currentText(),
            "--armor-pool-size", str(int(self.armor_pool_size.value())),
            "--session-dir", str(sdir),
            "--control-file", str(self.active_control_file),
            "--status-json", str(self.active_status_json),
            "--preview-dir", str(self.active_preview_dir),
            "--timeline-jsonl", str(sdir / "timeline.jsonl"),
        ]
        if self.strict_device.isChecked():
            args.append("--strict-device")
        if self.chk_rec_overlay.isChecked():
            args.append("--record-overlay")
        if self.chk_rec_raw.isChecked():
            args.append("--record-raw")

        self.last_restart_args = (str(cpp_bin), args, {})
        self._launch_main(str(cpp_bin), args, {}, "vision")

    def _restart_vision(self) -> None:
        if self._is_running():
            self._send_control({"action": "restart"})
        elif self.last_restart_args:
            self._start_vision()

    def _start_calibration(self) -> None:
        if self._is_running():
            QMessageBox.warning(self, "正在运行", "请先停止当前程序。")
            return
        sdir = self._make_session_dir()
        eff_path = write_effective_config(
            self.base_cfg, sdir / "calib_effective.yaml", self._build_overrides(), project_root=PROJECT_ROOT
        )
        args = ["-u", str(PROJECT_ROOT / "python" / "calibration.py"), "--config", str(eff_path)]
        extra_env: dict[str, str] = {}
        preset_name = str(self.calib_preset.currentData() or "").strip()
        if preset_name:
            extra_env[PRESET_ENVIRONMENT_VARIABLE] = preset_name
        self._launch_main(sys.executable, args, extra_env, "calibration")

    def _launch_main(self, exe: str, args: list[str], extra_env: dict[str, str], kind: str) -> None:
        self.process = QProcess(self)
        self.process_kind = kind
        self.run_started_mono = time.monotonic()
        self.process.setWorkingDirectory(str(PROJECT_ROOT))
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        for k, v in extra_env.items():
            env.insert(str(k), str(v))
        self.process.setProcessEnvironment(env)
        self.process.readyReadStandardOutput.connect(self._read_main_out)
        self.process.finished.connect(self._main_finished)
        self.process.start(exe, args)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_restart.setEnabled(True)
        self._append_log(f"已启动 [{kind}]: {exe} {' '.join(args)}")

    def _read_main_out(self) -> None:
        if self.process is None:
            return
        text = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        for line in text.rstrip().splitlines():
            self._append_log(line, include_time=False)

    def _main_finished(self, code: int, _status) -> None:
        self._append_log(f"[{self.process_kind}] 已退出，退出码={code}")
        if self.active_session_dir and (self.active_session_dir / "frames.jsonl").is_file():
            try:
                session_report.generate_session_report(self.active_session_dir)
                self._refresh_sessions_list()
            except Exception as exc:
                self._append_log(f"会话报告生成失败: {exc}")
        if self.process is not None:
            self.process.deleteLater()
        self.process = None
        self.process_kind = None
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self._poll_status()

    def _stop_main_process(self) -> None:
        if not self._is_running():
            return
        self._send_control({"action": "stop"})
        assert self.process is not None
        proc = self.process
        proc.terminate()
        QTimer.singleShot(3000, lambda: proc.kill() if self.process is proc and self._is_running() else None)

    def _toggle_pause(self) -> None:
        self.active_paused = not self.active_paused
        self.btn_pause.setText("继续" if self.active_paused else "暂停")
        self._send_control({"action": "pause" if self.active_paused else "resume"})

    def _send_control(self, payload: dict[str, Any]) -> None:
        if self.active_control_file is None or not self._is_running():
            return
        try:
            with open(self.active_control_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception as exc:
            self._append_log(f"发送控制命令失败: {exc}")

    def _is_running(self) -> bool:
        return self.process is not None and self.process.state() != QProcess.NotRunning

    def _poll_status(self) -> None:
        running = self._is_running()
        st: dict[str, Any] = {}
        if self.active_status_json and self.active_status_json.is_file():
            try:
                st = json.loads(self.active_status_json.read_text(encoding="utf-8"))
            except Exception:
                st = {}

        telem_ready = bool(running and st.get("telemetry_ready", False))
        readiness = build_readiness_status(running, {}, telemetry_ready=telem_ready)
        self.ind_process.set_status("运行中" if readiness["vision_running"] else "未运行", "good" if readiness["vision_running"] else "neutral")
        self.ind_telemetry.set_status("帧已就绪" if readiness["telemetry_ready"] else ("等待首帧" if running else "未就绪"), "good" if readiness["telemetry_ready"] else ("warning" if running else "neutral"))
        self.ind_bridge.set_status("在线" if readiness["bridge_online"] else "未连接（离线）", "good" if readiness["bridge_online"] else "neutral")
        self.ind_referee.set_status("已确认" if readiness["referee_confirmed"] else "未确认（禁外发）", "good" if readiness["referee_confirmed"] else "neutral")

        elapsed = int(time.monotonic() - self.run_started_mono) if (running and self.run_started_mono) else 0
        fps = st.get("fps")
        fps_txt = f"{float(fps):.1f}" if isinstance(fps, (int, float)) else "-"
        drops = int(st.get("drops") or 0)
        dom = st.get("clock_domain", "offline_replay")
        self.meta_label.setText(f"时钟: {dom} | FPS: {fps_txt} | 时长: {elapsed}s | 丢帧: {drops}")

        if st.get("targets"):
            has_gt = bool(st.get("has_ground_truth", False))
            tmap = st["targets"]
            for idx, role in enumerate(ROLES_2027):
                td = tmap.get(role) or {}
                pos = td.get("position_cm")
                self.targets_table.setItem(idx, 1, QTableWidgetItem(str(td.get("state") or "missing")))
                self.targets_table.setItem(idx, 2, QTableWidgetItem(f"{pos[0]:.0f}" if pos else "-"))
                self.targets_table.setItem(idx, 3, QTableWidgetItem(f"{pos[1]:.0f}" if pos else "-"))
                conf = td.get("confidence")
                self.targets_table.setItem(idx, 4, QTableWidgetItem(f"{float(conf):.2f}" if isinstance(conf, (int, float)) else "-"))
                age = td.get("data_age_s")
                self.targets_table.setItem(idx, 5, QTableWidgetItem(f"{float(age):.2f}" if isinstance(age, (int, float)) else "-"))
                self.targets_table.setItem(idx, 6, QTableWidgetItem("有GT" if has_gt else "未提供（无真值）"))

        if self.active_preview_dir:
            cam_p = self.active_preview_dir / "camera.jpg"
            map_p = self.active_preview_dir / "map.jpg"
            if cam_p.is_file():
                pm = QPixmap(str(cam_p))
                if not pm.isNull():
                    self.cam_preview.setPixmap(pm.scaled(self.cam_preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            if map_p.is_file():
                pm = QPixmap(str(map_p))
                if not pm.isNull():
                    self.map_preview.setPixmap(pm.scaled(self.map_preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _run_preflight_ui(self) -> None:
        sdir = PROJECT_ROOT / ".runtime"
        overrides = self._video_overrides()
        if overrides is None:
            return
        eff = write_effective_config(
            self.base_cfg, sdir / "diag_effective.yaml", overrides, project_root=PROJECT_ROOT
        )
        rep = run_preflight_check(eff, repo_root=PROJECT_ROOT, allow_sim_modes=self.is_sim_branch)
        checks = rep.get("checks") or []
        self.diag_table.setRowCount(len(checks))
        probe_payload = None
        for r, c in enumerate(checks):
            self.diag_table.setItem(r, 0, QTableWidgetItem(str(c.get("name", ""))))
            lvl = str(c.get("level", ""))
            it = QTableWidgetItem(lvl)
            self.diag_table.setItem(r, 1, it)
            self.diag_table.setItem(r, 2, QTableWidgetItem(str(c.get("detail", ""))))
            self.diag_table.setItem(r, 3, QTableWidgetItem(str(c.get("fix_cmd", ""))))
            if "probe" in c:
                probe_payload = c["probe"]
        self.diag_output.setPlainText(
            json.dumps(probe_payload or rep, indent=2, ensure_ascii=False)
        )

    def _copy_selected_fix(self) -> None:
        row = self.diag_table.currentRow()
        if row < 0:
            return
        item = self.diag_table.item(row, 3)
        if item and item.text().strip():
            QApplication.clipboard().setText(item.text().strip())
            self._append_log(f"已复制修复命令: {item.text().strip()}")

    def _run_benchmark_ui(self) -> None:
        if self.aux_process is not None and self.aux_process.state() != QProcess.NotRunning:
            QMessageBox.information(self, "任务运行中", "请等待当前诊断/仿真任务完成。")
            return
        cpp_bin = find_cpp_binary(PROJECT_ROOT)
        if cpp_bin is None:
            QMessageBox.critical(
                self, "未找到 C++ 可执行文件",
                "请先编译：bash scripts/build_v1.sh --ros2 off"
            )
            return
        out_dir = PROJECT_ROOT / ".runtime" / "nuc_benchmark"
        self.diag_output.setPlainText("正在运行单轮设备初筛（仅作初筛，不会修改正式配置）…")
        args = [
            str(PROJECT_ROOT / "tools" / "nuc_benchmark.py"),
            "--mode", "screen",
            "--cpp-bin", str(cpp_bin),
            "--out-dir", str(out_dir),
            "--frames", "40",
        ]
        if self.video_path.text().strip():
            args.extend(["--video", self.video_path.text().strip(), "--start-frame", str(self.start_frame.value())])
        self._start_aux(sys.executable, args, "bench")

    def _run_simulation_ui(self) -> None:
        if not self.is_sim_branch:
            return
        if self.aux_process is not None and self.aux_process.state() != QProcess.NotRunning:
            QMessageBox.information(self, "仿真运行中", "请等待当前仿真任务完成。")
            return
        rep = self._check_sim_assets()
        self.sim_asset_hint.setText(rep["formatted"])
        if not rep["ok"]:
            self.sim_asset_hint.setStyleSheet("color: #9f2631; background: #fcecef; padding: 8px; border-radius: 4px;")
            self.btn_run_sim.setEnabled(False)
            self.sim_output.setPlainText(rep["formatted"])
            return
        args = self.build_sim_command()
        self.sim_output.clear()
        self.sim_output.appendPlainText("bash " + " ".join(args))
        self.btn_stop_sim.setEnabled(True)
        self._start_aux("bash", args, "sim")

    def _stop_simulation(self) -> None:
        if self.aux_process is not None and self.aux_kind == "sim":
            self.aux_process.terminate()

    def _start_aux(self, exe: str, args: list[str], kind: str) -> None:
        self.aux_process = QProcess(self)
        self.aux_kind = kind
        self.aux_process.setWorkingDirectory(str(PROJECT_ROOT))
        self.aux_process.setProcessChannelMode(QProcess.MergedChannels)
        self.aux_process.readyReadStandardOutput.connect(self._read_aux_out)
        self.aux_process.finished.connect(self._aux_finished)
        self.aux_process.start(exe, args)

    def _read_aux_out(self) -> None:
        if self.aux_process is None:
            return
        txt = bytes(self.aux_process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if self.aux_kind == "sim":
            self.sim_output.appendPlainText(txt.rstrip())
        else:
            self.diag_output.appendPlainText(txt.rstrip())

    def _aux_finished(self, code: int, _status) -> None:
        if self.aux_kind == "bench":
            md = PROJECT_ROOT / ".runtime" / "nuc_benchmark" / "benchmark_summary.md"
            banner = (
                "[单轮初筛说明] 本次结果仅用于初筛，不会自动修改任何正式配置。\n"
                "如需正式选型，请在目标机运行 --mode paired --repeats 3 --warmup-frames 20 --frames 150。\n"
                "回退命令: ./cpp/build/radar_vision_cpp --config configs/offline_video_template.yaml "
                "--schedule serial --car-device CPU --armor-device CPU\n"
            )
            if code == 0 and md.is_file():
                self.diag_output.setPlainText(banner + f"(exit_code={code})\n\n" + md.read_text(encoding="utf-8"))
            else:
                self.diag_output.appendPlainText(f"\n[初筛结束] exit_code={code}\n{banner}")
        elif self.aux_kind == "sim":
            self.btn_stop_sim.setEnabled(False)
            self.sim_output.appendPlainText(f"\n[仿真结束] exit_code={code}")
        if self.aux_process is not None:
            self.aux_process.deleteLater()
        self.aux_process = None
        self.aux_kind = None

    def _refresh_calibration_info(self) -> None:
        side = "R" if self.red_side.isChecked() else "B"
        calib_cfg = (self.base_cfg.get("paths") or {}).get("calibration") or {}
        rel = calib_cfg.get("red" if side == "R" else "blue", "")
        cpath = PROJECT_ROOT / rel if rel else None
        lines = [f"当前模板: {self.base_template_path.name}", f"阵营: {side}", f"标定文件: {rel}"]
        if cpath and cpath.is_file():
            meta_p = calibration_meta_path_for(cpath)
            if meta_p.is_file():
                lines.append(f"元数据 sidecar: 存在 ({meta_p.name})")
                lines.append(meta_p.read_text(encoding="utf-8"))
            else:
                lines.append("元数据 sidecar: 不存在（metadata_known=false；比赛配置将拒绝启动，离线演示允许带警告运行）")
        else:
            lines.append("标定文件缺失")
        self.calib_info.setPlainText("\n".join(lines))

        self.calib_preset.clear()
        self.calib_preset.addItem("不使用地图预制", "")
        try:
            for p in list_presets(DEFAULT_PRESET_PATH, side=side, points_per_layer=4):
                self.calib_preset.addItem(p["name"], p["name"])
        except CalibrationPresetError:
            pass

    def _refresh_sessions_list(self) -> None:
        self.session_list.clear()
        if not SESSIONS_ROOT.is_dir():
            return
        for d in sorted(SESSIONS_ROOT.iterdir(), reverse=True):
            if d.is_dir():
                self.session_list.addItem(d.name)

    def _view_selected_session_report(self) -> None:
        items = self.session_list.selectedItems()
        if not items:
            return
        sdir = SESSIONS_ROOT / items[0].text()
        try:
            session_report.generate_session_report(sdir)
            self.replay_text.setPlainText((sdir / "session_report.md").read_text(encoding="utf-8"))
        except Exception as exc:
            self.replay_text.setPlainText(f"生成报告失败: {exc}")

    def _compare_selected_sessions(self) -> None:
        items = self.session_list.selectedItems()
        if len(items) < 2:
            QMessageBox.information(self, "提示", "请按住 Ctrl 选择两个会话目录进行对比。")
            return
        da = SESSIONS_ROOT / items[0].text()
        db = SESSIONS_ROOT / items[1].text()
        res = session_report.compare_sessions(da, db)
        self.replay_text.setPlainText(json.dumps(res, indent=2, ensure_ascii=False))

    def _run_protocol_selftest_ui(self) -> None:
        rep = protocol_selftest.run_protocol_selftest()
        checks = rep.get("checks") or []
        self.proto_table.setRowCount(len(checks))
        for r, c in enumerate(checks):
            self.proto_table.setItem(r, 0, QTableWidgetItem(str(c["name"])))
            self.proto_table.setItem(r, 1, QTableWidgetItem("PASS" if c["ok"] else "FAIL"))
            self.proto_table.setItem(r, 2, QTableWidgetItem(str(c["detail"])))
        self.replay_text.setPlainText(
            f"[2027 协议回环自测] ok={rep['ok']} | hardware_touched={rep['hardware_touched']}\n"
            + json.dumps(rep, indent=2, ensure_ascii=False)
        )

    def _append_log(self, msg: str, include_time: bool = True) -> None:
        if not msg:
            return
        prefix = datetime.now().strftime("[%H:%M:%S] ") if include_time else ""
        self.log_output.appendPlainText(prefix + msg)

    def _update_clock(self) -> None:
        self.clock_label.setText(datetime.now().strftime("%Y-%m-%d  %H:%M:%S"))

    def closeEvent(self, event) -> None:
        if self._is_running():
            proc = self.process
            self._stop_main_process()
            if not proc.waitForFinished(4000) and self.process is proc and self._is_running():
                event.ignore()
                return
        if self.aux_process is not None and self.aux_process.state() != QProcess.NotRunning:
            if self.aux_kind == "sim":
                proc = self.aux_process
                self._stop_simulation()
                if not proc.waitForFinished(5000) and self.aux_process is proc:
                    event.ignore()
                    return
            else:
                QMessageBox.information(self, "诊断运行中", "请在设备基准结束后关闭窗口。")
                event.ignore()
                return
        event.accept()


def _save_screenshot(window: MatchLauncher, output_path: Path, app: QApplication) -> None:
    app.processEvents()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    window.grab().save(str(output_path))
    app.quit()


def main() -> int:
    parser = argparse.ArgumentParser(description="Uprising 雷达站 V1.0 统一控制台")
    parser.add_argument("--smoke-test", action="store_true", help="启动页面后立即退出")
    parser.add_argument("--screenshot", type=Path, help="保存页面截图后退出")
    parser.add_argument("--windowed", action="store_true", help="使用普通窗口")
    parser.add_argument("--tab", type=int, default=0, help="默认打开的页签索引 (0..4)")
    args = parser.parse_args()

    app = QApplication(sys.argv[:1])
    app.setApplicationName("Uprising Radar V1 Console")
    window = MatchLauncher(initial_tab=args.tab)
    if args.windowed or args.smoke_test or args.screenshot:
        window.show()
    else:
        window.showMaximized()

    if args.screenshot:
        QTimer.singleShot(600, lambda: _save_screenshot(window, args.screenshot, app))
    elif args.smoke_test:
        QTimer.singleShot(300, app.quit)
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
