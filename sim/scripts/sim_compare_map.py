"""Read-only live or offline comparison of settled Gazebo and vision coordinates."""
from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MAP = Path(__file__).resolve().parents[2] / "assets/maps/2027/image_2027.jpg"
WINDOW = "sim_compare"
LEFT, TOP, WIDTH, HEIGHT = 20, 74, 952, 510
BG, PANEL, WHITE, MUTED = "#0b1422", "#132338", "#f2f7fa", "#acbfd4"
GT, OBS, HOLD = "#35f4e7", "#ffb340", "#c697ff"
TEAM = {"R": "#ff848a", "B": "#7dbaff"}


def pixel(xy):
    """Referee cm, origin at bottom left for either camera."""
    return (LEFT + round(xy[0] * (WIDTH - 1) / 2800),
            TOP + round((1500 - xy[1]) * (HEIGHT - 1) / 1500))


def markers(slot):
    gt = slot["gt_xy"] if slot["gt_status"] == "ok" else None
    state = slot["state"]
    obs = slot.get("vis_xy") if state in ("measured", "occlusion_hold", "blind_prediction") else None
    err = slot.get("err_cm") if gt and obs and state == "measured" else None
    return pixel(gt) if gt else None, pixel(obs) if obs else None, err


class Comparison:
    def __init__(self):
        self.key = self.row = None
        self.total = self.count = 0

    def add(self, row):
        if row.get("schema") != "uprising.radar.sim_eval_record.v2" or not row.get("robots"):
            return False
        key = row["run_id"], row["side"], row["sim_epoch"]
        if key != self.key:
            self.total = self.count = 0
            self.key = key
        elif row["proc_seq"] <= self.row["proc_seq"]:
            return False
        self.row = row
        self.points = {name: markers(slot) for name, slot in row["robots"].items()}
        errors = [e for _, _, e in self.points.values() if e is not None]
        self.count += len(errors)
        self.total += sum(errors)
        self.current = sum(errors) / len(errors) if errors else None
        self.pairs = len(errors)
        return True


@lru_cache(maxsize=None)
def font(size, bold=False):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size, index=2)


@lru_cache(maxsize=1)
def background():
    with Image.open(MAP) as image:
        field = image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS
                                              if hasattr(Image, "Resampling") else Image.LANCZOS)
    return Image.blend(field, Image.new("RGB", field.size, BG), .27)


def render(view, stale=False):
    row = view.row
    im = Image.new("RGB", (1280, 648), BG)
    im.paste(background(), (LEFT, TOP))
    d = ImageDraw.Draw(im)

    def text(x, y, value, color=WHITE, size=17, bold=False, anchor="lm"):
        d.text((x, y), value, font=font(size, bold), fill=color, anchor=anchor)

    def ring(x, y):
        d.ellipse((x-10, y-10, x+10, y+10), outline=BG, width=5)
        d.ellipse((x-9, y-9, x+9, y+9), outline=GT, width=3)

    def dot(x, y):
        d.ellipse((x-6, y-6, x+6, y+6), fill=OBS, outline=BG, width=2)

    def cross(x, y):
        for dy in (-6, 6):
            d.line((x-6, y-dy, x+6, y+dy), BG, 5)
            d.line((x-6, y-dy, x+6, y+dy), HOLD, 3)

    text(20, 35, "仿真定位对照", size=26, bold=True)
    side = "B" if row["side"] == "blue" else "R"
    text(214, 36, "蓝方视角" if side == "B" else "红方视角", TEAM[side], 18, True)
    text(325, 36, f"图像时间  {row['image_stamp_ns']/1e9:.3f} s     帧  {row['proc_seq']}", MUTED)
    if stale:
        text(690, 36, "等待新帧 · 画面已暂停", OBS)
    text(1258, 36, "RMUC 2027   /   GAZEBO", MUTED, 16, True, "rm")
    ring(36, 614)
    text(56, 614, "实际位置", GT)
    dot(184, 614)
    text(200, 614, "识别位置", OBS)
    cross(334, 614)
    text(352, 614, "保持或预测", HOLD)
    d.line((500, 614, 539, 614), WHITE, 2)
    text(552, 614, "同编号误差", WHITE)
    text(970, 614, "未对齐的真值不画点、不计分", MUTED, 15, anchor="rm")

    d.rounded_rectangle((991, 74, 1260, 584), radius=12, fill=PANEL)
    text(1009, 104, "本帧平均误差", MUTED)
    text(1009, 149, f"{view.current:.1f} cm" if view.current is not None else "—", WHITE, 32, True)
    text(1241, 149, f"配对 {view.pairs}/{len(view.points)}", GT, 16, anchor="rm")
    text(1009, 192, "累计均值", MUTED, 16)
    text(1241, 192, f"{view.total/view.count:.1f} cm" if view.count else "—", anchor="rm")
    d.line((1009, 217, 1241, 217), "#365069")
    states = {"missing": "漏检", "occlusion_hold": "遮挡保持", "blind_prediction": "盲区预测",
              "invalid": "无效", "measured": "无配对真值"}
    for gt, obs, err in view.points.values():
        if err is not None:
            d.line([gt, obs], BG, 5)
            d.line([gt, obs], WHITE, 2)
    for i, (name, (gt, obs, err)) in enumerate(view.points.items()):
        color = TEAM[name[0]]
        state = row["robots"][name]["state"]
        if gt:
            ring(*gt)
        if obs:
            (dot if state == "measured" else cross)(*obs)
        # Repeat the ID at both ends of long outliers so crossing lines stay readable.
        labels = [gt or obs] if gt or obs else []
        if err is not None and err > 160:
            labels.append(obs)
        for j, (x, y) in enumerate(labels):
            y += 23 if j or y < TOP + 40 else -23
            x, y = max(38, min(954, x)), min(570, y)
            d.rounded_rectangle((x-16, y-11, x+16, y+11), 5, fill=BG)
            text(x, y-1, name, color, 15, True, "mm")
        y = 242 + i * 42
        text(1009, y, name, color, 18, True)
        text(1066, y, "己方" if name[0] == side else "敌方", MUTED, 15)
        value = f"{err:.1f} cm" if err is not None else states.get(state, "无配对")
        ink = (WHITE if err < 80 else OBS if err < 160 else TEAM["R"]) if err is not None else MUTED
        text(1241, y, value, ink, 16, anchor="rm")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def read_available(source, view):
    changed = False
    while True:
        start = source.tell()
        line = source.readline()
        if not line.endswith(b"\n"):
            source.seek(start)  # The writer may still be flushing a record.
            return changed
        changed |= view.add(json.loads(line))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("jsonl", type=Path)
    ap.add_argument("--save", type=Path, help="Save the last settled frame and exit")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    view = Comparison()
    if args.save:
        with args.jsonl.open("rb") as source:
            read_available(source, view)
        if view.row is None:
            raise SystemExit("No settled frames for comparison")
        args.save.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.save), render(view)):
            raise OSError(args.save)
        print(f"[sim_compare] {args.save}  frame={view.row['proc_seq']}  pairs={view.count}")
        return

    while not args.jsonl.exists():
        time.sleep(.05)
    stale = False
    with args.jsonl.open("rb") as source:
        while not read_available(source, view):
            time.sleep(.05)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 900, 456)
        cv2.moveWindow(WINDOW, 340, 340)
        cv2.imshow(WINDOW, render(view))
        last = time.monotonic()
        while True:
            changed = read_available(source, view)
            now = time.monotonic()
            if changed:
                last = now
            paused = now - last > 1.5
            if view.row and (changed or paused != stale):
                cv2.imshow(WINDOW, render(view, paused))
            stale = paused
            # GTK reports -1 for WND_PROP_VISIBLE even while the window is open.
            if cv2.waitKey(30) & 255 in (27, ord("q")):
                break
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_AUTOSIZE) < 0:
                break
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
