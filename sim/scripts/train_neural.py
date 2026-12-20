"""Train two lightweight OpenVINO detectors on randomized Gazebo captures.

No ROS or CAD access at inference. The output follows the existing YOLOv5
row ABI: cx, cy, width, height, objectness, class probabilities.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import robot_profiles
import sim_camera_profiles as cameras
from sim_scenes import rpy_to_matrix

CAR_HW = (480, 768)
ROI = 160
LABELS = [side + digit for side in "BR" for digit in "123457"]


def project(row, geom):
    """Supervision only. Predict the chassis footprint at the pipeline's 0.92 anchor."""
    profile = cameras.get_camera_profile(row["profile"])
    K, R, t, camera = cameras.camera_matrices_from_profile(profile, row["side"])

    def uv(world):
        p = K @ (R @ world + t.reshape(3))
        return p[:2] / p[2]

    for name, (x, y, z, *rpy) in row["poses"].items():
        origin = np.array([x, y, z])
        rotation = np.array(rpy_to_matrix(*rpy))
        scale = K[0, 0] / (R @ (origin - camera))[2]
        car = np.r_[uv(origin) - [0, .42 * .9 * scale], scale, .9 * scale]
        mount = max(geom.armor_mounts_local,
                    key=lambda m: (camera - origin) @ rotation @ [m.cx, m.cy, 0])
        center = origin + rotation @ ([mount.cx, mount.cy, mount.cz] +
                                      np.array(rpy_to_matrix(mount.roll, mount.pitch, mount.yaw))[:, 0] * .012)
        armor = np.r_[uv(center), .15 * scale, .13 * scale]
        yield car, armor, LABELS.index(name[-2:].upper())


def dataset(folder):
    geom = robot_profiles.get_robot_geometry_spec("shared_2026", "1")
    full, boxes, crops, plates = [], [], [], []
    seen = set()
    rows = [json.loads(line) for line in (folder / "labels.jsonl").read_text().splitlines()]
    for row in rows:
        image = cv2.imread(str(folder / row["file"]))
        if hashlib.sha256(image.tobytes()).hexdigest() != row["sha256"]:
            raise ValueError("Invalid frame hash")
        if row["sha256"] in seen:
            continue
        seen.add(row["sha256"])
        rgb = image[:, :, ::-1].copy()
        full.append(cv2.resize(rgb, CAR_HW[::-1]))
        cars = []
        for car, plate, label in project(row, geom):
            cars.append(np.r_[car * CAR_HW[1] / image.shape[1], 0])
            x, y, w, h = car
            left, right = int(x - .6*w), int(np.ceil(x + .6*w))
            top, bottom = int(y - .6*h), int(np.ceil(y + .6*h))
            patch = rgb[top:bottom, left:right]
            s = ROI / max(patch.shape[:2])
            new_w, new_h = round(patch.shape[1]*s), round(patch.shape[0]*s)
            ox, oy = (ROI-new_w)//2, (ROI-new_h)//2
            crop = np.full((ROI, ROI, 3), 114, dtype=np.uint8)
            crop[oy:oy+new_h, ox:ox+new_w] = cv2.resize(patch, (new_w, new_h))
            box = (plate - [left, top, 0, 0])*s + [ox, oy, 0, 0]
            # Do not supervise a hidden plate as a digit. Keep negative ROIs.
            px, py = np.rint(box[:2]).astype(int)
            face = crop[py-6:py+6, px-6:px+6]
            if np.count_nonzero(face.min(axis=2) > 90) < 3:
                label = -1
            plates.append([np.r_[box, label]])
            crops.append(crop)
        boxes.append(cars)
    print(folder, len(full), "frames, plate histogram", Counter(int(p[0][-1]) for p in plates), flush=True)
    return [(np.stack(full), np.float32(boxes)), (np.stack(crops), np.float32(plates))], seen


def network(armor):
    layers = []
    channels = 3
    stages = ([(16, 2), (24, 1), (32, 2), (48, 1), (64, 1), (64, 1), (64, 1)]
              if armor else [(16, 2), (24, 2), (32, 1), (48, 2), (64, 1), (64, 1), (64, 1), (64, 1)])
    for width, stride in stages:
        layers.extend((nn.Conv2d(channels, width, 3, stride, 1, bias=False),
                       nn.BatchNorm2d(width), nn.SiLU()))
        channels = width
    layers.append(nn.Conv2d(channels, 5 + (len(LABELS) if armor else 1), 1))
    nn.init.constant_(layers[-1].bias[4], -4)
    return nn.Sequential(*layers)


class Detector(nn.Module):
    def __init__(self, model, armor):
        super().__init__()
        self.model = model
        self.stride = 4 if armor else 8
        self.size = 20 if armor else 48
        h, w = (ROI, ROI) if armor else CAR_HW
        yy, xx = torch.meshgrid(torch.arange(h // self.stride), torch.arange(w // self.stride), indexing="ij")
        self.register_buffer("grid", torch.stack((xx, yy), -1).float() + .5)

    def forward(self, image):
        p = self.model(image).permute(0, 2, 3, 1)
        xy = (p[..., :2] + self.grid)*self.stride
        wh = p[..., 2:4].clamp(-2, 2).exp()*self.size
        obj = p[..., 4:5].sigmoid()
        peaks = F.max_pool2d(obj.permute(0, 3, 1, 2), 3, 1, 1).permute(0, 2, 3, 1)
        prob = p[..., 5:].softmax(-1)
        return torch.cat((xy, wh, obj*(obj >= peaks), prob), -1).flatten(1, 2)


def augment(im, boxes, armor):
    # Camera exposure and crop jitter. Never mirror a digit.
    n, _, h, w = im.shape
    dev = im.device
    rand = lambda *dims: torch.rand(*dims, device=dev)
    ratio = (rand(n, 1) - .5) * (.32 if armor else .16) + 1
    delta = (rand(n, 2) - .5) * (29 if armor else 45)
    dims = im.new_tensor([w, h])
    mat = im.new_zeros((n, 2, 3))
    mat[:, 0, 0] = mat[:, 1, 1] = 1 / ratio[:, 0]
    mat[:, :, 2] = -2 * delta / dims / ratio
    im = F.grid_sample(im, F.affine_grid(mat, im.shape, align_corners=False), align_corners=False)
    boxes[:, :, :2] = (boxes[:, :, :2]-dims/2)*ratio[:, None] + dims/2 + delta[:, None]
    boxes[:, :, 2:4] *= ratio[:, None]
    flip = rand(n) < .5
    im = torch.where(flip[:, None, None, None], im.flip(1), im)
    labels = boxes[:, :, 4]
    if armor:
        labels.copy_(torch.where(flip[:, None] & (labels >= 0), (labels+6) % 12, labels))
    im = (im*(.78 + .44*rand(n, 1, 1, 1)) + .055*rand(n, 1, 1, 1) - .02).clamp(0, 1)
    return im.contiguous(memory_format=torch.channels_last), boxes


def loss_fn(raw, boxes, det):
    pred = raw.float().permute(0, 2, 3, 1)
    b, h, w, _ = pred.shape
    xy = boxes[..., :2]/det.stride
    # Four nearby cells regress the same center with soft objectness.
    offsets = pred.new_tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    ij = (xy[:, :, None]-.5).floor()+offsets
    diff = xy[:, :, None] - (ij+.5)
    pos = (1 - diff.square().sum(-1)*.6).clamp(0, 1)
    pos *= (boxes[..., 4:] >= 0)
    idx = (torch.arange(b, device=raw.device)[:, None, None]*h*w +
           ij[..., 1].long().clamp(0, h-1)*w + ij[..., 0].long().clamp(0, w-1))
    target = pred.new_zeros(b*h*w).scatter_reduce_(0, idx.flatten(), pos.flatten(), "amax").view(b, h, w)
    conf = pred[..., 4]
    focal = (conf.sigmoid()-target).square()*F.binary_cross_entropy_with_logits(conf, target, reduction="none")
    norm = pos.sum().clamp_min(1)
    selected = pred.flatten(0, 2)[idx]
    wh = (boxes[..., 2:4]/det.size).log()
    reg = (selected[..., :2]-diff).abs().sum(-1) + 2*(selected[..., 2:4]-wh[:, :, None]).abs().sum(-1)
    classes = boxes[..., 4].long().clamp_min(0)
    ce = -selected[..., 5:].log_softmax(-1).gather(-1, classes[..., None, None].expand(-1, -1, 4, 1)).squeeze(-1)
    return (focal.sum()*3 + (pos*(reg+ce)).sum())/norm


@torch.no_grad()
def diagnostics(det, validation, armor):
    """Single-frame center matches, distinct from live tracking results."""
    frames, targets = validation
    hit = emitted = expected = correct = 0
    det.eval()
    for start in range(0, len(frames), 8):
        out = det(frames[start:start+8].float()/255)
        cls, label = out[:, :, 5:].max(2)
        score = cls*out[:, :, 4]
        scores, sel = score.topk(1 if armor else 14, dim=1)
        pred = out.gather(1, sel[..., None].expand(-1, -1, out.shape[-1]))
        names = label.gather(1, sel)
        for row, conf, num, truth in zip(pred.cpu(), scores.cpu(), names.cpu(), targets[start:start+8].cpu()):
            available = {j for j, t in enumerate(truth) if t[4] >= 0}
            expected += len(available)
            for box, s, k in zip(row, conf, num):
                if s < (.22 if armor else .18):
                    continue
                emitted += 1
                dist = ((truth[:, :2]-box[:2])/truth[:, 2:4]).norm(dim=1)
                best = min(available, key=lambda j: dist[j], default=None)
                if best is not None and dist[best] < .35:
                    available.remove(best)
                    hit += 1
                    correct += int(k == truth[best, 4])
    return dict(expected=expected, emitted=emitted, matched=hit, correct=correct)


def train(armor, train_set, valid_set, device, steps, out):
    import openvino as ov

    name = "armor" if armor else "car"
    frames, labels = [torch.as_tensor(t, device=device) for t in train_set]
    valid = [torch.as_tensor(t, device=device) for t in valid_set]
    frames = frames.permute(0, 3, 1, 2)
    valid[0] = valid[0].permute(0, 3, 1, 2)
    model = network(armor).to(device=device, memory_format=torch.channels_last)
    det = Detector(model, armor).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=.0025, total_steps=steps, pct_start=.08)
    amp = device == "cuda"
    batch = 48 if armor else 5
    for step in range(1, steps+1):
        idx = torch.randint(len(frames), (batch,), device=device)
        x, boxes = augment(frames[idx].float()/255, labels[idx], armor)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device, enabled=amp, dtype=torch.bfloat16):
            raw = model(x)
        loss = loss_fn(raw, boxes, det)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
        optimizer.step()
        schedule.step()
        if step == 1 or step % 200 == 0 or step == steps:
            print(name, step, round(loss.item(), 4), flush=True)
    result = diagnostics(det, valid, armor)
    print(name, result, flush=True)
    det = det.cpu().eval()
    sample = valid[0][:1].float().cpu().contiguous()/255
    ir = ov.convert_model(torch.jit.trace(det, sample), example_input=sample)
    ir.reshape(list(sample.shape))
    ov.save_model(ir, out / f"{name}.xml")
    (out / f"{name}.yaml").write_text(json.dumps({"names": LABELS if armor else ["car"]}))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, nargs="+", required=True)
    ap.add_argument("--valid", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=1400)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(2027)
    sets = [dataset(path) for path in args.train]
    valid, seen = dataset(args.valid)
    for _, hashes in sets:
        if not hashes.isdisjoint(seen):
            raise ValueError("Overlapping captures")
        seen.update(hashes)
    device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
    print("Using", device, flush=True)
    metrics = {"steps": args.steps, "seed": 2027, "car_hw": CAR_HW, "roi": ROI,
               "train": [str(p) for p in args.train], "valid": str(args.valid)}
    for i, name in enumerate(["car", "armor"]):
        data = [np.concatenate([ds[i][j] for ds, _ in sets]) for j in [0, 1]]
        metrics[name] = train(bool(i), data, valid[i], device, args.steps, args.out)
    metrics["hashes"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.out.iterdir()}
    (args.out / "manifest.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
