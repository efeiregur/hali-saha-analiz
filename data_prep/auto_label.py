"""Auto-label dataset/hali_saha_v1/images with models/best.pt (pre-labels for Roboflow).

Classes are reduced to 2:  0 = player (player + goalkeeper + referee), 1 = ball.
Person boxes keep conf >= --person-conf and go through class-agnostic NMS
(IoU --iou) to drop stacked duplicates (e.g. same person as player AND goalkeeper).
Ball boxes keep conf >= --ball-conf; only the most confident ball per frame is kept
(there is one ball on the pitch; extra low-conf balls are almost always false hits).

Writes:
  dataset/hali_saha_v1/labels/*.txt     YOLO format (cls cx cy w h, normalized)
  dataset/hali_saha_v1/data.yaml, classes.txt
  dataset/hali_saha_v1/preview/*.jpg    6 frames with labels drawn
  dataset/hali_saha_v1.zip              Roboflow YOLO import layout:
        data.yaml, classes.txt, train/images/*, train/labels/*

Usage (from project root):
    .venv\\Scripts\\python.exe scripts\\auto_label.py
"""
import argparse
import glob
import os
import zipfile

import cv2
import numpy as np
import torch
import torchvision
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, "dataset", "hali_saha_v1")
OUT_NAMES = ["player", "ball"]
PERSON_SRC = {"player", "goalkeeper", "referee"}
COLORS = [(0, 0, 255), (0, 255, 0)]


def imread_unicode(path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def imwrite_unicode(path, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok:
        buf.tofile(path)


def detect_boxes(model, img, imgsz=1280, person_conf=0.25, ball_conf=0.05, iou=0.5):
    """Return [(out_cls, x1, y1, x2, y2, conf)] in the 2-class scheme."""
    names = model.names
    r = model.predict(img, imgsz=imgsz, conf=min(person_conf, ball_conf), verbose=False)[0]
    xyxy = r.boxes.xyxy.cpu()
    cls = r.boxes.cls.cpu().int().tolist()
    conf = r.boxes.conf.cpu()
    p_idx = [k for k, c in enumerate(cls) if names[c] in PERSON_SRC and conf[k] >= person_conf]
    b_idx = [k for k, c in enumerate(cls) if names[c] == "ball" and conf[k] >= ball_conf]
    boxes = []
    if p_idx:
        pb, pc = xyxy[p_idx], conf[p_idx]
        keep = torchvision.ops.nms(pb, pc, iou).tolist()
        boxes += [(0, *pb[k].tolist(), float(pc[k])) for k in keep]
    if b_idx:
        k = max(b_idx, key=lambda j: float(conf[j]))
        boxes.append((1, *xyxy[k].tolist(), float(conf[k])))
    return boxes


def yolo_lines(boxes, w, h):
    lines = []
    for c, x1, y1, x2, y2, _ in boxes:
        x1, x2 = max(0.0, x1), min(float(w), x2)
        y1, y2 = max(0.0, y1), min(float(h), y2)
        if x2 <= x1 or y2 <= y1:
            continue
        lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def draw(img, boxes):
    vis = img.copy()
    for c, x1, y1, x2, y2, p in boxes:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), COLORS[c], 2)
        cv2.putText(vis, f"{OUT_NAMES[c]} {p:.2f}", (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[c], 1, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "best.pt"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--person-conf", type=float, default=0.25)
    ap.add_argument("--ball-conf", type=float, default=0.05)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--n-preview", type=int, default=6)
    args = ap.parse_args()

    img_dir = os.path.join(DS, "images")
    lbl_dir = os.path.join(DS, "labels")
    prev_dir = os.path.join(DS, "preview")
    os.makedirs(lbl_dir, exist_ok=True)
    os.makedirs(prev_dir, exist_ok=True)

    model = YOLO(args.model)
    images = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    if not images:
        raise SystemExit(f"no images in {img_dir}; run scripts/extract_frames.py first")

    preview_set = set(np.linspace(0, len(images) - 1, args.n_preview).round().astype(int).tolist())
    stats = {}  # video tag -> [frames, players, balls, frames_with_ball]

    for i, path in enumerate(images):
        img = imread_unicode(path)
        h, w = img.shape[:2]
        boxes = detect_boxes(model, img, args.imgsz, args.person_conf, args.ball_conf, args.iou)
        lines = yolo_lines(boxes, w, h)
        stem = os.path.splitext(os.path.basename(path))[0]
        with open(os.path.join(lbl_dir, stem + ".txt"), "w") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

        tag = stem.rsplit("_f", 1)[0]
        s = stats.setdefault(tag, [0, 0, 0, 0])
        n_ball = sum(1 for b in boxes if b[0] == 1)
        s[0] += 1
        s[1] += sum(1 for b in boxes if b[0] == 0)
        s[2] += n_ball
        s[3] += n_ball > 0

        if i in preview_set:
            imwrite_unicode(os.path.join(prev_dir, stem + "_preview.jpg"), draw(img, boxes))
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(images)}", flush=True)

    with open(os.path.join(DS, "classes.txt"), "w") as f:
        f.write("\n".join(OUT_NAMES) + "\n")
    yaml_disk = ("path: .\ntrain: images\nval: images\n\nnc: 2\nnames: ['player', 'ball']\n")
    with open(os.path.join(DS, "data.yaml"), "w") as f:
        f.write(yaml_disk)

    zip_path = os.path.join(ROOT, "dataset", "hali_saha_v1.zip")
    yaml_zip = ("train: train/images\nval: train/images\n\nnc: 2\nnames: ['player', 'ball']\n")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data.yaml", yaml_zip)
        z.write(os.path.join(DS, "classes.txt"), "classes.txt")
        for p in images:
            stem = os.path.splitext(os.path.basename(p))[0]
            z.write(p, f"train/images/{stem}.jpg")
            z.write(os.path.join(lbl_dir, stem + ".txt"), f"train/labels/{stem}.txt")

    tf = tp = tb = twb = 0
    print("\nvideo        frames  player/frame  ball/frame  %frames_with_ball")
    for tag, (fr, pl, bl, wb) in sorted(stats.items()):
        print(f"{tag:<12} {fr:>6}  {pl / fr:>12.1f}  {bl / fr:>10.2f}  {100 * wb / fr:>16.0f}%")
        tf, tp, tb, twb = tf + fr, tp + pl, tb + bl, twb + wb
    print(f"{'TOTAL':<12} {tf:>6}  {tp / tf:>12.1f}  {tb / tf:>10.2f}  {100 * twb / tf:>16.0f}%")
    print(f"\nlabels -> {lbl_dir}\npreview -> {prev_dir}\nzip -> {zip_path}")


if __name__ == "__main__":
    main()
