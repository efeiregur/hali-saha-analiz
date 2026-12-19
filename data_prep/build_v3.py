"""Build dataset hali_saha_v3 from the 7 Sosyal Hali Saha fixed-camera clips added
on 2026-12-16 (v1/v2 are not touched).

One frame every --step seconds, near-duplicates dropped with the fixed-camera
threshold from build_v2, auto-labelled with the 2-class scheme of auto_label.py
(0 = player, 1 = ball) but with ball conf 0.15 to cut false ball boxes.

Output: dataset/hali_saha_v3/{images,labels,preview}, data.yaml, classes.txt,
        dataset/hali_saha_v3.zip (Roboflow YOLO layout: train/images, train/labels).

Usage (from project root):
    .venv\\Scripts\\python.exe scripts\\build_v3.py
"""
import argparse
import os
import sys
import zipfile

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from auto_label import detect_boxes, draw, imwrite_unicode, yolo_lines  # noqa: E402
from build_v2 import collect, decode, read_every  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.path.join(ROOT, "dataset", "hali_saha_v3")

CLIPS = [
    ("gol-1.Saha-09.Aralık.2026-19.00.02-23923030.mp4", "saha1_0912_1900"),
    ("gol-1.Saha-14.Aralık.2026-20.00.01-23961335.mp4", "saha1_1412_2000"),
    ("gol-1.Saha-14.Aralık.2026-21.00.01-23961320.mp4", "saha1_1412_2100"),
    ("gol-2. Saha-14.Aralık.2026-23.30.01-23964410.mp4", "saha2_1412_2330"),
    ("gol-2.Saha-14.Aralık.2026-22.30.01-23960415.mp4", "saha2_1412_2230"),
    ("gol-Iskenderun Futbol Park Halı Saha-15.Aralık.2026-20.00.02-23965830.mp4", "iskenderun_1512_2000"),
    ("gol-MCL Spor Kompleksi Halı Saha-14.Aralık.2026-21.00.01-23963955.mp4", "mcl_1412_2100"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "best.pt"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--person-conf", type=float, default=0.25)
    ap.add_argument("--ball-conf", type=float, default=0.15)
    ap.add_argument("--step", type=float, default=0.5, help="seconds between samples")
    ap.add_argument("--dup", type=float, default=0.4, help="near-dup threshold (fixed cams)")
    args = ap.parse_args()

    if os.path.exists(DS):
        raise SystemExit(f"{DS} already exists; move it away first")
    for sub in ("images", "labels", "preview"):
        os.makedirs(os.path.join(DS, sub))
    model = YOLO(args.model)

    print("clip                   frames  player/frame  ball/frame  %frames_with_ball")
    tot = [0, 0, 0, 0]
    stems = []
    for fname, tag in CLIPS:
        path = os.path.join(ROOT, "input_videos", fname)
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        cands = collect(read_every(path, max(1, int(round(fps * args.step)))), args.dup)
        if not cands:
            print(f"{tag:<22} SKIPPED (unreadable)")
            continue
        prev_k = len(cands) // 2
        pl = bl = wb = 0
        for k, (idx, buf) in enumerate(cands):
            img = decode(buf)
            h, w = img.shape[:2]
            boxes = detect_boxes(model, img, args.imgsz, args.person_conf, args.ball_conf)
            stem = f"{tag}_f{idx:05d}"
            buf.tofile(os.path.join(DS, "images", stem + ".jpg"))
            lines = yolo_lines(boxes, w, h)
            with open(os.path.join(DS, "labels", stem + ".txt"), "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            if k == prev_k:
                imwrite_unicode(os.path.join(DS, "preview", stem + "_preview.jpg"), draw(img, boxes))
            nb = sum(b[0] == 1 for b in boxes)
            pl += sum(b[0] == 0 for b in boxes)
            bl += nb
            wb += nb > 0
            stems.append(stem)
        n = len(cands)
        print(f"{tag:<22} {n:>6}  {pl / n:>12.1f}  {bl / n:>10.2f}  {100 * wb / n:>16.0f}%", flush=True)
        tot = [tot[0] + n, tot[1] + pl, tot[2] + bl, tot[3] + wb]
    t = max(1, tot[0])
    print(f"{'TOTAL':<22} {tot[0]:>6}  {tot[1] / t:>12.1f}  {tot[2] / t:>10.2f}  {100 * tot[3] / t:>16.0f}%")

    with open(os.path.join(DS, "classes.txt"), "w") as f:
        f.write("player\nball\n")
    with open(os.path.join(DS, "data.yaml"), "w") as f:
        f.write("path: .\ntrain: images\nval: images\n\nnc: 2\nnames: ['player', 'ball']\n")
    zip_path = os.path.join(ROOT, "dataset", "hali_saha_v3.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data.yaml", "train: train/images\nval: train/images\n\nnc: 2\nnames: ['player', 'ball']\n")
        z.write(os.path.join(DS, "classes.txt"), "classes.txt")
        for s in stems:
            z.write(os.path.join(DS, "images", s + ".jpg"), f"train/images/{s}.jpg")
            z.write(os.path.join(DS, "labels", s + ".txt"), f"train/labels/{s}.txt")
    print(f"\nzip -> {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
