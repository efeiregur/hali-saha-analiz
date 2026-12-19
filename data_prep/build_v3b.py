"""Re-pre-label the hali_saha_v3 frames with the fine-tuned model (models/best.pt)
into dataset/hali_saha_v3b (v3 is only read).

Labels use the NEW model's class order:  0 = ball, 1 = player
(goalkeeper/referee, if a model has them, are merged into player).
Player conf 0.25, ball conf 0.15, max 1 ball per frame, class-agnostic NMS IoU 0.5 on players.

Output: dataset/hali_saha_v3b/{images,labels,preview}, data.yaml, classes.txt,
        dataset/hali_saha_v3b.zip (Roboflow YOLO layout: train/images, train/labels).

Usage (from project root):
    .venv\\Scripts\\python.exe scripts\\build_v3b.py [--imgsz 640]
"""
import argparse
import glob
import os
import shutil
import sys
import zipfile
from collections import defaultdict

from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from auto_label import detect_boxes, draw, imread_unicode, imwrite_unicode, yolo_lines  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "dataset", "hali_saha_v3", "images")
DS = os.path.join(ROOT, "dataset", "hali_saha_v3b")
NAMES = ["ball", "player"]
REMAP = {0: 1, 1: 0}  # detect_boxes' scheme (0=player, 1=ball) -> v3b scheme (0=ball, 1=player)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--person-conf", type=float, default=0.25)
    ap.add_argument("--ball-conf", type=float, default=0.15)
    ap.add_argument("--iou", type=float, default=0.5)
    args = ap.parse_args()

    if os.path.exists(DS):
        raise SystemExit(f"{DS} already exists; move it away first")
    for sub in ("images", "labels", "preview"):
        os.makedirs(os.path.join(DS, sub))
    model = YOLO(args.model)
    print("model classes:", model.names)

    images = sorted(glob.glob(os.path.join(SRC, "*.jpg")))
    by_clip = defaultdict(list)
    for p in images:
        by_clip[os.path.basename(p).rsplit("_f", 1)[0]].append(p)

    print("clip                   frames  player/frame  %frames_with_ball")
    tot = [0, 0, 0]
    stems = []
    for clip, paths in by_clip.items():
        pl = wb = 0
        for k, p in enumerate(paths):
            stem = os.path.splitext(os.path.basename(p))[0]
            img = imread_unicode(p)
            h, w = img.shape[:2]
            boxes = detect_boxes(model, img, args.imgsz, args.person_conf, args.ball_conf, args.iou)
            shutil.copy2(p, os.path.join(DS, "images", stem + ".jpg"))
            remapped = [(REMAP[b[0]], *b[1:]) for b in boxes]
            lines = yolo_lines(remapped, w, h)
            with open(os.path.join(DS, "labels", stem + ".txt"), "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            if k == len(paths) // 2:
                imwrite_unicode(os.path.join(DS, "preview", stem + "_preview.jpg"), draw(img, boxes))
            pl += sum(b[0] == 0 for b in boxes)
            wb += any(b[0] == 1 for b in boxes)
            stems.append(stem)
        n = len(paths)
        print(f"{clip:<22} {n:>6}  {pl / n:>12.1f}  {100 * wb / n:>16.0f}%", flush=True)
        tot = [tot[0] + n, tot[1] + pl, tot[2] + wb]
    t = max(1, tot[0])
    print(f"{'TOTAL':<22} {tot[0]:>6}  {tot[1] / t:>12.1f}  {100 * tot[2] / t:>16.0f}%")

    with open(os.path.join(DS, "classes.txt"), "w") as f:
        f.write("\n".join(NAMES) + "\n")
    with open(os.path.join(DS, "data.yaml"), "w") as f:
        f.write(f"path: .\ntrain: images\nval: images\n\nnc: 2\nnames: {NAMES}\n")
    zip_path = os.path.join(ROOT, "dataset", "hali_saha_v3b.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data.yaml", f"train: train/images\nval: train/images\n\nnc: 2\nnames: {NAMES}\n")
        z.write(os.path.join(DS, "classes.txt"), "classes.txt")
        for s in stems:
            z.write(os.path.join(DS, "images", s + ".jpg"), f"train/images/{s}.jpg")
            z.write(os.path.join(DS, "labels", s + ".txt"), f"train/labels/{s}.txt")
    print(f"\nzip -> {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
