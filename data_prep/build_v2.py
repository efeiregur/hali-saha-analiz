"""Build dataset hali_saha_v2, rebalanced toward the target domain
(fixed, high, wide venue camera). dataset/hali_saha_v1 is only read, never changed.

Sources:
  mac1      broadcast-style, many close-ups. Candidates = the 320 v1 frames;
            keep only wide shots (>= --wide-min-persons players, median player box
            height <= --wide-max-h of frame height, turf green >= --wide-min-green),
            then at most --mac1-max frames spread over the match.
  mac2      high elevated night camera; ~--mac2-n frames evenly over the video.
  fixed     fixed venue cameras (2. saha clip + the 3 Ekspres clips): one frame
            every --fixed-step seconds; near-duplicates dropped with a low threshold
            because the background never moves.

Each kept frame is auto-labelled exactly like scripts/auto_label.py
(0 = player incl. goalkeeper/referee, 1 = ball).

Output: dataset/hali_saha_v2/{images,labels,preview}, data.yaml, classes.txt,
        dataset/hali_saha_v2.zip (Roboflow YOLO layout: train/images, train/labels).

Usage (from project root):
    .venv\\Scripts\\python.exe scripts\\build_v2.py
"""
import argparse
import glob
import os
import sys
import zipfile

import cv2
import numpy as np
from ultralytics import YOLO

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from auto_label import detect_boxes, draw, imread_unicode, imwrite_unicode, yolo_lines  # noqa: E402
from extract_frames import green_fraction, small_gray  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1_IMAGES = os.path.join(ROOT, "dataset", "hali_saha_v1", "images")
DS = os.path.join(ROOT, "dataset", "hali_saha_v2")

FIXED = [
    ("gol-2 .saha-06.Aralık.2026-21.00.01-23911040.mp4", "saha2_clip"),
    ("gol-Ekspres Halı Saha-01.Haziran.2022-21.00.01-4208863.mp4", "ekspres_0106"),
    ("gol-Ekspres Halı Saha-05.Ekim.2021-20.00.02-2212960.mp4", "ekspres_0510"),
    ("gol-Ekspres Halı Saha-22.Ekim.2021-21.00.01-2331352.mp4", "ekspres_2210"),
]


def read_every(path, step_frames, start=0, stop=None):
    """Sequential read (no seeking), yielding (frame_idx, frame) every step_frames."""
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stop = n if stop is None else stop
    i = 0
    while i < stop:
        ok = cap.grab()
        if not ok:
            break
        if i >= start and (i - start) % step_frames == 0:
            ok, frame = cap.retrieve()
            if ok:
                yield i, frame
        i += 1
    cap.release()


def collect(frames, thresh, min_green=0.0):
    """Stream frames, drop non-pitch and near-duplicates, keep them JPEG-encoded."""
    kept, prev = [], None
    for idx, fr in frames:
        if min_green and green_fraction(fr) < min_green:
            continue
        g = small_gray(fr)
        if prev is not None and float(np.abs(g - prev).mean()) < thresh:
            continue
        kept.append((idx, cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]))
        prev = g
    return kept


def decode(buf):
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def spread(items, n):
    if len(items) <= n:
        return items
    keep = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "best.pt"))
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--mac1-max", type=int, default=100)
    ap.add_argument("--wide-max-h", type=float, default=0.18)
    ap.add_argument("--wide-min-persons", type=int, default=5)
    ap.add_argument("--wide-min-green", type=float, default=0.35)
    ap.add_argument("--mac2-n", type=int, default=150)
    ap.add_argument("--fixed-step", type=float, default=0.5, help="seconds between fixed-cam samples")
    ap.add_argument("--fixed-dup", type=float, default=1.0, help="near-dup threshold for fixed cams")
    ap.add_argument("--moving-dup", type=float, default=3.0, help="near-dup threshold for mac2")
    args = ap.parse_args()

    if os.path.exists(DS):
        raise SystemExit(f"{DS} already exists; move it away first")
    for sub in ("images", "labels", "preview"):
        os.makedirs(os.path.join(DS, sub))
    model = YOLO(args.model)
    selected = {}  # tag -> [(stem, jpg_buffer, boxes)]

    # --- mac1: wide shots from the v1 pool -------------------------------------
    pool = sorted(glob.glob(os.path.join(V1_IMAGES, "mac1_f*.jpg")))
    wide = []
    for p in pool:
        img = imread_unicode(p)
        H = img.shape[0]
        boxes = detect_boxes(model, img, args.imgsz)
        hs = [(b[4] - b[2]) / H for b in boxes if b[0] == 0]
        if (len(hs) >= args.wide_min_persons and float(np.median(hs)) <= args.wide_max_h
                and green_fraction(img) >= args.wide_min_green):
            wide.append((os.path.splitext(os.path.basename(p))[0], np.fromfile(p, dtype=np.uint8), boxes))
    selected["mac1"] = spread(wide, args.mac1_max)
    print(f"mac1: pool={len(pool)} wide={len(wide)} kept={len(selected['mac1'])}", flush=True)

    # --- mac2: evenly over the video ------------------------------------------
    path = os.path.join(ROOT, "input_videos", "mac2.mp4")
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    step = max(1, int(n * 0.98 / (args.mac2_n * 1.3)))
    cands = collect(read_every(path, step, start=int(n * 0.01), stop=int(n * 0.99)),
                    args.moving_dup, min_green=0.25)
    cands = spread(cands, args.mac2_n)
    selected["mac2"] = [(f"mac2_f{i:06d}", b, detect_boxes(model, decode(b), args.imgsz))
                        for i, b in cands]
    print(f"mac2: kept={len(selected['mac2'])}", flush=True)

    # --- fixed venue cameras ----------------------------------------------------
    for fname, tag in FIXED:
        path = os.path.join(ROOT, "input_videos", fname)
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        cands = collect(read_every(path, max(1, int(round(fps * args.fixed_step)))), args.fixed_dup)
        selected[tag] = [(f"{tag}_f{i:06d}", b, detect_boxes(model, decode(b), args.imgsz))
                         for i, b in cands]
        print(f"{tag}: kept={len(selected[tag])}", flush=True)

    # --- write -----------------------------------------------------------------
    print("\nsource        frames  player/frame  ball/frame  %frames_with_ball")
    tot = [0, 0, 0, 0]
    all_stems = []
    for tag, items in selected.items():
        pl = bl = wb = 0
        prev_idx = set(np.linspace(0, len(items) - 1, min(2, len(items))).round().astype(int).tolist())
        for k, (stem, buf, boxes) in enumerate(items):
            img = decode(buf)
            h, w = img.shape[:2]
            buf.tofile(os.path.join(DS, "images", stem + ".jpg"))
            lines = yolo_lines(boxes, w, h)
            with open(os.path.join(DS, "labels", stem + ".txt"), "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
            if k in prev_idx:
                imwrite_unicode(os.path.join(DS, "preview", stem + "_preview.jpg"), draw(img, boxes))
            nb = sum(b[0] == 1 for b in boxes)
            pl += sum(b[0] == 0 for b in boxes)
            bl += nb
            wb += nb > 0
            all_stems.append(stem)
        fr = max(1, len(items))
        print(f"{tag:<13} {len(items):>6}  {pl / fr:>12.1f}  {bl / fr:>10.2f}  {100 * wb / fr:>16.0f}%")
        tot = [tot[0] + len(items), tot[1] + pl, tot[2] + bl, tot[3] + wb]
    t = max(1, tot[0])
    print(f"{'TOTAL':<13} {tot[0]:>6}  {tot[1] / t:>12.1f}  {tot[2] / t:>10.2f}  {100 * tot[3] / t:>16.0f}%")

    with open(os.path.join(DS, "classes.txt"), "w") as f:
        f.write("player\nball\n")
    with open(os.path.join(DS, "data.yaml"), "w") as f:
        f.write("path: .\ntrain: images\nval: images\n\nnc: 2\nnames: ['player', 'ball']\n")
    zip_path = os.path.join(ROOT, "dataset", "hali_saha_v2.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("data.yaml", "train: train/images\nval: train/images\n\nnc: 2\nnames: ['player', 'ball']\n")
        z.write(os.path.join(DS, "classes.txt"), "classes.txt")
        for s in all_stems:
            z.write(os.path.join(DS, "images", s + ".jpg"), f"train/images/{s}.jpg")
            z.write(os.path.join(DS, "labels", s + ".txt"), f"train/labels/{s}.txt")
    print(f"\nzip -> {zip_path} ({os.path.getsize(zip_path) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
