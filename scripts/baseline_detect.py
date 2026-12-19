"""Baseline detection check of models/best.pt on hali saha footage.

Runs the pretrained YOLO model (same conf=0.1 as trackers/tracker.py) on the first
N seconds of each video in input_videos/, and writes:
  - 5 evenly spaced annotated frames per video (JPG)
  - a short annotated clip (first 15 s) per video (MP4)
to output_videos/baseline/, and prints per-class stats.

Usage (from project root):
    .venv\\Scripts\\python.exe scripts\\baseline_detect.py [--seconds 30] [--clip-seconds 15]
"""
import argparse
import glob
import os
import shutil
import sys
import tempfile
from collections import defaultdict

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["player", "goalkeeper", "referee", "ball"]
COLORS = {"player": (0, 0, 255), "goalkeeper": (255, 0, 255),
          "referee": (0, 255, 255), "ball": (0, 255, 0)}


def imwrite_unicode(path, img):
    # cv2.imwrite fails on non-ASCII Windows paths; encode then write via numpy.
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok:
        buf.tofile(path)


def annotate(frame, boxes, names):
    out = frame.copy()
    for (x1, y1, x2, y2), cls_id, conf in boxes:
        name = names[cls_id]
        color = COLORS.get(name, (200, 200, 200))
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(out, f"{name} {conf:.2f}", (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def process(video_path, model, out_dir, seconds, clip_seconds, conf):
    stem = os.path.splitext(os.path.basename(video_path))[0]
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(3)), int(cap.get(4))
    n_frames = min(total, int(round(seconds * fps)))
    clip_frames = min(n_frames, int(round(clip_seconds * fps)))
    snap_idx = set(np.linspace(0, n_frames - 1, 5).astype(int).tolist())

    tmp_video = os.path.join(tempfile.gettempdir(), f"baseline_{os.getpid()}.mp4")
    writer = cv2.VideoWriter(tmp_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    counts = defaultdict(int)
    confs = defaultdict(list)
    ball_frames = 0
    names = model.names
    for i in range(n_frames):
        ok, frame = cap.read()
        if not ok:
            n_frames = i
            break
        r = model.predict(frame, conf=conf, verbose=False)[0]
        boxes = []
        seen_ball = False
        for xyxy, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            name = names[int(c)]
            counts[name] += 1
            confs[name].append(p)
            seen_ball |= name == "ball"
            boxes.append((xyxy, int(c), p))
        ball_frames += seen_ball
        if i < clip_frames or i in snap_idx:
            ann = annotate(frame, boxes, names)
            if i < clip_frames:
                writer.write(ann)
            if i in snap_idx:
                imwrite_unicode(os.path.join(out_dir, f"{stem}_f{i:04d}.jpg"), ann)
    cap.release()
    writer.release()
    shutil.move(tmp_video, os.path.join(out_dir, f"{stem}_first{clip_seconds}s.mp4"))

    print(f"\n=== {stem}  ({w}x{h}, {fps:.1f} fps, {n_frames} frames analysed)")
    print(f"{'class':<11}{'avg/frame':>10}{'avg conf':>10}{'conf>=0.5 /frame':>18}")
    for name in CLASSES:
        n = counts.get(name, 0)
        cs = confs.get(name, [])
        hi = sum(1 for x in cs if x >= 0.5)
        print(f"{name:<11}{n / max(n_frames, 1):>10.2f}{(np.mean(cs) if cs else 0):>10.2f}"
              f"{hi / max(n_frames, 1):>18.2f}")
    print(f"ball detected in {100 * ball_frames / max(n_frames, 1):.1f}% of frames")
    return n_frames, counts, confs, ball_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--clip-seconds", type=int, default=15)
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--videos", default=os.path.join(ROOT, "input_videos", "*.mp4"))
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "output_videos", "baseline")
    os.makedirs(out_dir, exist_ok=True)
    model = YOLO(os.path.join(ROOT, "models", "best.pt"))
    print("model classes:", model.names)

    videos = sorted(glob.glob(args.videos))
    if not videos:
        sys.exit("no videos found")
    tot_frames, tot_ball = 0, 0
    tot_counts, tot_confs = defaultdict(int), defaultdict(list)
    for v in videos:
        n, c, cf, b = process(v, model, out_dir, args.seconds, args.clip_seconds, args.conf)
        tot_frames += n
        tot_ball += b
        for k in c:
            tot_counts[k] += c[k]
            tot_confs[k] += cf[k]

    print(f"\n=== ALL VIDEOS ({tot_frames} frames)")
    for name in CLASSES:
        cs = tot_confs.get(name, [])
        print(f"{name:<11}{tot_counts.get(name, 0) / max(tot_frames, 1):>10.2f}"
              f"{(np.mean(cs) if cs else 0):>10.2f}")
    print(f"ball detected in {100 * tot_ball / max(tot_frames, 1):.1f}% of frames")
    print("outputs:", out_dir)


if __name__ == "__main__":
    main()
