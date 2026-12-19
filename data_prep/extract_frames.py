"""Sample frames from hali saha match videos for dataset hali_saha_v1.

Frames are spread evenly over each video, with the per-video quota proportional
to duration (plus a minimum floor so short videos still contribute). Candidate
frames are dropped when they are:
  - near-duplicates of the previously kept frame (small mean abs diff), or
  - not pitch views (too little green turf: scoreboard/close-up/replay graphics,
    black or transition frames).

Output: dataset/hali_saha_v1/images/<video_tag>_f<frame>.jpg

Usage (from project root):
    .venv\\Scripts\\python.exe scripts\\extract_frames.py
    .venv\\Scripts\\python.exe scripts\\extract_frames.py --total 400 --min-per-video 40
"""
import argparse
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (file in input_videos/, ASCII tag used in output file names)
DEFAULT_VIDEOS = [
    ("mac1.mp4", "mac1"),
    ("mac2.mp4", "mac2"),
    ("gol-2 .saha-06.Aralık.2026-21.00.01-23911040.mp4", "saha2_clip"),
]


def imwrite_unicode(path, img, quality=95):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        buf.tofile(path)
    return ok


def small_gray(frame):
    return cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY).astype(np.float32)


def green_fraction(frame):
    hsv = cv2.cvtColor(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA),
                       cv2.COLOR_BGR2HSV)
    # turf green incl. dim night lighting
    mask = cv2.inRange(hsv, (30, 40, 35), (90, 255, 255))
    return float(mask.mean()) / 255.0


def allocate(durations, total, floor):
    tot = sum(durations)
    q = [max(floor, int(round(total * d / tot))) for d in durations]
    # trim the largest quotas until the total fits
    while sum(q) > total:
        i = int(np.argmax(q))
        q[i] -= 1
    return q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total", type=int, default=400)
    ap.add_argument("--min-per-video", type=int, default=40)
    ap.add_argument("--oversample", type=float, default=3.0,
                    help="candidates per wanted frame before filtering")
    ap.add_argument("--dup-thresh", type=float, default=3.0,
                    help="mean abs gray diff (0-255) below which a frame is a near-duplicate")
    ap.add_argument("--min-green", type=float, default=0.25,
                    help="minimum turf-green pixel fraction for a pitch view")
    ap.add_argument("--out", default=os.path.join(ROOT, "dataset", "hali_saha_v1", "images"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    videos = []
    for fname, tag in DEFAULT_VIDEOS:
        path = os.path.join(ROOT, "input_videos", fname)
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        if n <= 0:
            print(f"SKIP {fname}: cannot open / no frames")
            continue
        videos.append((path, tag, n, fps))

    quotas = allocate([n / fps for _, _, n, fps in videos], args.total, args.min_per_video)
    grand = 0
    for (path, tag, n, fps), quota in zip(videos, quotas):
        cap = cv2.VideoCapture(path)
        n_cand = int(quota * args.oversample)
        # skip first/last 1% (intro/outro graphics)
        cand_idx = np.linspace(int(n * 0.01), int(n * 0.99) - 1, n_cand).astype(int)
        survivors = []  # (idx, frame)
        prev = None
        drop_dup = drop_green = drop_read = 0
        for idx in cand_idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                drop_read += 1
                continue
            if green_fraction(frame) < args.min_green:
                drop_green += 1
                continue
            g = small_gray(frame)
            if prev is not None and float(np.abs(g - prev).mean()) < args.dup_thresh:
                drop_dup += 1
                continue
            prev = g
            survivors.append((int(idx), frame))
        cap.release()

        # pick `quota` evenly spaced among survivors
        if len(survivors) > quota:
            keep = np.linspace(0, len(survivors) - 1, quota).round().astype(int)
            survivors = [survivors[i] for i in keep]
        for idx, frame in survivors:
            imwrite_unicode(os.path.join(args.out, f"{tag}_f{idx:06d}.jpg"), frame)
        grand += len(survivors)
        print(f"{tag}: quota={quota} candidates={n_cand} kept={len(survivors)} "
              f"dropped(non-pitch={drop_green}, near-dup={drop_dup}, unreadable={drop_read})")
    print(f"total frames written: {grand} -> {args.out}")


if __name__ == "__main__":
    main()
