"""Read the two fixed cameras by presentation time. Cache only the pilot window."""
import json
import os
from pathlib import Path

import av
import cv2
import numpy as np

from .detection import Detector

ROOT = Path(__file__).resolve().parents[1]
BALL_PATH = ROOT / 'models' / 'ball_v2.pt'
OUTPUT = ROOT / 'output_videos' / 'CiftKamera_V2'
CACHE = OUTPUT / 'cache'
START, END, FPS, STEP = 270, 330, 25, 4
# V3 separates the V4 player boxes from the Ball V2 detections.
VERSION = 3


def read_image(cam, index, cache=CACHE):
    path = cache / str(cam) / f'{index}.jpg'
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)


def prepare(start=START, end=END, output=OUTPUT):
    os.environ['YOLO_OFFLINE'] = 'true'
    from ultralytics.utils import ONLINE
    if ONLINE:
        raise RuntimeError("Çevrimdışı mod gerekli")
    cv2.setNumThreads(2)
    weights = ROOT / 'models' / 'PitchVision_V4.pt'
    detector = None
    for cam in (1, 2):
        path = ROOT / 'input_videos' / f'full_match_cam{cam}.mp4'
        if not path.exists():
            path = Path.home() / 'Downloads' / f'full_match_cam{cam}.mp4'
        folder = output / 'cache' / str(cam)
        folder.mkdir(exist_ok=True, parents=True)
        meta = folder / 'index.json'
        key = [path.stat().st_mtime_ns, weights.stat().st_mtime_ns,
               BALL_PATH.stat().st_mtime_ns, start, end, FPS, STEP, VERSION]
        if meta.exists() and json.loads(meta.read_text())['key'] == key:
            continue
        if detector is None:
            detector = Detector(weights, 1280, None, ball_path=BALL_PATH)
            if detector.names != {0: 'ball', 1: 'player'}:
                raise ValueError(detector.names)
        meta.unlink(missing_ok=True)
        samples, pts = {}, []
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            if (stream.width, stream.height) != (3840, 2160):
                raise ValueError("Kamera profili için görüntü boyutu uygun değil")
            stream.thread_count = 4
            video.seek((start-3)*1000000)
            target = start-2
            for frame in video.decode(stream):
                if frame.time < start-2.04:
                    continue
                if frame.time > end+2.1:
                    break
                idx = len(pts)
                pts.append(frame.time)
                image = frame.reformat(width=1280, height=720, format='bgr24').to_ndarray()
                (folder / f'{idx}.jpg').write_bytes(cv2.imencode('.jpg', image, [1,94])[1].tobytes())
                if frame.time >= target-.019:
                    boxes = detector(frame.to_ndarray(format='bgr24'), small=image)
                    boxes[:, :4] /= 3   # dual.py 1280x720 koordinatlarıyla çalışır
                    samples[idx] = boxes.round(4).tolist()
                    target += STEP / FPS
                if idx % 50 == 0:
                    print(f'Kamera {cam}   {frame.time:.2f} s   {len(samples)}', flush=True)
        if not pts or pts[0] > start-1 or pts[-1] < end+1:
            raise ValueError("Klip eksik")
        meta.write_text(json.dumps(dict(key=key, pts=pts, samples=samples)))


if __name__ == '__main__':
    prepare()
