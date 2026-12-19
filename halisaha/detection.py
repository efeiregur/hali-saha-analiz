"""Translate detector class *names*, not class IDs, into tracking inputs."""
import numpy as np

from .tracking import Ball, Person, foot, duplicate


def extract(frame, boxes, names, pitch, teams, ball_conf=.09):
    people, balls = [], []
    height, width = frame.shape[:2]
    for row in sorted(boxes, key=lambda b: -b[4]):
        name = names[int(row[5])].lower()
        confidence = float(row[4])
        box = np.clip(np.asarray(row[:4], float), 0, [width,height,width,height])
        x,y,right,bottom = box
        if right<=x or bottom<=y:
            continue
        if name == "ball" and confidence >= ball_conf:
            xy = ((x+right)/2, (y+bottom)/2)
            # Thin, low-score spots (leaves and paint) can trap the tracker for seconds.
            aspect = min(right-x,bottom-y)/max(right-x,bottom-y)
            if aspect < (.64 if confidence < .23 else .39):
                continue
            if pitch.enabled and confidence < .23 and min(right-x,bottom-y) < width*.013*(y/height)**2:
                continue
            if pitch.contains(xy) and max(right-x,bottom-y) < width*.07:
                balls.append(Ball(xy, confidence))
        elif name in {"player", "goalkeeper", "person"} and confidence>=.12:
            if right-x<4 or bottom-y<9 or not pitch.contains(foot(box), .075*(bottom-y)):
                continue
            if any(duplicate(box, p.box) for p in people):
                continue
            color, bib = teams.sample(frame, box)
            people.append(Person(box, confidence, color, bib))
    return people, balls


class Detector:
    def __init__(self, path, imgsz, device):
        import torch
        from ultralytics import YOLO
        if not path.is_file():
            raise FileNotFoundError(f"Model bulunamadı: {path}")
        if device == 'cpu' or (not device and not torch.cuda.is_available()):
            torch.set_num_threads(min(5, torch.get_num_threads()))
        self.model = YOLO(str(path))
        self.names = self.model.names
        if not set(n.lower() for n in self.names.values()) & {"player", "person"}:
            raise ValueError(f"Oyuncu sınıfı yok: {self.names}")
        self.imgsz, self.device = imgsz, device

    def __call__(self, frame):
        result = self.model.predict(frame, imgsz=self.imgsz, conf=.06,
                                    device=self.device, verbose=False)[0]
        return result.boxes.data.cpu().numpy()
