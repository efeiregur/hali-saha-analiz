"""Translate detector class *names*, not class IDs, into tracking inputs."""
import numpy as np

from .tracking import Ball, Person, foot, duplicate


def extract(frame, boxes, names, pitch, teams, ball_conf=.09, *, outside=None):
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
            # Test ground contact before a spare ball can lock the tracker.
            # Keep the centre for the on-screen marker and motion tracking.
            diameter = max(right-x,bottom-y)
            if diameter >= width*.07:
                continue
            contact = (xy[0], bottom)
            if pitch.contains(contact):
                balls.append(Ball(xy, confidence))
            elif (outside is not None and confidence >= .35 and
                  pitch.contains(contact, min(3*diameter, width*.04))):
                # Display-only evidence. Never pass this list to in-play tracking.
                outside.append(Ball(xy, confidence))
        elif name in {"player", "goalkeeper", "person"} and confidence>=.12:
            if right-x<4 or bottom-y<9 or not pitch.contains(foot(box), .075*(bottom-y)):
                continue
            if any(duplicate(box, p.box) for p in people):
                continue
            color, bib = teams.sample(frame, box)
            people.append(Person(box, confidence, color, bib))
    return people, balls


class Detector:
    def __init__(self, path, imgsz, device, ball_path=None):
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
        self.ball_model = None
        if ball_path is not None:
            if not ball_path.is_file():
                raise FileNotFoundError(f"Top modeli bulunamadı: {ball_path}")
            self.ball_model = YOLO(str(ball_path))
            if self.ball_model.names != {0: "ball"}:
                raise ValueError(f"Tek sınıflı ball modeli bekleniyor: {self.ball_model.names}")
            self.names = dict(self.names)
            self.ball_id = next((i for i,n in self.names.items() if n.lower()=="ball"),
                                max(self.names)+1)
            self.names[self.ball_id] = "ball"
            self.has_ball = self.ball_id in self.model.names
            self.people_ids = [i for i,n in self.names.items()
                               if n.lower() in {"player","person","goalkeeper"}]

    def rescan(self, frame, center):
        """Check one native-scale square, returning source-frame coordinates."""
        height, width = frame.shape[:2]
        side = min(768, height, width)
        x,y = (int(np.clip(round(c)-side//2,0,s-side)) for c,s in zip(center,(width,height)))
        crop = frame[y:y+side,x:x+side]
        result = self.ball_model.predict(crop,imgsz=side,conf=.40,device=self.device,verbose=False)[0]
        for x1,y1,x2,y2,score,cls in result.boxes.data.cpu().numpy():
            w,h = x2-x1,y2-y1
            if cls != 0 or min(w,h)<.66*max(w,h) or min(x1,y1,side-x2,side-y2)<2:
                continue
            xy = float(x+(x1+x2)*.5),float(y+(y1+y2)*.5)
            diameter = width*.003125 + .018*xy[1]
            if .57*diameter <= max(w,h) <= 1.65*diameter:
                yield Ball(xy,float(score))

    def __call__(self, frame, *, small=None):
        """Return original-frame pixels even when a pre-scaled player frame is supplied."""
        player_frame = frame if small is None else small
        result = self.model.predict(player_frame, imgsz=self.imgsz, conf=.06,
                                    device=self.device, verbose=False)[0]
        boxes = result.boxes.data.cpu().numpy()
        if small is not None:
            boxes = boxes.copy()
            boxes[:, :4] *= [frame.shape[1]/small.shape[1], frame.shape[0]/small.shape[0]]*2
        if self.ball_model is None:
            return boxes
        from .ball_tiles import T, detect_tiles
        people = boxes[np.isin(boxes[:, 5], self.people_ids)]
        if frame.shape[:2] == (2160,3840):
            balls = detect_tiles(self.ball_model, frame, conf=.09, small=small, device=self.device)
        else:
            pred = self.ball_model.predict(frame, imgsz=T, conf=.09,
                                           device=self.device, verbose=False)[0]
            balls = pred.boxes.data.cpu().numpy().copy()
        balls = balls[balls[:, 5] == 0]
        balls[:, 5] = self.ball_id
        # At ordinary resolution V4 can see a moving ball that V2 misses.
        # Keep only strong fallback observations, never two copies of one ball.
        if self.has_ball and frame.shape[:2] != (2160,3840) and not np.any(balls[:,4] >= .20):
            fallback = boxes[(boxes[:,5] == self.ball_id) & (boxes[:,4] >= .40)]
            if len(fallback):
                balls = fallback
        return np.concatenate((people, balls))
