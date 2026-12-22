"""Short-range verification for a light ball in the fixed wide-angle cameras."""
from functools import lru_cache
from math import hypot
import cv2
import numpy as np
from .tracking import Ball


@lru_cache(maxsize=24)
def disk(radius):
    axis = np.arange(-2*radius,2*radius+1)
    d2 = axis[:,None]**2 + axis[None,:]**2
    kernel = np.float32(d2 <= radius**2)
    return cv2.GaussianBlur(kernel,(3,3),.7)


def white_center(frame, xy, radius):
    x,y = np.rint(xy).astype(int)
    r = max(2, round(.50*radius))
    area = frame[max(0,y-r):y+r+1,max(0,x-r):x+r+1]
    if not area.size:
        return False
    rgb = area.mean((0,1))
    return rgb.min() >= 155 and np.ptp(rgb) < 40


class LocalBall:
    """Learn whether to use the bright-ball cue from confident detections.
    Never assign a touch from a visual recovery or extend it indefinitely.
    """
    def __init__(self, fps, width):
        self.width, self.fps = width, fps
        self.last_model = -100000
        self.light = 0
        self.anchor = None
        self.scale = width/3840.

    def radius(self,y):
        return self.scale*6 + y*.009

    def observe(self, frame, n, ball):
        if ball is not None:
            self.anchor = (n,np.asarray(ball.xy))
        if ball is None or ball.inferred:
            return
        if ball.score >= .50:
            white = white_center(frame,ball.xy,self.radius(ball.xy[1]))
            self.light = min(8,max(0,self.light + (1 if white else -2)))
        if ball.score >= .38:
            self.last_model = n

    def candidates(self, frame, n, tracker, balls, outside, rescan=None):
        if self.light < 3:
            return balls
        gap = n-tracker.ball_index
        recent = tracker.ball is not None and 0 < gap <= tracker.lookahead
        radius = self.radius(tracker.ball.xy[1]) if recent else 0
        if recent:
            old = np.asarray(tracker.ball.xy)
            pred = old + tracker.ball_speed*min(gap,3)
            step = max(self.width*.24/self.fps, np.linalg.norm(tracker.ball_speed)*1.25)
            bound = radius*1.7 + step*gap
        good = []
        for b in balls:
            if b.score >= .50:
                good.append(b)
                continue
            if not white_center(frame,b.xy,self.radius(b.xy[1])):
                continue
            if not recent:
                continue
            if np.linalg.norm(pred-b.xy) <= bound and (b.score >= .28 or
                    (n-self.last_model <= self.fps*.36 and np.linalg.norm(pred-b.xy) < .70*bound)):
                good.append(b)
        if not recent and self.anchor is not None:
            age = n-self.anchor[0]
            if age <= self.fps*.95:
                pred = self.anchor[1]
                radius = self.radius(pred[1])
                step = self.width*.24/self.fps
                bound = min(self.width*.093,step*age)
        if n-self.last_model > self.fps*1.65 or radius < 7:
            return good
        if any(np.linalg.norm(pred-b.xy)<bound and b.score>=.36 for b in good):
            return good
        if outside and any(np.linalg.norm(pred-b.xy)<bound for b in outside):
            return good
        # The fixed tiles cover the far strip only. Ask the same model about a
        # close-up when the track enters the near area and loses support.
        if rescan is not None and pred[1] > .38*frame.shape[0]:
            local = []
            for b in rescan(frame,pred):
                if np.linalg.norm(pred-b.xy) > bound or not white_center(frame,b.xy,self.radius(b.xy[1])):
                    continue
                if tracker.pitch and not tracker.pitch.contains((b.xy[0],b.xy[1]+self.radius(b.xy[1]))):
                    continue
                if b.score >= (.40 if recent else .60):
                    local.append(b)
            if local:
                return good+local
        # Look only around the predicted location. Local contrast rejects field
        # lines and the long, flat tips of shoes even when they are white.
        reach = round(bound+2*radius) if not recent else min(int(8*radius + step*min(gap,3)),round(self.width*.072))
        x,y = np.rint(pred).astype(int)
        l,t = max(0,x-reach),max(0,y-reach)
        roi = frame[t:y+reach,l:x+reach]
        if min(roi.shape[:2]) < 6*radius or y+reach<=0 or x+reach<=0:
            return good
        small = cv2.resize(roi,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small,cv2.COLOR_BGR2GRAY).astype(np.float32)
        best = None
        for r in sorted(set(round(radius*s) for s in (.42,.53))):
            mask = disk(r)
            scores = cv2.matchTemplate(gray,mask,cv2.TM_CCOEFF_NORMED)
            for _ in range(4):
                _,score,_,(u,v) = cv2.minMaxLoc(scores)
                if score < (.67 if not recent else .55):
                    break
                cv2.circle(scores,(u,v),r,0,-1)
                xy = (l+2*(u+2*r)+.5,t+2*(v+2*r)+.5)
                dist = hypot(xy[0]-pred[0],xy[1]-pred[1])
                if dist > bound or not white_center(frame,xy,r*2):
                    continue
                if tracker.pitch and not tracker.pitch.contains((xy[0],xy[1]+2*r)):
                    continue
                merit = score-.22*dist/bound
                if merit > (.57 if not recent else .46) and (not best or merit > best[0]):
                    best = (merit,xy)
        if best:
            xy = best[1]
            if not any(hypot(b.xy[0]-xy[0],b.xy[1]-xy[1])<radius for b in good):
                good.append(Ball(xy,.32,True))
        return good
