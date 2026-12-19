"""Estimate ground motion only when metric field dimensions have been provided."""
import numpy as np


class Motion:
    def __init__(self, fps, dimensions):
        self.fps = fps
        self.dimensions = np.asarray(dimensions)
        self.last = None
        self.distance = 0.
        self.speed = None
        self.samples = 0

    def add(self, index, point):
        pos = np.asarray(point)*self.dimensions
        if self.last is not None:
            prev, start = self.last
            dt = (index-prev)/self.fps
            if dt < .4:
                return
            distance = float(np.linalg.norm(pos-start))
            if dt <= .65 and distance <= 11*dt:
                distance = 0 if distance < .18 else distance
                self.distance += distance
                self.speed = distance / dt * 3.6
                self.samples += 1
            else:
                self.speed = None
        self.last = index, pos
