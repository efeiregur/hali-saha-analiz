"""Shirt appearance and bib classification for small-sided matches."""
import cv2
import numpy as np

# Hue on OpenCV's 0..179 scale, then minimum saturation and brightness.
BIBS = {"yellow": (19, 44, 65, 140), "orange": (2, 30, 52, 133),
        "red": (167, 8, 80, 78), "blue": (82, 110, 48, 113),
        "green": (38, 83, 65, 152)}


class TeamAssigner:
    def __init__(self, bib):
        self.bib = bib
        self.thresholds = BIBS[bib] if bib else None

    def sample(self, frame, box):
        x, y, right, bottom = box
        w, h = right-x, bottom-y
        torso = frame[int(y+.19*h):int(y+.48*h), int(x+.26*w):int(x+.74*w)]
        color = np.mean(torso, axis=(0, 1))
        if self.thresholds is None:
            return color, None
        lo, hi, sat, value = self.thresholds
        if self.bib == "yellow":
            # Include the shirt around a yellow back number. Dim yellow-green
            # grass at the shoulder should contribute less than a bright bib.
            torso = frame[int(y+.17*h):int(y+.55*h), int(x+.17*w):int(x+.83*w)]
        hue, s, v = cv2.split(cv2.cvtColor(torso, cv2.COLOR_BGR2HSV))
        match = (hue >= lo) & (hue <= hi) if lo < hi else (hue >= lo) | (hue <= hi)
        pixels = match & (s >= sat) & (v >= value)
        if self.bib == "yellow":
            brightness = np.clip((v.astype(float)-125)/65, .20, 1.)
            return color, float(np.mean(pixels * brightness))
        return color, float(np.mean(pixels))
