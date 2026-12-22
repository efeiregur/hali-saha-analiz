"""Resolve shirt votes and filter ground trajectories without buffering video."""
from collections import defaultdict
from itertools import islice
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, minimum_filter1d

from .tracking import Ball, Label, Observation, Scene, foot


class MatchLog:
    """Only numeric measurements go to the temporary file. No model replay."""

    def __init__(self, stream):
        self.stream = stream
        self.labels = {}

    def record(self, scene):
        people = []
        for key, obs in scene.players.items():
            self.labels[key] = Label(key, obs.identity.team)
            people.append((key, obs.box.tolist(), obs.inferred))
        b = scene.ball
        ball = (b.xy, b.score, b.inferred) if b else None
        self.stream.write(json.dumps((scene.index, people, ball, scene.outside)) + "\n")

    def scenes(self):
        self.stream.seek(0)
        for line in self.stream:
            index, people, ball, outside = json.loads(line)
            players = {key: Observation(self.labels[key], np.asarray(box), inferred)
                       for key, box, inferred in people}
            yield Scene(index, players, Ball(*ball) if ball else None, tuple(outside) if outside else None)


def smooth(points, fps, ball=False):
    """Symmetric time windows preserve timing and constant-velocity runs."""
    radius = round(.08*fps)
    data = np.asarray(points, dtype=float)
    if len(data) < 3 and ball:
        return data
    if not ball and radius:
        data = median_filter(data, size=(2*radius+1, 1), mode="reflect")
    # The ball can change direction much faster than a player.
    sigma = (.035 if ball else .115)*fps
    return gaussian_filter1d(data, sigma, axis=0, mode="reflect", truncate=3.)


def correct_occluded_feet(segment, pitch, fps):
    """Guard against a box including a nearer player's legs.

    Only use a shorter reference height with a stable run of observations
    at the same head position. Leave camera measurements untouched.
    """
    points = np.asarray([item[2] for item in segment])
    span = round(.6*fps)
    support = max(3, round(.13*fps))
    if len(points) < support:
        return points
    boxes = np.array([obs.box for _,obs,_ in segment])
    heads = np.column_stack(((boxes[:,0]+boxes[:,2])*.5, boxes[:,1]))
    heights = boxes[:,3]-boxes[:,1]
    measured = np.array([not obs.inferred for _,obs,_ in segment])
    shortlist = minimum_filter1d(heights, 2*span+1, mode="nearest") < .76*heights
    for i in np.flatnonzero(shortlist):
        h = heights[i]
        near = slice(max(0,i-span), i+span+1)
        smaller = heights[near] < .76*h
        if np.count_nonzero(smaller) < support:
            continue
        dist = np.linalg.norm(heads[near]-heads[i],axis=1)
        valid = smaller & measured[near] & (dist < .16*h)
        if np.count_nonzero(valid) < support:
            continue
        reference = heights[near][valid]
        typical = np.median(reference)
        if np.ptp(reference) > .20*typical:
            continue
        adjusted = pitch.project(heads[i]+[0,typical])
        if adjusted is not None and np.linalg.norm(points[i]-adjusted) > .065:
            points[i] = adjusted
    return points


def project_window(window, pitch, fps, first, last):
    tracks = defaultdict(list)
    for scene in window:
        for key, obs in scene.players.items():
            point = pitch.project(foot(obs.box))
            if point is not None:
                tracks[key].append((scene.index, obs, point))
        if scene.ball:
            point = pitch.project(scene.ball.xy)
            if point is not None:
                tracks[None].append((scene.index, scene.ball, point))
    for key, track in tracks.items():
        start = 0
        for end in range(1, len(track)+1):
            if end < len(track) and track[end][0] == track[end-1][0]+1:
                # A confirmed switch can jump across the image in a single frame.
                if key is not None or np.linalg.norm(np.subtract(
                        track[end][1].xy, track[end-1][1].xy)) < pitch.width*(.009+.76/fps):
                    continue
            # Never bridge missing data or connect two different identities.
            segment = track[start:end]
            points = ([item[2] for item in segment] if key is None
                      else correct_occluded_feet(segment, pitch, fps))
            path = smooth(points, fps, ball=key is None)
            for (index, sample, _), point in zip(segment, path):
                if first <= index <= last:
                    sample.ground = tuple(point)
            start = end


def stabilized(scenes, pitch, fps):
    if not pitch.enabled:
        yield from scenes
        return
    # Reproject from original boxes in overlapping chunks. Context exceeds
    # occlusion, median and Gaussian radii on both sides of every seam.
    scenes = iter(scenes)
    pad = round(.6*fps) + round(.08*fps) + round(3*.115*fps) + 1
    block = max(64, round(4*fps))
    prior, future = [], []
    while True:
        batch = future + list(islice(scenes, block+pad-len(future)))
        if not batch:
            return
        current, future = batch[:block], batch[block:]
        project_window(prior+batch, pitch, fps, current[0].index, current[-1].index)
        yield from current
        prior = current[-pad:]
