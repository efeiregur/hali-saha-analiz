"""Player identity association and a bounded look-ahead for short occlusions."""
from collections import deque
from dataclasses import dataclass, field
from math import hypot

import numpy as np
from scipy.optimize import linear_sum_assignment


def foot(box):
    return np.array([(box[0]+box[2])/2, box[3]])


def iou(a, b):
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    intersection = max(dx, 0)*max(dy, 0)
    return intersection / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection)


@dataclass
class Person:
    box: np.ndarray
    confidence: float
    color: np.ndarray
    bib: float | None


@dataclass
class Identity:
    number: int
    person: Person
    last: int
    hits: int = 1
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))

    bib_vote: float = 0.
    weight: float = 0.
    reliable: int = 0
    strong_bibs: int = 0

    def __post_init__(self):
        self.vote(self.person)

    def vote(self, detection):
        if detection.bib is None:
            return
        # Count only measured shirts. A single close-up or a weak recovery
        # shouldn't decide the team for the entire sequence.
        height = detection.box[3]-detection.box[1]
        weight = detection.confidence**2 * min(1., height/75)
        self.bib_vote += weight * np.clip((detection.bib-.28)/.23, -1., 1.)
        self.weight += weight
        if detection.confidence >= .46:
            self.reliable += 1
            self.strong_bibs += int(detection.bib >= .40)

    @property
    def team(self):
        if not self.weight:
            return 0
        # An open vest can disappear when a player turns round. Require
        # repeated strong positive observations to override a weak majority.
        intermittent = (self.strong_bibs >= 8 and 4*self.strong_bibs >= self.reliable
                        and self.bib_vote > -.45*self.weight)
        return 1 if self.bib_vote > 0 or intermittent else 2

    def predict(self, n):
        return self.person.box + np.tile(self.velocity * min(n-self.last, 10), 2)

    def update(self, n, detection):
        old = self.person
        motion = (foot(detection.box)-foot(old.box))/(n-self.last)
        self.velocity = .6*self.velocity + .4*motion
        alpha = min(.95, .72+.05*(n-self.last-1))
        box = alpha*detection.box + (1-alpha)*self.predict(n)
        rate = max(.04, 1/(self.hits+1))
        bib = None if old.bib is None else (1-rate)*old.bib + rate*detection.bib
        self.person = Person(box, detection.confidence, .87*old.color+.13*detection.color, bib)
        self.vote(detection)
        self.last, self.hits = n, self.hits+1


@dataclass(frozen=True)
class Label:
    number: int
    team: int
    keeper: bool = False


@dataclass
class Observation:
    identity: Identity | Label
    box: np.ndarray
    inferred: bool = False
    ground: tuple | None = None


@dataclass
class Ball:
    xy: tuple
    score: float
    inferred: bool = False
    ground: tuple | None = None


@dataclass
class Scene:
    index: int
    players: dict
    ball: Ball | None
    outside: tuple | None = None


def duplicate(a, b):
    height = min(a[3]-a[1], b[3]-b[1])
    dx, dy = abs(foot(a)-foot(b))
    return (iou(a,b) > .48 or (dx < .145*height and dy < .105*height)
            or (dx < .21*height and dy < .055*height and iou(a,b) > .34))


class Tracker:
    """Associate strong detections first. Weak boxes can recover but never start IDs."""
    def __init__(self, fps, width, threshold=.46, pitch=None, ball_start=.14):
        self.pitch = pitch if pitch and pitch.enabled else None
        self.ball_start = ball_start
        self.fps = fps
        self.width = width
        self.threshold = threshold
        self.active = {}
        self.next_id = 1
        self.pending = deque()
        self.lookahead = max(3, round(fps*.24))
        self.max_age = max(5, round(fps*1.1))
        self.ball = None
        self.ball_index = -1000
        self.ball_speed = np.zeros(2)
        self.challenger = None
        self.edge = deque(maxlen=self.lookahead)

    def match(self, n, identities, detections):
        if not identities or not detections:
            return [], identities, detections
        cost = np.full((len(identities), len(detections)), 10.)
        ground = [self.pitch.project(foot(d.box)) for d in detections] if self.pitch else []
        for i, track in enumerate(identities):
            old = track.person
            prediction = track.predict(n)
            height = prediction[3]-prediction[1]
            gap = (n-track.last-1) / self.fps
            origin = self.pitch.project(foot(old.box)) if self.pitch else None
            for j, det in enumerate(detections):
                ratio = (det.box[3]-det.box[1])/height
                if not .48 < ratio < 2.05:
                    continue
                dx, dy = foot(prediction)-foot(det.box)
                d = hypot(dx, dy)/height
                if d > .55+min(gap*2.7, 1.3):
                    continue
                color = np.linalg.norm(old.color-det.color) / 250
                bib = 0 if old.bib is None else abs(det.bib-old.bib)
                # Perspective can make two distant players look adjacent in
                # camera pixels. Check ground displacement after an occlusion.
                travel = 0.
                if origin is not None and ground[j] is not None:
                    u,v = ground[j]
                    travel = hypot(.65*(origin[0]-u), origin[1]-v)
                    if gap:
                        if travel > .052 + .2*(gap+1/self.fps):
                            continue
                    else:
                        # A strong but much shorter box above the predicted
                        # player can be a different person standing behind him.
                        if travel > .10 + .2/self.fps and ratio < .78 and det.box[1] < prediction[1]-.08*height:
                            continue
                        travel = 0.
                cost[i,j] = (.61*d + .32*(1-iou(prediction, det.box)) + .35*color
                             + .18*bib + .1*abs(1-ratio) + .09*gap + .9*travel)
        # A private dummy column lets each track reject an implausible assignment.
        limit = .91
        rows, cols = linear_sum_assignment(np.c_[cost, np.full((len(identities), len(identities)), limit)])
        used_i, used_j, pairs = set(), set(), []
        for i,j in zip(rows, cols):
            if j < len(detections) and cost[i,j] < limit:
                used_i.add(i)
                used_j.add(j)
                pairs.append((identities[i], detections[j]))
        return (pairs, [v for i,v in enumerate(identities) if i not in used_i],
                [v for j,v in enumerate(detections) if j not in used_j])

    def players(self, n, detections):
        self.active = {k:t for k,t in self.active.items() if n-t.last <= self.max_age}
        strong = [d for d in detections if d.confidence>=self.threshold]
        weak = [d for d in detections if d.confidence<self.threshold]
        first, missing, new = self.match(n, list(self.active.values()), strong)
        second, _, _ = self.match(n, [t for t in missing if n-t.last<=self.lookahead], weak)
        current = {}
        for track, detection in first+second:
            last, before = track.last, track.person.box
            track.update(n, detection)
            if 1 < n-last <= self.lookahead:
                for scene in reversed(self.pending):
                    if scene.index <= last:
                        break
                    t = (scene.index-last)/(n-last)
                    scene.players[track.number] = Observation(track, before*(1-t)+track.person.box*t, True)
            current[track.number] = Observation(track, track.person.box)
        for det in sorted(new, key=lambda p: p.box[0]):
            if any(duplicate(det.box, o.box) for o in current.values()):
                continue
            key = self.next_id
            self.next_id += 1
            self.active[key] = Identity(key, det, n)
            current[key] = Observation(self.active[key], det.box)
        return current

    def select_ball(self, n, balls):
        previous, self.challenger = self.challenger, None
        if not balls:
            return None
        gap = n-self.ball_index
        if self.ball is None or gap > self.lookahead:
            best = max(balls, key=lambda b:b.score)
            if best.score < self.ball_start:
                return None
            self.ball_speed[:] = 0
        else:
            start = np.asarray(self.ball.xy)
            predicted = start+self.ball_speed*gap
            gate = self.width * (.009 + .76*gap/self.fps)
            nearby = [b for b in balls if np.linalg.norm(b.xy-start) < gate]
            if gap > 1:
                # A weak new spot must agree with velocity before we fill a gap.
                uncertainty = self.width*(.008+.29*gap/self.fps)
                nearby = [b for b in nearby if b.score >= .32 or
                          np.linalg.norm(np.subtract(b.xy,predicted)) < uncertainty]
            # A chain of weak shoe detections can otherwise renew the gate forever.
            # Require two adjacent, mutually consistent observations before switching.
            candidate = max(balls, key=lambda b:b.score)
            local = max((b.score for b in nearby), default=0.)
            if (local < .50 and candidate.score >= .50 and candidate.score >= local + .20 and
                    np.linalg.norm(candidate.xy-start) >= gate):
                self.challenger = (n, candidate)
                if (previous and previous[0] == n-1 and
                        np.linalg.norm(np.subtract(previous[1].xy, candidate.xy)) <
                        self.width * (.009 + .76/self.fps)):
                    if self.pending and self.pending[-1].index == n-1:
                        self.pending[-1].ball = previous[1]
                        self.pending[-1].outside = None
                    self.ball_speed = np.subtract(candidate.xy, previous[1].xy)
                    self.ball, self.ball_index = candidate, n
                    self.challenger = None
                    return candidate
            if not nearby:
                return None
            best = max(nearby, key=lambda b:b.score-.6*np.linalg.norm(predicted-b.xy)/gate)
            displacement = np.asarray(best.xy)-start
            self.ball_speed = .35*self.ball_speed + .65*displacement/gap
            for scene in reversed(self.pending):
                if scene.index<=self.ball_index:
                    break
                point = start + displacement*((scene.index-self.ball_index)/gap)
                scene.ball = Ball(tuple(point), 0, True)
        self.ball, self.ball_index = best, n
        return best

    def moving_outside(self, n, outside):
        """Show only a short, moving sequence near the line, never a parked spare."""
        if not outside:
            self.edge.clear()
            return None
        b = max(outside, key=lambda b:b.score)
        if self.edge:
            last, prev = self.edge[-1]
            if last != n-1 or np.linalg.norm(np.subtract(prev.xy,b.xy)) > self.width*.65/self.fps:
                self.edge.clear()
        self.edge.append((n,b))
        if (len(self.edge) >= 3 and max(x.score for _,x in self.edge) >= .55 and
                np.linalg.norm(np.subtract(b.xy,self.edge[0][1].xy)) > self.width*.003):
            return b.xy
        return None

    def push(self, n, detections, balls, *, outside=()):
        edge = self.moving_outside(n, outside)
        if edge is not None and not any(b.score >= .50 for b in balls) and (
                self.ball is None or n-self.ball_index > self.lookahead):
            # Do not start a weak, unrelated track while the ball is crossing the line.
            balls = []
        ball = self.select_ball(n, balls)
        if edge is not None and ball is None:
            # No interpolation of the in-play trajectory across an exit.
            self.ball = self.challenger = None
        self.pending.append(Scene(n, self.players(n, detections), ball, edge if ball is None else None))
        if len(self.pending)>self.lookahead:
            return self.pop()
        return None

    def pop(self):
        scene = self.pending.popleft()
        visible = {}
        # A gap fill must not add a second badge on top of an observed player.
        for i, obs in sorted(scene.players.items(), key=lambda item: (item[1].inferred, -item[1].identity.hits)):
            if obs.identity.hits >= 3 and not any(duplicate(obs.box, p.box) for p in visible.values()):
                visible[i] = obs
        scene.players = visible
        if scene.ball and not scene.ball.inferred:
            # Suppress weak isolated spots. Never extend a lost ball indefinitely.
            if not any(f.ball for f in list(self.pending)[:3]) and scene.ball.score < .28:
                scene.ball = None
        return scene
