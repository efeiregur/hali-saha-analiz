"""Fixed 7-a-side lineups, inferred once per clip from a fixed camera."""
from collections import deque
from mmap import mmap

import numpy as np
from scipy.optimize import linear_sum_assignment

from .tracking import Label, Observation, duplicate, foot

SIZE = 7
PLAYERS = 2 * SIZE
# Fixed-size disk rows allow reverse tracking without keeping a match in RAM.
# xyxy, confidence, bib, shirt BGR, shorts BGR, pitch uv, assigned slot (1-based), lower legs BGR
ROW = (PLAYERS + 4, 18)


def measurements(frame, people, pitch):
    rows = np.zeros(ROW, np.float32)
    for row, p in zip(rows, people):
        x, y, r, b = p.box
        w, h = r-x, b-y
        shorts = frame[int(y+.52*h):int(y+.71*h), int(x+.23*w):int(x+.77*w)]
        row[:4] = p.box
        row[4:6] = p.confidence, p.bib
        row[6:9] = p.color
        row[9:12] = shorts.mean(axis=(0, 1))
        legs = frame[int(y+.69*h):int(y+.86*h), int(x+.18*w):int(x+.82*w)]
        row[15:18] = legs.mean(axis=(0, 1))
        row[12:14] = pitch.project(foot(p.box)) or (-1, -1)
    return rows


def centers(rows):
    # Shoulders are less affected by a merged box or a running stride than feet.
    h = rows[:, 3] - rows[:, 1]
    return np.column_stack(((rows[:, 0]+rows[:, 2])*.5, rows[:, 1]+.32*h)), h


def reference(rows):
    # Prefer clear separation over a crowded frame with a stray extra box.
    good = rows[rows[:, 4] >= .46][:PLAYERS]
    if not len(good):
        return (0, 0.)
    xy, h = centers(good)
    dist = np.linalg.norm(xy[:, None]-xy, axis=2) / h[:, None]
    np.fill_diagonal(dist, np.inf)
    separation = np.minimum(1., dist.min(axis=1))
    return (len(good), float(np.mean(good[:, 4]+.25*separation) + .25*separation.min()))


class Lineup:
    """Track in both directions from the clearest view of the whole lineup."""

    def __init__(self, seed, fps):
        self.fps = fps
        self.last = seed.copy()
        self.appearance = seed[:, 5:12].copy()
        self.velocity = np.zeros((len(seed), 2))
        self.age = np.zeros(len(seed), int)

    def match(self, rows):
        self.age += 1
        candidates = rows[:np.count_nonzero(rows[:, 4])]
        if not len(candidates):
            return
        old, h = centers(self.last)
        xy, height = centers(candidates)
        dt = self.age[:, None]
        gap = (dt-1) / self.fps
        predicted = old + self.velocity * np.minimum(dt, .36*self.fps)*np.exp(-gap)
        scale = h[:, None] + np.minimum(gap, 1)*np.maximum(0, height-h[:, None])
        dist = np.linalg.norm(predicted[:, None]-xy, axis=2) / scale
        size = np.abs(np.log(height/h[:, None]))
        # Long-term colour resists a passing occluder, the last sample adapts
        # to turns, changing exposure and partial visibility.
        looks = .7*self.appearance + .3*self.last[:, 5:12]
        diff = np.abs(looks[:, None]-candidates[:, 5:12])
        shirt = np.linalg.norm(diff[:, :, 1:4], axis=2)/255
        shorts = np.linalg.norm(diff[:, :, 4:7], axis=2)/255
        cost = (dist/(.62+np.minimum(3.7*gap, 6)) + .36*size/(1+gap)
                + .54*shirt + .28*shorts + .35*diff[:, :, 0]
                + .23*(1-candidates[:, 4]) + np.minimum(.21, gap*.32))
        # Reject teleports after overlaps and allow missing observations.
        origin, dest = self.last[:, None, 12:14], candidates[:, 12:14]
        travel = np.linalg.norm((origin-dest)*[.65, 1.], axis=2)
        valid = (origin[:, :, 0] >= 0) & (dest[:, 0] >= 0)
        cost[:, candidates[:, 4] < .4] += np.minimum(gap*2, .7)
        cost[valid & (travel > .085 + .26*dt/self.fps)] = 10.
        cost[(size > .80+np.minimum(.9, gap*2)) | (dist > .50+np.minimum(4*gap, 7))] = 10.
        limit = 1.13
        slots, cols = linear_sum_assignment(np.c_[cost, np.full((len(old), len(old)), limit)])
        use = cols < len(candidates)
        slots, cols = slots[use], cols[use]
        if not len(slots):
            return
        rows[cols, 14] = slots+1
        delta = (xy[cols]-old[slots])/dt[slots]
        self.velocity[slots] = .65*self.velocity[slots] + .35*delta
        self.last[slots] = candidates[cols]
        rate = np.where(candidates[cols, 4:5] >= .5, .08, .01)
        self.appearance[slots] += rate*(candidates[cols, 5:12]-self.appearance[slots])
        self.age[slots] = 0


def repair_overlaps(tracks, fps, check):
    """When two players emerge from one box, compare both possible pairings.

    Use several seconds on either side, not one noisy return detection. The
    permutation maps raw slots to stable identities for all subsequent frames.
    """
    last = np.full(PLAYERS, -1, int)
    order = np.arange(PLAYERS)
    span = round(3*fps)
    support = max(3, round(.25*fps))

    def signature(segment, slot):
        samples = segment[:, slot]
        samples = samples[samples[:, 4] >= .46]
        if len(samples) >= support:
            return np.median(samples[:, [6, 7, 8, 9, 10, 11, 15, 16, 17]], axis=0)

    for n, frame in enumerate(tracks):
        check()
        frame[:] = frame[order]
        present = frame[:, 4] >= .46
        for i in np.flatnonzero(present & (last >= 0) & (n-last > .45*fps)):
            xy, h = centers(frame)
            near = np.linalg.norm(xy-xy[i], axis=1) < np.maximum(h, h[i])
            before = tracks[max(0, last[i]-span):last[i]]
            # Future rows still use the original order.
            after = tracks[n+1:n+1+round(2*fps), order]
            best, partner = 45., None
            for j in np.flatnonzero(near & present & (last == n-1)):
                a, b = signature(before, i), signature(before, j)
                c, d = signature(after, i), signature(after, j)
                if any(x is None for x in (a,b,c,d)):
                    continue
                norm = np.linalg.norm
                gain = norm(a-c)+norm(b-d)-norm(a-d)-norm(b-c)
                if gain > best:
                    best, partner = gain, j
            if partner is not None:
                pair = [i, partner]
                order[pair] = order[pair[::-1]]
                frame[pair] = frame[pair[::-1]]
        last[present] = n


def shirts(tracks, bib, fps):
    """Assign two distinct keepers by sustained goal proximity, then six
    outfield places per side. Reserve #1 even when a goal is out of view.
    """
    count = np.zeros(PLAYERS)
    votes = np.zeros(PLAYERS)
    goals = np.zeros((2, PLAYERS))
    width = np.zeros(PLAYERS)
    for start in range(0, len(tracks), 1024):
        block = tracks[start:start+1024]
        weight = block[:, :, 4]**2
        evidence = block[:, :, 5]
        if bib == "yellow":
            # A fluorescent yellow/green vest has a bright green channel
            # even when washed out. Ordinary gold fabric can pass HSV alone.
            g, r = block[:, :, 7], block[:, :, 8]
            bright = np.clip((g-190+.6*(g-r))/35, 0., 1.)
            green = np.clip((g-r-12)/28, 0., 1.)
            evidence = .35*evidence + (.38*bright+.27*green)*np.minimum(1., 4*evidence)
        count += weight.sum(axis=0)
        votes += (weight*evidence).sum(axis=0)
        u, v = block[:, :, 12], block[:, :, 13]
        width += (weight*u).sum(axis=0)
        for end in (0, 1):
            distance = np.hypot(.65*(u-.5), v-end)
            goals[end] += (weight*np.clip(1-distance/.24, 0., 1.)**2).sum(axis=0)
    active = set(np.flatnonzero(count >= min(1., .18*len(tracks))).tolist())
    vote = votes/np.maximum(count, 1e-6)
    keepers = {}
    # A keeper hidden behind a defender may have fewer detections but
    # spends a larger proportion of their visible time in the goal mouth.
    residence = goals / np.maximum(count, .25*count.max()+1e-6)
    for end, idx in zip(*linear_sum_assignment(-residence)):
        if idx in active and goals[end, idx] >= min(.5, .04*len(tracks), .1*fps):
            keepers[int(end)] = int(idx)
    # If both keepers wear the same colour use teammates' territory as a tie-break.
    field = active.difference(keepers.values())
    red_end = 0
    if keepers:
        strength = [vote[keepers[e]] if e in keepers else .25 for e in (0,1)]
        if abs(strength[0]-strength[1]) < .07:
            strength = [sum(goals[e, i]*(vote[i]-.25) for i in field) for e in (0,1)]
        red_end = int(strength[1] > strength[0])
    labels = {i: Label(1, 1 if end == red_end else 2, True) for end,i in keepers.items()}
    ranked = sorted(field, key=lambda i: (-vote[i], i))
    capacity = SIZE-1
    red = min(capacity, max(len(field)-capacity, sum(vote[i] >= .25 for i in field)))
    for team, members in [(1,ranked[:red]), (2,ranked[max(red,len(field)-capacity):])]:
        # Deterministic order independent of detector confidence at any one frame.
        for num,i in enumerate(sorted(members, key=lambda j: (width[j]/count[j],j)), 2):
            labels[i] = Label(num, team)
    return labels


class Roster:
    def __init__(self, stream, fps, pitch, bib):
        self.stream, self.fps, self.pitch, self.bib = stream, fps, pitch, bib
        self.best = (0, 0.)
        self.anchor = self.length = 0

    def record(self, frame, people):
        rows = measurements(frame, people, self.pitch)
        self.stream.write(rows.tobytes())
        score = reference(rows)
        if score > self.best:
            self.best, self.anchor = score, self.length
        self.length += 1

    def resolve(self, scenes, cancelled=None):
        if not self.best[0]:
            yield from scenes
            return

        def check():
            if cancelled is not None and cancelled.is_set():
                raise InterruptedError("Analiz durduruldu.")

        self.stream.flush()
        # Each row is first used for raw detections, then for assigned slots.
        with mmap(self.stream.fileno(), 0) as storage:
            rows = np.ndarray((self.length, *ROW), dtype=np.float32, buffer=storage)
            seed = rows[self.anchor]
            seed = seed[seed[:, 4] >= .46][:PLAYERS]
            rows[self.anchor] = 0
            rows[self.anchor,:len(seed)] = seed
            for indices in (range(self.anchor-1,-1,-1), range(self.anchor+1,self.length)):
                lineup = Lineup(seed, self.fps)
                for n in indices:
                    check()
                    current = rows[n]
                    lineup.match(current)
                    used = current[current[:, 14] > 0]
                    current[:] = 0
                    current[used[:, 14].astype(int)-1] = used
            tracks = rows[:, :PLAYERS]
            repair_overlaps(tracks, self.fps, check)
            labels = shirts(tracks, self.bib, self.fps)
            yield from self.replay(scenes, tracks, labels)

    def replay(self, scenes, tracks, labels):
        pending = deque()
        previous = {}
        delay = max(3, round(.24*self.fps))
        for scene in scenes:
            n = scene.index
            for slot, label in labels.items():
                row = tracks[n, slot]
                if row[4] <= 0:
                    continue
                # Internal keys are unique even when both teams have a #1.
                key = (label.team-1)*SIZE + label.number
                box = row[:4].astype(float)
                scene.players[key] = Observation(label, box)
                if key in previous:
                    start, old = previous[key]
                    if 1 < n-start <= delay:
                        for s in pending:
                            if s.index > start:
                                t = (s.index-start)/(n-start)
                                interp = old*(1-t)+box*t
                                if not any(duplicate(interp,p.box) for p in s.players.values()):
                                    s.players[key] = Observation(label, interp, True)
                previous[key] = n, box
            pending.append(scene)
            if len(pending) > delay:
                yield pending.popleft()
        yield from pending

