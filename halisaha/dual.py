"""Two opposite corners of the Downloads match. All distances use pitch length units."""
import json
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .camera_profiles import PIXELS, camera_profile
from .pitch import ViewTransformer
from .dual_source import CACHE, START, END, FPS, STEP, read_image

RATIO = np.array([.65, 1.])  # approximate, never used for metre statistics
DT = STEP/FPS


@lru_cache
def view(cam):
    return ViewTransformer(camera_profile(cam), (1280,720))


@dataclass
class Spot:
    xy: np.ndarray
    red: float
    score: float
    # centre of feet, height and detector confidence per supporting camera
    sources: dict

    @property
    def quality(self):
        return max(h*c for _,_,h,c in self.sources.values())


@dataclass
class Sample:
    time: float
    players: list
    balls: list


def observe(cam, frame, time, boxes):
    pitch = view(cam)
    people, balls = [], []
    player_boxes = [row[:4] for row in boxes if row[5]==1 and row[4]>=.40]
    for x,y,r,b,conf,cls in sorted(boxes, key=lambda a: -a[4]):
        h,w = b-y, r-x
        mid = (x+r)/2
        if cls == 0:
            if conf < .09 or min(w,h) < .45*max(w,h):
                continue
            # Suppress weak badges, heads and tiny shoe-sized detections. Keep
            # larger foot-level candidates: the ball is often close to a player.
            if conf < .40 and any(
                l <= mid <= rgt and top <= (y+b)/2 <= bot
                and ((y+b)/2 < top+.72*(bot-top) or max(w,h) < .105*(bot-top))
                for l,top,rgt,bot in player_boxes
            ):
                continue
            # Use contact with the ground, not the centre of a distant sphere.
            if not pitch.contains((mid,b)):
                continue
            pos = np.array(pitch.raw((mid,b)))
            if np.min(pos) >= .003 and np.max(pos) <= .997:
                balls.append(Spot(pos, 0., conf, {cam:(mid,(y+b)/2,h,conf)}))
            continue
        if conf < .46 or h < 15 or w < 4:
            continue
        pos = np.array(pitch.raw((mid,b)))
        if np.min(pos) < -.044 or np.max(pos) > 1.035:
            continue
        if any(np.linalg.norm((a.xy-pos)*RATIO)<.012 for a in people):
            continue
        # Pink/red vests have strong R-G; cyan vests and the turf do not.
        shirt = frame[int(y+.18*h):int(y+.52*h), int(x+.16*w):int(r-.16*w)].astype(float)
        delta = shirt[:,:,2]-shirt[:,:,1]
        red = float(np.clip((np.percentile(delta,76)-9)/39,0,1))
        people.append(Spot(pos, red, conf, {cam:(mid,b,h,conf)}))
    return Sample(time,people,balls)


def load(cam, cache=CACHE):
    index = json.loads((cache/str(cam)/'index.json').read_text())
    pts = np.array(index['pts'])
    samples = [observe(cam,read_image(cam,int(k),cache),pts[int(k)],boxes)
               for k,boxes in index['samples'].items()]
    return pts, samples


def positions(players):
    return np.array([p.xy for p in players]).reshape(-1,2)


def align(a, b):
    """Estimate camera 2 lag from simultaneous player distributions over the clip."""
    clouds = [[positions(s.players)*RATIO for s in stream] for stream in (a,b)]
    def score(lag):
        values = []
        for i in range(10,min(len(a),len(b))-10):
            x,y = clouds[0][i], clouds[1][i+lag]
            if min(len(x),len(y)) >= 6:
                dist = cdist(x,y)
                values.append(np.minimum(.07,np.r_[dist.min(0),dist.min(1)]).mean())
        if len(values) < 20:
            raise ValueError("Senkronizasyon için yeterli ortak oyuncu bulunamadı.")
        return np.mean(values)
    costs = np.array([score(i) for i in range(-10,11)])
    j = int(costs.argmin())
    if j in (0,20) or costs.max()-costs.min() < .001:
        raise ValueError("Zaman farkı güvenilir biçimde bulunamadı.")
    l,c,r = costs[j-1:j+2]
    frac = .5*(l-r)/max(l+r-2*c,1e-9)
    period = np.median([b[i].time-a[i].time for i in range(min(len(a),len(b)))])
    return float(period+(j-10+frac)*DT), costs


def pair(a,b,gate=.065):
    """One-to-one evidence. A second view of one person is not another player."""
    if not a or not b:
        return a+b
    dist = cdist(positions(a)*RATIO, positions(b)*RATIO)
    diff = np.abs(np.subtract.outer([p.red for p in a],[p.red for p in b]))
    cost = dist+.031*diff
    rows,cols = linear_sum_assignment(np.c_[cost,np.full((len(a),len(a)),gate)])
    merged, used = [], set()
    for i,j in zip(rows,cols):
        p = a[i]
        if j>=len(b):
            merged.append(p)
            continue
        q = b[j]
        used.add(j)
        w = p.quality**1.5/(p.quality**1.5+q.quality**1.5)
        merged.append(Spot(w*p.xy+(1-w)*q.xy, w*p.red+(1-w)*q.red,
                           max(p.score,q.score), p.sources|q.sources))
    return merged+[p for j,p in enumerate(b) if j not in used]


def closest(times,t):
    i = np.searchsorted(times,t)
    return min((max(i-1,0),min(i,len(times)-1)),key=lambda j: abs(times[j]-t))


def seed_team(players):
    if len(players)<14:
        return None
    # During this minute red defends camera 1's near goal. Reserve both #1s.
    xy = positions(players)
    distances = cdist([[.325,1],[.325,0]],xy*RATIO)
    _,keepers = linear_sum_assignment(distances)
    if distances[[0,1],keepers].max() > .21:
        return None
    rest = [i for i in range(len(players)) if i not in keepers]
    if len(rest)>12:
        rest = sorted(rest,key=lambda i: (len(players[i].sources),players[i].score),reverse=True)[:12]
    rest.sort(key=lambda i:-players[i].red)
    ids = [keepers[0],*sorted(rest[:6],key=lambda i:xy[i,0]),
           keepers[1],*sorted(rest[6:],key=lambda i:xy[i,0])]
    roster = [players[i] for i in ids]
    d = cdist(xy[ids]*RATIO,xy[ids]*RATIO)+np.eye(14)
    certainty = np.mean([p.red if i<7 else 1-p.red for i,p in enumerate(roster)])
    coverage = np.mean([len(p.sources)==2 for p in roster])
    score = certainty+.42*coverage+min(.12,d.min())*3-abs(len(players)-14)*.15
    return score, roster


def track(frames):
    options = [(i,seed_team(players)) for i,players in enumerate(frames)]
    viable = [(s[0],i,s[1]) for i,s in options if s]
    if not viable:
        raise ValueError("14 kişilik kadro için net bir an bulunamadı.")
    _,anchor,seed = max(viable,key=lambda x:x[0])
    tracks = [[None]*14 for _ in frames]
    tracks[anchor] = seed
    red = np.repeat([1.,0.],7)[:,None]
    for direction in (-1,1):
        xy = positions(seed)*RATIO
        v = np.zeros_like(xy)
        age = np.zeros(14)
        for i in range(anchor+direction,len(frames) if direction>0 else -1,direction):
            candidates = frames[i]
            age += 1
            if not candidates:
                continue
            current = positions(candidates)*RATIO
            predicted = xy + v*np.minimum(age,3)[:,None]
            distance = cdist(predicted,current)
            color = np.abs(red-[p.red for p in candidates])
            cost = distance + .045*color**2 + [.014*(len(p.sources)==1) for p in candidates]
            cost += np.minimum(.025,.004*(age[:,None]-1))
            # Keepers can come out, but not reappear at the opposite end after a gap.
            cost[0] += np.maximum(0,.65-current[:,1])
            cost[7] += np.maximum(0,current[:,1]-.35)
            gate = np.minimum(.28,.069+.023*(age[:,None]-1))
            cost[distance>gate] = 2
            rows,cols = linear_sum_assignment(np.c_[cost,np.repeat(gate+.018,14,axis=1)])
            for slot,j in zip(rows,cols):
                if j>=len(current):
                    continue
                p = candidates[j]
                tracks[i][slot] = p
                speed = (current[j]-xy[slot])/age[slot]
                v[slot] = np.clip(.45*v[slot]+.55*speed,-.028,.028)
                xy[slot] = current[j]
                age[slot] = 0
    return anchor, tracks


def ball_track(frames):
    # Keep credible chains, reject isolated flashes, never count interpolation as a hit.
    result = []
    prev, last = None, -10
    velocity = np.zeros(2)
    for i,balls in enumerate(frames):
        choices = []
        for p in balls:
            def distance(other):
                return np.linalg.norm((other.xy-p.xy)*RATIO)
            support = sum(any(distance(q)<.01+.07*abs(k-i) for q in frames[k])
                          for k in range(max(0,i-2),min(len(frames),i+3)) if k!=i)
            paired = len(p.sources) == 2
            gap = i-last
            if not paired and (not support or (support==1 and p.score<.18)):
                continue
            continuity = 0
            if gap <= 3:
                if distance(prev)>.03+.105*gap:
                    continue
                expected = prev.xy + velocity*gap
                error = np.linalg.norm((p.xy-expected)*RATIO)
                continuity = .35*np.exp(-error/(.045*gap))
            choices.append((p.score+.12*support+continuity+.25*paired,p))
        if choices:
            best = max(choices,key=lambda a:a[0])[1]
            if i-last <= 3:
                velocity = .4*velocity + .6*(best.xy-prev.xy)/(i-last)
            else:
                velocity[:] = 0
            prev, last = best, i
        result.append(prev if i==last else None)
    return result


def reference_lag(cache, start, end):
    """A longer measurement of the same two files is preferable for short clips."""
    if end-start >= 60:
        return None
    for folder in (CACHE.parent, CACHE.parent.with_name("CiftKamera")):
        if folder/"cache" == cache:
            continue
        try:
            summary = json.loads((folder/"ozet.json").read_text(encoding="utf-8"))
            if not (summary["start"] <= start and summary["end"] >= end
                    and summary["end"]-summary["start"] >= 60):
                continue
            for cam in ("1","2"):
                old = json.loads((folder/"cache"/cam/"index.json").read_text())["key"]
                new = json.loads((cache/cam/"index.json").read_text())["key"]
                if old[:2] != new[:2] or old[-5:-3] != [summary["start"],summary["end"]]:
                    break
            else:
                lag = float(summary["cam2_offset"])
                costs = np.asarray(summary["sync_costs"],float)
                if abs(lag) <= 10*DT and costs.shape == (21,) and np.isfinite(costs).all():
                    return lag,costs
        except (OSError,KeyError,ValueError,TypeError):
            continue
    return None


def analyse(start=START, end=END, cache=CACHE):
    t1,a = load(1,cache)
    t2,b = load(2,cache)
    lag, costs = reference_lag(cache,start,end) or align(a,b)
    left = [s for s in a if start <= s.time < end]
    times = np.array([s.time for s in left])
    tb = np.array([s.time for s in b])
    right = [b[closest(tb,t+lag)] for t in times]
    joint = [pair(u.players,v.players) for u,v in zip(left,right)]
    anchor, tracks = track(joint)
    streams = [[s.balls for s in group] for group in (left,right)]
    streams.append([pair(u,v,gate=.035) for u,v in zip(*streams)])
    balls = [ball_track(s) for s in streams]
    return (t1,t2),times,lag,costs,left,right,joint,anchor,tracks,balls
