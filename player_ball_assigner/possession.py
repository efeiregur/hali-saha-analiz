"""Team possession, passes and turnovers from per-frame touch candidates.

A player gains the ball after touching it in a few consecutive measured
frames. The team keeps possession while the ball travels or is briefly
hidden, until another player confirms a touch or nobody touches it for
`hold` seconds. Changes between teammates far enough apart count as passes,
changes between the two teams as turnovers.
"""
from math import hypot

from .player_ball_assigner import PlayerBallAssigner

PASS = "pass"
TURNOVER = "turnover"


class Possession:
    def __init__(self, fps, confirm=.1, hold=3., max_pass=4., min_pass=.07):
        self.fps = fps
        self.confirm = max(2, round(confirm*fps))
        self.hold = round(hold*fps)
        self.max_pass = round(max_pass*fps)
        self.min_pass = min_pass
        self.owner = None          # dict(key, team, number, ground)
        self.last_touch = None
        self.candidate, self.streak = None, 0
        self.frames = [0, 0, 0]
        self.passes = [0, 0, 0]
        self.turnovers = [0, 0, 0]  # balls lost by each team
        self.events = []
        self.players = {}

    def _player(self, key, obs):
        stats = self.players.setdefault(key, dict(touches=0, passes=0, received=0, lost=0, won=0))
        stats.update(number=obs.identity.number, team=obs.identity.team)
        return stats

    def _event(self, kind, n, old, new):
        self.events.append(dict(type=kind, frame=n, time_s=round(n/self.fps, 2), team=old["team"],
                                source=old["number"], source_id=old["key"],
                                target=new["number"], target_id=new["key"], target_team=new["team"]))

    def _take(self, n, key, obs, scene):
        new = dict(key=key, team=obs.identity.team, number=obs.identity.number, ground=obs.ground)
        old = self.owner
        self._player(key, obs)["touches"] += int(old is None or old["key"] != key)
        if old is not None and old["key"] != key and n-self.last_touch <= self.max_pass:
            if old["ground"] is not None and new["ground"] is not None:
                distinct = hypot(*(a-b for a, b in zip(old["ground"], new["ground"]))) >= self.min_pass
            else:
                # Without a pitch map, a vanished owner replaced by a teammate
                # is usually the same person with a new tracking ID.
                distinct = old["key"] in scene.players
            if old["team"] and old["team"] == new["team"]:
                if distinct:
                    self.passes[old["team"]] += 1
                    self.players[old["key"]]["passes"] += 1
                    self.players[key]["received"] += 1
                    self._event(PASS, n, old, new)
            elif old["team"] and new["team"]:
                self.turnovers[old["team"]] += 1
                self.players[old["key"]]["lost"] += 1
                self.players[key]["won"] += 1
                self._event(TURNOVER, n, old, new)
        self.owner = new

    def update(self, scene):
        """Return the key of the player in possession (or None) for this frame."""
        n = scene.index
        key = PlayerBallAssigner.candidate(scene)
        if key is None or key != self.candidate:
            self.candidate, self.streak = key, 0
        if key is not None:
            self.streak += 1
            current = self.owner is not None and self.owner["key"] == key
            if current or self.streak >= self.confirm:
                obs = scene.players[key]
                if current:
                    self.owner["ground"] = obs.ground or self.owner["ground"]
                    self.owner["team"] = obs.identity.team
                else:
                    self._take(n, key, obs, scene)
                self.last_touch = n
        if self.owner is not None and n-self.last_touch > self.hold:
            self.owner = None
        team = self.owner["team"] if self.owner else 0
        self.frames[team] += 1
        if self.owner is None or self.owner["key"] not in scene.players:
            return None, team
        return self.owner["key"], team

    def share(self, team):
        played = self.frames[1]+self.frames[2]
        return self.frames[team]/played if played else 0.

    def summary(self):
        return dict(frames=self.frames, passes=self.passes, turnovers=self.turnovers,
                    events=self.events,
                    players={str(k): v for k, v in sorted(self.players.items())})
