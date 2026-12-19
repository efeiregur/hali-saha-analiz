"""Streaming tables and spatial summaries. No decoded video is stored here."""
import csv
import json
from collections import Counter
from pathlib import Path

from player_ball_assigner import PlayerBallAssigner, Possession
from speed_and_distance_estimator import Motion
from trackers.tracker import foot


def coords(point):
    return [round(float(v), 5) for v in point] if point is not None else ["", ""]


class Analytics:
    def __init__(self, folder, fps, pitch, dimensions, source):
        self.folder, self.fps, self.pitch = folder, fps, pitch
        self.dimensions = dimensions
        self.source = source
        self.total = 0
        self.seen = 0
        self.interpolated = 0
        self.control = [0,0,0]
        self.possession = Possession(fps)
        self.tracks = {}
        self.motion = {}
        self.player_file = (folder/"oyuncular.csv").open("w", newline="", encoding="utf-8-sig")
        self.ball_file = (folder/"top.csv").open("w", newline="", encoding="utf-8-sig")
        self.players = csv.writer(self.player_file)
        self.players.writerow(["frame","time_s","id","team","source","foot_x","foot_y","pitch_x","pitch_y",
                               "near_ball","speed_kmh","distance_m","number","keeper"])
        self.balls = csv.writer(self.ball_file)
        self.balls.writerow(["frame","time_s","source","confidence","x","y","pitch_x","pitch_y","nearest_id","team","nearest_number",
                             "possession_team","possession_id"])

    def close(self):
        self.player_file.close()
        self.ball_file.close()

    def update(self, scene):
        self.total += 1
        n = scene.index
        t = round(n/self.fps, 4)
        owner = PlayerBallAssigner.owner(scene)
        team = scene.players[owner].identity.team if owner is not None else 0
        self.control[team] += 1
        holder, holding = self.possession.update(scene)
        holder_id = self.possession.owner["key"] if self.possession.owner else ""
        ball = scene.ball
        location = ball.ground if ball else None
        status = "missing"
        if ball:
            if ball.inferred:
                self.interpolated += 1
                status = "interpolated"
            else:
                self.seen += 1
                status = "detected"
        self.balls.writerow([n, t, status, round(ball.score,4) if status=="detected" else "",
                             *coords(ball.xy if ball else None), *coords(location), owner or "", team,
                             scene.players[owner].identity.number if owner is not None else "",
                             holding, holder_id])
        positions = {}
        for key, obs in scene.players.items():
            xy = foot(obs.box)
            point = obs.ground
            positions[key] = point
            group = obs.identity.team
            number = obs.identity.number
            keeper = getattr(obs.identity, "keeper", False)
            tr = self.tracks.setdefault(key, dict(id=key, frames=0, first=t, near=0, measured=0,
                                                  number=number, keeper=keeper,
                                                  votes=Counter(), zones=Counter()))
            tr["frames"] += 1
            tr["near"] += int(key == owner)
            tr["votes"][group] += 1
            speed, distance = "", ""
            if not obs.inferred:
                tr["measured"] += 1
                if point is not None:
                    u, v = point
                    tr["zones"][min(39,int(v*40))*24 + min(23,int(u*24))] += 1
                    if self.dimensions:
                        if key not in self.motion:
                            self.motion[key] = Motion(self.fps, self.dimensions)
                        motion = self.motion[key]
                        motion.add(n, point)
                        if motion.speed is not None:
                            speed, distance = round(motion.speed,2), round(motion.distance,2)
            self.players.writerow([n,t,key,group,"interpolated" if obs.inferred else "detected",
                                   *coords(xy),*coords(point),int(key==owner),speed,distance,number,int(keeper)])
        return holder, positions, location

    def save(self, metadata):
        tracks = []
        for key, track in sorted(self.tracks.items()):
            motion = self.motion.get(key)
            ball = self.possession.players.get(key, {})
            tracks.append(dict(**{k:v for k,v in track.items() if k!="votes"},
                               team=track["votes"].most_common(1)[0][0],
                               **{k: ball.get(k, 0) for k in ("touches","passes","received","lost","won")},
                               distance_m=round(motion.distance,2) if motion and motion.samples else None))
        data = dict(source=self.source, frames=self.total, fps=self.fps,
                    duration_s=round(self.total/self.fps,3), ball_detected=self.seen,
                    ball_interpolated=self.interpolated, control=self.control, tracks=tracks,
                    possession=self.possession.summary(),
                    pitch_m=self.dimensions, calibrated=self.pitch.enabled, **metadata)
        summary = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        (self.folder/"ozet.json").write_text(summary, encoding="utf-8")
        template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
        html = template.replace("__MATCH_DATA__", summary.replace("<", r"\u003c"))
        (self.folder/"rapor.html").write_text(html, encoding="utf-8")
