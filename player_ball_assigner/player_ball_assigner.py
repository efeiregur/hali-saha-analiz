"""Foot-proximity estimates between the ball and the players."""
from math import hypot


def ranked(scene, reach):
    """Measured players whose feet are within `reach` body heights of the ball."""
    bx, by = scene.ball.xy
    result = []
    for key, obs in scene.players.items():
        if obs.inferred:
            continue
        x, y, right, bottom = obs.box
        h = bottom-y
        if h <= 0:
            continue
        horizontal = max(0, abs(bx-(x+right)/2) - .25*(right-x))
        d = hypot(horizontal, by-bottom)/h
        if d < reach:
            result.append((d, key))
    result.sort()
    return result


class PlayerBallAssigner:
    @staticmethod
    def owner(scene):
        """Conservative: a single player clearly at the ball in this frame."""
        if not scene.ball or scene.ball.inferred:
            return None
        near = ranked(scene, .36)
        if not near or (len(near)>1 and near[1][0]-near[0][0]<.08):
            return None
        return near[0][1]

    @staticmethod
    def candidate(scene):
        """Looser per-frame touch candidate. Possession confirms it over time."""
        if not scene.ball or scene.ball.inferred:
            return None
        near = ranked(scene, .55)
        if not near or (len(near)>1 and near[1][0]-near[0][0]<.04):
            return None
        return near[0][1]
