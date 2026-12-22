"""Regression tests for the paired 04:30–05:30 pilot. No videos or weights needed."""
import unittest

import numpy as np

from halisaha.dual import (DT, PIXELS, Sample, Spot, align, ball_track,
                           observe, pair, track, view)
from halisaha.dual_render import interpolate, marker_positions, stats
from halisaha.detection import Detector, extract
from halisaha.pitch import ViewTransformer, load_profile
from halisaha.teams import TeamAssigner
from halisaha.tracking import Ball, Identity, Tracker
from unittest.mock import patch
from pathlib import Path
from halisaha.ball_tiles import detect_tiles


class FakeModel:
    """Her görüntünün sol üst köşesinde 12 piksellik bir top ve bir oyuncu 'bulur'."""
    def __init__(self):
        self.calls = []

    def predict(self, image, **kw):
        self.calls.append(image.shape[:2])
        data = np.array([[100,100,112,112,.5,0],[300,300,340,420,.9,1]],float)
        box = type('B',(),{'data':__import__('torch').tensor(data)})
        return [type('R',(),{'boxes':box})]


def point(cam, x, y, red=0.0):
    return Spot(np.array([x,y]), red, .9, {cam:(100.,100.,50.,.9)})


class DualTests(unittest.TestCase):
    def test_opposite_corners_and_midpoint(self):
        self.assertLess(view(1).raw(PIXELS[1][0])[0],.05)
        self.assertGreater(view(2).raw(PIXELS[2][0])[0],.95)
        for cam,xy in [(1,(430,155)),(2,(457,184))]:
            np.testing.assert_allclose(view(cam).raw(xy),[.5,.5],atol=.035)

    def test_weak_badge_and_shoe_vs_ball(self):
        frame = np.zeros((720,1280,3),np.uint8)
        player = [400,80,450,180,.8,1]
        cases = [[419,110,431,122,.28,0], [420,170,427,177,.21,0],
                 [418,168,432,182,.31,0]]
        sample = observe(1,frame,0,[player,*cases])
        self.assertEqual(len(sample.balls),1)
        self.assertEqual(sample.balls[0].score,.31)

    def test_spare_ball(self):
        obs = observe(1,None,0,[(1146,529,1160,545,.9,0)])
        self.assertFalse(obs.balls)

    def test_single_camera_profiles_and_teams(self):
        frame = np.zeros((720,1280,3),np.uint8)
        frame[140:200,310:340] = (110,70,220)  # pink vest
        frame[110:165,360:380] = (224,202,131)  # cyan vest
        boxes = [[310,140,340,200,.9,1],[360,110,380,165,.8,1]]
        for cam in (1,2):
            profile = load_profile(f"full_match_cam{cam}.mp4")
            pitch = ViewTransformer(profile,(1280,720))
            np.testing.assert_allclose(pitch.matrix,view(cam).matrix)
            players, _ = extract(frame,boxes,{1:"player"},pitch,TeamAssigner(profile["bib"]))
            self.assertEqual([Identity(i,p,0).team for i,p in enumerate(players)], [1,2])
        self.assertIsNone(load_profile("unknown-full_match_cam1.mp4"))
        with patch("halisaha.pitch.PRESETS") as presets:
            presets.read_text.return_value = '{"full_match_cam1":{"bib":"yellow"}}'
            self.assertEqual(load_profile("full_match_cam1.mp4")["bib"],"yellow")

    def test_ekspres_clips_keep_camera_two(self):
        camera2 = load_profile("full_match_cam2.mp4")
        for name in ("ekspres hali saha video 1.mp4", "ekspres hali saha video 2.mp4",
                     "Ekspres Halı Saha Video 1.MP4", "full_match_cam2_41m20s-41m40s.mp4",
                     "full_match_cam2_41m40s-42m20s.mp4"):
            with self.subTest(name=name):
                self.assertEqual(load_profile(name), camera2)
        self.assertEqual(load_profile("full_match_cam1_41m20s-41m40s.mp4"),
                         load_profile("full_match_cam1.mp4"))
        self.assertIsNone(load_profile("ekspres hali saha video 12.mp4"))
        self.assertIsNone(load_profile("full_match_cam2_cropped.mp4"))

    def test_clip_calibration_does_not_cross_cameras(self):
        with patch("halisaha.pitch.PRESETS") as presets:
            presets.read_text.return_value = '{"full_match_cam1_41m20s-41m40s":{"bib":"yellow"}}'
            self.assertEqual(load_profile("full_match_cam1_41m20s-41m40s.mp4")["bib"], "yellow")
            self.assertEqual(load_profile("full_match_cam2_41m20s-41m40s.mp4"),
                             load_profile("full_match_cam2.mp4"))

    def test_single_camera_rejects_spare_before_tracking(self):
        for scale in (1,3):
            frame = np.zeros((720*scale,1280*scale,3),np.uint8)
            pitch = ViewTransformer(load_profile("full_match_cam1.mp4"),frame.shape[1::-1])
            rows = np.array([[1146,529,1160,545,.99,0],[337,183,345,191,.30,0]])
            rows[:,:4] *= scale
            tracker = Tracker(25,1280*scale,pitch=pitch,ball_start=.2)
            for n, candidates in enumerate((rows[:1],rows,rows[:1])):
                _, balls = extract(frame,candidates,{0:"ball"},pitch,TeamAssigner("red"))
                ball = tracker.select_ball(n,balls)
                if n == 1:
                    np.testing.assert_allclose(ball.xy, np.array([341,187])*scale)
                else:
                    self.assertIsNone(ball)

    def test_match_is_one_to_one(self):
        merged = pair([point(1,.35,.4),point(1,.40,.4)],
                      [point(2,.41,.4),point(2,.8,.6)])
        self.assertEqual(len(merged),3)
        self.assertEqual(sum(len(p.sources)==2 for p in merged),1)

    def test_time_offset(self):
        def stream(offset):
            return [Sample(i*DT,[point(1,j/8,.4+.15*np.sin((i-offset)/6+j))
                                 for j in range(7)],[]) for i in range(90)]
        self.assertAlmostEqual(align(stream(0),stream(2))[0],2*DT,delta=.02)
        with self.assertRaises(ValueError):
            align([],[])

    def test_keeper_and_short_dropout(self):
        lineup = [point(1,.5,.97,1.),point(1,.5,.03)]
        lineup += [point(1,(j+1)/7,y,red) for j in range(6)
                   for y,red in [(.6,1.),(.4,0.)]]
        _,rows = track([lineup,lineup[:-1],list(reversed(lineup))])
        self.assertIs(rows[0][0],lineup[0])
        self.assertIs(rows[0][7],lineup[1])
        self.assertEqual(sum(p is not None for p in rows[1]),13)
        for a,b in zip(rows[0],rows[2]):
            self.assertIs(a,b)

    def test_ball_support(self):
        p = point(1,.5,.5)
        q = point(2,.54,.54)
        self.assertIsNone(ball_track([[p],[],[]])[0])
        self.assertIs(ball_track([[p],[q]])[1],q)

    def test_no_long_interpolation(self):
        data = np.full((10,1,2),np.nan)
        data[[0,2,9],0] = [[0,0],[.2,.4],[1,1]]
        out = interpolate(np.arange(10)*DT,np.arange(10)*DT,data,3)
        np.testing.assert_allclose(out[1,0],[.1,.2])
        self.assertTrue(np.isnan(out[5]).all())

    def test_first_frame_timestamp_rounding(self):
        data = np.array([[[.7,.2]]])
        out = interpolate(np.array([270.]),np.array([270.081]),data,2)
        np.testing.assert_allclose(out,data)

    def test_badges_do_not_move_ball_or_source_data(self):
        field = np.full((15,2),np.nan)
        field[[1,2,14]] = [[.5,.51],[.48,.51],[.5,.5]]
        original = field.copy()
        screen = marker_positions(field)
        np.testing.assert_equal(field,original)
        np.testing.assert_equal(screen[14],[1178,581])
        self.assertGreater(np.linalg.norm(screen[1]-screen[2]),25)


    def test_ball_pair_and_motion(self):
        p = point(1,.40,.5)
        q = point(2,.41,.5)
        merged = pair([p],[q],gate=.035)
        self.assertEqual(set(merged[0].sources),{1,2})
        self.assertIs(ball_track([merged])[0],merged[0])
        a,b,c,d = [point(1,x,.5) for x in (.34,.40,.46,.36)]
        self.assertIs(ball_track([[a],[b],[d,c]])[-1],c)
        self.assertEqual(ball_track([[a],[b],[],[],[point(2,.92,.8)]])[-1],None)

    def test_shared_counts_without_full_single_view(self):
        a = point(1,.40,.5)
        b = point(2,.41,.5)
        both = pair([a],[b])[0]
        counts,summary = stats([[a,b,both,None]],[[a],[None],[both]])
        self.assertEqual(counts.tolist(),[[2,2,3]])
        self.assertEqual(summary["dual"]["ball_samples"],1)

    def test_start_strict_continue_weak(self):
        tracker = Tracker(25,1280,ball_start=.20)
        weak = Ball((101,100),.12)
        self.assertIsNone(tracker.select_ball(0,[weak]))
        strong = Ball((100,100),.25)
        self.assertIs(tracker.select_ball(1,[strong]),strong)
        self.assertIs(tracker.select_ball(2,[weak]),weak)

    def test_two_models_and_class_mapping(self):
        players,balls = FakeModel(),FakeModel()
        players.names = {0:"ball",1:"player"}
        balls.names = {0:"ball"}
        with patch("ultralytics.YOLO",side_effect=[players,balls]):
            detector = Detector(Path(__file__),960,"cpu",Path(__file__))
        frame = np.zeros((2160,3840,3),np.uint8)
        small = np.zeros((720,1280,3),np.uint8)
        out = detector(frame,small=small)
        self.assertEqual(players.calls,[(720,1280)])
        self.assertEqual(len(balls.calls),5)
        np.testing.assert_allclose(out[out[:,5]==1,:4],[[900,900,1020,1260]])
        self.assertEqual((out[:,5]==0).sum(),5)
        with patch("ultralytics.YOLO",side_effect=[players,players]):
            with self.assertRaisesRegex(ValueError,"Tek sınıflı"):
                Detector(Path(__file__),960,"cpu",Path(__file__))

    def test_strong_fallback_only_when_v2_is_weak(self):
        v4,v2 = FakeModel(),FakeModel()
        v4.names,v2.names = {0:"ball",1:"player"},{0:"ball"}
        with patch("ultralytics.YOLO",side_effect=[v4,v2]):
            detector = Detector(Path(__file__),1280,"cpu",Path(__file__))
        frame = np.zeros((720,1280,3),np.uint8)
        prediction = v2.predict(frame)
        data = prediction[0].boxes.data
        data[0,0] = 75
        with patch.object(v2,"predict",return_value=prediction):
            for confidence,expected in [(.15,100),(.25,75)]:
                data[0,4] = confidence
                rows = detector(frame)
                self.assertEqual(rows[rows[:,5]==0,0].tolist(),[expected])
                self.assertEqual((rows[:,5]==1).sum(),1)

    def test_far_strip(self):
        model = FakeModel()
        out = detect_tiles(model, np.zeros((2160,3840,3),np.uint8))
        self.assertEqual(model.calls[0],(720,1280))
        self.assertEqual(len(model.calls),5)
        balls = out[out[:,5]==0]
        # Tam karedeki top 3 kat büyür, parçalardaki toplar kendi konumuna kayar.
        np.testing.assert_allclose(sorted(balls[:,0]),[100,300,1180,2260,2660])
        self.assertEqual(int((out[:,5]==1).sum()),1)
        with self.assertRaises(ValueError):
            detect_tiles(model, np.zeros((720,1280,3),np.uint8))


if __name__ == '__main__':
    unittest.main()
