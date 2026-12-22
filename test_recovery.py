import unittest
from unittest.mock import Mock
import cv2
import numpy as np

from halisaha.ball_recovery import LocalBall
from halisaha.detection import Detector
from halisaha.tracking import Tracker,Ball
from halisaha.pitch import load_profile,ViewTransformer
from halisaha.possession import PlayerBallAssigner

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.frame=np.zeros((2160,3840,3),np.uint8)
        self.frame[:]=(60,110,65)
        self.pitch=ViewTransformer(load_profile('full_match_cam2.mp4'),(3840,2160))
        self.t=Tracker(25,3840,ball_start=.2,pitch=self.pitch)
        self.rec=LocalBall(25,3840)
        for i in range(4):
            ball=Ball((1500,1100),.9)
            cv2.circle(self.frame,ball.xy,16,(215,215,215),-1)
            self.t.push(i,[],[ball])
            self.rec.observe(self.frame,i,ball)
        self.frame[:]=(60,110,65)

    def test_shoe_rejected_and_ball_recovered(self):
        cv2.circle(self.frame,(1510,1110),16,(216,216,216),-1)
        cv2.rectangle(self.frame,(1460,841),(1540,859),(225,225,225),-1)
        candidates=self.rec.candidates(self.frame,4,self.t,[Ball((1500,850),.16)],[])
        self.assertEqual(len(candidates),1)
        self.assertTrue(candidates[0].inferred)
        self.assertLess(np.linalg.norm(np.subtract(candidates[0].xy,(1510,1110))),4)
        self.t.push(4,[],candidates)
        self.assertIsNone(PlayerBallAssigner.candidate(self.t.pending[-1]))

    def test_blank_and_long_dropout(self):
        self.assertFalse(self.rec.candidates(self.frame,4,self.t,[],[]))
        cv2.circle(self.frame,(1510,1110),16,(214,214,214),-1)
        self.assertFalse(self.rec.candidates(self.frame,65,self.t,[],[]))

    def test_local_box_restored_and_spurious_boxes_ignored(self):
        detector=Detector.__new__(Detector)
        detector.device='cpu'
        detector.ball_model=Mock()
        result=Mock()
        result.boxes.data.cpu.return_value.numpy.return_value=np.float32([
            [369,369,399,399,.84,0],[1,1,10,10,.98,0],[349,380,410,387,.97,0]])
        detector.ball_model.predict.return_value=[result]
        cv2.circle(self.frame,(1500,1100),16,(215,215,215),-1)
        c=self.rec.candidates(self.frame,4,self.t,[],[],detector.rescan)
        self.assertEqual([b.xy for b in c],[(1500,1100)])
        self.assertFalse(c[0].inferred)

    def test_no_search_when_confirmed_or_crossing_line(self):
        hook=Mock(side_effect=AssertionError)
        b=Ball((1500,1100),.92)
        self.assertEqual(self.rec.candidates(self.frame,4,self.t,[b],[],hook),[b])
        self.assertFalse(self.rec.candidates(self.frame,4,self.t,[],[b],hook))

    def test_displaced_weak_ball_cannot_fill_gap(self):
        self.t.push(4,[],[])
        self.t.push(5,[],[])
        self.t.push(6,[],[Ball((1500,850),.11)])
        self.assertTrue(all(s.ball is None for s in list(self.t.pending)[-3:]))
