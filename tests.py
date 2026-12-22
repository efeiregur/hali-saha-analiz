"""CPU-only regression tests with synthetic video and detections."""
from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import panel

import av
import cv2
import numpy as np

from main import parser, run
from halisaha.smoothing import MatchLog, smooth, stabilized, correct_occluded_feet
from halisaha.tracking import foot
from halisaha.overlay import Broadcast, draw_ball, screen, GOLD
from halisaha.possession import PlayerBallAssigner, Possession
from halisaha.motion import Motion
from halisaha.teams import TeamAssigner
from halisaha.detection import extract
from halisaha.roster import Roster, repair_overlaps
from halisaha.tracking import Ball, Identity, Label, Observation, Person, Scene, Tracker
from halisaha.pitch import ViewTransformer, PRESETS, four_corners, custom_profile, LANDMARKS

PROFILE = dict(size=[200,100],roi=[[10,10],[190,10],[190,90],[10,90]],
               anchors=[[10,10,0,0],[190,10,1,0],[190,90,1,1],[10,90,0,1]])


def person(x, confidence=.9, color=100):
    return Person(np.array([x-5,10,x+5,50],float),confidence,np.full(3,color),None)


class GeometryTests(unittest.TestCase):
    def test_projection_and_rescaling(self):
        v=ViewTransformer(PROFILE,(400,200))
        np.testing.assert_allclose(v.project((200,100)),(.5,.5))
        self.assertFalse(v.contains((1,0)))
        with self.assertRaises(ValueError):
            ViewTransformer(PROFILE,(400,100))

    def test_degenerate_rejected(self):
        with self.assertRaises(ValueError):
            ViewTransformer(dict(PROFILE,anchors=[[0,1,0,1]]*4),(200,100))

    def test_presets(self):
        profiles=json.loads(PRESETS.read_text(encoding="utf-8"))
        for name,c in profiles.items():
            v=ViewTransformer(c, c["size"])
            for x,y,u,w in c["anchors"]:
                self.assertIsNotNone(v.project((x,y)),name)
                np.testing.assert_allclose(v.project((x,y)),(u,w),atol=.15,err_msg=name)

    def test_manual_calibration(self):
        pts = PROFILE["roi"]
        profile = four_corners(pts,(200,100))
        v = ViewTransformer(profile,(200,100))
        np.testing.assert_allclose(v.project((100,50)),(.5,.5))
        for bad in (pts[::-1],pts[:3],[[0,0],[50,0],[1,3],[80,90]]):
            with self.assertRaises(ValueError):
                four_corners(bad,(200,100))

    def test_partial_view_with_landmarks(self):
        truth=json.loads(PRESETS.read_text(encoding="utf-8-sig"))["23911040"]
        view=ViewTransformer(truth,tuple(truth["size"]))
        anchors=[]
        for u,v in LANDMARKS.values():
            q=view.pixel((u,v))
            if q is not None and 0<=q[0]<=960 and 0<=q[1]<=592:
                anchors.append([*q,u,v])
        self.assertGreaterEqual(len(anchors),5)
        pentagon=[[24,242],[616,52],[911,94],[766,539],[180,539]]
        cfg=custom_profile(pentagon,anchors,(960,592))
        self.assertLess(cfg["residual"],.01)
        self.assertAlmostEqual(cfg["radial"],truth["radial"],delta=.04)
        fitted=ViewTransformer(cfg,(1920,1184))
        np.testing.assert_allclose(fitted.project((1232,242)),ViewTransformer(truth,(1920,1184)).project((1232,242)),atol=.02)
        self.assertTrue(fitted.lines())
        with self.assertRaises(ValueError):
            custom_profile(pentagon,[[10,10,0,0],[20,20,0,.5],[30,30,0,1],[40,40,0,.25]],(960,592))
        with self.assertRaises(ValueError):
            custom_profile(pentagon[:2],anchors,(960,592))

    def test_uncalibrated(self):
        v=ViewTransformer(None,(100,100))
        self.assertTrue(v.contains((95,95)))
        self.assertIsNone(v.project((95,95)))


class TrackingTests(unittest.TestCase):
    def test_recover_ball_after_weak_distant_lock(self):
        tracker = Tracker(25,3840,ball_start=.20)
        shoe = Ball((626,772),.25)
        goal = Ball((3281,1859),.73)
        tracker.push(0,[],[shoe])
        tracker.push(1,[],[shoe,goal])
        tracker.push(2,[],[shoe])
        self.assertIs(tracker.pending[1].ball,shoe)
        tracker.push(3,[],[shoe,goal])
        next_ball = Ball((3270,1864),.75)
        tracker.push(4,[],[shoe,next_ball])
        self.assertIs(tracker.pending[-2].ball,goal)
        self.assertIs(tracker.pending[-1].ball,next_ball)
        distant = Ball((626,772),.99)
        for i in (5,6):
            tracker.push(i,[],[next_ball,distant])
            self.assertIs(tracker.pending[-1].ball,next_ball)

    def test_near_line_display_and_reentry(self):
        frame = np.zeros((100,200,3),np.uint8)
        pitch = ViewTransformer(PROFILE,(200,100))
        t = Tracker(25,200,pitch=pitch,ball_start=.20)
        for i,x in enumerate([195,195,195,194,193,187]):
            outside = []
            _,balls = extract(frame,[[x-2,45,x+2,49,.82,0]],{0:"ball"},pitch,None,outside=outside)
            if i == 4:
                balls.append(Ball((30,40),.25))
            t.push(i,[],balls,outside=outside)
        self.assertIsNone(t.pending[2].outside)
        self.assertIsNone(t.pending[4].ball)
        self.assertEqual(t.pending[4].outside,(193,47))
        self.assertEqual(t.pending[5].ball.xy,(187,47))
        self.assertIsNone(t.pending[5].outside)
        log = MatchLog(io.StringIO())
        log.record(t.pending[4])
        scene = next(log.scenes())
        self.assertEqual(scene.outside,(193,47))
        p = Possession(25)
        p.owner = {"key":1,"team":1}
        p.last_touch = 3
        self.assertEqual(p.update(scene),(None,0))
        self.assertEqual(p.events,[])

    def test_filter_spare_ball_and_class_mapping(self):
        frame=np.zeros((100,200,3),np.uint8)
        pitch=ViewTransformer(PROFILE,(200,100))
        for names in [{0:"ball",1:"player"}, {0:"player",1:"ball"}, {0:"goalkeeper",1:"ball"}]:
            ball_id=next(i for i,v in names.items() if v=="ball")
            p,b=extract(frame,[[11,10,40,50,.8,1-ball_id],[191,54,199,62,.95,ball_id],
                               [80,50,89,59,.34,ball_id],[90,80,91,86,.19,ball_id]],
                        names,pitch,TeamAssigner(None))
            self.assertEqual(len(p),1)
            self.assertEqual([v.xy for v in b],[(84.5,54.5)])

    def test_id_and_short_gap(self):
        t=Tracker(25,1000)
        for i in range(7):
            t.push(i,[] if i==3 else [person(30+i,.2 if i==4 else .8)],[])
        missing=next(s for s in t.pending if s.index==3)
        self.assertTrue(missing.players[1].inferred)
        self.assertEqual(t.next_id,2)

    def test_order_and_weak_noise(self):
        t=Tracker(30,1000)
        for n in range(8):
            people=[person(50+n,color=210),person(100-n,color=30)]
            t.push(n,people[::1 if n%2 else -1]+[person(150,.2)],[])
        self.assertEqual(t.next_id,3)
        self.assertGreater(t.active[1].person.color[0],180)

    def test_ball_short_and_long_gap(self):
        t=Tracker(30,1000)
        data=[]
        for n in range(20):
            scene=t.push(n,[],[Ball((n+20,40),.8)] if n in [2,5,18] else [])
            if scene:
                data.append(scene)
        while t.pending:
            data.append(t.pop())
        self.assertTrue(data[4].ball.inferred)
        self.assertEqual(data[4].ball.xy,(24,40))
        self.assertIsNone(data[0].ball)
        self.assertTrue(all(s.ball is None for s in data[6:18]))
        self.assertIsNone(data[-1].ball)

    def test_ambiguous_control(self):
        p=person(50)
        s=Scene(0,{1:Observation(Identity(1,p,0),p.box)},None)
        self.assertIsNone(PlayerBallAssigner.owner(s))
        s.ball=Ball((50,50),.9)
        self.assertEqual(PlayerBallAssigner.owner(s),1)
        s.ball.inferred=True
        self.assertIsNone(PlayerBallAssigner.owner(s))
        s.ball.inferred=False
        s.players[2]=s.players[1]
        self.assertIsNone(PlayerBallAssigner.owner(s))

    def test_fps_metric_motion(self):
        for fps in [25,30,60]:
            m=Motion(fps,[20,40])
            m.add(0,(.1,.5))
            m.add(round(.4*fps),(.2,.5))
            self.assertAlmostEqual(m.distance,2)
            self.assertAlmostEqual(m.speed,18)
            m.add(3*fps,(.95,.5))
            self.assertAlmostEqual(m.distance,2)
            self.assertIsNone(m.speed)


class PossessionTests(unittest.TestCase):
    @staticmethod
    def scene(n, players, ball=None):
        obs={k:Observation(Label(num,team),person(x).box,ground=g) for k,(num,team,x,g) in players.items()}
        return Scene(n,obs,Ball(ball,.9) if ball else None)

    def test_pass_turnover_and_hold(self):
        p=Possession(10)
        a,b,c=(3,1,40,(.5,.2)),(5,1,100,(.5,.6)),(4,2,160,(.2,.8))
        everyone={1:a,2:b,3:c}
        plan=[40]*3+[None]*3+[100]*3+[160]*3+[None]*40
        owners=[p.update(self.scene(n,everyone,(x,50) if x else None)) for n,x in enumerate(plan)]
        self.assertEqual(owners[0],(None,0))
        self.assertEqual(owners[1],(1,1))
        self.assertEqual(owners[5],(1,1))
        self.assertEqual(owners[7],(2,1))
        self.assertEqual(owners[10],(3,2))
        self.assertEqual(owners[-1],(None,0))
        self.assertEqual(p.passes,[0,1,0])
        self.assertEqual(p.turnovers,[0,1,0])
        self.assertEqual([(e["type"],e["source"],e["target"]) for e in p.events],[("pass",3,5),("turnover",5,4)])
        self.assertEqual(sum(p.frames),len(plan))
        self.assertEqual(p.players[2]["received"],1)
        self.assertEqual(p.players[3]["won"],1)

    def test_new_id_at_same_spot_is_not_a_pass(self):
        p=Possession(10)
        for n in range(3):
            p.update(self.scene(n,{1:(3,1,40,(.5,.2))},(40,50)))
        for n in range(3,6):
            p.update(self.scene(n,{9:(3,1,42,(.51,.2))},(42,50)))
        self.assertEqual(p.passes,[0,0,0])
        self.assertEqual(p.owner["key"],9)

    def test_contested_ball_has_no_new_owner(self):
        p=Possession(10)
        for n in range(4):
            p.update(self.scene(n,{1:(3,1,40,None),2:(4,2,41,None)},(40.5,50)))
        self.assertIsNone(p.owner)
        self.assertEqual(p.frames,[4,0,0])


class StabilityTests(unittest.TestCase):
    def test_replay_resolves_early_color_error_without_flicker(self):
        measurements=MatchLog(io.StringIO())
        for i in range(32):
            p=person(80)
            p.bib=.81 if i<4 or i==29 else .01
            if i==0:
                identity=Identity(1,p,0)
            else:
                identity.update(i,p)
            measurements.record(Scene(i,{1:Observation(identity,p.box)},None))
        self.assertEqual([scene.players[1].identity.team for scene in measurements.scenes()],[2]*32)
        self.assertEqual(Identity(2,person(60),0).team,0)

    def test_transient_shadow_does_not_erase_bib(self):
        shirt=person(80)
        shirt.bib=.8
        identity=Identity(1,shirt,0)
        for i in range(1,30):
            detection=person(80)
            detection.bib=.7 if i<12 else .02
            identity.update(i,detection)
        self.assertEqual(identity.team,1)

    def test_reject_impossible_ground_recovery(self):
        pitch=ViewTransformer(PROFILE,(200,100))
        t=Tracker(30,200,pitch=pitch)
        for i in range(6):
            t.push(i,[person(80)],[])
        for i in range(6,12):
            t.push(i,[],[])
        # Within a box height in the image, but a quarter of the field away.
        moved=person(80)
        moved.box[[1,3]]+=20
        t.push(12,[moved],[])
        self.assertEqual(list(t.pending[-1].players),[2])

    def test_stationary_head_with_foreground_legs(self):
        pitch=ViewTransformer(PROFILE,(200,100))
        track=[]
        for i in range(25):
            p=person(90)
            if i<6:
                p.box[3]=75
            track.append((i,Observation(Identity(1,p,i),p.box),pitch.project(foot(p.box))))
        points=correct_occluded_feet(track,pitch,30)
        np.testing.assert_allclose(points[:,1],.5)
        self.assertEqual(track[0][1].box[3],75)
        # A nearby but different head position cannot support this repair.
        track[0][1].box[[0,2]]+=32
        self.assertGreater(correct_occluded_feet(track,pitch,30)[0,1],.75)

    def test_weak_correct_box_can_beat_strong_distant_box(self):
        pitch=ViewTransformer(PROFILE,(200,100))
        t=Tracker(30,200,pitch=pitch)
        for i in range(6):
            t.push(i,[person(90)],[])
        # Strong detection is a smaller, more distant player.
        distant=person(90)
        distant.box[[1,3]]=[5,34]
        t.push(6,[distant,person(91,.3)],[])
        self.assertEqual(t.active[1].person.confidence,.3)
        self.assertEqual(t.active[2].person.confidence,.9)

    def test_centered_motion_and_single_bad_foot(self):
        for fps in (25,30,60):
            x=np.arange(2*fps)/fps
            run=np.column_stack((.1+.13*x, .15+.2*x))
            output=smooth(run,fps)
            np.testing.assert_allclose(output[fps//2:-fps//2],run[fps//2:-fps//2],atol=1e-8)
            noisy=run.copy()
            noisy[fps,1]=.95
            self.assertLess(abs(smooth(noisy,fps)[fps,1]-run[fps,1]),.005)

    def test_chunks_match_full_filter_and_do_not_cross_gaps(self):
        pitch=ViewTransformer(PROFILE,(200,100))
        def generate():
            for i in range(325):
                p=person(60+4*np.sin(i/10) if i<195 else 170)
                yield Scene(i,{} if i==195 else {1:Observation(Identity(1,p,i),p.box)},None)
        result=list(stabilized(generate(),pitch,30))
        raw=[pitch.project(foot(f.players[1].box)) for f in result[:195]]
        np.testing.assert_allclose([f.players[1].ground for f in result[:195]],smooth(raw,30))
        self.assertFalse(result[195].players)
        self.assertAlmostEqual(result[196].players[1].ground[0],160/180)
        self.assertEqual(len(result),325)

    def test_nearby_map_markers_stay_at_true_coordinates(self):
        display=Broadcast((200,100),30,1,PROFILE,"yellow",0)
        players={i:Observation(Identity(i,person(60+i),0),person(60+i).box) for i in [1,2]}
        scene=Scene(0,players,Ball((60,50),.9))
        xy={1:(.5,.5),2:(.51,.5)}
        with patch.object(display,"dot") as draw:
            display.render(display.resize(np.zeros((100,200,3),np.uint8)),scene,None,xy,xy[1],
                           type("Summary",(),{"control":[1,0,0],"total":1,"possession":Possession(25)})())
        coords={call.args[3]:call.args[1] for call in draw.call_args_list if call.kwargs.get("compact")}
        self.assertEqual(coords,{i:screen(pt) for i,pt in xy.items()})

    def test_ball_ring_leaves_the_ball_visible(self):
        source = np.full((80,100,3), 140, np.uint8)
        camera = source.copy()
        camera[35:45,45:55] = 0  # a player marker crosses the centre
        draw_ball(camera,source,[(25,40),(54,40),(50,40)],GOLD)
        np.testing.assert_array_equal(camera[36:45,46:55], source[36:45,46:55])
        np.testing.assert_array_equal(camera[40,60], GOLD)
        np.testing.assert_array_equal(camera[40,65], source[40,65])
        self.assertTrue(np.all(source == 140))

    def test_ball_ring_clips_to_camera_edges(self):
        source = np.full((80,100,3), 140, np.uint8)
        for point in [(0,0),(100,0),(0,80),(100,80)]:
            camera = source.copy()
            draw_ball(camera,source,[point],GOLD)
            self.assertFalse(np.array_equal(source,camera))
            np.testing.assert_array_equal(camera[30:50,40:60],source[30:50,40:60])


class RosterTests(unittest.TestCase):
    def track(self, frames):
        pitch = ViewTransformer(PROFILE, (200,100))
        image = np.full((100,200,3), 100, np.uint8)
        with tempfile.TemporaryFile() as stream:
            roster = Roster(stream, 25, pitch, "yellow")
            for players in frames:
                roster.record(image, players)
            return list(roster.resolve(Scene(i, {}, None) for i in range(len(frames))))

    @staticmethod
    def player(x, y, bib):
        color = [40,220,180] if bib else [20,20,20]
        return Person(np.array([x-4,y-12,x+4,y],float), .9, np.array(color), float(bib))

    def test_both_dark_keepers_and_matching_numbers(self):
        # Both goalies in black. The team with bibs defends the far goal.
        players = [self.player(100,14,False),self.player(100,88,False)]
        for x in (27,52,85,115,145,172):
            players += [self.player(x,24,True),self.player(x,70,False)]
        scenes = self.track([players, players[::-1]]*12)
        for scene in scenes:
            self.assertEqual(len(scene.players),14)
            self.assertEqual({(p.identity.team,p.identity.number) for p in scene.players.values()},
                             {(team,n) for team in (1,2) for n in range(1,8)})
            self.assertEqual({k for k,p in scene.players.items() if p.identity.keeper},{1,8})
            self.assertEqual(scene.players[1].box[3],14)
            self.assertEqual(scene.players[8].box[3],88)
            self.assertEqual(scene.players[2].box[3],24)

    def test_crossing_and_lost_bib(self):
        frames = []
        for n in range(50):
            a = self.player(50+2*n,50,True)
            b = self.player(150-2*n,50,False)
            if n < 3:
                a.bib = 0.  # A bad initial vote should not override the clip.
            frames.append([b] if 23 <= n <= 26 else [a,b])
        scenes = self.track(frames)
        for n in (0,20,28,49):
            self.assertEqual(scenes[n].players[2].box[0],46+2*n)
            self.assertEqual(scenes[n].players[9].box[0],146-2*n)
            self.assertEqual(scenes[n].players[2].identity.team,1)
            self.assertNotIn(1,scenes[n].players)

    def test_after_long_overlap_repair_permutation(self):
        # One dark player disappears. The returning boxes have swapped slots.
        tracks = np.zeros((120,14,18),np.float32)
        tracks[:,0,:5] = [40,10,60,60,.9]
        tracks[:,1,:5] = [60,10,80,60,.9]
        tracks[:50,0,15:18] = 200
        tracks[50:80,0] = 0
        tracks[80:,1,15:18] = 200
        repair_overlaps(tracks,25,lambda:None)
        self.assertTrue((tracks[80:,0,15:18] == 200).all())
        self.assertTrue((tracks[80:,1,15:18] == 0).all())
        self.assertTrue((tracks[50:80,0,4] == 0).all())

    def test_empty_and_missing_players(self):
        self.assertFalse(self.track([[],[]])[1].players)
        a = self.player(50,50,True)
        scenes = self.track([[],[a],[a],[a],*([[]]*40),[a],[a],[a]])
        self.assertFalse(scenes[20].players)
        self.assertEqual(scenes[2].players[2].identity, scenes[-1].players[2].identity)

    def test_duplicate_jerseys_keep_distinct_markers(self):
        display = Broadcast((200,100),30,1,PROFILE,"yellow",0)
        people = [self.player(100,14,True), self.player(100,88,False)]
        scene = self.track([people]*12)[0]
        with patch.object(display,"dot") as draw:
            display.render(display.resize(np.zeros((100,200,3),np.uint8)),scene,8,
                           {1:(.5,.05),8:(.5,.95)},None,
                           type("Summary",(),{"control":[0,0,1],"total":1,"possession":Possession(25)})())
        self.assertEqual([c.args[3] for c in draw.call_args_list],[1]*4)
        # Only the map badge is ringed; the camera badge must not look like the ball.
        self.assertEqual([c.args[4] for c in draw.call_args_list if c.kwargs.get("compact")].count(True),1)
        self.assertFalse(any(c.args[4] for c in draw.call_args_list if not c.kwargs.get("compact")))
        self.assertEqual(len({c.args[2] for c in draw.call_args_list}),2)
        self.assertEqual(set(display.trail),{1,8})


class FakeDetector:
    names={0:"ball",1:"player"}

    def __init__(self,*args):
        self.n=0

    def __call__(self,frame):
        self.n+=1
        return [] if self.n<3 else [[40,10,60,60,.8,1],[51,56,59,64,.83,0]]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        root=Path(self.folder.name)
        self.video=root/"maç-ş.avi"
        self.out=root/"test"
        self.profile=root/"camera.json"
        self.profile.write_text(json.dumps(PROFILE))
        v=cv2.VideoWriter(str(self.video),cv2.VideoWriter_fourcc(*"MJPG"),25,(200,100))
        self.assertTrue(v.isOpened())
        for _ in range(12):
            v.write(np.full((100,200,3),100,np.uint8))
        v.release()
        self.args=parser().parse_args(["-i",str(self.video),"-o",str(self.out),
                                       "--calibration",str(self.profile),"--pitch-m","20","40"])

    def test_full_pipeline_and_non_overwrite(self):
        with redirect_stdout(io.StringIO()):
            run(self.args,FakeDetector)
        meta=json.loads((self.out/"ozet.json").read_text(encoding="utf-8"))
        self.assertEqual((meta["frames"],meta["ball_detected"]),(12,10))
        self.assertEqual(sum(meta["control"]),12)
        self.assertEqual(sum(meta["possession"]["frames"]),12)
        self.assertTrue(meta["stabilized"])
        with (self.out/"oyuncular.csv").open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
            self.assertTrue(rows)
            self.assertTrue(all(row["pitch_x"] and row["pitch_y"] for row in rows))
        self.assertNotIn("__MATCH_DATA__",(self.out/"rapor.html").read_text(encoding="utf-8"))
        with (self.out/"top.csv").open(encoding="utf-8-sig") as f:
            self.assertEqual(len(list(csv.DictReader(f))),12)
        with av.open(str(self.out/"analiz.mp4")) as v:
            self.assertEqual(v.streams.video[0].average_rate,25)
            self.assertEqual(sum(1 for _ in v.decode(video=0)),12)
        with self.assertRaises(FileExistsError):
            run(self.args,FakeDetector)

    def test_cancel_cleans_staging(self):
        cancel=threading.Event()
        cancel.set()
        with self.assertRaises(InterruptedError),redirect_stdout(io.StringIO()):
            run(self.args,FakeDetector,cancelled=cancel)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.out.parent.glob(".pitchvision-*")))

    def test_cancel_during_second_pass(self):
        self.args.bib = "yellow"
        cancel=threading.Event()
        def progress(n,total,stage):
            if stage=="render":
                cancel.set()
        with self.assertRaises(InterruptedError),redirect_stdout(io.StringIO()):
            run(self.args,FakeDetector,progress=progress,cancelled=cancel)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.out.parent.glob(".pitchvision-*")))

    def test_invalid_configuration(self):
        self.args.start=55
        with self.assertRaises(ValueError):
            run(self.args,FakeDetector)
        self.args.start=0
        self.args.calibration=None
        with self.assertRaises(ValueError):
            run(self.args,FakeDetector)

    def test_partial_unmapped(self):
        self.args.calibration=None
        self.args.pitch_m=None
        self.args.start=.04
        self.args.seconds=.16
        with redirect_stdout(io.StringIO()):
            run(self.args,FakeDetector)
        data=json.loads((self.out/"ozet.json").read_text(encoding="utf-8"))
        self.assertFalse(data["calibrated"])
        self.assertEqual((data["frames"],data["start_frame"]),(4,1))



class ModelSelectionTests(unittest.TestCase):
    def test_choices_and_resolution(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(panel, "ROOT", Path(temp)), patch.object(panel, "Thread") as launch:
            models = Path(temp)/"models"
            models.mkdir()
            (models/"best.pt").touch()
            self.assertEqual([m["id"] for m in panel.available_models()], ["default"])
            (models/"PitchVision_V4.pt").touch()
            self.assertEqual([m["id"] for m in panel.available_models()], ["default", "v4"])
            with self.assertRaisesRegex(ValueError,"Top modeli"):
                app = panel.App()
                app.files = [Path("sample.mp4")]
                app.start({"index":0, "model":"v4_ball_v2"})
            (models/"ball_v2.pt").touch()
            self.assertEqual(panel.available_models()[0]["id"],"v4_ball_v2")
            for options, filename, size in [
                ({"model":"v4_ball_v2"}, "PitchVision_V4.pt", 1280),
                ({}, "best.pt", 960),
                ({"model":"v4"}, "PitchVision_V4.pt", 1280),
                ({"model":"v4", "resolution":"960"}, "PitchVision_V4.pt", 960),
            ]:
                app = panel.App()
                app.files = [Path("sample.mp4")]
                app.start({"index":0, **options})
                args = launch.call_args.kwargs["args"][0]
                self.assertEqual((args.model, args.imgsz), (models/filename, size))
                expected = models/"ball_v2.pt" if options.get("model")=="v4_ball_v2" else None
                self.assertEqual(args.ball_model, expected)

    def test_invalid_or_unavailable_model(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(panel, "ROOT", Path(temp)):
            app = panel.App()
            app.files = [Path("sample.mp4")]
            for model in ["v4", "../best.pt", None, []]:
                with self.assertRaises(ValueError):
                    app.start({"index":0, "model":model})


class ReportServerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        patcher = patch.object(panel, "OUTPUT", root)
        patcher.start()
        self.addCleanup(patcher.stop)
        folder = root/"maç 1"
        folder.mkdir()
        (folder/"rapor.html").write_bytes(b"report")
        (folder/"analiz.mp4").write_bytes(b"0123456789")
        (folder/"ozet.json").write_text(json.dumps(dict(frames=10,fps=25,duration_s=.4,source="sample.mp4")))
        http = panel.server()
        self.addCleanup(http.server_close)
        threading.Thread(target=http.serve_forever, kwargs={"poll_interval":.05}, daemon=True).start()
        self.addCleanup(http.shutdown)
        self.base = f"http://127.0.0.1:{http.server_port}"+http.app.token
        with urlopen(self.base+"status",timeout=3) as response:
            self.report = json.load(response)["report"]
        self.video = self.base+self.report.replace("rapor.html","analiz.mp4")

    def test_direct_links_after_restart(self):
        with urlopen(self.base+"models",timeout=3) as r:
            self.assertEqual(json.load(r),panel.available_models())
        with urlopen(self.base+self.report,timeout=3) as r:
            self.assertEqual(r.read(),b"report")
        with urlopen(self.base+"outputs/raporlar.html",timeout=3) as r:
            self.assertIn(self.report.removeprefix("outputs/").encode(),r.read())
        with urlopen(self.base,timeout=3) as r:
            self.assertIn(b'<a id="result"', r.read())

    def test_play_and_seek(self):
        for requested, expected in [("bytes=2-5",b"2345"),("bytes=7-",b"789"),("bytes=-4",b"6789")]:
            with urlopen(Request(self.video,headers={"Range":requested}),timeout=3) as r:
                self.assertEqual(r.status,206)
                self.assertEqual(r.headers["Content-Type"],"video/mp4")
                self.assertEqual(r.read(),expected)
        with urlopen(Request(self.video,method="HEAD"),timeout=3) as r:
            self.assertEqual(r.headers["Content-Length"],"10")
            self.assertEqual(r.read(),b"")
        with self.assertRaises(HTTPError) as e:
            urlopen(Request(self.video,headers={"Range":"bytes=12-"}),timeout=3)
        self.assertEqual(e.exception.code,416)
        e.exception.close()

    def test_only_report_assets(self):
        for name in ["outputs/main.py","outputs/%2e%2e/rapor.html","outputs/.draft/analiz.mp4"]:
            with self.assertRaises(HTTPError) as e:
                urlopen(self.base+name,timeout=3)
            self.assertEqual(e.exception.code,404)
            e.exception.close()

    def test_bundled_fonts_only(self):
        with urlopen(self.base+"assets/fonts/archivo-latin.woff2",timeout=3) as r:
            self.assertEqual(r.headers["Content-Type"],"font/woff2")
            self.assertEqual(r.read(4),b"wOF2")
        for name in ["assets/fonts/../panel.py","assets/fonts/x.woff2","assets/panel.html"]:
            with self.assertRaises(HTTPError) as e:
                urlopen(self.base+name,timeout=3)
            self.assertEqual(e.exception.code,404)
            e.exception.close()

if __name__=="__main__":
    unittest.main()
