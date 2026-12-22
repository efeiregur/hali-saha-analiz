"""1920x1080 single-camera layout. Draw in BGR and keep the camera image intact."""
from collections import Counter, deque
from functools import lru_cache
from math import hypot
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Light "match sheet" palette shared with the web pages (BGR).
BG = (241, 244, 243)        # paper
PANEL = (255, 255, 255)     # sheet
INK = (26, 23, 21)
WHITE = (255, 255, 255)
DIM = (82, 76, 71)          # secondary text
EDGE = (211, 217, 214)      # hairline rule
GOLD = (10, 214, 255)       # bib yellow: the ball
COLORS = [(138, 144, 150), (42, 48, 196), (187, 92, 29)]
FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"
AA = cv2.LINE_AA
VIEW = (28, 96, 1440, 888)
MAP = (1528, 185, 328, 512)
BALL_RADIUS = 10  # Output pixels, independent of detection and tracking.


@lru_cache(maxsize=40)
def font(size, bold):
    for name in ((FONTS/"archivo-video-b.ttf", "C:/Windows/Fonts/segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf")
                 if bold else (FONTS/"archivo-video-r.ttf", "C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf")):
        try:
            return ImageFont.truetype(str(name), size)
        except OSError:
            pass
    return ImageFont.load_default(size)


@lru_cache(maxsize=512)
def label_mask(text, size, bold):
    face = font(size, bold)
    x, y, right, bottom = face.getbbox(text)
    im = Image.new("L", (max(1,right-x+2), max(1,bottom-y+2)))
    ImageDraw.Draw(im).text((1-x, 1-y), text, font=face, fill=255)
    return (np.array(im, dtype=np.float32)/255)[:, :, None]


def text(im, value, x, y, size=22, color=WHITE, bold=False, anchor="left"):
    mask = label_mask(str(value), size, bold)
    h, w = mask.shape[:2]
    left = int(x-(w if anchor == "right" else w//2 if anchor == "middle" else 0))
    top = int(y-h//2)
    if top < 0 or left < 0 or top+h > im.shape[0] or left+w > im.shape[1]:
        return
    part = im[top:top+h,left:left+w]
    part[:] = part*(1-mask) + np.array(color, np.float32)*mask


def panel(im, x, y, w, h, color, top=4):
    """A white sheet: hairline border and a heavy ink rule on top."""
    cv2.rectangle(im, (x,y), (x+w,y+h), color, -1)
    cv2.rectangle(im, (x,y), (x+w,y+h), EDGE, 1)
    if top:
        cv2.rectangle(im, (x,y), (x+w,y+top-1), INK, -1)


def pitch(im):
    x,y,w,h = MAP
    mid = (x+w//2,y+h//2)
    ink = (236, 244, 238)
    # Mowed turf: dark and light green bands like the real pitch.
    for i in range(12):
        cv2.rectangle(im, (x,y+h*i//12), (x+w,y+h*(i+1)//12),
                      [(50,125,47),(64,148,63)][i%2], -1)
    cv2.rectangle(im, (x,y),(x+w,y+h),ink,2,AA)
    cv2.line(im,(x,mid[1]),(x+w,mid[1]),ink,2,AA)
    cv2.circle(im,mid,44,ink,2,AA)
    cv2.circle(im,mid,4,ink,-1,AA)
    for end,sign in [(y,1),(y+h,-1)]:
        for span,depth in [(92,76),(46,28),(32,-9)]:
            cv2.rectangle(im,(mid[0]-span,end),(mid[0]+span,end+sign*depth),ink,2,AA)
        cv2.circle(im,(mid[0],end+sign*52),3,ink,-1,AA)
        cv2.ellipse(im,(mid[0],end+sign*52),(39,39),0,40*sign,140*sign,ink,2,AA)


def stamp(seconds):
    minutes, secs = divmod(int(seconds),60)
    return f"{minutes:02}:{secs:02}"


def screen(xy):
    x,y,w,h = MAP
    return (x + round(w*xy[0]), y + round(h*xy[1]))


def draw_ball(cam, source, trail, color, *, radius=BALL_RADIUS):
    """Keep the ball itself visible through the trail and nearby player badges."""
    x, y = trail[-1]
    r = radius
    if len(trail) > 2:
        cv2.polylines(cam, [np.int32(trail)[:-1]], False, color, 2, AA)
    # Restore only the circle's interior from the unmarked camera image.
    left, top = max(0, x-r), max(0, y-r)
    right, bottom = min(cam.shape[1], x+r+1), min(cam.shape[0], y+r+1)
    dy, dx = np.ogrid[top-y:bottom-y, left-x:right-x]
    inside = (dx*dx + dy*dy <= r*r)
    cam[top:bottom, left:right][inside] = source[top:bottom, left:right][inside]
    cv2.circle(cam, (x,y), r, INK, 4, AA)
    cv2.circle(cam, (x,y), r, color, 2, AA)
    tip = y-r-5
    cv2.fillConvexPoly(cam, np.int32([[x-5,tip-7],[x+5,tip-7],[x,tip]]), color, AA)


class Broadcast:
    def __init__(self, source_size, fps, count, profile, bib, start):
        self.fps, self.count, self.start = fps, count, start
        self.bib = bib
        self.mapped = profile is not None
        self.trail = {}
        self.offsets = {}
        self.ball_path = deque(maxlen=max(2, round(fps*.33)))
        x,y,w,h = VIEW
        self.scale = min(w/source_size[0], h/source_size[1])
        self.size = tuple(round(s*self.scale) for s in source_size)
        self.x = x+(w-self.size[0])//2
        self.y = y+(h-self.size[1])//2
        self.base = b = np.full((1080,1920,3), BG, np.uint8)
        # Brand mark: a small pitch outline, as on the web pages.
        cv2.rectangle(b,(30,32),(76,62),INK,2,AA)
        cv2.line(b,(53,32),(53,62),INK,2,AA)
        cv2.circle(b,(53,47),6,INK,2,AA)
        for x0,x1 in ((30,37),(76,69)):
            cv2.rectangle(b,(min(x0,x1),40),(max(x0,x1),54),INK,2,AA)
        text(b,"Halı Saha Analiz",92,47,36,INK,True)
        edge = 92 + label_mask("Halı Saha Analiz",36,True).shape[1] + 26
        cv2.line(b,(edge,29),(edge,67),EDGE,2)
        title = profile.get("name","Sabit kamera") if profile else "Kamera"
        text(b, title[:32], edge+28,48,24,DIM,True)
        cv2.rectangle(b,(28,82),(1892,84),INK,-1)
        panel(b,1570,19,322,57,PANEL,0)
        panel(b,1492,96,400,643,PANEL)
        text(b,"Taktik görünüm",1520,136,26,INK,True)
        if self.mapped:
            text(b,"2D",1861,136,20,DIM,True,"right")
            pitch(b)
        else:
            text(b,"Kalibrasyon gerekli",1692,367,25,INK,True,"middle")
            text(b,"Bu açı için saha noktaları",1692,417,21,DIM,False,"middle")
            text(b,"tanımlanmadı.",1692,448,21,DIM,False,"middle")
        panel(b,1492,757,400,227,PANEL)
        text(b,"Topa sahiplik",1520,795,24,INK,True)
        for i,(name,c) in enumerate([("Kırmızı",COLORS[1]), ("Mavi",COLORS[2])]):
            cv2.circle(b,(1531,874+i*37),6,c,-1,AA)
            text(b,name,1553,873+i*37,20,INK)
        text(b,"PAS",1752,846,14,DIM,True,"right")
        text(b,"KAYIP",1862,846,14,DIM,True,"right")
        text(b,"TAKİPTE",32,1033,19,DIM,True)
        if bib:
            for k,name in enumerate(["Kırmızı","Mavi"]):
                cv2.circle(b,(327+k*219,1033),8,COLORS[k+1],-1,AA)
                text(b,name,350+k*219,1032,22,INK,True)
        cv2.line(b,(1492,1010),(1492,1054),EDGE,2)
        cv2.rectangle(b,(self.x-1,self.y-1),(self.x+self.size[0],self.y+self.size[1]),INK,1)
        text(b, "KARE",1520,1033,19,DIM,True)
        text(b, f"{fps:.2f} fps",1890,1032,21,DIM,False,"right")

    def resize(self, frame):
        return cv2.resize(frame, self.size, interpolation=cv2.INTER_LINEAR)

    def dot(self, image, xy, color, key, owner, compact=False):
        radius = (10 if compact else 12) + (2 if key>=100 else 0)
        if owner:
            # Ink, never gold: a gold ring next to the ball reads as a second ball.
            cv2.circle(image, xy, radius+6, INK, 2, AA)
        cv2.circle(image,xy,radius+2,WHITE,-1,AA)
        cv2.circle(image,xy,radius,color,-1,AA)
        text(image,key,*xy,13 if compact or key>=100 else 15,WHITE,True,"middle")

    def render(self, image, scene, owner, positions, location, analytics):
        b = self.base.copy()
        n = scene.index
        y,x = self.y,self.x
        h,w = image.shape[:2]
        b[y:y+h,x:x+w] = image
        cam = b[y:y+h,x:x+w]
        text(b,stamp((n+self.start)/self.fps),1653,47,29,INK,True,"middle")
        text(b,"/",1740,48,25,DIM,False,"middle")
        text(b,stamp((self.count+self.start)/self.fps) if self.count else "--:--",1812,47,23,DIM,False,"middle")
        if self.count:
            cv2.line(b,(28,988),(1468,988),EDGE,4)
            cv2.line(b,(28,988),(28+min(1440,round((n+1)/self.count*1440)),988),INK,4)
        dots, labels = [], []
        marker = scene.ball.xy if scene.ball else scene.outside
        if marker is not None:
            labels.append(tuple(np.asarray(marker)*self.scale))
        self.trail = {i:p for i,p in self.trail.items() if i in positions}
        self.offsets = {i:p for i,p in self.offsets.items() if i in scene.players}
        for i in sorted(scene.players):
            p = scene.players[i]
            color = COLORS[p.identity.team]
            left,top,right,bottom = p.box*self.scale
            px, py = round((left+right)/2), round(bottom)
            half = max(10, min(41,round((right-left)*.61)))
            axes = (half, max(4,int(half*.31)))
            if i == owner:
                # Mark the player in possession at the feet, away from the
                # number badge, so the badge can't be mistaken for the ball.
                for c,a in [(INK,7),(WHITE,4)]:
                    cv2.ellipse(cam,(px,py),(axes[0]+4,axes[1]+2),0,0,360,c,a,AA)
            for c,a in [(INK,5),(color,3)]:
                cv2.ellipse(cam,(px,py),axes,0,-38,218,c,a,AA)
            lx,ly = max(18,min(w-18,px)), min(h-18, py+axes[1]+16)
            if ly-py<12:
                ly = max(17, round(top)-16)
            # Only the camera number may move to avoid another label. Ease
            # into the new offset and keep the foot marker on the detection.
            target = np.zeros(2)
            for sx,sy in ((0,0),(0,31),(30,0),(-30,0),(0,-32)):
                if (16<lx+sx<w-16 and 16<ly+sy<h-16 and
                        all(abs(lx+sx-u)>27 or abs(ly+sy-v)>27 for u,v in labels)):
                    target[:] = sx,sy
                    break
            offset = self.offsets.get(i, target)
            offset = offset + (target-offset)*min(1., 7/self.fps)
            self.offsets[i] = offset
            lx = max(17,min(w-17,round(lx+offset[0])))
            ly = max(17,min(h-17,round(ly+offset[1])))
            labels.append((lx,ly))
            self.dot(cam,(lx,ly),color,p.identity.number,False)
            if positions[i] is None:
                self.trail.pop(i, None)
            else:
                pt = screen(positions[i])
                path = self.trail.setdefault(i,deque(maxlen=max(2,round(.65*self.fps))))
                path.append(pt)
                cv2.polylines(b,[np.int32(path)],False,color,2,AA)
                dots.append((pt,color,i))
        # Never displace a player to make room on the map. Use small
        # centred markers, with the nearest player drawn last in a crowd.
        for point,color,i in sorted(dots, key=lambda item:item[2]==owner):
            self.dot(b,point,color,scene.players[i].identity.number,i==owner,compact=True)
        if scene.ball:
            bx,by = (np.asarray(scene.ball.xy)*self.scale).round().astype(int)
            c = GOLD if not scene.ball.inferred else DIM
            if self.ball_path and hypot(bx-self.ball_path[-1][0],by-self.ball_path[-1][1]) > w*(.009+.76/self.fps):
                self.ball_path.clear()
            self.ball_path.append((bx, by))
            draw_ball(cam, image, self.ball_path, c)
            if location is not None:
                cv2.circle(b,screen(location),8,INK,-1,AA)
                cv2.circle(b,screen(location),5,c,-1,AA)
            state = "Top tahmini" if scene.ball.inferred else "Top tespit edildi"
        elif scene.outside is not None:
            self.ball_path.clear()
            state, c = "Saha dışı top adayı", (180, 145, 12)
            xy = tuple((np.asarray(scene.outside)*self.scale).round().astype(int))
            draw_ball(cam, image, [xy], c)
        else:
            self.ball_path.clear()
            state, c = "Top bulunamadı", COLORS[0]
        groups = Counter(p.identity.team for p in scene.players.values())
        text(b,f"{len(scene.players)} oyuncu",151,1032,23,INK,True)
        if self.bib:
            for k in (1,2):
                text(b,groups[k],459+(k-1)*200,1032,23,COLORS[k],True)
        cv2.circle(b,(1000,1033),8,INK,-1,AA)
        cv2.circle(b,(1000,1033),6,c,-1,AA)
        text(b,state,1021,1032,22,INK,True)
        if owner is not None:
            player = scene.players[owner].identity
            text(b,f"Topta   #{player.number}",1465,1032,21,COLORS[player.team],True,"right")
        text(b,f"{n+self.start+1:05d}",1601,1031,23,INK,True)
        ball = analytics.possession
        cursor = 1522
        played = ball.frames[1]+ball.frames[2]
        for k in (1,2):
            end = cursor + round(ball.frames[k]/max(1,played)*340)
            if ball.frames[k]:
                cv2.rectangle(b,(cursor,814),(end,824),COLORS[k],-1)
            cursor = end
        if not played:
            cv2.rectangle(b,(1522,814),(1862,824),EDGE,-1)
        for j,k in enumerate((1,2)):
            row = 873+37*j
            text(b,f"%{round(100*ball.share(k))}" if played else "--",1690,row,20,INK,True,"right")
            text(b,ball.passes[k],1752,row,20,INK,True,"right")
            text(b,ball.turnovers[k],1862,row,20,INK,True,"right")
        recent = [e for e in ball.events if e["frame"]<=n and n-e["frame"]<4*self.fps]
        if recent:
            e = recent[-1]
            when = stamp((e["frame"]+self.start)/self.fps)
            if e["type"]=="pass":
                line, color = f"{when}  Pas  #{e['source']} → #{e['target']}", COLORS[e["team"]]
            else:
                line, color = f"{when}  Top kaybı  #{e['source']} → #{e['target']}", COLORS[e["target_team"]]
            text(b,line,1520,947,19,color,True)
        else:
            text(b,f"Belirsiz {ball.frames[0]/self.fps:.1f} sn",1520,947,19,DIM)
        return b
