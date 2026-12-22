"""Fixed-camera ground plane. Source coordinates are always native video pixels."""
import json
from pathlib import Path

import cv2
import numpy as np

from .camera_profiles import camera_number, camera_profile

PRESETS = Path(__file__).resolve().parents[1] / "cameras.json"


def profile_key(video):
    stem = Path(video).stem
    # Simultaneous clips from opposite cameras share the same end timestamp.
    return stem if camera_number(stem) is not None else stem.split("-")[-1]


def load_profile(video, calibration=None):
    if calibration:
        return json.loads(Path(calibration).read_text(encoding="utf-8-sig"))
    profiles = json.loads(PRESETS.read_text(encoding="utf-8-sig"))
    profile = profiles.get(profile_key(video))
    cam = camera_number(Path(video).stem)
    if profile is None and cam is not None:
        return camera_profile(cam)
    return profile


class ViewTransformer:
    def __init__(self, profile, size):
        self.profile = profile
        self.width, self.height = size
        self.enabled = profile is not None
        if not self.enabled:
            return
        base = np.asarray(profile["size"], dtype=float)
        self.scale = np.array(size) / base
        if not np.isfinite(self.scale).all() or min(self.scale) <= 0 or abs(self.scale[0]/self.scale[1]-1) > .02:
            raise ValueError("Kalibrasyon ile video en-boy oranı uyuşmuyor.")
        self.center = np.array([base[0]/2, profile.get("cy", base[1]/2)])
        self.radial = float(profile.get("radial", 0))
        self.roi = np.float32(np.array(profile["roi"]) * self.scale)
        points = np.asarray(profile["anchors"], dtype=float)
        if (points.ndim != 2 or points.shape[1] != 4 or len(points) < 4 or
                not np.isfinite(points).all() or abs(cv2.contourArea(self.roi)) < 16):
            raise ValueError("Saha alanı veya referans noktaları hatalı.")
        src = self.correct(points[:, :2])
        self.matrix, _ = cv2.findHomography(src, points[:, 2:])
        if self.matrix is None or not np.isfinite(self.matrix).all() or np.linalg.matrix_rank(self.matrix) < 3:
            raise ValueError("Saha dönüşümü hesaplanamadı. Referansları kontrol et.")

    def correct(self, points):
        p = (points-self.center) / self.center[0]
        return p / (1 - self.radial * np.sum(p*p, axis=-1, keepdims=True))

    def contains(self, xy, margin=0):
        return not self.enabled or cv2.pointPolygonTest(self.roi, tuple(map(float, xy)), True) >= -margin

    def raw(self, xy):
        """Unclipped pitch coordinates of a source pixel, or None."""
        x, y = self.correct(np.asarray(xy, dtype=float) / self.scale)
        u, v, w = self.matrix @ (x, y, 1)
        if abs(w) < 1e-8:
            return None
        return u/w, v/w

    def project(self, xy):
        if not self.enabled:
            return None
        point = self.raw(xy)
        if point is None:
            return None
        a, b = point
        if not (-.1 <= a <= 1.1 and -.1 <= b <= 1.1):
            return None
        return (float(max(0, min(a, 1))), float(max(0, min(b, 1))))

    def pixel(self, uv):
        """Source pixel of a pitch coordinate (inverse of raw), or None."""
        x, y, w = np.linalg.inv(self.matrix) @ (uv[0], uv[1], 1)
        if abs(w) < 1e-8:
            return None
        c = np.array([x/w, y/w])
        t = float(np.hypot(*c))
        if self.radial and t > 1e-9:
            disc = 1 + 4*self.radial*t*t
            s = (np.sqrt(disc)-1) / (2*self.radial*t)
            if 1 - self.radial*s*s <= .05:
                return None
            c = c*s/t
        return (c*self.center[0] + self.center) * self.scale

    def lines(self, steps=48):
        """Pitch markings in source pixels, split where they leave the image."""
        segments = [[(0,0),(1,0)],[(1,0),(1,1)],[(1,1),(0,1)],[(0,1),(0,0)],[(0,.5),(1,.5)],
                    [(.42,0),(.58,0)],[(.42,1),(.58,1)],[(.49,.5),(.51,.5)]]
        out = []
        for a, b in segments:
            part = []
            for t in np.linspace(0, 1, steps):
                q = self.pixel((a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t))
                inside = q is not None and -2 <= q[0] <= self.width+2 and -2 <= q[1] <= self.height+2
                if inside:
                    part.append([round(float(q[0]),1), round(float(q[1]),1)])
                elif part:
                    out.append(part) if len(part) > 1 else None
                    part = []
            if len(part) > 1:
                out.append(part)
        return out


# Known pitch points in normalized coordinates: u across, v from far goal (0)
# to near goal (1). Hali saha penalty boxes vary, so only universal marks.
LANDMARKS = {
    "far_left": (0, 0), "far_goal": (.5, 0), "far_right": (1, 0),
    "half_left": (0, .5), "center": (.5, .5), "half_right": (1, .5),
    "near_left": (0, 1), "near_goal": (.5, 1), "near_right": (1, 1),
}


def custom_profile(roi, anchors, size, name="Özel kamera"):
    """Pitch outline with any number of corners plus at least four known points.

    `roi` is the visible pitch area (3+ pixels, may follow the image border).
    `anchors` rows are pixel x, pixel y, pitch u, pitch v. With five or more
    anchors the lens bend (radial) is fitted to minimise their error.
    """
    w, h = size
    area = np.float32(roi)
    if (area.ndim != 2 or area.shape[1] != 2 or len(area) < 3 or not np.isfinite(area).all()
            or np.any(area < -2) or np.any(area[:,0] > w+2) or np.any(area[:,1] > h+2)
            or abs(cv2.contourArea(area)) < w*h*.01):
        raise ValueError("Saha sınırı için görünen alanın çevresine en az 3 nokta koy.")
    points = np.asarray(anchors, dtype=float)
    if points.ndim != 2 or points.shape[1] != 4 or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("En az 4 referans noktası gerekli.")
    pitch = points[:, 2:]
    if (np.any(pitch < -.01) or np.any(pitch > 1.01)
            or len({tuple(np.round(p, 3)) for p in pitch}) != len(pitch)
            or len({tuple(np.round(p)) for p in points[:, :2]}) != len(points)):
        raise ValueError("Her referans noktası farklı bir saha noktası ve farklı bir piksel olmalı.")
    if cv2.contourArea(cv2.convexHull(np.float32(pitch))) < .08:
        raise ValueError("Referans noktaları sahaya yayılmalı. Üçü aynı çizgi üzerinde olmayan 4 nokta seç.")
    best = None
    radii = np.linspace(0, .45, 46) if len(points) >= 5 else [0.]
    centres = np.linspace(.35, .65, 7)*h if len(points) >= 6 else [h/2]
    for radial, cy in ((r, c) for r in radii for c in centres):
        cfg = dict(name=name, size=[w, h], roi=area.round(1).tolist(),
                   anchors=points.round(4).tolist(), radial=round(float(radial), 3), cy=round(float(cy), 1))
        try:
            view = ViewTransformer(cfg, size)
        except ValueError:
            continue
        error = []
        for x, y, u, v in points:
            q = view.raw((x, y))
            error.append(np.inf if q is None else np.hypot(q[0]-u, q[1]-v))
        score = float(np.mean(error))
        if best is None or score < best[0] - 1e-6:
            best = score, cfg
    if best is None or not np.isfinite(best[0]):
        raise ValueError("Saha dönüşümü hesaplanamadı. Referansları kontrol et.")
    if best[0] > .06:
        raise ValueError("Referans noktaları birbiriyle uyuşmuyor. Yanlış eşleşen noktayı geri al.")
    best[1]["residual"] = round(best[0], 4)
    return best[1]


def four_corners(points, size):
    corners = np.float32(points)
    if (corners.shape != (4, 2) or not np.isfinite(corners).all()
            or np.any(corners<0) or np.any(corners>size)
            or not cv2.isContourConvex(corners)
            or cv2.contourArea(corners, oriented=True) < size[0]*size[1]*.01):
        raise ValueError("Dört köşeyi uzak soldan başlayarak saat yönünde seç.")
    goals = [(0,0),(1,0),(1,1),(0,1)]
    cfg = dict(name="Özel kamera", size=list(size), roi=points,
               anchors=[[*a,*b] for a,b in zip(points,goals)])
    ViewTransformer(cfg, size)
    return cfg


def calibrate(frame, output):
    """Point selection for the command line. The web app uses the same validation."""
    if output.exists():
        raise FileExistsError(f"Kalibrasyon mevcut: {output}")
    w = min(1100, frame.shape[1])
    h = round(w*frame.shape[0]/frame.shape[1])
    preview = cv2.resize(frame,(w,h))
    window = "Hali Saha Analiz - Kalibrasyon"
    points = []

    def click(event, x, y, flags, params):
        if event==cv2.EVENT_LBUTTONDOWN and len(points)<4:
            points.append([x,y])
        elif event==cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, click)
    try:
        while True:
            b = preview.copy()
            msg = ["Uzak sol","Uzak sag","Yakin sag","Yakin sol","Enter - Kaydet"][len(points)]
            cv2.rectangle(b,(0,0),(w,34),(10,20,30),-1)
            cv2.putText(b,msg+"    |    Sag tik: Geri    Esc: Iptal",(10,23),
                        cv2.FONT_HERSHEY_SIMPLEX,.56,(185,250,115),1,cv2.LINE_AA)
            for point in points:
                cv2.circle(b,tuple(point),5,(150,255,120),-1)
            if len(points)>1:
                cv2.polylines(b,[np.int32(points)],len(points)==4,(150,255,120),2)
            cv2.imshow(window,b)
            key = cv2.waitKey(35)
            if key==27 or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                return
            if key in (10,13) and len(points)==4:
                config = four_corners(points,(w,h))
                output.parent.mkdir(exist_ok=True,parents=True)
                with output.open("x", encoding="utf-8") as f:
                    json.dump(config,f,indent=2,ensure_ascii=False)
                return
    finally:
        cv2.destroyWindow(window)
