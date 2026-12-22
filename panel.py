"""Loopback-only control panel. Input selection is restricted to local project videos."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
from urllib.parse import quote, unquote, urlsplit
import secrets
from threading import Event, Lock, Thread
import webbrowser

import cv2

from halisaha.catalog import catalog, ROOT as OUTPUT
from main import INPUT, ROOT, parser, run
from halisaha.teams import BIBS
from halisaha.pitch import PRESETS, ViewTransformer, custom_profile, load_profile, profile_key


MODELS = {
    "v4_ball_v2": ("PitchVision_V4.pt", "V4 oyuncu + Ball V2", 1280),
    "default": ("best.pt", "Mevcut model (best.pt)", 960),
    "v4": ("PitchVision_V4.pt", "V4 modeli (PitchVision_V4.pt)", 1280),
}
BALL_MODELS = {"v4_ball_v2": "ball_v2.pt"}


FONTS = {"archivo-latin.woff2", "archivo-tr.woff2"}


def available_models():
    return [{"id": key, "label": label, "resolution": size}
            for key, (filename, label, size) in MODELS.items()
            if (ROOT / "models" / filename).is_file()
            and (key not in BALL_MODELS or (ROOT / "models" / BALL_MODELS[key]).is_file())]


class App:
    def __init__(self):
        self.files = sorted(INPUT.glob("*.mp4"),key=lambda f:(f.stem != "Sunum", f.name))
        self.token = "/" + secrets.token_hex(16) + "/"
        self.stop = Event()
        self.lock = Lock()
        self.state = {"phase":"idle"}
        reports = [p for p in OUTPUT.glob("*/rapor.html")
                   if not p.parent.name.startswith(".") and (p.parent/"analiz.mp4").is_file()
                   and (p.parent/"ozet.json").is_file()]
        if reports:
            self.completed(max(reports, key=lambda p:p.stat().st_mtime_ns).parent)

    def completed(self, folder):
        relative = folder.relative_to(OUTPUT).as_posix()
        self.state = {"phase":"done", "folder":folder.name,
                      "report":"outputs/"+quote(relative)+"/rapor.html"}

    def read_frame(self, index):
        capture = cv2.VideoCapture(str(self.files[index]))
        try:
            ok, frame = capture.read()
            if not ok:
                raise ValueError("Video açılamadı.")
            w = min(frame.shape[1],1152)
            return cv2.resize(frame,(w,round(w*frame.shape[0]/frame.shape[1])))
        finally:
            capture.release()

    def start(self, body):
        with self.lock:
            if self.state["phase"]=="running":
                raise ValueError("Analiz sürüyor.")
            args = parser().parse_args([])
            index = int(body["index"])
            args.input = str(self.files[index])
            args.seconds = int(body.get("seconds",0)) or None
            key = body.get("model", "default")
            if not isinstance(key, str) or key not in MODELS:
                raise ValueError("Geçersiz model seçimi.")
            filename, _, default_size = MODELS[key]
            args.model = ROOT / "models" / filename
            if not args.model.is_file():
                raise ValueError(f"Model bulunamadı. models klasörünü kontrol et ({filename}).")
            if key in BALL_MODELS:
                args.ball_model = ROOT / "models" / BALL_MODELS[key]
                if not args.ball_model.is_file():
                    raise ValueError(f"Top modeli bulunamadı ({args.ball_model.name}).")
            args.imgsz = int(body.get("resolution",default_size))
            args.bib = body.get("bib") or None
            args.no_roster = body.get("roster") == "off"
            args.no_map = body.get("view")=="none"
            if args.imgsz not in (640,960,1280) or args.bib not in [None,"none",*BIBS]:
                raise ValueError("Model ayarlarını kontrol et.")
            profile = None
            if body.get("view")=="manual":
                profile = self.custom(index, body)
                if body.get("save"):
                    self.save(index, profile)
            self.stop.clear()
            self.state={"phase":"running","n":0,"limit":0,"seconds":args.seconds}
            Thread(target=self.analyze,args=(args,profile),daemon=False).start()

    def custom(self, index, body):
        h,w = self.read_frame(index).shape[:2]
        code = profile_key(self.files[index])
        profile = custom_profile(body["roi"], body["anchors"], (w,h), f"Özel kamera · {code}"[:32])
        if body.get("bib") and body["bib"] != "none":
            profile["bib"] = body["bib"]
        return profile

    def calibrate(self, body):
        profile = self.custom(int(body["index"]), body)
        view = ViewTransformer(profile, tuple(profile["size"]))
        return {"lines": view.lines(), "radial": profile["radial"], "residual": profile["residual"]}

    def save(self, index, profile):
        """Remember a manual calibration for this clip code in cameras.json."""
        code = profile_key(self.files[index])
        profiles = json.loads(PRESETS.read_text(encoding="utf-8-sig"))
        profiles[code] = {k: v for k, v in profile.items() if k != "residual"}
        temp = PRESETS.with_suffix(".tmp")
        temp.write_text(json.dumps(profiles, ensure_ascii=False, indent=1), encoding="utf-8")
        temp.replace(PRESETS)

    def analyze(self, args, profile):
        def progress(n,limit,stage="detect"):
            self.state={"phase":"running","n":n,"limit":limit,"stage":stage,"seconds":args.seconds}
        try:
            folder=run(args,progress=progress,cancelled=self.stop,custom_profile=profile)
            self.completed(folder)
        except Exception as e:
            self.state={"phase":"error","message":str(e)}


class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):
        pass

    def respond(self, data, mime="application/json", code=200):
        if not isinstance(data,bytes):
            data=json.dumps(data,ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type",mime)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("X-Frame-Options","DENY")
        self.end_headers()
        if self.command!="HEAD":
            self.wfile.write(data)

    def output(self, route):
        types = {"rapor.html":"text/html; charset=utf-8", "onizleme.jpg":"image/jpeg",
                 "analiz.mp4":"video/mp4", "karsilastirma.mp4":"video/mp4",
                 "analiz.webm":"video/webm", "karsilastirma.webm":"video/webm",
                 "ozet.json":"application/json",
                 "top.csv":"text/csv; charset=utf-8", "oyuncular.csv":"text/csv; charset=utf-8"}
        if route == "raporlar.html":
            return self.respond(catalog(OUTPUT).read_bytes(),"text/html; charset=utf-8")
        parts = unquote(route).split("/")
        if (len(parts)<2 or parts[-1] not in types or
                any(not x or x.startswith(".") or "\\" in x or ":" in x or "\0" in x for x in parts)):
            return self.send_error(404)
        file = OUTPUT.joinpath(*parts).resolve()
        if (not file.is_relative_to(OUTPUT.resolve()) or not file.is_file()
                or not (file.parent/"ozet.json").is_file()):
            return self.send_error(404)
        size = file.stat().st_size
        first,last = 0,size-1
        requested = self.headers.get("Range") if types[parts[-1]].startswith("video/") else None
        if requested:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)",requested)
            if match and any(match.groups()):
                left,right = match.groups()
                first = int(left) if left else max(0,size-int(right))
                last = min(last,int(right)) if left and right else last
            else:
                first = size
            if first>last:
                self.send_response(416)
                self.send_header("Content-Range",f"bytes */{size}")
                self.end_headers()
                return
        self.send_response(206 if requested else 200)
        self.send_header("Content-Type",types[parts[-1]])
        self.send_header("Content-Length",str(last-first+1))
        self.send_header("Cache-Control","no-store")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("X-Content-Type-Options","nosniff")
        if types[parts[-1]].startswith("video/"):
            self.send_header("Accept-Ranges","bytes")
        if requested:
            self.send_header("Content-Range",f"bytes {first}-{last}/{size}")
        self.end_headers()
        if self.command=="HEAD":
            return
        with file.open("rb") as stream:
            stream.seek(first)
            remaining = last-first+1
            while remaining:
                chunk = stream.read(min(remaining,256*1024))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def handle_route(self, post):
        app=self.server.app
        if (not self.path.startswith(app.token) or
                self.headers.get("Host")!=f"127.0.0.1:{self.server.server_port}"):
            return self.send_error(404)
        path=urlsplit(self.path).path[len(app.token):]
        try:
            if not post:
                if path.startswith("outputs/"):
                    return self.output(path[len("outputs/"):])
                if path.startswith("assets/fonts/") and path[13:] in FONTS:
                    return self.respond((ROOT/"assets"/"fonts"/path[13:]).read_bytes(),"font/woff2")
                if not path:
                    return self.respond((ROOT/"panel.html").read_bytes(),"text/html; charset=utf-8")
                if path=="izle":
                    page=(ROOT/"IZLE.html").read_text(encoding="utf-8")
                    return self.respond(page.replace("output_videos/","outputs/").encode("utf-8"),"text/html; charset=utf-8")
                if path=="inputs":
                    return self.respond([{"name":p.name,"profile":load_profile(p)} for p in app.files])
                if path=="models":
                    return self.respond(available_models())
                if path=="status":
                    return self.respond(app.state)
                if path.startswith("preview/"):
                    frame=app.read_frame(int(path.split("/")[1]))
                    return self.respond(cv2.imencode(".jpg",frame)[1].tobytes(),"image/jpeg")
            else:
                length=int(self.headers.get("Content-Length",0))
                if not 0<length<=16384 or self.headers.get("Content-Type")!="application/json":
                    return self.send_error(400)
                data=json.loads(self.rfile.read(length))
                if path=="calibrate":
                    return self.respond(app.calibrate(data))
                if path=="start":
                    app.start(data)
                elif path=="stop":
                    app.stop.set()
                else:
                    return self.send_error(404)
                return self.respond({"ok":True})
            self.send_error(404)
        except (ConnectionResetError,ConnectionAbortedError,BrokenPipeError):
            return
        except (OSError,TypeError,ValueError,KeyError,IndexError,cv2.error) as exc:
            self.respond({"error":str(exc)},code=400)

    def do_HEAD(self):
        self.handle_route(False)

    def do_GET(self):
        self.handle_route(False)

    def do_POST(self):
        self.handle_route(True)


def server(port=0):
    http = ThreadingHTTPServer(("127.0.0.1",port),Handler)
    http.app=App()
    return http


if __name__=="__main__":
    cv2.setNumThreads(2)
    with server() as http:
        url=f"http://127.0.0.1:{http.server_port}"+http.app.token
        print("Halı Saha Analiz",url,"\nKapatmak için Ctrl+C",flush=True)
        webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            http.app.stop.set()
