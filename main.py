"""Halı Saha Analiz. One camera, bounded memory, no precomputed match stubs."""
import argparse
import math
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp, TemporaryFile
import time

os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("YOLO_AUTOINSTALL", "false")

import cv2

from halisaha.stats import Analytics
from halisaha.ball_recovery import LocalBall
from halisaha.camera_profiles import camera_number
from halisaha.overlay import Broadcast
from halisaha.teams import BIBS, TeamAssigner
from halisaha.detection import Detector, extract
from halisaha.tracking import Tracker
from halisaha.roster import Roster
from halisaha.smoothing import MatchLog, stabilized
from halisaha.video import VideoWriter
from halisaha.pitch import ViewTransformer, calibrate, load_profile


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input_videos"


def resolve_video(value):
    videos = sorted(INPUT.glob("*.mp4"), key=lambda p: p.stat().st_size)
    if value is None:
        if not videos:
            raise FileNotFoundError("input_videos klasöründe MP4 bulunamadı. --input ile video seç.")
        return next((p for p in videos if p.stem.endswith("23911040")), videos[0])
    path = Path(value)
    for candidate in [path, INPUT/path]:
        if candidate.is_file():
            return candidate.resolve()
    matches = [p for p in videos if p.stem.split("-")[-1]==value]
    if len(matches)!=1:
        raise FileNotFoundError(f"Video bulunamadı: {value}. --list ile listele.")
    return matches[0]


def parser():
    p = argparse.ArgumentParser(description="Halı Saha Analiz • maç analizi")
    p.add_argument("--list", action="store_true", help="Video kodlarını ve kayıtlı kameraları göster")
    p.add_argument("--input", "-i", help="MP4 dosyası veya --list çıktısındaki kod")
    p.add_argument("--output", "-o", type=Path, help="Yeni çıktı klasörü")
    p.add_argument("--model", type=Path, default=ROOT/"models"/"best.pt")
    p.add_argument("--ball-model", type=Path, help="Top için ayrı tek sınıflı model (1280)")
    p.add_argument("--start", type=float, default=0, help="Başlangıç (saniye)")
    p.add_argument("--seconds", type=float, help="İşlenecek süre (varsayılan: tamamı)")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--device", help="cpu veya CUDA aygıtı (ör. 0)")
    p.add_argument("--bib", choices=[*BIBS, "none"], help="Yelek rengi")
    p.add_argument("--no-roster", action="store_true", help="Sabit 7'şer kişilik kadroyu kapat")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--no-map", action="store_true", help="Kalibrasyonu kapat")
    group.add_argument("--calibration", type=Path, help="Kamera JSON profili")
    group.add_argument("--calibrate", type=Path, help="Dört köşeyi tıklayıp yeni JSON oluştur")
    p.add_argument("--pitch-m", type=float, nargs=2, metavar=("EN","BOY"), help="Gerçek saha ölçüleri (metre)")
    return p


def destination(video, requested):
    if requested:
        if requested.exists():
            raise FileExistsError(f"Çıktı klasörü zaten var: {requested}")
        return requested.resolve()
    name = video.stem.split("-")[-1]
    folder = ROOT/"output_videos"/name
    idx = 1
    while folder.exists():
        idx += 1
        folder = folder.with_name(f"{name}_{idx}")
    return folder


def run(args, detector_factory=Detector, progress=None, cancelled=None, custom_profile=None):
    if args.list:
        for path in sorted(INPUT.glob("*.mp4")):
            view = "2D" if load_profile(path) else "--"
            print(f"{path.stem.split('-')[-1]:12} {view}  {path.name}")
        return
    if (not math.isfinite(args.start) or args.start<0 or args.imgsz<32 or
            (args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds<=0))):
        raise ValueError("Başlangıç negatif olamaz. Süre pozitif, imgsz en az 32 olmalı.")
    video = resolve_video(args.input)
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise ValueError(f"Video açılamadı: {video}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or not 0<fps<=240:
            raise ValueError("Geçerli bir sabit kare hızı okunamadı.")
        start, total = round(args.start*fps), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if start and (total>0 and start>=total or not cap.set(cv2.CAP_PROP_POS_FRAMES,start)):
            raise ValueError("Başlangıç karesine gidilemedi.")
        ok, first = cap.read()
        if not ok:
            raise ValueError("İlk video karesi okunamadı.")
        if args.calibrate:
            calibrate(first, args.calibrate)
            return
        limit = max(1,round(args.seconds*fps)) if args.seconds is not None else None
        count = max(0,total-start)
        if limit:
            count = min(limit,count) if count else limit
        size = first.shape[1],first.shape[0]
        profile = None if args.no_map else (custom_profile or load_profile(video,args.calibration))
        pitch = ViewTransformer(profile,size)
        if args.pitch_m and (not pitch.enabled or not all(math.isfinite(v) and v>0 for v in args.pitch_m)):
            raise ValueError("Metre hesabı için saha kalibrasyonu ve pozitif ölçüler gerekli.")
        bib = args.bib or (profile or {}).get("bib")
        if bib=="none":
            bib = None
        target = destination(video, args.output)
        print(f"{video.name} | {fps:.3f} fps | {count or '?'} kare | 2D: {pitch.enabled} | yelek: {bib}",flush=True)
        options = {"ball_path": args.ball_model} if args.ball_model else {}
        detector = detector_factory(args.model,args.imgsz,args.device,**options)
        teams = TeamAssigner(bib)
        tracker = Tracker(fps,size[0],pitch=pitch, ball_start=.20 if args.ball_model else .14)
        recovery = (LocalBall(fps,size[0]) if args.ball_model and pitch.enabled and
                    size == (3840,2160) and camera_number(video.stem) else None)
        display = Broadcast(size,fps,count,profile,bib,start)
        target.parent.mkdir(parents=True,exist_ok=True)
        temp = Path(mkdtemp(prefix=".pitchvision-",dir=target.parent))
        try:
            stats = Analytics(temp,fps,pitch,args.pitch_m,video.name)
            begin = time.monotonic()
            best = -1
            n = 0

            def render(scene, image):
                nonlocal best
                owner, positions, location = stats.update(scene)
                output = display.render(display.resize(image),scene,owner,positions,location,stats)
                writer.write(output)
                score = min(12,len(scene.players)) + 5*bool(owner)
                if scene.ball and not scene.ball.inferred:
                    score += 12+round(scene.ball.score*18)
                if score>best:
                    success, jpg = cv2.imencode(".jpg",output,[cv2.IMWRITE_JPEG_QUALITY,92])
                    if success:
                        jpg.tofile(temp/"onizleme.jpg")
                        best = score

            try:
                with TemporaryFile(mode="w+", encoding="utf-8", dir=temp) as log, TemporaryFile(dir=temp) as raw:
                    match = MatchLog(log)
                    roster = Roster(raw, fps, pitch, bib) if bib and pitch.enabled and not args.no_roster else None
                    frame = first
                    while True:
                        if cancelled is not None and cancelled.is_set():
                            raise InterruptedError("Analiz durduruldu.")
                        if frame.shape != first.shape:
                            raise ValueError("Video ortasında çözünürlük değişti.")
                        boxes = detector(frame)
                        outside = []
                        people, balls = extract(frame,boxes,detector.names,pitch,teams,outside=outside)
                        if roster:
                            roster.record(frame, people)
                            people = []  # The online tracker handles only the ball in roster mode.
                        if recovery is not None:
                            balls = recovery.candidates(frame,n,tracker,balls,outside,getattr(detector,"rescan",None))
                        ready = tracker.push(n,people,balls,outside=outside)
                        if recovery is not None:
                            recovery.observe(frame,n,tracker.pending[-1].ball)
                        if ready is not None:
                            match.record(ready)
                        n += 1
                        if progress and (n==1 or n%5==0):
                            progress(n, count, "detect")
                        if n==1 or n%100==0:
                            print(f"{n}/{count or '?'} kare  |  {time.monotonic()-begin:.1f} sn",flush=True)
                        if limit and n>=limit:
                            break
                        ok, frame = cap.read()
                        if not ok:
                            break
                    while tracker.pending:
                        match.record(tracker.pop())
                    if count and n < count-1 and total>0:
                        raise ValueError(f"Video beklenenden erken kesildi ({n}/{count} kare).")

                    # Resolve every track first, then decode the same frames for
                    # drawing. Run the detector only once, even for long matches.
                    cap.release()
                    cap = cv2.VideoCapture(str(video))
                    if not cap.isOpened() or (start and not cap.set(cv2.CAP_PROP_POS_FRAMES,start)):
                        raise ValueError("Çizim için başlangıç karesine gidilemedi.")
                    display.count = n
                    scenes = match.scenes()
                    if roster:
                        scenes = roster.resolve(scenes, cancelled)
                    with VideoWriter(temp/"analiz.mp4",fps) as writer:
                        for scene in stabilized(scenes,pitch,fps):
                            if cancelled is not None and cancelled.is_set():
                                raise InterruptedError("Analiz durduruldu.")
                            ok, frame = cap.read()
                            if not ok:
                                raise ValueError("Çizim sırasında video kesildi.")
                            render(scene, frame)
                            if progress and (scene.index%5==0 or scene.index+1==n):
                                progress(scene.index+1, n, "render")
                    if stats.total != n:
                        raise ValueError("Çizilen kare sayısı kaynakla uyuşmuyor.")
                stats.save(dict(start_frame=start, bib=bib, model=args.model.name,
                                ball_model=args.ball_model.name if args.ball_model else None,
                                ball_imgsz=1280 if args.ball_model else None,
                                local_recovery=recovery is not None, ball_tiles=bool(args.ball_model and size == (3840,2160)),
                                imgsz=args.imgsz, calibration=profile, stabilized=True, roster=bool(roster)))
            finally:
                stats.close()
            if target.exists():
                raise FileExistsError(f"Çıktı klasörü zaten var: {target}")
            temp.rename(target)
            print(f"Tamamlandı: {target} | {n} kare | top {stats.seen} tespit, {stats.interpolated} tahmin",flush=True)
            return target
        finally:
            if temp.exists():
                shutil.rmtree(temp)
    finally:
        cap.release()


def main():
    cv2.setNumThreads(2)
    try:
        run(parser().parse_args())
    except (OSError, ValueError, RuntimeError, cv2.error) as e:
        raise SystemExit(f"Hata: {e}") from e


if __name__ == "__main__":
    main()
