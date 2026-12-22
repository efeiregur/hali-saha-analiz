"""Çift kamera maçından top etiketleme parçaları üret (Roboflow için ön etiketli).

Küçültülmüş 1280 karede uzak top 3-7 piksele iner ve model onu göremez. Bu betik
kaynak karelerden 1280x1280 parçaları doğal çözünürlükte keser. Böylece top
10-20 piksel kalır ve eğitimdeki görünüş, parçalı (tiled) çıkarımla aynı olur.
Ön etiketler halisaha.ball_tiles.detect_tiles ile bulunur (tam kare + uzak şerit parçaları).

İki açının asıl faydası: bir kamera topu net görüp öteki kaçırdığında topun
saha konumu öteki kameraya izdüşürülür ve o bölge "kaçırılan" parça olarak
kesilir. Bunlar modelin en çok öğreneceği zor örneklerdir. Yerdeki top için
izdüşüm iyidir, havadaki topta sapar. Parça geniş olduğu için yine içinde kalır.

Parça türleri (dosya adının sonunda):
  _hit   iki kamerada da top var veya güvenli tespit (ön etiket büyük olasılıkla doğru)
  _low   düşük güvenli aday (Roboflow'da kontrol et, yanlışsa sil)
  _miss  öteki kamera topu gördü, bu kamera görmedi (topu elle işaretle)
  _neg   topsuz rastgele saha parçası (gerçekten top yoksa boş bırak)

Dosya adları PitchVision_Top_Colab defterine uyar: fm1912b2_f031250_c1_x1080y0_hit.jpg
Defter "_f" öncesini maç kimliği sayar. Tek uzun maç bölmeleri bozmasın diye kimlik
10 dakikalık bloktur (b0..b5). Aynı anın iki açısı aynı blokta, yani aynı bölümde kalır.

Kullanım (proje kökünden):
    .venv\\Scripts\\python.exe data_prep\\ball_tiles_4k.py --step 6
"""
import argparse
import json
import random
import zipfile
from pathlib import Path

import av
import cv2
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from halisaha.ball_tiles import detect_tiles

ROOT = Path(__file__).resolve().parents[1]
T = 1280
TILES = [(x, y) for y in (0, 880) for x in (0, 1080, 2160, 2560)]
NAMES = ['ball']


def detect(model, img, ball_id, player_id, vt, cam, history, moment):
    d = detect_tiles(model, img, ball_id)
    balls = d[d[:, 5] == ball_id]
    balls = balls[np.argsort(-balls[:, 4])]
    # Topa benzemeyen uzun kutuları ele (çizgi parçası, ayakkabı).
    w, h = balls[:, 2]-balls[:, 0], balls[:, 3]-balls[:, 1]
    balls = balls[(np.minimum(w, h) >= .55*np.maximum(w, h)) & (np.maximum(w, h) < 90)]
    # Yedek toplar (köşedeki top, kenarda bekleyen toplar) uzun süre aynı pikselde durur.
    # Son 20 örneğin en az 3'ünde 40 piksel yakınında aday varsa duran top say ve ele.
    # Havadaki ve ağdaki topları korumak için saha sınırı geniş tutulur.
    keep = []
    for b in balls:
        cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
        moments = {m for m, x, y in history if abs(x-cx) < 40 and abs(y-cy) < 40}
        uv = vt[cam].raw(ground(b))
        keep.append(len(moments) < 3 and uv is not None and min(uv) >= -.15 and max(uv) <= 1.15)
    history.extend((moment, (b[0]+b[2])/2, (b[1]+b[3])/2) for b in balls if b[4] >= .1)
    while history and history[0][0] < moment - 20:
        history.pop(0)
    balls = balls[np.array(keep, bool)] if len(balls) else balls
    players = d[(d[:, 5] == player_id) & (d[:, 4] >= .35)]
    return balls, players


def views():
    from halisaha.dual import view
    return {c: view(c) for c in (1, 2)}


def ground(box):
    return ((box[0]+box[2])/2/3, box[3]/3)   # Kaynak -> dual.py referansı (1280x720)


def crop_origin(cx, cy, rng):
    # Top parçanın ortasında sabit kalmasın; kenarlardan 120 piksel içeride olsun.
    x = int(np.clip(cx - rng.uniform(120, T-120), 0, 3840-T))
    y = int(np.clip(cy - rng.uniform(120, T-120), 0, 2160-T))
    return x, y


def yolo_lines(boxes_by_cls, x0, y0):
    lines = []
    for cls, boxes in boxes_by_cls:
        for b in boxes:
            l, t, r, btm = np.clip([b[0]-x0, b[1]-y0, b[2]-x0, b[3]-y0], 0, T)
            if (r-l) < 3 or (btm-t) < 3:
                continue
            # Parça kenarında yarısından fazlası kesilen oyuncuyu etiketleme.
            if cls == 1 and (r-l)*(btm-t) < .5*(b[2]-b[0])*(b[3]-b[1]):
                continue
            lines.append(f'{cls} {(l+r)/2/T:.6f} {(t+btm)/2/T:.6f} {(r-l)/T:.6f} {(btm-t)/T:.6f}')
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--videos', nargs=2, default=['input_videos/full_match_cam1.mp4',
                                                   'input_videos/full_match_cam2.mp4'])
    ap.add_argument('--tag', default='fm1912')
    ap.add_argument('--model', default='models/best.pt')
    ap.add_argument('--step', type=float, default=6, help='saniye; 2nin katı (anahtar kare) hızlıdır')
    ap.add_argument('--start', type=float, default=0)
    ap.add_argument('--end', type=float, default=None)
    ap.add_argument('--hit', type=float, default=.30)
    ap.add_argument('--neg-every', type=int, default=6)
    ap.add_argument('--out', default='dataset/ball_4k')
    ap.add_argument('--players', action='store_true', help='oyuncu ön etiketlerini de yaz (varsayılan: yalnızca top)')
    ap.add_argument('--no-pack', action='store_true', help='ZIP yazma (paralel çalıştırırken)')
    ap.add_argument('--pack-only', action='store_true', help='yalnızca klasördeki parçalardan ZIP yaz')
    args = ap.parse_args()

    out = ROOT / args.out
    if args.pack_only:
        return pack(out, args.players)
    rng = random.Random(int(args.start) + 42)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    (out / 'labels').mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    model = YOLO(str(ROOT / args.model))
    ids = {v.lower(): k for k, v in model.names.items()}
    ball_id, player_id = ids['ball'], ids['player']
    vt = views()

    conts = [av.open(str(ROOT / v)) for v in args.videos]
    streams = [c.streams.video[0] for c in conts]
    duration = min(float(s.duration * s.time_base) for s in streams)
    end = min(args.end or duration, duration - 1)
    history = ([], [])
    stats, log = dict(hit=0, low=0, miss=0, neg=0, moments=0), []
    t = args.start
    while t < end:
        frames = []
        for c, s in zip(conts, streams):
            c.seek(int(t / s.time_base), stream=s, backward=True)
            f = next(f for f in c.decode(s) if f.time >= t - .02)
            frames.append((f.time, f.to_ndarray(format='bgr24')))
        stats['moments'] += 1
        det = [detect(model, img, ball_id, player_id, vt, k+1, history[k], stats['moments']) for k, (_, img) in enumerate(frames)]
        for cam in (0, 1):
            other = 1 - cam
            time, img = frames[cam]
            balls, players = det[cam]
            fidx = int(round(time * 25))
            name = f'{args.tag}b{int(time // 600)}_f{fidx:06d}_c{cam+1}'
            jobs = []
            best = balls[0] if len(balls) else None
            ob = det[other][0][0] if len(det[other][0]) else None
            # Öteki kameradaki güvenli topun bu kameradaki beklenen yeri
            expect = None
            if ob is not None and ob[4] >= args.hit:
                uv = vt[other+1].raw(ground(ob))
                if uv is not None and -.05 <= min(uv) and max(uv) <= 1.05:
                    px = vt[cam+1].pixel(uv)
                    if px is not None and 0 <= px[0] < 1280 and 0 <= px[1] < 720:
                        expect = np.array(px) * 3
            if best is not None and best[4] >= args.hit:
                jobs.append(('hit', (best[0]+best[2])/2, (best[1]+best[3])/2, balls[:1]))
            elif expect is not None:
                near = [b for b in balls if np.hypot((b[0]+b[2])/2-expect[0], (b[1]+b[3])/2-expect[1]) < 250]
                if near:
                    b = near[0]
                    jobs.append(('hit', (b[0]+b[2])/2, (b[1]+b[3])/2, np.array([b])))
                else:
                    jobs.append(('miss', expect[0], expect[1], balls[:0]))
            elif best is not None and best[4] >= .08:
                jobs.append(('low', (best[0]+best[2])/2, (best[1]+best[3])/2, balls[:1]))
            if stats['moments'] % args.neg_every == cam * (args.neg_every // 2):
                x, y = TILES[rng.randrange(len(TILES))]
                if not any(x <= (b[0]+b[2])/2 < x+T and y <= (b[1]+b[3])/2 < y+T for b in balls):
                    jobs.append(('neg', x + T/2, y + T/2, balls[:0]))
            for kind, cx, cy, bl in jobs:
                x0, y0 = (int(cx-T/2), int(cy-T/2)) if kind == 'neg' else crop_origin(cx, cy, rng)
                x0, y0 = int(np.clip(x0, 0, 3840-T)), int(np.clip(y0, 0, 2160-T))
                stem = f'{name}_x{x0}y{y0}_{kind}'
                tile = img[y0:y0+T, x0:x0+T]
                cv2.imencode('.jpg', tile, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(out/'images'/f'{stem}.jpg'))
                lines = yolo_lines([(0, bl)] + ([(1, players)] if args.players else []), x0, y0)
                (out/'labels'/f'{stem}.txt').write_text('\n'.join(lines) + ('\n' if lines else ''))
                stats[kind] += 1
                log.append(dict(file=stem, time=round(time, 3), kind=kind,
                                conf=float(bl[0][4]) if len(bl) else None))
        print(f"{t:7.0f} s  " + '  '.join(f'{k} {v}' for k, v in stats.items()), flush=True)
        t += args.step
    for c in conts:
        c.close()
    (out/f'parcalar_{int(args.start):05d}.json').write_text(json.dumps(dict(stats=stats, items=log), indent=1))
    print('Bitti:', stats)
    if not args.no_pack:
        pack(out, args.players)


def pack(out, players=False):
    """data.yaml, classes.txt ve Roboflow'a sürüklenecek ZIP'i klasördeki tüm parçalardan yaz."""
    names = NAMES + (['player'] if players else [])
    (out/'data.yaml').write_text('names:\n' + ''.join(f'  {i}: {n}\n' for i, n in enumerate(names)) +
                                 f'nc: {len(names)}\n', encoding='utf-8')
    (out/'classes.txt').write_text('\n'.join(names) + '\n')
    zpath = out.with_suffix('.zip')
    images = sorted((out/'images').glob('*.jpg'))
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_STORED) as z:
        z.write(out/'data.yaml', 'data.yaml')
        z.write(out/'classes.txt', 'classes.txt')
        for p in images:
            z.write(p, f'train/images/{p.name}')
            z.write(out/'labels'/f'{p.stem}.txt', f'train/labels/{p.stem}.txt')
    print(len(images), 'parça ->', zpath)


if __name__ == '__main__':
    main()
