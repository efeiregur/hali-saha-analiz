"""Top için kareyi iki ölçekte tara: tüm kare 1280'de, uzak şerit doğal çözünürlükte.

Kameradan uzak bölgede (karenin üstü) top kaynakta 10-20 piksel, 1280'e küçültünce
3-7 piksel olur ve model onu kaçırır. Yakın bölgede ise doğal çözünürlüklü parça
eller, eldivenler ve ayakkabılar yüzünden yanlış top üretir. Bu yüzden yalnızca
üst şerit parçalara bölünür; yakın bölge küçültülmüş tam kareden gelir.

19.12 maçının 04:30-05:30 bölümünde gözle doğrulanan 60+60 karede (best.pt, güven >= .15):
  kamera 1: 17 -> 37 kare topu buldu, kamera 2: 31 -> 34, iki kameradan en az biri: 36 -> 47.
"""
import numpy as np

T = 1280            # parça kenarı, modelin imgsz değeriyle aynı
FAR_Y = 900         # bu satırın üstündeki toplar parçalardan alınır (kaynak piksel)
FAR_TILES = [(0, 0), (1080, 0), (2160, 0), (2560, 0)]


def _predict(model, image, conf, device):
    r = model.predict(image, imgsz=T, conf=conf, device=device, verbose=False)[0]
    return r.boxes.data.cpu().numpy().reshape(-1, 6).copy()


def detect_tiles(model, frame, ball_id=0, conf=.05, small=None, device=None):
    """frame: BGR. small: aynı karenin 1280x720 hali (varsa tekrar küçültülmez).

    Dönen dizi kaynak piksel koordinatlarında [x1, y1, x2, y2, güven, sınıf] satırlarıdır.
    """
    import cv2
    h, w = frame.shape[:2]
    if (w, h) != (3840, 2160):
        raise ValueError("Bölgesel tarama için görüntü boyutu uygun değil")
    if small is None:
        small = cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA)
    full = _predict(model, small, conf, device)
    full[:, :4] *= 3
    parts = [full]
    for x, y in FAR_TILES:
        d = _predict(model, frame[y:y+T, x:x+T], conf, device)
        d = d[d[:, 5] == ball_id]
        d[:, [0, 2]] += x
        d[:, [1, 3]] += y
        parts.append(d[(d[:, 1]+d[:, 3])/2 < FAR_Y])
    d = np.concatenate(parts)
    balls = np.where(d[:, 5] == ball_id)[0]
    if len(balls) > 1:
        import torch
        from torchvision.ops import nms
        keep = nms(torch.tensor(d[balls, :4]), torch.tensor(d[balls, 4]), .3).numpy()
        drop = np.setdiff1d(np.arange(len(balls)), keep)
        d = np.delete(d, balls[drop], axis=0)
    return d
