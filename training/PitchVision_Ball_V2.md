# PitchVision • Top modeli V2

**Açık Colab defterinin sonuna üç yeni kod hücresi ekle.** V1’in çalıştığı oturumu kullan. İlk hücre, daha önce oluşturduğun `root`, `data`, `best`, `groups` ve `selected` değişkenlerini kullanıyor. Defterin başındaki yükleme ve eğitim hücrelerini tekrar çalıştırma.

## 1 · Eğitim karelerini seç

Bu hücre yalnızca V1 eğitim kümesinden seçim yapar. Doğrulama için aynı 283 kare kullanılır. Bağımsız 80 test karesini son seçimden sonraya saklıyoruz.

```python
from pathlib import Path
import random, tempfile, shutil, yaml, pandas as pd

v1 = Path(best)
assert v1.is_file() and Path(data).is_file(), "V1 veya veri dosyası bulunamadı."
train_keys, val_keys, test_keys = map(set, selected)
assert not (train_keys & val_keys or train_keys & test_keys or val_keys & test_keys)
assert "fm1912" in train_keys and len(groups["fm1912"]) == 978

rows2 = [(k, p, r) for k in sorted(train_keys - {"fm1912"})
         for p, r in groups[k]]
assert len(rows2) == 98
rng2 = random.Random(42)
for cam, n in [("c1", 41), ("c2", 40)]:
    for has_ball, count in [(True, n), (False, 49-n)]:
        pool = [(p, r) for p, r in groups["fm1912"]
                if f"_{cam}_" in p.name.lower() and bool(r) == has_ball]
        rows2.extend(("fm1912", p, r) for p, r in rng2.sample(pool, count))

v2 = Path(tempfile.mkdtemp(prefix="ball_v2_", dir=root))
(v2/"images").mkdir()
(v2/"labels").mkdir()
for i, (k, p, r) in enumerate(rows2):
    shutil.copyfile(p, v2/"images"/f"{i:04d}{p.suffix}")
    (v2/"labels"/f"{i:04d}.txt").write_text("\n".join(r))

cfg2 = yaml.safe_load(Path(data).read_text())
cfg2["train"] = str(v2/"images")
data2 = v2/"ball_v2.yaml"
data2.write_text(yaml.safe_dump(cfg2))
liste2 = pd.DataFrame([(k,p.name,bool(r)) for k,p,r in rows2],
                      columns=["mac","kaynak","top_var"])
liste2.to_csv(v2/"secim.csv", index_label="id")
assert len(rows2) == 196 and liste2.top_var.sum() == 134
print(liste2.groupby("mac").top_var.agg(["size","sum"]))
print(len(rows2), "kare,", liste2.top_var.sum(), "top etiketli")
```

**Beklenen çıktı** 196 kare, 134 top etiketli. Bunların 98'i beş farklı maçtan, diğer 98'i aynı 4K maçın iki kamerasından geliyor. Kamera başına 49 örnek var. 62 karede top etiketi yok. Dosyalar yeni bir geçici dizine kopyalanır. V1’in dosyaları korunur.

## 2 · V2’yi eğit

V1 ile aynı ön eğitimli YOLOv8s ağırlıklarını ve aynı eğitim ayarlarını kullanıyoruz. Giriş boyutu 1280, batch 4, en fazla 100 tur ve erken durdurma için bekleme süresi 20 tur. Bu denemede veri sayısı da azalır. Her turda yaklaşık 49 eğitim adımı vardır. 

```python
from ultralytics import YOLO
import torch

assert torch.cuda.is_available(), "GPU bağlı değil."
run2 = v2/"PitchVision_Ball_V2"
if run2.exists():
    raise RuntimeError("V2 klasörü var. Eğitim bittiyse sonraki hücreye geç.")
ayar = yaml.safe_load((v1.parents[1]/"args.yaml").read_text())
keys2 = """epochs patience imgsz batch workers seed amp cache optimizer lr0 lrf
cos_lr warmup_epochs mosaic close_mosaic mixup scale translate degrees
fliplr flipud hsv_h hsv_s hsv_v""".split()
m2 = YOLO("yolov8s.pt")
m2.train(data=str(data2), project=str(v2), name=run2.name,
         device=0, save=True, plots=True, **{k: ayar[k] for k in keys2})
best2 = Path(m2.trainer.best)
assert best2.is_file()
print("V2 hazır", best2)
```

**V2 hazır** mesajını gördüğünde üçüncü hücreye geç. Eğitimin ardından Colab oturumunu kapatmadan modeli indir.

## 3 · V1 ile V2’yi karşılaştır ve indir

İki model de aynı doğrulama kümesinde, her çözünürlük için aynı batch ayarıyla ölçülür. Bu hücreyi yeniden çalıştırmak eğitim başlatmaz.

```python
from google.colab import files

out2 = v2/"paket"
out2.mkdir(exist_ok=True)
shutil.copyfile(best2, out2/"ball_v2.pt")
shutil.copyfile(v2/"secim.csv", out2/"secim.csv")
for fn in ["args.yaml", "results.csv", "results.png", "BoxPR_curve.png"]:
    if (run2/fn).is_file():
        shutil.copyfile(run2/fn, out2/fn)

sonuclar2 = []
for size in (1280, 1920):
    for ad, pt in [("V1", v1), ("V2", best2)]:
        s = YOLO(str(pt)).val(
            data=str(data), split="val", imgsz=size, batch=2,
            device=0, plots=False, project=str(v2), name=f"{ad}_{size}"
        )
        sonuclar2.append([ad, size, s.box.mp, s.box.mr, s.box.map50, s.box.map])
tablo2 = pd.DataFrame(sonuclar2, columns=[
    "Model", "Boyut", "Precision", "Recall", "mAP50", "mAP50-95"])
print(tablo2.round(4).to_string(index=False))
tablo2.to_csv(out2/"karsilastirma.csv", index=False)
files.download(shutil.make_archive(str(v2/"PitchVision_Ball_V2"), "zip", out2))
```

### Sonuçları okuma

Aynı boyuttaki iki satırı karşılaştır. Recall yükselirse daha fazla gerçek top yakalanır. Precision düşerse tahminler içindeki hatalı tespitlerin oranı artar. mAP50 ve mAP50-95 farklı güven eşiklerindeki performansı özetler. Küçük farkların başka maçlarda da süreceğini varsayma. Eğitim örneği sayısı da değiştiği için olası farkı yalnızca maç dağılımına bağlayamayız.

ZIP’teki `ball_v2.pt` yalnızca top tespiti yapar. Oyuncu modelinin üzerine yazma. `secim.csv` hangi karelerin kullanıldığını, `karsilastirma.csv` dört doğrulama sonucunu gösterir. İndirme kesilirse aynı oturumda yalnızca son hücrenin en alttaki `files.download(...)` satırını yeniden çalıştırabilirsin.
