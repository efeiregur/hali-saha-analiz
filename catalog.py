"""Create an offline overview. Each card links to a self-contained match directory."""
from html import escape
import json
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent / "output_videos"
HEADER = """<!doctype html><html lang="tr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>PitchVision · Maçlar</title>
<style>
*{box-sizing:border-box}body{max-width:1540px;margin:auto;background:#0b121b;color:#f5faff;padding:30px 4vw;font:16px/1.4 "Segoe UI",Arial,sans-serif}
header,section,footer{display:flex;align-items:center;justify-content:space-between;gap:12px}header{border-bottom:1px solid #283845;padding-bottom:22px}
header b{font-size:25px;letter-spacing:-1px}i{display:inline-block;width:9px;height:23px;background:#57f5b0;transform:skew(-23deg);box-shadow:13px 0 #57f5b0;margin:0 26px 0 7px;vertical-align:-2px}
small,p{color:#a9bece}h1{font-size:36px;margin:32px 0 5px;letter-spacing:-1px}p{margin:0 0 23px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(400px,100%),1fr));gap:21px}
article{background:#14202b;overflow:hidden;border-radius:16px;border:1px solid #263847}
article:hover{border-color:#57f5b0}img{width:100%;display:block;aspect-ratio:16/9;object-fit:contain;background:#0b121b}
a{color:inherit;text-decoration:none}section,footer{padding:14px 19px}section b{font-size:20px}footer{border-top:1px solid #263847;color:#57f5b0;font-size:15px}
footer a:last-child{color:#b9cfda}a:hover{text-decoration:underline}article small{display:block;margin-top:5px}section div:last-child{white-space:nowrap}
</style>
<header><b><i></i>PitchVision</b><small>Halı saha analizi</small></header>"""


def catalog(root=ROOT):
    cards = []
    for file in sorted(root.rglob("ozet.json"),key=lambda p:p.stat().st_mtime_ns,reverse=True):
        rel = file.parent.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        folder = quote(rel.as_posix())
        try:
            d = json.loads(file.read_text(encoding="utf-8"))
            profile = d.get("calibration") or {}
            title = escape(profile.get("name") or file.parent.name)
            frames = int(d["frames"])
            duration = float(d["duration_s"])
            source = escape(Path(d["source"]).stem.split("-")[-1])
            fps = float(d["fps"])
        except (KeyError,TypeError,OSError,ValueError):
            continue
        demo = "2D harita" if d.get("calibrated") else "Kamera"
        if d.get("roster"):
            demo += " · 7’ye 7"
        elif d.get("stabilized"):
            demo += " · Sabit renkler"
        model = escape(str(d.get("model") or ""))
        if model and d.get("imgsz"):
            model += " · " + escape(str(d["imgsz"]))
        model_line = f"<small>{model}</small>" if model else ""
        cards.append(f"""<article><a href="{folder}/rapor.html">
        <img src="{folder}/onizleme.jpg" alt="{title} maç önizlemesi">
        <section><div><b>{title}</b><small>{source} · {frames} kare · {fps:g} fps</small>{model_line}</div>
        <div>{duration:.1f} sn<small>{demo}</small></div></section></a>
        <footer><a href="{folder}/rapor.html">Raporu incele →</a><a href="{folder}/analiz.mp4">Videoyu oynat</a></footer></article>""")
    page = root/"raporlar.html"
    page.write_text(HEADER+f"<h1>Maçlar</h1><p>{len(cards)} analiz · Oyuncu takibi, konum yoğunluğu ve top verileri</p><main>"
                    +"".join(cards)+"</main></html>",encoding="utf-8")
    return page


if __name__ == "__main__":
    print(catalog())
