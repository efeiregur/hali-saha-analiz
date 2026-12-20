"""Create an offline overview. Each row links to a self-contained match directory."""
from html import escape
import json
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1] / "output_videos"
HEADER = """<!doctype html><html lang="tr"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Halı Saha Analiz · Maçlar</title>
<style>
@font-face{font-family:Archivo;src:url(../assets/fonts/archivo-latin.woff2) format("woff2");font-weight:400 750;font-stretch:75% 100%;font-display:swap}
@font-face{font-family:Archivo;src:url(../assets/fonts/archivo-tr.woff2) format("woff2");font-weight:400 750;font-stretch:75% 100%;font-display:swap;unicode-range:U+011E-011F,U+0130-0131,U+015E-015F}
:root{--paper:#f3f4f1;--white:#fff;--ink:#15171a;--ink2:#474c52;--ink3:#686e75;--rule:#d6d9d3;--mark:#ffd60a;--font:Archivo,"Segoe UI",system-ui,sans-serif}
*{box-sizing:border-box}
html{background:var(--paper);color:var(--ink);font:15px/1.5 var(--font);font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
body{margin:0 auto;max-width:1280px;padding:0 32px 64px}
::selection{background:var(--mark)}:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
a{color:inherit;text-underline-offset:3px}
.top{display:flex;align-items:center;justify-content:space-between;gap:24px;padding:18px 0;border-bottom:2px solid var(--ink)}
.brand{display:flex;align-items:center;gap:10px;font-weight:720;font-stretch:80%;font-size:21px;letter-spacing:-.01em;text-decoration:none}
.brand svg{width:30px;height:20px;fill:none;stroke:currentColor;stroke-width:1.6}
.top nav a{padding:6px 12px;border-radius:3px;text-decoration:none;font-weight:560;color:var(--ink2)}.top nav a:hover{color:var(--ink);background:#e6e8e3}
.intro{display:flex;align-items:end;justify-content:space-between;gap:24px;padding:32px 0 18px;border-bottom:1px solid var(--ink)}
h1{font-size:40px;font-weight:720;font-stretch:80%;letter-spacing:-.01em;line-height:1.05;margin:0}
.intro p{margin:0;color:var(--ink2)}
article{display:grid;grid-template-columns:240px minmax(0,1fr) auto;gap:24px;align-items:center;padding:16px 0;border-bottom:1px solid var(--rule)}
article:hover{background:linear-gradient(90deg,transparent,#eaece7 8%,#eaece7 92%,transparent)}
article img{width:240px;aspect-ratio:16/9;object-fit:cover;display:block;border-radius:3px;background:#121413}
h2{font-size:22px;font-weight:700;font-stretch:80%;letter-spacing:-.01em;margin:0 0 4px}
h2 a{text-decoration:none}h2 a:hover{text-decoration:underline}
dl{display:flex;flex-wrap:wrap;gap:4px 22px;margin:0;font-size:14px}
dl div{display:flex;gap:6px}dt{color:var(--ink3)}dd{margin:0;color:var(--ink)}
.tag{display:inline-block;font-size:13px;font-weight:600;background:var(--white);border:1px solid var(--rule);border-radius:3px;padding:1px 7px;margin-top:8px}
.go{display:flex;flex-direction:column;gap:8px;align-items:stretch;min-width:150px}
.go a{text-align:center;font-weight:600;text-decoration:none;border:1px solid #b9bdb6;border-radius:4px;padding:7px 12px;background:var(--white)}
.go a:hover{border-color:var(--ink)}
.go a:first-child{background:var(--ink);color:var(--paper);border-color:var(--ink)}
.empty{padding:40px 0;color:var(--ink2)}
@media(max-width:760px){body{padding:0 16px 48px}.intro{display:block}.intro p{margin-top:8px}h1{font-size:30px}
article{grid-template-columns:1fr;gap:12px}article img{width:100%}.go{flex-direction:row}.go a{flex:1}}
</style>
<header class="top"><a class="brand" href="../"><svg viewBox="0 0 30 20" aria-hidden="true"><rect x="1" y="1" width="28" height="18" rx="1"/><path d="M15 1v18M1 6h4v8H1M29 6h-4v8h4"/><circle cx="15" cy="10" r="3.4"/></svg>Halı Saha Analiz</a><nav><a href="../">Yeni analiz</a></nav></header>"""


def catalog(root=ROOT):
    rows = []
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
        if d.get("ball_model"):
            model += " + " + escape(str(d["ball_model"]))
        model_line = f"<div><dt>Model</dt><dd>{model}</dd></div>" if model else ""
        rows.append(f"""<article><a href="{folder}/rapor.html" tabindex="-1"><img src="{folder}/onizleme.jpg" alt="{title} maç önizlemesi" loading="lazy"></a>
        <div><h2><a href="{folder}/rapor.html">{title}</a></h2>
        <dl><div><dt>Klip</dt><dd>{source}</dd></div><div><dt>Süre</dt><dd>{duration:.1f} sn</dd></div><div><dt>Kare</dt><dd>{frames} · {fps:g} fps</dd></div>{model_line}</dl>
        <span class="tag">{demo}</span></div>
        <div class="go"><a href="{folder}/rapor.html">Raporu incele</a><a href="{folder}/analiz.mp4">Videoyu oynat</a></div></article>""")
    page = root/"raporlar.html"
    body = "".join(rows) or '<p class="empty">Henüz analiz yok. Panelden yeni bir analiz başlat.</p>'
    page.write_text(HEADER+f'<div class="intro"><h1>Maçlar</h1><p>{len(rows)} analiz · Oyuncu takibi, konum yoğunluğu ve top verileri</p></div><main>'
                    +body+"</main></html>",encoding="utf-8")
    return page


if __name__ == "__main__":
    print(catalog())
