"""Check available local inputs without requiring the presentation bundle."""
from pathlib import Path
import av
from halisaha.detection import Detector
from panel import App

av.codec.Codec("libx264", "w")
app = App()
v4 = Path("models/PitchVision_V4.pt")
ball = Path("models/ball_v2.pt")
model = v4 if v4.is_file() else Path("models/best.pt")
if app.files and model.is_file():
    index = next((i for i, f in enumerate(app.files) if f.stem.endswith("23911040")), 0)
    frame = app.read_frame(index)
    detector = Detector(model, 960, "cpu", ball if v4.is_file() and ball.is_file() else None)
    print("Video ve model kontrolü tamamlandı.", len(detector(frame)), "aday kutu.")
else:
    print("Analiz için models klasörüne model ve input_videos klasörüne MP4 ekle.")
