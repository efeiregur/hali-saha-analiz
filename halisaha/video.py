"""Constant-rate H.264 output. No dependency on an ffmpeg executable."""
from fractions import Fraction

import av


class VideoWriter:
    def __init__(self, path, fps):
        self.file = av.open(str(path), mode="w", options={"movflags": "+faststart"})
        self.stream = self.file.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
        self.stream.width, self.stream.height = 1920, 1080
        self.stream.pix_fmt = "yuv420p"
        self.stream.options = {"preset":"veryfast", "crf":"19"}
        self.stream.thread_count = 3

    def write(self, image):
        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        for packet in self.stream.encode(frame):
            self.file.mux(packet)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                for packet in self.stream.encode():
                    self.file.mux(packet)
        finally:
            self.file.close()
