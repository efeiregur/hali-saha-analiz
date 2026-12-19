"""Inspect raw detection counts for a single frame without saving model artifacts."""
import argparse
from collections import Counter
import cv2
from main import Detector, ROOT, resolve_video


def main():
    cli = argparse.ArgumentParser(description="Tek karede model kontrolü")
    cli.add_argument("--input")
    cli.add_argument("--frame", type=int, default=0)
    args = cli.parse_args()
    path = resolve_video(args.input)
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES,args.frame)
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise SystemExit("Kare okunamadı.")
    detector = Detector(ROOT/"models"/"best.pt",960,None)
    print(path.name, args.frame, Counter(detector.names[int(r[5])] for r in detector(image) if r[4]>=.25))


if __name__=="__main__":
    main()
