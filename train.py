"""Train the helmet/plate model:  python train.py path/to/data.yaml"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    model = YOLO("yolo26s.pt")
    model.train(data=sys.argv[1], epochs=80, imgsz=640, patience=20)
    dest = Path(__file__).with_name("models") / "best.pt"
    shutil.copy(model.trainer.best, dest)
    print("Saved", dest)
