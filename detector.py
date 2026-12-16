"""Runs the YOLO models on one frame and feeds violations to the log."""
from pathlib import Path

import cv2
from ultralytics import YOLO

from core import bike_plate, class_role, crop, read_plate, rider_bike

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
COLORS = {"no_helmet": (0, 0, 255), "helmet": (0, 180, 0),
          "plate": (0, 200, 255), "bike": (255, 140, 0)}
MOTORCYCLE = 3  # COCO class id


def find_model():
    """models/best.pt, or else the first .pt file in models/."""
    if (MODELS / "best.pt").exists():
        return MODELS / "best.pt"
    return next(iter(sorted(MODELS.glob("*.pt"))), None)


def draw(img, box, label, color):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    top = max(y1, h + 8)
    cv2.rectangle(img, (x1, top - h - 8), (x1 + w + 6, top), color, -1)
    cv2.putText(img, label, (x1 + 3, top - 5), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 2)


class Detector:
    def __init__(self, model_path, reader, conf=0.4):
        self.helmet = YOLO(str(model_path))
        self.roles = {i: class_role(n) for i, n in self.helmet.names.items()}
        missing = {"no_helmet", "plate"} - set(self.roles.values())
        if missing:
            raise ValueError(
                f"Model classes are {list(self.helmet.names.values())}. "
                f"Missing: {', '.join(sorted(missing))}. See README, 'Training'.")
        # Pretrained COCO model (auto-downloads once) finds and tracks motorcycles.
        self.bikes = YOLO("yolo26n.pt")
        self.reader, self.conf = reader, conf

    def process(self, frame, log, now, video_time):
        """Return (annotated frame, newly logged rows)."""
        out, rows = frame.copy(), []
        bikes = {}
        res = self.bikes.track(frame, persist=True, classes=[MOTORCYCLE],
                               tracker="bytetrack.yaml", conf=0.25, verbose=False)[0]
        if res.boxes.id is not None:
            for box, tid in zip(res.boxes.xyxy.tolist(), res.boxes.id.int().tolist()):
                bikes[tid] = box
                draw(out, box, f"bike #{tid}", COLORS["bike"])

        heads, plates = [], []
        det = self.helmet.predict(frame, conf=self.conf, verbose=False)[0]
        for box, cls, score in zip(det.boxes.xyxy.tolist(), det.boxes.cls.int().tolist(),
                                   det.boxes.conf.tolist()):
            role = self.roles.get(cls)
            if role is None:
                continue
            draw(out, box, f"{role.replace('_', ' ').upper()} {score:.2f}", COLORS[role])
            if role == "no_helmet":
                heads.append(box)
            elif role == "plate":
                plates.append((box, score))

        violators = {rider_bike(h, bikes) for h in heads} - {None}
        for tid in violators:
            plate_img, text, conf = None, "", 0.0
            plate = bike_plate(bikes[tid], plates)
            if plate and not log.is_done(tid, now):
                plate_img = crop(frame, plate)
                text, conf = read_plate(self.reader, plate_img)
                if text:
                    draw(out, plate, text, COLORS["plate"])
            x1, y1, x2, y2 = bikes[tid]
            vehicle = crop(frame, (x1, y1 - (y2 - y1) * 0.6, x2, y2))
            row = log.observe(tid, now, video_time, vehicle, plate_img, text, conf)
            if row:
                rows.append(row)
            draw(out, bikes[tid], f"VIOLATION #{tid}", COLORS["no_helmet"])
        rows += log.flush(now)
        return out, rows
