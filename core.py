"""Violation logic. No model or UI imports, so it can be tested on its own."""
import csv
import re
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

FIELDS = ["timestamp", "plate_text", "ocr_confidence", "vehicle_id",
          "source", "video_time_s", "plate_image", "vehicle_image"]


def class_role(name):
    """Map a model's class name to 'no_helmet', 'plate', 'helmet' or None."""
    n = re.sub(r"[^a-z]", "", str(name).lower())
    if "plate" in n:
        return "plate"
    if any(k in n for k in ("nohelmet", "withouthelmet", "nonhelmet", "helmetless")):
        return "no_helmet"
    if "helmet" in n:
        return "helmet"
    return None


def center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def rider_bike(head, bikes):
    """Return the id of the motorcycle this head belongs to, or None.
    bikes: {id: (x1, y1, x2, y2)}. A rider's head sits above the bike's
    middle and may stick out well above the bike box."""
    hx, hy = center(head)
    best, best_dist = None, float("inf")
    for bid, (x1, y1, x2, y2) in bikes.items():
        w, h = x2 - x1, y2 - y1
        if x1 - 0.15 * w <= hx <= x2 + 0.15 * w and y1 - h <= hy <= y1 + 0.5 * h:
            dist = abs(hx - (x1 + x2) / 2) + abs(hy - y1)
            if dist < best_dist:
                best, best_dist = bid, dist
    return best


def bike_plate(bike, plates):
    """Pick the most confident plate inside the bike box. plates: [(box, conf)]."""
    x1, y1, x2, y2 = bike
    inside = [(b, c) for b, c in plates
              if x1 <= center(b)[0] <= x2 and y1 <= center(b)[1] <= y2 + 0.1 * (y2 - y1)]
    return max(inside, key=lambda p: p[1])[0] if inside else None


def clean_plate(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def fix_indian_plate(text):
    """Fix O/0, I/1 style mix-ups using the layout AA 00 [A{1,3}] 0000.
    Anything that does not fit that layout is returned unchanged."""
    if not 8 <= len(text) <= 11:
        return text
    to_digit = str.maketrans("OQDIZSBG", "00012586")
    to_alpha = str.maketrans("012586", "OIZSBG")
    fixed = (text[:2].translate(to_alpha) + text[2:4].translate(to_digit)
             + text[4:-4].translate(to_alpha) + text[-4:].translate(to_digit))
    return fixed if re.fullmatch(r"[A-Z]{2}\d{2}[A-Z]{0,3}\d{4}", fixed) else text


def crop(img, box, pad=0.05):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    return img[max(0, int(y1 - py)):min(h, int(y2 + py)),
               max(0, int(x1 - px)):min(w, int(x2 + px))].copy()


def read_plate(reader, img):
    """OCR a plate crop; handles two-line plates. Returns (text, confidence)."""
    if img.size == 0:
        return "", 0.0
    scale = max(1.0, 320 / img.shape[1])
    big = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    big = cv2.copyMakeBorder(big, 10, 10, 10, 10, cv2.BORDER_REPLICATE)
    parts = reader.readtext(cv2.cvtColor(big, cv2.COLOR_BGR2GRAY),
                            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    if not parts:
        return "", 0.0
    boxes = [(np.mean([p[1] for p in b]), np.mean([p[0] for p in b]),
              max(p[1] for p in b) - min(p[1] for p in b), t, c) for b, t, c in parts]
    line_h = np.median([b[2] for b in boxes])
    lines = []
    for b in sorted(boxes):
        if lines and b[0] - lines[-1][-1][0] < 0.6 * line_h:
            lines[-1].append(b)
        else:
            lines.append([b])
    ordered = [b for line in lines for b in sorted(line, key=lambda x: x[1])]
    return (fix_indian_plate(clean_plate("".join(b[3] for b in ordered))),
            float(np.mean([b[4] for b in ordered])))


@dataclass
class Pending:
    first: float
    last: float
    hits: int = 0
    text: str = ""
    conf: float = 0.0
    plate_img: object = None
    vehicle_img: object = None
    video_time: float = 0.0


class ViolationLog:
    """Confirms a violation over several frames, keeps the best plate read,
    then writes it once. Repeats of the same vehicle id or a similar plate are
    skipped until it has been unseen for `cooldown` seconds."""

    def __init__(self, out_dir="outputs", cooldown=30, min_hits=3,
                 wait=3.0, good_conf=0.6, source="video"):
        self.dir = Path(out_dir)
        self.csv = self.dir / "violations.csv"
        (self.dir / "plates").mkdir(parents=True, exist_ok=True)
        (self.dir / "vehicles").mkdir(parents=True, exist_ok=True)
        self.cooldown, self.min_hits, self.wait = cooldown, min_hits, wait
        self.good_conf = good_conf
        self.source = re.sub(r"[^A-Za-z0-9._ -]", "_", source).lstrip("-. ") or "video"
        self.pending = {}
        self.done_ids = {}     # vehicle id -> last seen
        self.done_plates = {}  # plate text -> last seen

    def is_done(self, vid, now):
        return vid in self.done_ids and now - self.done_ids[vid] < self.cooldown

    def _similar(self, text, now):
        for old, seen in self.done_plates.items():
            if now - seen < self.cooldown and SequenceMatcher(None, old, text).ratio() >= 0.8:
                return old
        return None

    def observe(self, vid, now, video_time, vehicle_img, plate_img=None, text="", conf=0.0):
        if self.is_done(vid, now):
            self.done_ids[vid] = now  # still in view: restart the cooldown
            return None
        p = self.pending.setdefault(vid, Pending(now, now, video_time=video_time))
        p.last, p.hits = now, p.hits + 1
        if p.vehicle_img is None:
            p.vehicle_img = vehicle_img
        if plate_img is not None:
            better = len(text) >= 4 and conf > p.conf
            if better or p.plate_img is None:
                p.plate_img, p.vehicle_img = plate_img, vehicle_img
            if better:
                p.text, p.conf = text, conf
        if p.hits >= self.min_hits and (p.conf >= self.good_conf or now - p.first >= self.wait):
            return self._write(vid, now)
        return None

    def flush(self, now, everything=False):
        """Log confirmed violations whose vehicle left the frame."""
        rows = []
        for vid, p in list(self.pending.items()):
            if everything or now - p.last > 1.5:
                if p.hits >= self.min_hits:
                    rows.append(self._write(vid, now))
                else:
                    del self.pending[vid]
        return [r for r in rows if r]

    def _write(self, vid, now):
        p = self.pending.pop(vid)
        self.done_ids[vid] = now
        if p.text:
            old = self._similar(p.text, now)
            self.done_plates[old or p.text] = now
            if old:
                return None
        stamp = datetime.now()
        tag = f"{stamp:%Y%m%d_%H%M%S_%f}_{vid}"
        paths = {}
        for key, folder, img in (("plate_image", "plates", p.plate_img),
                                 ("vehicle_image", "vehicles", p.vehicle_img)):
            paths[key] = ""
            if img is not None and img.size:
                path = self.dir / folder / f"{tag}.jpg"
                if cv2.imwrite(str(path), img):
                    paths[key] = str(path)
        row = {"timestamp": f"{stamp:%Y-%m-%d %H:%M:%S}",
               "plate_text": p.text or "UNREADABLE",
               "ocr_confidence": round(p.conf, 2), "vehicle_id": vid,
               "source": self.source, "video_time_s": round(p.video_time, 1), **paths}
        new = not self.csv.exists() or self.csv.stat().st_size == 0
        with self.csv.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        return row
