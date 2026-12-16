import tempfile
import time
from pathlib import Path

import cv2
import easyocr
import pandas as pd
import streamlit as st

from core import ViolationLog
from detector import ROOT, Detector, find_model

OUT = ROOT / "outputs"
st.set_page_config(page_title="Helmet Violation Detector", page_icon="🏍️", layout="wide")


@st.cache_resource(show_spinner="Loading OCR (first run downloads it)...")
def ocr_reader():
    return easyocr.Reader(["en"])


def history(slot, key=None):
    path = OUT / "violations.csv"
    with slot.container():
        if not path.exists():
            st.info("No violations logged yet.")
            return
        df = pd.read_csv(path)
        st.dataframe(df.iloc[::-1].drop(columns=["vehicle_image", "plate_image"]),
                     hide_index=True, width="stretch")
        recent = df.tail(6).iloc[::-1]
        for col, (_, r) in zip(st.columns(6), recent.iterrows()):
            for field in ("plate_image", "vehicle_image"):
                if isinstance(r[field], str) and Path(r[field]).exists():
                    col.image(r[field], caption=r["plate_text"], width="stretch")
                    break
        if key:
            st.download_button("Download CSV", path.read_bytes(), "violations.csv",
                               "text/csv", key=key)


st.title("🏍️ Helmet Violation Detector")
with st.sidebar:
    source = st.radio("Source", ["Uploaded video", "Webcam"])
    upload, cam = None, 0
    if source == "Uploaded video":
        upload = st.file_uploader("Video", type=["mp4", "avi", "mov", "mkv"])
    else:
        cam = st.number_input("Camera index", 0, 10, 0)
    conf = st.slider("Detection confidence", 0.1, 0.9, 0.4, 0.05)
    cooldown = st.slider("Cooldown (seconds)", 5, 300, 30, 5)
    skip = st.slider("Process every Nth frame", 1, 5, 2,
                     help="Higher is faster on a slow computer. Uploaded video only.")
    start = st.button("Start", type="primary", width="stretch")
    st.button("Stop", width="stretch")  # any click reruns the script and ends the loop

video_slot = st.empty()
status = st.empty()
st.subheader("Violation history")
history_slot = st.empty()

model_path = find_model()
if model_path is None:
    st.warning("No trained model found. Put your weights at `models/best.pt` "
               "(classes: helmet, no_helmet, number_plate). See README.")

if start and model_path is None:
    st.error("Cannot start without a model.")
elif start and source == "Uploaded video" and upload is None:
    st.error("Upload a video first.")
elif start:
    history(history_slot)
    tmp = None
    if upload:
        with tempfile.NamedTemporaryFile(delete=False, suffix=Path(upload.name).suffix) as f:
            f.write(upload.getbuffer())
            tmp = f.name
    cap = cv2.VideoCapture(tmp if tmp else int(cam))
    log = None
    now = 0.0
    try:
        if not cap.isOpened():
            st.error("Could not open the video or camera.")
        else:
            detector = Detector(model_path, ocr_reader(), conf)
            log = ViolationLog(OUT, cooldown, source=upload.name if upload else f"webcam {cam}")
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            n, total, began = 0, 0, time.monotonic()
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                n += 1
                if upload and (n - 1) % skip:
                    continue
                # Video files use video time, so cooldown ignores processing speed.
                now = n / fps if upload else time.monotonic() - began
                shown, rows = detector.process(frame, log, now, now)
                video_slot.image(shown, channels="BGR", width="stretch")
                total += len(rows)
                status.caption(f"Time {now:.1f}s · violations logged this run: {total}")
                for r in rows:
                    st.toast(f"No helmet: {r['plate_text']}")
                if rows:
                    history(history_slot)
            status.success("Finished.")
    except ValueError as e:
        st.error(str(e))
    finally:
        cap.release()
        if log:
            log.flush(now, everything=True)
        if tmp:
            Path(tmp).unlink(missing_ok=True)

history(history_slot, key="download")
