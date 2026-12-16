# Helmet Violation Detector

Finds motorcycle riders without helmets, reads the number plate, logs to CSV.

## Run
    python -m venv .venv
    # Windows: .venv\Scripts\activate    Mac/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    python main.py
The first run needs internet (downloads the YOLO and OCR weights).

## Model (required)
Put your weights at `models/best.pt`. The model must have classes for
no-helmet and number plate (helmet optional), e.g. `helmet`, `no_helmet`,
`number_plate`. A standard COCO YOLO model cannot detect helmets.

## Training
1. Get a labelled helmet + number plate dataset (for example from Roboflow
   Universe) and export it in YOLO format. Check its licence.
2. `python train.py path/to/data.yaml` (use a GPU, e.g. Google Colab).
3. Note the validation mAP, and test on videos the model never saw.

## How it works
1. A COCO YOLO model finds motorcycles; ByteTrack gives each an ID.
2. Your model finds bare heads and plates, matched to a motorcycle by position.
3. A violation needs 3 processed frames. The clearest OCR read is kept.
4. The same ID or a similar plate is not logged again within the cooldown.

Output: `outputs/violations.csv`, `outputs/plates/`, `outputs/vehicles/`.

## Limits
- OCR is weak on blurry, small or angled plates; check entries by eye.
- Crowded traffic can match a head or plate to the wrong bike.
- Webcam means a camera attached to the computer running the app.
- Logs hold number plates: keep them private; do not issue fines from them
  without human review.
- Ultralytics is AGPL-3.0 licensed.
