# Sign Language Detector

Real-time hand sign recognition (numbers 0-9 and the alphabet) using a webcam,
with a live text transcript built from the signs you hold up.

## How it works

- **`Frontend/app.py`** — MediaPipe hand-landmark detection + geometric rules
  (finger up/down, distances) to classify numbers and letters. No training
  required, runs on CPU.
- **`Frontend/app_yolo.py`** — an alternative digit detector using a trained
  YOLO model (`Frontend/best.pt`).
- **`Backend/`** — Jupyter notebooks used to explore/prepare the training data
  for the YOLO model.

## Features (`app.py`)

- Two modes: **Numbers (0-9)** and **Alphabets**, selectable from the on-screen menu
- Live hand-skeleton overlay and a bounding box with the detected sign
- **Transcript**: hold a sign steady for about half a second and it's "typed"
  into a running transcript shown in a bar at the bottom of the window
  - `SPACE` — add a space
  - `BACKSPACE` — delete the last character
  - `C` — clear the transcript
  - `S` — save the transcript to `Frontend/transcripts/transcript_<timestamp>.txt`
  - `Q` — quit

## Setup

Requires Python 3.9+ and a webcam.

```bash
cd Frontend
pip install -r requirements.txt
python app.py
```

For the YOLO variant:

```bash
cd Frontend
pip install -r requirements.txt
python app_yolo.py
```

## Notes

- `app.py` tries camera index `0` by default. If your webcam doesn't show up,
  open the file and adjust `camera_indices`.
- Detection accuracy depends on lighting, hand angle, and distance from the
  camera — the rule-based classifier in `app.py` is a heuristic, not a
  trained model.
- The raw training dataset (`Backend/Sign Numbers.zip`, ~17MB) is excluded
  from version control via `.gitignore` to keep the repo lean. Keep it locally
  if you want to retrain the YOLO model, or add it back with
  `git add -f "Backend/Sign Numbers.zip"` if you'd rather have it in history.

## License

Add a license of your choice (e.g. MIT) before making this repo public.
