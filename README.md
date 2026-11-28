# City Object Detection Dashboard (v1)

Upload street footage (mp4/mov/avi/mkv) or a photo (jpg/png). The app detects and tracks
people, bicycles, cars, motorcycles, buses, trucks, traffic lights and stop signs with YOLO11 + ByteTrack.

**Dashboard shows:** unique object counts, counting-line crossings (up/down), objects over time,
a position heatmap, an annotated video download, and CSV exports.

## Run
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py --server.maxUploadSize 1024
```

Files: `detector.py` (detection/tracking logic), `app.py` (Streamlit UI),
`models/` (downloaded weights), `outputs/` (annotated videos).
