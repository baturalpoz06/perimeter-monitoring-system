# Perimeter Monitoring System

An end-to-end aerial object detection pipeline built around a **reliability layer** that turns raw, noisy detections into trustworthy scene information. Given a drone video stream, the system detects and tracks multiple object classes, filters out spurious "ghost" tracks, and flags detections whose reliability is questionable.

The core design principle: **a detection is only useful if you know how much to trust it.** This project makes that trust explicit.

## Motivation

Object detectors produce a flood of bounding boxes, but raw output is deceptively unreliable — false positives flicker in and out, distant objects are barely visible, and the model is sometimes genuinely unsure what it is looking at. In a surveillance/perimeter context, treating every detection as equally valid leads to false alarms and missed threats.

This system adds a **reliability layer** on top of detection and tracking that classifies every tracked object by how much it can be trusted.

## Pipeline

```
Video → Detection (YOLOv8s) → Tracking (BoTSORT) → Ghost Filtering → Reliability Categorization → API
```

1. **Detection** — YOLOv8s fine-tuned on VisDrone2019-MOT (8 classes: person, car, van, truck, bus, motor, bicycle, tricycle).
2. **Tracking** — BoTSORT assigns persistent IDs across frames.
3. **Ghost filtering** — Tracks that survive fewer than `MIN_TRACK_AGE=30` frames are treated as spurious and discarded (~53% of raw IDs removed).
4. **Reliability categorization** — Each surviving track is labelled:
   - `reliable` — stable class, sustained high confidence
   - `low_visibility` — persistently low confidence relative to the scene (typically distant/small objects at the detection range limit)
   - `class_ambiguous` — the model keeps changing its mind about the object type
5. **Deployment** — The full pipeline is served as a FastAPI web service and packaged with Docker.

## Reliability Layer — Key Design Decisions

The reliability layer went through several iterations, and the failures were instructive:

- **Absolute confidence thresholds failed.** Distant objects in aerial footage naturally have low confidence — flagging them all as "suspicious" produced ~85% false positives.
- **Frame-to-frame confidence volatility failed.** Confidence jitter is universal in drone footage due to scale/perspective changes, not a rare anomaly signal.
- **Distribution-aware thresholds worked.** Flagging tracks in the bottom percentile of *scene-relative* mean confidence, combined with class-consistency, produced a clean, interpretable signal (~18% of valid tracks flagged, matching manual inspection).

The final insight: **two different sources of uncertainty were being conflated** — distance/visibility (a physics artifact) versus genuine class ambiguity (a real model uncertainty). Separating them made the signal meaningful.

## Results

| Metric | Value |
|---|---|
| Detection mAP50 (8-class, VisDrone-MOT val) | 0.436 |
| Ghost track reduction | ~53% (189 → 89 raw IDs on test sequence) |
| Reliability breakdown (test sequence) | 73 reliable / 13 low-visibility / 3 class-ambiguous |

**Note on mAP50:** VisDrone is a deliberately hard aerial benchmark — dense scenes (~40 objects/frame), small top-down objects, and severe class imbalance (e.g. bus: 88 vs car: 10,578 instances). The model was trained with frame subsampling (stride=3) and a small backbone for fast iteration; higher scores are achievable with a larger model, full-resolution input, and the complete dataset.

## Scope Decision: Why No Line-Crossing Counting

Perimeter monitoring often implies line-crossing counts, but VisDrone-MOT mixes **static** and **moving** camera sequences. A fixed counting line is only meaningful for a static camera; on a moving drone the line drifts arbitrarily. Rather than force a metric that would be invalid on half the data, this project focuses on camera-motion-independent reliability analysis. This is a deliberate engineering choice, not an omission.

## Tech Stack

- **Model:** Ultralytics YOLOv8s, PyTorch
- **Tracking:** BoTSORT
- **Dataset:** VisDrone2019-MOT
- **Serving:** FastAPI + Uvicorn
- **Packaging:** Docker

## Running the API

### With Docker
```bash
docker build -t perimeter-monitoring .
docker run -p 8000:8000 perimeter-monitoring
```

### Locally
```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

### Example request
```bash
curl -X POST "http://localhost:8000/analyze" \
  -F "file=@your_video.mp4"
```

Response:
```json
{
  "ghost_count": 100,
  "summary": {"reliable": 73, "low_visibility": 13, "class_ambiguous": 3},
  "class_counts": {"car": 69, "person": 14, "truck": 2, "van": 1},
  "total_valid_tracks": 89
}
```

## Model Weights

The trained model (`best.pt`, ~43 MB) exceeds GitHub's file size limit and is hosted on [Hugging Face Hub](https://huggingface.co/baturalpoz06/perimeter-monitoring-yolov8s). Download it and place it in the project root before building the Docker image or running the API locally:

```bash
wget https://huggingface.co/baturalpoz06/perimeter-monitoring-yolov8s/resolve/main/best.pt
```

## Project Structure

```
perimeter-monitoring-system/
├── app.py               # FastAPI service (full pipeline)
├── Dockerfile
├── requirements.txt
├── .dockerignore
├── README.md
└── notebooks/
    └── training.ipynb   # Dataset prep, training, reliability analysis
```
