
import os
import tempfile
from collections import defaultdict, Counter
import statistics

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
from ultralytics import YOLO

app = FastAPI(title="Perimeter Monitoring System", version="1.0")

CLASS_NAMES = ["person", "car", "van", "truck", "bus", "motor", "bicycle", "tricycle"]

# Load the model once at startup, not per request
MODEL_PATH = os.environ.get("MODEL_PATH", "best.pt")
model = YOLO(MODEL_PATH)


def classify_track_reliability(track_data, min_track_age=30, low_conf_percentile=0.15, consistency_threshold=0.85):
    valid = {tid: d for tid, d in track_data.items() if len(d["classes"]) >= min_track_age}
    ghost_ids = {tid for tid, d in track_data.items() if len(d["classes"]) < min_track_age}

    if not valid:
        return {}, ghost_ids

    mean_confs = {tid: statistics.mean(d["confs"]) for tid, d in valid.items()}
    sorted_confs = sorted(mean_confs.values())
    n = len(sorted_confs)
    low_conf_cutoff = sorted_confs[int(n * low_conf_percentile)]

    categorized = {}
    for tid, d in valid.items():
        class_counter = Counter(d["classes"])
        majority_class, majority_count = class_counter.most_common(1)[0]
        consistency = majority_count / len(d["classes"])
        mean_conf = mean_confs[tid]

        if consistency < consistency_threshold:
            category = "class_ambiguous"
        elif mean_conf <= low_conf_cutoff:
            category = "low_visibility"
        else:
            category = "reliable"

        categorized[tid] = {
            "category": category,
            "majority_class": CLASS_NAMES[majority_class],
            "mean_conf": round(mean_conf, 2),
            "consistency": round(consistency, 2),
            "lifespan": len(d["classes"]),
        }

    return categorized, ghost_ids


@app.get("/")
def health_check():
    return {"status": "ok", "service": "Perimeter Monitoring System"}


@app.post("/analyze")
async def analyze(file: UploadFile = File(...)):
    # Save uploaded video to a temporary file
    suffix = os.path.splitext(file.filename)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        results = model.track(
            source=tmp_path,
            tracker="botsort.yaml",
            conf=0.3,
            iou=0.5,
            persist=True,
            save=False,
            verbose=False,
        )

        track_data = defaultdict(lambda: {"classes": [], "confs": []})
        for r in results:
            if r.boxes is not None and r.boxes.id is not None:
                ids = r.boxes.id.int().tolist()
                clss = r.boxes.cls.int().tolist()
                confs = r.boxes.conf.tolist()
                for tid, c, conf in zip(ids, clss, confs):
                    track_data[tid]["classes"].append(c)
                    track_data[tid]["confs"].append(conf)

        categorized, ghost_ids = classify_track_reliability(track_data)

        summary = Counter(v["category"] for v in categorized.values())
        class_counts = Counter(
            v["majority_class"] for v in categorized.values() if v["category"] != "class_ambiguous"
        )

        return JSONResponse({
            "ghost_count": len(ghost_ids),
            "summary": dict(summary),
            "class_counts": dict(class_counts),
            "total_valid_tracks": len(categorized),
        })
    finally:
        os.remove(tmp_path)
