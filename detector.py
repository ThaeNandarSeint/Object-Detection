"""Detection + tracking logic for the City Object Detection dashboard.

Kept separate from the UI so it can be tested or reused (e.g. later with live camera streams).
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision
from ultralytics import YOLO

# COCO classes that matter for a city view (id -> name)
CITY_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
    11: "stop sign",
}

# Fixed colours per class (BGR for OpenCV)
CLASS_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "person": (80, 175, 76),
    "bicycle": (243, 150, 33),
    "car": (54, 67, 244),
    "motorcycle": (176, 39, 156),
    "bus": (0, 152, 255),
    "truck": (139, 125, 96),
    "traffic light": (59, 235, 255),
    "stop sign": (99, 30, 233),
    "rider": (166, 184, 20),
}

# Detection quality presets. Small, distant objects (busy streets, motorbike traffic) need
# more pixels: "high" runs the model at 1280 px, "dense" also slices the image into
# overlapping tiles and merges the results (best for crowded photos; video uses "high").
QUALITY_MODES: dict[str, str] = {
    "fast": "Fast (640 px)",
    "high": "High resolution (1280 px)",
    "dense": "Dense scene (tiled)",
}
_IMGSZ = {"fast": 640, "high": 1280, "dense": 1280}
TILE_SIZE, TILE_OVERLAP, TILE_IMGSZ = 512, 0.25, 960
RIDEABLE = {"motorcycle", "bicycle"}


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


_MODELS: dict[str, YOLO] = {}


def load_model(name: str = "yolo11n.pt") -> YOLO:
    """Load (and cache) a YOLO model. Weights are downloaded on first use."""
    if name not in _MODELS:
        weights_dir = Path(__file__).parent / "models"
        weights_dir.mkdir(exist_ok=True)
        local = weights_dir / name
        model = YOLO(str(local) if local.exists() else name)
        # Move downloaded weights into models/ so the project folder stays tidy
        downloaded = Path(name)
        if not local.exists() and downloaded.exists():
            # shutil.move works across filesystems (e.g. a Docker volume mount)
            shutil.move(str(downloaded), str(local))
        _MODELS[name] = model
    return _MODELS[name]


@dataclass
class VideoResult:
    detections: pd.DataFrame          # one row per tracked box per processed frame
    crossings: pd.DataFrame           # one row per object crossing the counting line
    fps: float
    width: int
    height: int
    total_frames: int
    duration_s: float
    output_video: Path | None
    heatmap: np.ndarray               # accumulated object centres (height x width, float)
    sample_frame: np.ndarray | None = field(default=None)  # RGB frame for heatmap background
    line_pos: float | None = None     # counting line used for this run (None = off)


def _merge(xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray, iou: float = 0.5, ios: float = 0.7):
    """Merge overlapping detections: per-class NMS, then drop boxes mostly inside a stronger
    box of the same class (the half-objects that appear where tiles meet)."""
    if len(xyxy) == 0:
        return xyxy, conf, cls
    b, s, c = torch.tensor(xyxy, dtype=torch.float32), torch.tensor(conf), torch.tensor(cls)
    keep = torchvision.ops.batched_nms(b, s, c, iou).numpy()  # sorted by score, high first
    xyxy, conf, cls = xyxy[keep], conf[keep], cls[keep]
    areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    kept: list[int] = []
    for i in range(len(xyxy)):
        drop = False
        for j in kept:
            if cls[j] != cls[i]:
                continue
            iw = min(xyxy[i, 2], xyxy[j, 2]) - max(xyxy[i, 0], xyxy[j, 0])
            ih = min(xyxy[i, 3], xyxy[j, 3]) - max(xyxy[i, 1], xyxy[j, 1])
            if iw > 0 and ih > 0 and iw * ih / max(1e-6, min(areas[i], areas[j])) > ios:
                drop = True
                break
        if not drop:
            kept.append(i)
    return xyxy[kept], conf[kept], cls[kept]


def detect_boxes(model: YOLO, image: np.ndarray, conf: float, class_ids: list[int], quality: str = "dense"):
    """Detect objects in one BGR image. Returns (xyxy int array, confidences, class names)."""
    device = best_device()
    common = dict(conf=conf, classes=class_ids, device=device, verbose=False, max_det=1000)
    parts = []

    def collect(res, ox: int = 0, oy: int = 0):
        if res.boxes is not None and len(res.boxes):
            b = res.boxes.xyxy.cpu().numpy()
            b[:, [0, 2]] += ox
            b[:, [1, 3]] += oy
            parts.append((b, res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)))

    collect(model.predict(image, imgsz=_IMGSZ.get(quality, 640), **common)[0])
    if quality == "dense":
        h, w = image.shape[:2]
        tile = min(TILE_SIZE, h, w)
        step = max(1, int(tile * (1 - TILE_OVERLAP)))
        ys = list(range(0, h - tile + 1, step))
        xs = list(range(0, w - tile + 1, step))
        if ys[-1] + tile < h:
            ys.append(h - tile)
        if xs[-1] + tile < w:
            xs.append(w - tile)
        origins = [(x, y) for y in ys for x in xs]
        if len(origins) > 1:
            crops = [image[y:y + tile, x:x + tile] for x, y in origins]
            for (x, y), res in zip(origins, model.predict(crops, imgsz=TILE_IMGSZ, **common)):
                collect(res, x, y)

    if not parts:
        return np.zeros((0, 4), int), np.zeros(0), []
    xyxy = np.concatenate([p[0] for p in parts])
    confs = np.concatenate([p[1] for p in parts])
    cls = np.concatenate([p[2] for p in parts])
    xyxy, confs, cls = _merge(xyxy, confs, cls)
    names = label_riders(xyxy, [model.names[int(c)] for c in cls])
    return xyxy.astype(int), confs, names


def label_riders(xyxy: np.ndarray, names: list[str]) -> list[str]:
    """Relabel a person sitting on a motorcycle/bicycle as "rider", so pedestrian counts stay honest."""
    bikes = [xyxy[i] for i, n in enumerate(names) if n in RIDEABLE]
    if not bikes:
        return names
    out = list(names)
    for i, n in enumerate(names):
        if n != "person":
            continue
        px1, py1, px2, py2 = xyxy[i]
        pcx, pcy, parea = (px1 + px2) / 2, (py1 + py2) / 2, max(1e-6, (px2 - px1) * (py2 - py1))
        for bx1, by1, bx2, by2 in bikes:
            iw = min(px2, bx2) - max(px1, bx1)
            ih = min(py2, by2) - max(py1, by1)
            if iw > 0 and ih > 0 and iw * ih / parea > 0.15 and bx1 <= pcx <= bx2 and pcy < by2:
                out[i] = "rider"
                break
    return out


def _draw(frame: np.ndarray, boxes: list, line_y: int | None, counts: dict[str, int],
          show_labels: bool = True) -> np.ndarray:
    out = frame.copy()
    for x1, y1, x2, y2, cls_name, conf, tid in boxes:
        color = CLASS_COLORS_BGR.get(cls_name, (200, 200, 200))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        if not show_labels:
            continue
        label = f"{cls_name} #{tid}" if tid is not None else cls_name
        label += f" {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(out, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if line_y is not None:
        cv2.line(out, (0, line_y), (out.shape[1], line_y), (0, 255, 255), 2)
        text = "Crossed: " + "  ".join(f"{k} {v}" for k, v in counts.items()) if counts else "Crossed: 0"
        cv2.putText(out, text, (10, max(20, line_y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, text, (10, max(20, line_y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1, cv2.LINE_AA)
    return out


def _open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    # avc1 (H.264) plays in browsers; fall back to mp4v if this OpenCV build lacks it.
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer
    raise RuntimeError("Could not open a video writer")


def process_video(
    video_path: str | Path,
    model_name: str = "yolo11n.pt",
    conf: float = 0.35,
    class_ids: list[int] | None = None,
    frame_stride: int = 1,
    line_pos: float | None = 0.6,
    output_path: str | Path | None = None,
    on_frame: Callable[[int, int, np.ndarray], None] | None = None,
    preview_every: int = 5,
    quality: str = "high",
) -> VideoResult:
    """Run detection + tracking over a video file.

    line_pos: counting line as a fraction of frame height (0 = top, 1 = bottom); None disables it.
    on_frame: callback(frame_index, total_frames, annotated_rgb_frame) for live previews.
    """
    model = load_model(model_name)
    device = best_device()
    class_ids = class_ids if class_ids is not None else list(CITY_CLASSES)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    line_y = int(line_pos * height) if line_pos is not None else None
    writer = _open_writer(Path(output_path), fps / frame_stride, (width, height)) if output_path else None

    rows: list[dict] = []
    crossings: list[dict] = []
    last_cy: dict[int, float] = {}
    crossed_ids: set[int] = set()
    cross_counts: dict[str, int] = {}
    heat = np.zeros((height, width), dtype=np.float32)
    sample_frame = None

    idx = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % frame_stride:
                continue
            if sample_frame is None:
                sample_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            res = model.track(
                frame, persist=(idx > 0), conf=conf, classes=class_ids,
                tracker="bytetrack.yaml", device=device, verbose=False,
                imgsz=_IMGSZ.get(quality, 640), max_det=1000,
            )[0]

            boxes_to_draw = []
            t = idx / fps
            if res.boxes is not None and len(res.boxes):
                xyxy = res.boxes.xyxy.cpu().numpy().astype(int)
                cls = res.boxes.cls.cpu().numpy().astype(int)
                confs = res.boxes.conf.cpu().numpy()
                ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else [None] * len(cls)
                frame_names = label_riders(xyxy, [model.names[int(c)] for c in cls])
                for (x1, y1, x2, y2), name, p, tid in zip(xyxy, frame_names, confs, ids):
                    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                    rows.append({
                        "frame": idx, "time_s": round(t, 2), "track_id": tid, "class": name,
                        "confidence": round(float(p), 3), "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "cx": cx, "cy": cy,
                    })
                    heat[min(int(cy), height - 1), min(int(cx), width - 1)] += 1
                    boxes_to_draw.append((x1, y1, x2, y2, name, float(p), tid))

                    # Line crossing: centre moved from one side of the line to the other
                    if line_y is not None and tid is not None:
                        prev = last_cy.get(tid)
                        if prev is not None and tid not in crossed_ids and (prev - line_y) * (cy - line_y) < 0:
                            crossed_ids.add(tid)
                            direction = "down" if cy > prev else "up"
                            crossings.append({"time_s": round(t, 2), "track_id": tid, "class": name, "direction": direction})
                            cross_counts[name] = cross_counts.get(name, 0) + 1
                        last_cy[tid] = cy

            annotated = _draw(frame, boxes_to_draw, line_y, cross_counts)
            if writer is not None:
                writer.write(annotated)
            if on_frame is not None and (idx // frame_stride) % preview_every == 0:
                on_frame(idx, total, cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        # Reset tracker state so the next video starts fresh
        if getattr(model, "predictor", None) is not None:
            model.predictor = None

    det_cols = ["frame", "time_s", "track_id", "class", "confidence", "x1", "y1", "x2", "y2", "cx", "cy"]
    detections = pd.DataFrame(rows, columns=det_cols)
    # A tracked object can flicker between labels (person/rider, car/truck); give each track
    # its most common label so it is counted once, under one type.
    has_id = detections["track_id"].notna()
    if has_id.any():
        stable = detections[has_id].groupby("track_id")["class"].agg(lambda s: s.mode().iat[0])
        detections.loc[has_id, "class"] = detections.loc[has_id, "track_id"].map(stable)
    return VideoResult(
        detections=detections,
        crossings=pd.DataFrame(crossings, columns=["time_s", "track_id", "class", "direction"]),
        fps=fps, width=width, height=height, total_frames=total,
        duration_s=(total / fps) if fps else 0.0,
        output_video=Path(output_path) if output_path else None,
        heatmap=heat, sample_frame=sample_frame, line_pos=line_pos,
    )


def process_image(image: np.ndarray, model_name: str = "yolo11n.pt", conf: float = 0.25,
                  class_ids: list[int] | None = None, quality: str = "dense",
                  show_labels: bool | None = None) -> tuple[np.ndarray, pd.DataFrame]:
    """show_labels=None hides text labels automatically when the image is crowded (> 60 objects)."""
    """Detect objects in a single BGR image. Returns (annotated RGB image, detections)."""
    model = load_model(model_name)
    class_ids = class_ids if class_ids is not None else list(CITY_CLASSES)
    xyxy, confs, names = detect_boxes(model, image, conf, class_ids, quality)
    rows = [{"class": n, "confidence": round(float(p), 3), "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]}
            for b, p, n in zip(xyxy, confs, names)]
    boxes = [(b[0], b[1], b[2], b[3], n, float(p), None) for b, p, n in zip(xyxy, confs, names)]
    annotated = _draw(image, boxes, None, {}, show_labels if show_labels is not None else len(boxes) <= 60)
    return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), pd.DataFrame(rows, columns=["class", "confidence", "x1", "y1", "x2", "y2"])
