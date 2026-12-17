"""Lightweight FastAPI backend for PathFinder YOLO object-aware A* navigation."""
from __future__ import annotations

import base64
import heapq
import importlib.util
import math
import os
import struct
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent

AUDIO_CUES = {
    "forward": "forward.mp3",
    "veer-left": "left.mp3",
    "veer-right": "right.mp3",
    "stop": "stop.mp3",
}

PRESET_SCENES: dict[str, dict[str, Any]] = {
    "hallway": {
        "name": "Indoor Hallway with Chair & Person",
        "frame_width": 640,
        "frame_height": 480,
        "target": [340, 84],
        "detections": [
            {"label": "chair", "confidence": 0.91, "bbox": [180, 210, 315, 420], "depth_score": 0.78},
            {"label": "person", "confidence": 0.88, "bbox": [410, 140, 520, 380], "depth_score": 0.62},
            {"label": "potted plant", "confidence": 0.79, "bbox": [45, 240, 125, 430], "depth_score": 0.72},
        ],
    },
    "crossing": {
        "name": "Sidewalk Crossing & Parked Bicycle",
        "frame_width": 640,
        "frame_height": 480,
        "target": [190, 75],
        "detections": [
            {"label": "bicycle", "confidence": 0.93, "bbox": [260, 225, 430, 440], "depth_score": 0.84},
            {"label": "person", "confidence": 0.85, "bbox": [95, 165, 175, 360], "depth_score": 0.55},
            {"label": "traffic light", "confidence": 0.76, "bbox": [520, 40, 585, 185], "depth_score": 0.25},
        ],
    },
    "blocked": {
        "name": "Narrow Corridor Obstacle Check",
        "frame_width": 640,
        "frame_height": 480,
        "target": [320, 72],
        "detections": [
            {"label": "couch", "confidence": 0.94, "bbox": [95, 250, 545, 445], "depth_score": 0.91},
            {"label": "backpack", "confidence": 0.81, "bbox": [265, 185, 365, 265], "depth_score": 0.76},
        ],
    },
}


class DetectionInput(BaseModel):
    """Single object detection bounding box in pixel coordinates."""

    label: str = Field(..., min_length=1, max_length=64)
    confidence: float = Field(0.85, ge=0.0, le=1.0)
    bbox: list[float] = Field(..., min_length=4, max_length=4, description="[x1, y1, x2, y2]")
    depth_score: float | None = Field(None, ge=0.0, le=1.0, description="Normalized closeness (0 far, 1 near)")


class PlanRequest(BaseModel):
    """Scene geometry and detections payload for A* obstacle-avoidance planning."""

    frame_width: int = Field(640, ge=160, le=3840)
    frame_height: int = Field(480, ge=120, le=2160)
    grid_step: int = Field(20, ge=10, le=60)
    model_name: str = Field("yolov8n.pt", max_length=64)
    start: list[float] | None = Field(None, min_length=2, max_length=2)
    target: list[float] | None = Field(None, min_length=2, max_length=2)
    min_clearance_px: float = Field(42.0, ge=10.0, le=240.0)
    detections: list[DetectionInput] = Field(default_factory=list)


def _runtime_capabilities() -> dict[str, bool]:
    return {
        "ultralytics": importlib.util.find_spec("ultralytics") is not None,
        "cv2": importlib.util.find_spec("cv2") is not None,
        "torch": importlib.util.find_spec("torch") is not None,
        "astar_planner": True,
    }


def _discover_weights() -> list[dict[str, Any]]:
    weights: list[dict[str, Any]] = []
    for path in sorted(BASE_DIR.glob("*.pt")):
        size_mb = round(path.stat().st_size / (1024 * 1024), 2)
        weights.append({
            "name": path.name,
            "size_mb": size_mb,
            "present": True,
            "family": "YOLOv8" if "v8" in path.name else "YOLOv5" if "v5" in path.name else "PyTorch",
        })
    return weights


def _discover_modules() -> list[dict[str, str]]:
    candidates = [
        ("yolo_v8.py", "YOLOv8 detection wrapper"),
        ("yolo.py", "YOLOv5 webcam detection"),
        ("path_finding.py", "A* & Dijkstra depth-map path planner"),
        ("run.py", "MiDaS monocular depth estimator"),
        ("tracker_gui.py", "PyQt5 desktop control console"),
        ("deepface_recognizer.py", "Face recognition helper"),
        ("blip.py", "Scene captioning helper"),
    ]
    return [
        {"file": fname, "role": role}
        for fname, role in candidates
        if (BASE_DIR / fname).exists()
    ]


def _allowed_origins() -> list[str]:
    origins = [
        "http://localhost:3000",
        "http://localhost:4173",
        "http://localhost:5173",
        "http://localhost:8000",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:4173",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:8000",
    ]
    for env_key in ("FRONTEND_URL", "ALLOWED_ORIGINS"):
        raw = os.environ.get(env_key, "")
        for item in raw.split(","):
            cleaned = item.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)
    return origins


def _distance_point_to_box(px: float, py: float, box: tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return math.hypot(dx, dy)


def _normalize_box(bbox: list[float], width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = bbox
    nx1 = max(0.0, min(float(width), min(x1, x2)))
    ny1 = max(0.0, min(float(height), min(y1, y2)))
    nx2 = max(0.0, min(float(width), max(x1, x2)))
    ny2 = max(0.0, min(float(height), max(y1, y2)))
    return nx1, ny1, nx2, ny2


def _plan_astar(req: PlanRequest) -> dict[str, Any]:
    w, h, step = req.frame_width, req.frame_height, req.grid_step
    cols = max(4, w // step)
    rows = max(4, h // step)

    start_px = req.start or [w / 2.0, h - step / 2.0]
    target_px = req.target or [w / 2.0, step * 1.5]

    start_cell = (
        max(0, min(cols - 1, int(start_px[0] // step))),
        max(0, min(rows - 1, int(start_px[1] // step))),
    )
    goal_cell = (
        max(0, min(cols - 1, int(target_px[0] // step))),
        max(0, min(rows - 1, int(target_px[1] // step))),
    )

    normalized_boxes: list[tuple[DetectionInput, tuple[float, float, float, float], float]] = []
    annotated_detections: list[dict[str, Any]] = []
    frame_area = float(w * h)

    for det in req.detections:
        box = _normalize_box(det.bbox, w, h)
        bw = max(1.0, box[2] - box[0])
        bh = max(1.0, box[3] - box[1])
        area_ratio = (bw * bh) / frame_area
        closeness = det.depth_score if det.depth_score is not None else min(1.0, round(bh / float(h) * 1.25, 3))
        if closeness >= 0.72 or area_ratio >= 0.14:
            hazard = "critical"
        elif closeness >= 0.45 or area_ratio >= 0.05:
            hazard = "caution"
        else:
            hazard = "clear"

        normalized_boxes.append((det, box, closeness))
        annotated_detections.append({
            "label": det.label,
            "confidence": round(det.confidence, 3),
            "bbox": [round(v, 1) for v in box],
            "center": [round((box[0] + box[2]) / 2.0, 1), round((box[1] + box[3]) / 2.0, 1)],
            "depth_score": round(closeness, 3),
            "area_percent": round(area_ratio * 100.0, 2),
            "hazard_level": hazard,
        })

    # Build grid cell penalty & obstacle occupancy matching path_finding.py semantics.
    blocked: set[tuple[int, int]] = set()
    cell_penalty: dict[tuple[int, int], float] = {}
    for gx in range(cols):
        cx = (gx + 0.5) * step
        for gy in range(rows):
            cy = (gy + 0.5) * step
            min_dist = float("inf")
            weighted_penalty = 0.0
            for _, box, closeness in normalized_boxes:
                dist = _distance_point_to_box(cx, cy, box)
                min_dist = min(min_dist, dist)
                if dist == 0.0:
                    blocked.add((gx, gy))
                    break
                if dist < req.min_clearance_px:
                    weighted_penalty += ((req.min_clearance_px - dist) / req.min_clearance_px) * (1.2 + closeness)
            cell_penalty[(gx, gy)] = weighted_penalty

    # Ensure start & goal cells remain searchable unless strictly impossible.
    blocked.discard(start_cell)
    blocked.discard(goal_cell)

    def h_cost(a: tuple[int, int], b: tuple[int, int]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def run_search(allow_blocked_soft: bool) -> list[tuple[int, int]] | None:
        open_heap: list[tuple[float, tuple[int, int]]] = [(0.0, start_cell)]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        g_score: dict[tuple[int, int], float] = {start_cell: 0.0}
        visited: set[tuple[int, int]] = set()

        while open_heap:
            _, current = heapq.heappop(open_heap)
            if current in visited:
                continue
            visited.add(current)
            if current == goal_cell:
                rev: list[tuple[int, int]] = [current]
                while current in came_from:
                    current = came_from[current]
                    rev.append(current)
                rev.reverse()
                return rev

            cx, cy = current
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = cx + dx, cy + dy
                    if not (0 <= nx < cols and 0 <= ny < rows):
                        continue
                    nxt = (nx, ny)
                    is_blocked = nxt in blocked
                    if is_blocked and not allow_blocked_soft:
                        continue
                    step_cost = math.hypot(dx, dy) + cell_penalty.get(nxt, 0.0) * 2.5
                    if is_blocked:
                        step_cost += 40.0
                    tentative = g_score[current] + step_cost
                    if tentative < g_score.get(nxt, float("inf")):
                        came_from[nxt] = current
                        g_score[nxt] = tentative
                        heapq.heappush(open_heap, (tentative + h_cost(nxt, goal_cell), nxt))
        return None

    cell_path = run_search(allow_blocked_soft=False)
    path_blocked = cell_path is None
    if cell_path is None:
        cell_path = run_search(allow_blocked_soft=True) or [start_cell]

    pixel_path = [
        [round((gx + 0.5) * step, 1), round((gy + 0.5) * step, 1)]
        for gx, gy in cell_path
    ]
    if pixel_path:
        pixel_path[0] = [round(start_px[0], 1), round(start_px[1], 1)]
        if not path_blocked:
            pixel_path[-1] = [round(target_px[0], 1), round(target_px[1], 1)]

    path_distance = 0.0
    for idx in range(len(pixel_path) - 1):
        path_distance += math.hypot(
            pixel_path[idx + 1][0] - pixel_path[idx][0],
            pixel_path[idx + 1][1] - pixel_path[idx][1],
        )

    # Determine directional guidance from initial lookahead segment.
    if path_blocked:
        command = "stop"
    elif len(pixel_path) >= 2:
        look_idx = min(len(pixel_path) - 1, max(1, len(pixel_path) // 4))
        dx_norm = (pixel_path[look_idx][0] - pixel_path[0][0]) / float(w)
        if dx_norm < -0.055:
            command = "veer-left"
        elif dx_norm > 0.055:
            command = "veer-right"
        else:
            command = "forward"
    else:
        command = "forward"

    blocked_ratio = len(blocked) / float(cols * rows)
    clearance_score = max(0, min(100, round((1.0 - blocked_ratio * 1.4) * 100)))
    if path_blocked:
        clearance_score = min(clearance_score, 25)

    return {
        "engine_mode": "astar_geometry_planner",
        "model_selected": req.model_name,
        "frame": {"width": w, "height": h, "grid_cols": cols, "grid_rows": rows, "grid_step": step},
        "start": pixel_path[0] if pixel_path else [round(v, 1) for v in start_px],
        "target": [round(v, 1) for v in target_px],
        "path_blocked": path_blocked,
        "navigation_command": command,
        "audio_cue": AUDIO_CUES[command],
        "clearance_score": clearance_score,
        "path_distance_px": round(path_distance, 1),
        "waypoints_count": len(pixel_path),
        "path": pixel_path,
        "detections": annotated_detections,
    }


def _inspect_image_header(raw: bytes, filename: str) -> tuple[int, int, str]:
    """Extract image dimensions from PNG/JPEG headers without requiring Pillow/cv2."""
    if raw[:8] == b"\x89PNG\r\n\x1a\n" and len(raw) >= 24:
        width, height = struct.unpack(">II", raw[16:24])
        return max(160, width), max(120, height), "PNG"
    if raw[:2] == b"\xff\xd8":
        idx = 2
        while idx + 9 < len(raw):
            if raw[idx] != 0xFF:
                idx += 1
                continue
            marker = raw[idx + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                height, width = struct.unpack(">HH", raw[idx + 5 : idx + 9])
                return max(160, width), max(120, height), "JPEG"
            if idx + 4 > len(raw):
                break
            seg_len = struct.unpack(">H", raw[idx + 2 : idx + 4])[0]
            idx += 2 + max(2, seg_len)
        return 640, 480, "JPEG"
    raise HTTPException(status_code=400, detail=f"Unsupported image format for '{filename}'. Upload PNG or JPEG.")


app = FastAPI(
    title="PathFinder YOLO & A* Navigation API",
    description="Computer vision detection analysis and A* obstacle-avoidance path planning API.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_origin_regex=r"^https://.*\.vercel\.app$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "yolo-project-api",
        "status": "ok",
        "endpoints": {
            "health": "/health",
            "models": "/api/models",
            "plan": "/api/detect/plan",
            "upload": "/api/detect/upload",
        },
    }


@app.get("/health")
@app.get("/api/health")
def health() -> dict[str, Any]:
    weights = _discover_weights()
    return {
        "status": "ok",
        "service": "yolo-project-api",
        "available_weights": [w["name"] for w in weights],
        "capabilities": _runtime_capabilities(),
    }


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    return {
        "weights": _discover_weights(),
        "modules": _discover_modules(),
        "presets": PRESET_SCENES,
        "capabilities": _runtime_capabilities(),
    }


@app.post("/api/detect/plan")
def detect_and_plan(payload: PlanRequest) -> dict[str, Any]:
    return _plan_astar(payload)


@app.post("/api/detect/upload")
async def detect_upload(request: Request) -> dict[str, Any]:
    content_type = (request.headers.get("content-type") or "").lower()
    filename = "frame.png"
    model_name = "yolov8n.pt"
    raw = b""

    if "application/json" in content_type:
        body = await request.json()
        filename = str(body.get("filename") or "frame.png")
        model_name = str(body.get("model_name") or "yolov8n.pt")
        b64_data = str(body.get("image_base64") or "")
        if "," in b64_data and b64_data.startswith("data:"):
            b64_data = b64_data.split(",", 1)[1]
        if not b64_data:
            raise HTTPException(status_code=400, detail="Missing image_base64 payload.")
        try:
            raw = base64.b64decode(b64_data)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 image encoding.") from exc
    elif "multipart/form-data" in content_type:
        try:
            form = await request.form()
        except RuntimeError as exc:
            raise HTTPException(
                status_code=501,
                detail="python-multipart is required for multipart form uploads; send JSON image_base64 instead.",
            ) from exc
        uploaded = form.get("file")
        model_name = str(form.get("model_name") or "yolov8n.pt")
        if uploaded is None or not hasattr(uploaded, "read"):
            raise HTTPException(status_code=400, detail="Missing 'file' field in multipart upload.")
        filename = getattr(uploaded, "filename", None) or "frame.png"
        raw = await uploaded.read()
    else:
        raw = await request.body()

    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    width, height, fmt = _inspect_image_header(raw, filename)

    # Lazily run ultralytics + cv2 if installed in the host environment.
    caps = _runtime_capabilities()
    detections: list[DetectionInput] = []
    engine_mode = "image_header_fallback_planner"

    if caps["ultralytics"] and caps["cv2"]:
        try:
            import cv2  # type: ignore
            import numpy as np  # type: ignore
            from ultralytics import YOLO  # type: ignore

            arr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            weight_path = BASE_DIR / model_name
            if img is not None and weight_path.exists():
                model = YOLO(str(weight_path))
                res = model(source=img, verbose=False)[0]
                names = res.names
                for box in res.boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    xyxy = [float(v) for v in box.xyxy[0].tolist()]
                    detections.append(DetectionInput(label=str(names[cls_id]), confidence=conf, bbox=xyxy))
                engine_mode = "ultralytics_live"
        except Exception:
            detections = []

    if not detections and engine_mode != "ultralytics_live":
        detections = [
            DetectionInput(
                label="foreground-region",
                confidence=0.72,
                bbox=[round(width * 0.34, 1), round(height * 0.42, 1), round(width * 0.62, 1), round(height * 0.86, 1)],
                depth_score=0.68,
            )
        ]

    plan = _plan_astar(
        PlanRequest(
            frame_width=width,
            frame_height=height,
            model_name=model_name,
            detections=detections,
        )
    )
    plan["engine_mode"] = engine_mode
    plan["uploaded_file"] = {"name": filename, "format": fmt, "bytes": len(raw)}
    return plan


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("api_server:app", host="0.0.0.0", port=port, reload=False)
