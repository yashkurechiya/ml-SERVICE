import os
from functools import lru_cache
from typing import Any

from ultralytics import YOLO

MODEL_NAME = os.getenv("YOLO_MODEL", "yolov8n.pt")


@lru_cache(maxsize=1)
def get_model() -> YOLO:
    return YOLO(MODEL_NAME)


def detect_objects(image: Any, confidence_threshold: float = 0.5) -> list[dict[str, Any]]:
    model = get_model()
    results = model.predict(image, conf=confidence_threshold, verbose=False)

    detections: list[dict[str, Any]] = []
    for result in results:
        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls.item())
            xyxy = box.xyxy[0].tolist()
            detections.append(
                {
                    "label": names.get(cls_id, str(cls_id)),
                    "confidence": round(float(box.conf.item()), 4),
                    "bbox": [round(float(value), 2) for value in xyxy],
                }
            )

    return detections
