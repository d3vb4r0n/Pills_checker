from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from PIL import Image


@dataclass
class DetectionResult:
    image: Image.Image
    summary: str


class YoloDetector:
    def __init__(
        self,
        model_path: Path,
        class_names: Optional[List[str]] = None,
        device: Optional[str] = None,
        conf: float = 0.25,
    ) -> None:
        self.model_path = model_path
        self.class_names = class_names
        self.device = device
        self.conf = conf
        self._model = None

    def _lazy_imports(self):
        try:
            from ultralytics import YOLO
        except Exception as exc:  # pragma: no cover - UI handles error
            raise RuntimeError("ultralytics is required for detection") from exc
        return YOLO

    def _ensure_model(self):
        if self._model is None:
            YOLO = self._lazy_imports()
            self._model = YOLO(str(self.model_path))

    def predict_path(self, image_path: Path) -> DetectionResult:
        self._ensure_model()
        results = self._model.predict(
            source=str(image_path),
            conf=self.conf,
            device=self.device,
            verbose=False,
        )
        result = results[0]
        rendered = result.plot()
        image = Image.fromarray(rendered[..., ::-1])

        names = result.names
        counts = {}
        if result.boxes is not None and len(result.boxes) > 0:
            for cls_id in result.boxes.cls.tolist():
                name = names[int(cls_id)] if names else str(int(cls_id))
                counts[name] = counts.get(name, 0) + 1
        summary = "No detections" if not counts else ", ".join(
            f"{name}: {count}" for name, count in counts.items()
        )
        return DetectionResult(image=image, summary=summary)

