from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image


@dataclass
class OnnxClassificationResult:
    label: str
    score: float
    scores: Dict[str, float]


class OnnxEfficientNetB3Classifier:
    def __init__(
        self,
        model_path: Path,
        class_names: List[str],
        device: Optional[str] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.class_names = class_names
        self.device = device
        self._session = None

    def _lazy_imports(self):
        try:
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover - UI handles error
            raise RuntimeError("onnxruntime is required for ONNX inference") from exc
        return ort

    def _ensure_session(self):
        if self._session is not None:
            return

        ort = self._lazy_imports()
        providers = None
        if self.device and self.device.lower().startswith("cuda"):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(self.model_path), providers=providers)

    def _preprocess(self, image: Image.Image, size: int = 300) -> np.ndarray:
        image = image.convert("RGB").resize((size, size))
        array = np.asarray(image).astype(np.float32) / 255.0
        array = (array - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        array = np.transpose(array, (2, 0, 1))
        return array[np.newaxis, ...]

    def predict_path(self, image_path: Path) -> OnnxClassificationResult:
        self._ensure_session()
        image = Image.open(image_path)
        input_tensor = self._preprocess(image)

        input_name = self._session.get_inputs()[0].name
        outputs = self._session.run(None, {input_name: input_tensor})
        logits = outputs[0][0]
        exp = np.exp(logits - np.max(logits))
        probs = exp / exp.sum()

        scores = {name: float(score) for name, score in zip(self.class_names, probs)}
        best_index = int(np.argmax(probs))
        return OnnxClassificationResult(
            label=self.class_names[best_index],
            score=float(probs[best_index]),
            scores=scores,
        )

