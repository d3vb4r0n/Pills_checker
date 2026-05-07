from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image


@dataclass
class ClassificationResult:
    label: str
    score: float
    scores: Dict[str, float]


class EfficientNetB3Classifier:
    def __init__(
        self,
        model_path: Path,
        class_names: List[str],
        device: Optional[str] = None,
    ) -> None:
        self.model_path = model_path
        self.class_names = class_names
        self.device = device
        self._model = None
        self._transform = None

    def _lazy_imports(self):
        import torch
        from torchvision import models, transforms

        return torch, models, transforms

    def _strip_prefix(self, state_dict: Dict[str, object]) -> Dict[str, object]:
        cleaned = {}
        for key, value in state_dict.items():
            if key.startswith("module."):
                cleaned[key[len("module.") :]] = value
            elif key.startswith("model."):
                cleaned[key[len("model.") :]] = value
            else:
                cleaned[key] = value
        return cleaned

    def _sanitize_classifier(self, state_dict: Dict[str, object]) -> Dict[str, object]:
        weight_key = "classifier.1.weight"
        bias_key = "classifier.1.bias"
        weight = state_dict.get(weight_key)
        if weight is not None and hasattr(weight, "shape"):
            if weight.shape[0] != len(self.class_names):
                state_dict = dict(state_dict)
                state_dict.pop(weight_key, None)
                state_dict.pop(bias_key, None)
        return state_dict

    def _load_model(self):
        torch, models, transforms = self._lazy_imports()
        model = models.efficientnet_b3(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(in_features, len(self.class_names))

        checkpoint = torch.load(self.model_path, map_location="cpu")
        if isinstance(checkpoint, torch.nn.Module):
            model = checkpoint
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint.get("state_dict", checkpoint)
            state_dict = self._strip_prefix(state_dict)
            state_dict = self._sanitize_classifier(state_dict)
            model.load_state_dict(state_dict, strict=False)
        else:
            raise ValueError("Unsupported checkpoint format")

        device = torch.device(
            self.device if self.device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        model.to(device).eval()

        self._transform = transforms.Compose(
            [
                transforms.Resize((300, 300)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
        self._model = model
        self.device = str(device)

    def _ensure_model(self):
        if self._model is None or self._transform is None:
            self._load_model()

    def export_onnx(
        self,
        output_path: Path,
        input_size: int = 300,
        opset: int = 17,
    ) -> Path:
        self._ensure_model()
        torch, _, _ = self._lazy_imports()
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        device = self._model.parameters().__next__().device
        dummy = torch.zeros(1, 3, input_size, input_size, device=device)
        torch.onnx.export(
            self._model,
            dummy,
            str(output_path),
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=opset,
        )
        return output_path

    def predict_path(self, image_path: Path) -> ClassificationResult:
        self._ensure_model()
        torch, _, _ = self._lazy_imports()

        image = Image.open(image_path).convert("RGB")
        tensor = self._transform(image).unsqueeze(0)
        tensor = tensor.to(self._model.parameters().__next__().device)

        with torch.no_grad():
            logits = self._model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()

        scores = {name: float(score) for name, score in zip(self.class_names, probs)}
        best_index = int(max(range(len(probs)), key=lambda i: probs[i]))
        return ClassificationResult(
            label=self.class_names[best_index],
            score=float(probs[best_index]),
            scores=scores,
        )
