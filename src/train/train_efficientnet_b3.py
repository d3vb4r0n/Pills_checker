from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

import yaml


@dataclass
class CsvSample:
    image_path: Path
    label: int


class CsvImageDataset(Dataset):
    def __init__(self, samples: List[CsvSample], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        sample = self.samples[index]
        image = Image.open(sample.image_path).convert("RGB")
        tensor = self.transform(image)
        return tensor, sample.label


def _load_class_names(data_yaml: Path) -> List[str]:
    with data_yaml.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    names = payload.get("names", [])
    if not names or not isinstance(names, list):
        raise ValueError("data.yaml must contain class names")
    return names


def _load_samples(csv_path: Path, class_to_idx: Dict[str, int], root: Path) -> List[CsvSample]:
    samples: List[CsvSample] = []
    with csv_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            image_path = root / row["image_path"]
            label_name = row["label"]
            if label_name not in class_to_idx:
                raise ValueError(f"Unknown label: {label_name}")
            samples.append(CsvSample(image_path=image_path, label=class_to_idx[label_name]))
    return samples


def _build_transforms(train: bool) -> transforms.Compose:
    items = [transforms.Resize((300, 300))]
    if train:
        items.append(transforms.RandomHorizontalFlip(p=0.5))
    items.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    return transforms.Compose(items)


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += labels.numel()
    return 0.0 if total == 0 else correct / total


def train(
    train_csv: Path,
    val_csv: Path,
    data_yaml: Path,
    output_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    num_workers: int,
    device: str,
    root: Path,
    freeze_backbone: bool,
) -> None:
    class_names = _load_class_names(data_yaml)
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    train_samples = _load_samples(train_csv, class_to_idx, root)
    val_samples = _load_samples(val_csv, class_to_idx, root)

    train_loader = DataLoader(
        CsvImageDataset(train_samples, _build_transforms(train=True)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = DataLoader(
        CsvImageDataset(val_samples, _build_transforms(train=False)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    device_obj = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(class_names))

    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("classifier"):
                param.requires_grad = False

    model.to(device_obj)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device_obj)
            labels = labels.to(device_obj)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        val_acc = _evaluate(model, val_loader, device_obj)
        avg_loss = total_loss / max(len(train_loader), 1)
        print(f"Epoch {epoch}/{epochs} - loss: {avg_loss:.4f} - val_acc: {val_acc:.4f}")

        if val_acc >= best_acc:
            best_acc = val_acc
            torch.save({"state_dict": model.state_dict(), "class_names": class_names}, output_path)
            print(f"Saved best model: {output_path}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train EfficientNet-B3 classifier.")
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=Path("data") / "train_classification.csv",
    )
    parser.add_argument(
        "--val-csv",
        type=Path,
        default=Path("data") / "val_classification.csv",
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=Path("data") / "data.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models") / "pill_checker_model_b3_v3.pth",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--freeze-backbone", action="store_true")
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    train(
        train_csv=args.train_csv,
        val_csv=args.val_csv,
        data_yaml=args.data_yaml,
        output_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        num_workers=args.num_workers,
        device=args.device,
        root=args.root,
        freeze_backbone=args.freeze_backbone,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

