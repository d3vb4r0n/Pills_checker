from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional

import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def _load_data_yaml(data_yaml: Path) -> Dict[str, object]:
    with data_yaml.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _resolve_path(base: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (base / path).resolve()
    if path.exists():
        return path
    if value.startswith("../"):
        fallback = (base / value.lstrip("../")).resolve()
        if fallback.exists():
            return fallback
    return path


def _iter_images(image_dir: Path, limit: Optional[int]) -> List[Path]:
    items = [
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    items.sort()
    if limit is not None:
        return items[:limit]
    return items


def _label_for_image(
    image_path: Path,
    labels_dir: Path,
    damaged_id: int,
    damaged_label: str,
    intact_label: str,
) -> str:
    label_path = labels_dir / f"{image_path.stem}.txt"
    if not label_path.exists():
        return intact_label

    try:
        content = label_path.read_text(encoding="utf-8").strip()
    except OSError:
        return intact_label

    if not content:
        return intact_label

    for line in content.splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            class_id = int(float(parts[0]))
        except ValueError:
            continue
        if class_id == damaged_id:
            return damaged_label
    return intact_label


def _write_csv(rows: List[Dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image_path", "label"])
        writer.writeheader()
        writer.writerows(rows)


def build_classification_csv(
    data_yaml: Path,
    output_dir: Path,
    limit: Optional[int],
) -> None:
    payload = _load_data_yaml(data_yaml)
    class_names = payload.get("names", [])
    if not class_names or not isinstance(class_names, list):
        raise ValueError("data.yaml must contain class names")

    damaged_label = "damaged"
    intact_label = "intact"
    if damaged_label not in class_names or intact_label not in class_names:
        raise ValueError("Expected class names ['damaged', 'intact'] in data.yaml")

    damaged_id = class_names.index(damaged_label)
    data_root = data_yaml.parent
    project_root = data_root.resolve().parent

    splits = {
        "train": payload.get("train"),
        "val": payload.get("val"),
        "test": payload.get("test"),
    }

    for split, value in splits.items():
        if not value:
            continue
        image_dir = _resolve_path(data_root, str(value))
        labels_dir = image_dir.parent / "labels"
        rows: List[Dict[str, str]] = []
        for image_path in _iter_images(image_dir, limit):
            label = _label_for_image(
                image_path,
                labels_dir,
                damaged_id=damaged_id,
                damaged_label=damaged_label,
                intact_label=intact_label,
            )
            relative_path = image_path.resolve().relative_to(project_root)
            rows.append({"image_path": str(relative_path), "label": label})

        output_path = output_dir / f"{split}_classification.csv"
        _write_csv(rows, output_path)
        print(f"{split}: {len(rows)} rows -> {output_path}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert YOLO labels to image-level classification CSV files."
    )
    parser.add_argument(
        "--data-yaml",
        type=Path,
        default=Path("data") / "data.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit per split for quick smoke tests.",
    )
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()
    build_classification_csv(
        data_yaml=args.data_yaml,
        output_dir=args.output_dir,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

