from __future__ import annotations

from pathlib import Path
from typing import List

import yaml

DEFAULT_CLASS_NAMES = ["damaged", "intact"]


def load_class_names(data_yaml_path: Path) -> List[str]:
    if not data_yaml_path.exists():
        return DEFAULT_CLASS_NAMES
    data = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, list) and names:
        return [str(n) for n in names]
    if isinstance(names, dict) and names:
        try:
            return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
        except (ValueError, TypeError):
            return [str(v) for v in names.values()]
    return DEFAULT_CLASS_NAMES

