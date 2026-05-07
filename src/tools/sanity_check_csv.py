from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Quickly inspect a classification CSV.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--limit", type=int, default=5)
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    counts = Counter()
    rows = []
    with args.csv.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            counts[row.get("label", "")] += 1
            if len(rows) < args.limit:
                rows.append(row)

    print("Counts:")
    for label, count in counts.items():
        print(f"  {label}: {count}")

    if rows:
        print("\nSample rows:")
        for row in rows:
            print(f"  {row['image_path']} -> {row['label']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

