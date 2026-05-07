from __future__ import annotations

import argparse
from pathlib import Path

from src.inference.common import load_class_names


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pills checker CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    classify = subparsers.add_parser("classify", help="Classify a single image")
    classify.add_argument("image", type=Path)
    classify.add_argument(
        "--model",
        type=Path,
        default=Path("models") / "pill_checker_model_b3_v3.pth",
    )
    classify.add_argument(
        "--data",
        type=Path,
        default=Path("data") / "data.yaml",
    )
    classify.add_argument("--device", type=str, default=None)
    classify.add_argument("--backend", choices=["torch", "onnx"], default="torch")

    detect = subparsers.add_parser("detect", help="Run YOLO detection")
    detect.add_argument("image", type=Path)
    detect.add_argument("--model", type=Path, required=True)
    detect.add_argument(
        "--data",
        type=Path,
        default=Path("data") / "data.yaml",
    )
    detect.add_argument("--device", type=str, default=None)
    detect.add_argument("--conf", type=float, default=0.25)

    export_onnx = subparsers.add_parser("export-onnx", help="Export EfficientNet-B3 to ONNX")
    export_onnx.add_argument(
        "--model",
        type=Path,
        default=Path("models") / "pill_checker_model_b3_v3.pth",
    )
    export_onnx.add_argument(
        "--data",
        type=Path,
        default=Path("data") / "data.yaml",
    )
    export_onnx.add_argument(
        "--output",
        type=Path,
        default=Path("models") / "pill_checker_model_b3_v3.onnx",
    )
    export_onnx.add_argument("--device", type=str, default=None)
    export_onnx.add_argument("--input-size", type=int, default=300)
    export_onnx.add_argument("--opset", type=int, default=17)

    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    class_names = load_class_names(args.data)

    if args.command == "classify":
        if args.backend == "onnx":
            from src.inference.onnx_classifier import OnnxEfficientNetB3Classifier

            classifier = OnnxEfficientNetB3Classifier(
                model_path=args.model,
                class_names=class_names,
                device=args.device,
            )
        else:
            from src.inference.classifier import EfficientNetB3Classifier

            classifier = EfficientNetB3Classifier(
                model_path=args.model,
                class_names=class_names,
                device=args.device,
            )
        result = classifier.predict_path(args.image)
        print(f"Prediction: {result.label} ({result.score:.3f})")
        for name, score in result.scores.items():
            print(f"  {name}: {score:.3f}")
        return 0

    if args.command == "detect":
        from src.inference.detector import YoloDetector

        detector = YoloDetector(
            model_path=args.model,
            class_names=class_names,
            device=args.device,
            conf=args.conf,
        )
        result = detector.predict_path(args.image)
        output = Path("detection_output.jpg")
        result.image.save(output)
        print(f"Saved: {output}")
        print(f"Summary: {result.summary}")
        return 0

    if args.command == "export-onnx":
        from src.inference.classifier import EfficientNetB3Classifier

        classifier = EfficientNetB3Classifier(
            model_path=args.model,
            class_names=class_names,
            device=args.device,
        )
        output = classifier.export_onnx(
            output_path=args.output,
            input_size=args.input_size,
            opset=args.opset,
        )
        print(f"Saved ONNX: {output}")
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

