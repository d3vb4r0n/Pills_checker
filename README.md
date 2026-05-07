# Pills Checker

Minimal Tkinter app + CLI for pill blister inspection.

## What this does

- **Classification**: uses EfficientNet-B3 weights (from `models/*.pth`) to predict `damaged` vs `intact`.
- **Batch folder run**: classify every image in a folder and save `batch_results.csv`.
- **ONNX export**: convert the EfficientNet-B3 `.pth` to `.onnx`.
- **ONNX inference**: run classification with the ONNX backend (faster on some CPUs).

## Install

Create/activate a venv, then install base requirements:

```powershell
pip install -r requirements.txt
```

## Run the Tkinter app

```powershell
python -m src.app
```

The app auto-selects the backend based on the model file extension (`.pth` -> torch, `.onnx` -> onnx).

## Prepare classification CSVs

```powershell
python -m src.tools.prepare_classification
```

This creates:
- `data/train_classification.csv`
- `data/val_classification.csv`
- `data/test_classification.csv`

## Train EfficientNet-B3 (GPU recommended)

```powershell
python -m src.train.train_efficientnet_b3 --epochs 10 --batch-size 16 --output models\pill_checker_model_b3_v3.pth
```

## Run CLI classification

```powershell
python -m src.cli classify data\test\images\0101069901524_top_png.rf.c2434df5288d34ed20016956dfe0f535.jpg --model models\pill_checker_model_b3_v3.pth
```

## Run CLI classification with ONNX

```powershell
python -m src.cli classify data\test\images\0101069901524_top_png.rf.c2434df5288d34ed20016956dfe0f535.jpg --model models\pill_checker_model_b3_v3.onnx --backend onnx
```

## Export to ONNX

```powershell
python -m src.cli export-onnx --model models\pill_checker_model_b3_v3.pth --output models\pill_checker_model_b3_v3.onnx
```

## Notes

- The dataset in `data` is labeled in YOLO format.
- Classification uses ImageNet normalization and 300x300 resize (EfficientNet-B3 default).
- If your `.pth` has different classifier head sizes, the loader drops mismatched classifier weights.
- ONNX is helpful when you want faster CPU inference or easier deployment.
