from __future__ import annotations

import csv
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from src.inference.classifier import EfficientNetB3Classifier
from src.inference.common import load_class_names
from src.inference.onnx_classifier import OnnxEfficientNetB3Classifier


class PillsCheckerApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Pills Checker")
        self.geometry("980x820")
        self.configure(bg="#f2f5f9")

        self.root_path = Path(__file__).resolve().parents[1]
        self.data_yaml = self.root_path / "data" / "data.yaml"
        self.class_names = load_class_names(self.data_yaml)

        self.image_path = tk.StringVar(value="")
        self.folder_path = tk.StringVar(value="")
        self.model_path = tk.StringVar(
            value=str(self.root_path / "models" / "pill_checker_model_b3_v3.pth")
        )
        self.mode = tk.StringVar(value="classify")
        self.backend = tk.StringVar(value="torch")
        self.status = tk.StringVar(value="Select an image to start.")

        self._preview = None
        self._classifier = None
        self._onnx_classifier = None
        self.result_badge = None
        self.result_details = None
        self._sync_backend_with_model(Path(self.model_path.get()))
        self._build_ui()

    def _build_ui(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"))
        style.configure("Subheader.TLabel", font=("Segoe UI", 10))
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"))
        style.map("Accent.TButton", background=[("active", "#2f5d9e")])

        header = tk.Frame(self, bg="#2f6fad")
        header.pack(fill=tk.X)
        tk.Label(
            header,
            text="Pills Checker",
            font=("Segoe UI", 16, "bold"),
            fg="white",
            bg="#2f6fad",
        ).pack(side=tk.LEFT, padx=16, pady=12)
        tk.Label(
            header,
            text="EfficientNet-B3 classification",
            font=("Segoe UI", 10),
            fg="#e7f0ff",
            bg="#2f6fad",
        ).pack(side=tk.LEFT, padx=8)

        top = ttk.Frame(self)
        top.pack(fill=tk.X, padx=12, pady=8)

        ttk.Button(top, text="Open Image", command=self._choose_image).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Button(top, text="Run", command=self._run_inference, style="Accent.TButton").pack(
            side=tk.LEFT, padx=4
        )
        ttk.Button(top, text="Open Folder", command=self._choose_folder).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Button(top, text="Run Folder", command=self._run_folder).pack(
            side=tk.LEFT, padx=4
        )

        ttk.Label(top, text="Mode:").pack(side=tk.LEFT, padx=8)
        ttk.Radiobutton(top, text="Classify", variable=self.mode, value="classify").pack(
            side=tk.LEFT
        )

        model_frame = ttk.Frame(self)
        model_frame.pack(fill=tk.X, padx=12, pady=4)
        ttk.Label(model_frame, text="Model:").pack(side=tk.LEFT)
        ttk.Entry(model_frame, textvariable=self.model_path, width=64).pack(
            side=tk.LEFT, padx=6
        )
        ttk.Button(model_frame, text="Browse", command=self._choose_model).pack(
            side=tk.LEFT
        )
        ttk.Label(model_frame, text="Backend:").pack(side=tk.LEFT, padx=(12, 4))
        ttk.Combobox(
            model_frame,
            textvariable=self.backend,
            values=("torch", "onnx"),
            state="readonly",
            width=8,
        ).pack(side=tk.LEFT)

        folder_frame = ttk.Frame(self)
        folder_frame.pack(fill=tk.X, padx=12, pady=4)
        ttk.Label(folder_frame, text="Folder:").pack(side=tk.LEFT)
        ttk.Entry(folder_frame, textvariable=self.folder_path, width=70).pack(
            side=tk.LEFT, padx=6
        )
        ttk.Button(folder_frame, text="Browse", command=self._choose_folder).pack(
            side=tk.LEFT
        )

        result_frame = ttk.Frame(self)
        result_frame.pack(fill=tk.X, padx=12, pady=(4, 8))
        ttk.Label(result_frame, text="Result:").pack(side=tk.LEFT)
        self.result_badge = tk.Label(
            result_frame,
            text="—",
            font=("Segoe UI", 12, "bold"),
            fg="#1f2a44",
            bg="#dfe6ef",
            padx=12,
            pady=4,
        )
        self.result_badge.pack(side=tk.LEFT, padx=8)
        self.result_details = ttk.Label(result_frame, text="")
        self.result_details.pack(side=tk.LEFT, padx=4)

        self.preview_label = tk.Label(
            self,
            text="No image loaded",
            bg="white",
            relief=tk.SOLID,
            borderwidth=1,
        )
        self.preview_label.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        ttk.Label(self, textvariable=self.status, anchor="w").pack(
            fill=tk.X, padx=12, pady=6
        )

    def _choose_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Select image",
            filetypes=[("Images", "*.jpg;*.jpeg;*.png;*.bmp")],
        )
        if path:
            self.image_path.set(path)
            self._load_preview(Path(path))
            self.status.set("Image loaded. Ready to run.")

    def _choose_folder(self) -> None:
        path = filedialog.askdirectory(title="Select folder with images")
        if path:
            self.folder_path.set(path)
            self.status.set("Folder selected. Ready to run batch.")

    def _choose_model(self) -> None:
        path = filedialog.askopenfilename(
            title="Select model",
            filetypes=[("Model files", "*.pth;*.pt;*.onnx"), ("All files", "*.*")],
        )
        if path:
            self.model_path.set(path)
            self._classifier = None
            self._onnx_classifier = None
            self._sync_backend_with_model(Path(path))
            self.status.set(f"Model updated. Backend: {self.backend.get()}.")

    def _sync_backend_with_model(self, model_path: Path) -> None:
        if model_path.suffix.lower() == ".onnx":
            self.backend.set("onnx")
        else:
            self.backend.set("torch")

    def _load_preview(self, image_path: Path, max_size: int = 700) -> None:
        image = Image.open(image_path).convert("RGB")
        image.thumbnail((max_size, max_size))
        self._preview = ImageTk.PhotoImage(image)
        self.preview_label.configure(image=self._preview, text="")

    def _ensure_classifier(self) -> EfficientNetB3Classifier:
        if self._classifier is None:
            model_path = Path(self.model_path.get())
            self._classifier = EfficientNetB3Classifier(model_path, self.class_names)
        return self._classifier

    def _ensure_onnx_classifier(self) -> OnnxEfficientNetB3Classifier:
        if self._onnx_classifier is None:
            model_path = Path(self.model_path.get())
            self._onnx_classifier = OnnxEfficientNetB3Classifier(
                model_path, self.class_names
            )
        return self._onnx_classifier

    def _set_result_badge(self, label: str, score: float) -> None:
        if not self.result_badge or not self.result_details:
            return
        lower = label.lower()
        if lower == "damaged":
            color = "#d9534f"
        elif lower == "intact":
            color = "#2ecc71"
        else:
            color = "#dfe6ef"
        self.result_badge.configure(text=label, bg=color, fg="white")
        self.result_details.configure(text=f"Confidence: {score:.3f}")

    def _set_result_neutral(self, message: str) -> None:
        if not self.result_badge or not self.result_details:
            return
        self.result_badge.configure(text=message, bg="#dfe6ef", fg="#1f2a44")
        self.result_details.configure(text="")

    def _iter_images(self, folder: Path):
        extensions = {".jpg", ".jpeg", ".png", ".bmp"}
        return sorted(
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.lower() in extensions
        )

    def _run_folder(self) -> None:
        if not self.folder_path.get():
            messagebox.showwarning("No folder", "Please select a folder first.")
            return
        if self.mode.get() != "classify":
            messagebox.showwarning("Unsupported", "Batch mode supports only Classify.")
            return

        folder = Path(self.folder_path.get())
        images = self._iter_images(folder)
        if not images:
            messagebox.showinfo("No images", "No supported images found in the folder.")
            return

        try:
            if self.backend.get() == "onnx":
                classifier = self._ensure_onnx_classifier()
            else:
                classifier = self._ensure_classifier()
        except Exception as exc:  # pragma: no cover - UI feedback
            messagebox.showerror("Error", str(exc))
            return

        output_path = folder / "batch_results.csv"
        counts = {name: 0 for name in self.class_names}
        rows = []
        first_scores = None
        all_same = True
        for image_path in images:
            try:
                result = classifier.predict_path(image_path)
                row = {
                    "file": image_path.name,
                    "label": result.label,
                    "score": f"{result.score:.6f}",
                }
                score_tuple = tuple(
                    round(result.scores.get(name, 0.0), 6) for name in self.class_names
                )
                if first_scores is None:
                    first_scores = score_tuple
                elif score_tuple != first_scores:
                    all_same = False

                for name in self.class_names:
                    row[name] = f"{result.scores.get(name, 0.0):.6f}"
                row["error"] = ""
                counts[result.label] = counts.get(result.label, 0) + 1
            except Exception as exc:  # pragma: no cover - per-file error
                row = {"file": image_path.name, "label": "", "score": ""}
                for name in self.class_names:
                    row[name] = ""
                row["error"] = str(exc)
            rows.append(row)

        fieldnames = ["file", "label", "score", *self.class_names, "error"]
        try:
            with output_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        except Exception as exc:  # pragma: no cover - IO error
            messagebox.showerror("Error", f"Failed to write CSV: {exc}")
            return

        summary = ", ".join(f"{name}: {count}" for name, count in counts.items())
        self.status.set(f"Batch done. {summary}. Saved: {output_path.name}")
        self._set_result_neutral("Batch")
        message = f"{summary}\nSaved: {output_path}"
        if first_scores is not None and all_same and len(rows) > 1:
            message += "\n\nNote: all predictions are identical. Verify model weights."
        messagebox.showinfo("Batch completed", message)

    def _run_inference(self) -> None:
        if not self.image_path.get():
            messagebox.showwarning("No image", "Please select an image first.")
            return

        image_path = Path(self.image_path.get())
        if self.mode.get() == "classify":
            try:
                if self.backend.get() == "onnx":
                    classifier = self._ensure_onnx_classifier()
                else:
                    classifier = self._ensure_classifier()
                result = classifier.predict_path(image_path)
            except Exception as exc:  # pragma: no cover - UI feedback
                messagebox.showerror("Error", str(exc))
                return

            parts = [f"{name}: {score:.3f}" for name, score in result.scores.items()]
            self.status.set(
                f"Prediction: {result.label} ({result.score:.3f}) | " + "; ".join(parts)
            )
            self._set_result_badge(result.label, result.score)
            self._load_preview(image_path)


if __name__ == "__main__":
    app = PillsCheckerApp()
    app.mainloop()

