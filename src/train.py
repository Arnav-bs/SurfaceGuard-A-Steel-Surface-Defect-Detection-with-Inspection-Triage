

import os
import sys
import shutil
import tempfile
import argparse
from pathlib import Path
from typing import Optional
import torch 

# Set YOLO config directory to temp directory
cfg_dir = Path(tempfile.gettempdir()) / "ultralytics_cfg"
cfg_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg_dir).replace("\\", "/"))

from ultralytics import YOLO


def train_model(
    data_yaml: str = "data/processed/data.yaml",
    weights: str = "yolov8n.pt",
    epochs: int = 15,
    imgsz: int = 320,
    batch_size: int = 16,
    seed: int = 42,
    patience: int = 5,
    project: Optional[str] = None,
    output_model_dir: str = "models",
    results_dir: str = "results"
) -> str:
    """
    Fine-tune YOLOv8 on the prepared NEU-DET dataset.

    Returns:
        Path to the best saved model file (models/best.pt).
    """
    data_path = Path(data_yaml)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset configuration '{data_yaml}' not found!\n"
            "Please run 'python src/prepare_data.py' first."
        )

    # Automatically select CUDA GPU if available, otherwise fallback to CPU
    has_cuda = torch.cuda.is_available()
    device = 0 if has_cuda else "cpu"
    device_name = torch.cuda.get_device_name(0) if has_cuda else "CPU"

    # Resolve project directory
    if project is None:
        project_dir = Path("runs/train").resolve()
    else:
        project_dir = Path(project).resolve()
    project_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SURFACEGUARD - YOLOv8 Fine-Tuning Pipeline")
    print("=" * 60)
    print(f"Device:           {device_name} (device parameter: {device})")
    print(f"Base Weights:     {weights}")
    print(f"Dataset Config:   {data_yaml}")
    print(f"Epochs:           {epochs}")
    print(f"Batch Size:       {batch_size}")
    print(f"Image Size:       {imgsz}")
    print(f"Random Seed:      {seed}")
    print(f"Early Stopping:   patience={patience}")
    print(f"Workers:          0 (Windows safe)")
    print(f"Project Dir:      {project_dir}")
    print("=" * 60)

    # Load YOLOv8n model
    model = YOLO(weights)

    # Train the model
    # Note: workers=0 is mandatory on Windows to avoid freeze/multiprocessing lockup
    results = model.train(
        data=str(data_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        seed=seed,
        patience=patience,
        device=device,
        workers=0,
        project=str(project_dir).replace("\\", "/"),
        name="neu_det_run",
        exist_ok=True,
        plots=True,
        save=True
    )

    # Locate best trained weights
    run_dir = project_dir / "neu_det_run"
    trained_best = run_dir / "weights" / "best.pt"
    if not trained_best.exists():
        # Fallback to last.pt if best.pt is absent
        trained_best = run_dir / "weights" / "last.pt"

    if not trained_best.exists():
        raise RuntimeError(f"Training completed but could not find weights at {trained_best}")

    # Ensure output directories exist
    out_models = Path(output_model_dir)
    out_results = Path(results_dir)
    out_models.mkdir(parents=True, exist_ok=True)
    out_results.mkdir(parents=True, exist_ok=True)

    # Copy best weights to models/best.pt
    dest_best = out_models / "best.pt"
    shutil.copy2(trained_best, dest_best)
    print(f"\nSuccessfully saved fine-tuned model to: {dest_best.resolve()}")

    # Copy key training plots and metrics to results/
    copied_plots = []
    plot_names = [
        "results.png",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "F1_curve.png",
        "PR_curve.png",
        "P_curve.png",
        "R_curve.png",
        "results.csv"
    ]
    for plot_file in plot_names:
        src_file = run_dir / plot_file
        if src_file.exists():
            dest_file = out_results / plot_file
            shutil.copy2(src_file, dest_file)
            copied_plots.append(plot_file)

    if copied_plots:
        print(f"Saved training visualization artifacts to '{results_dir}/': {', '.join(copied_plots)}")

    return str(dest_best)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 on NEU-DET surface defect dataset.")
    parser.add_argument("--data", type=str, default="data/processed/data.yaml", help="Path to data.yaml.")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="Initial pretrained weights.")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--imgsz", type=int, default=320, help="Input image dimension.")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    train_model(
        data_yaml=args.data,
        weights=args.weights,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch_size=args.batch,
        seed=args.seed,
        patience=args.patience
    )


if __name__ == "__main__":
    main()
