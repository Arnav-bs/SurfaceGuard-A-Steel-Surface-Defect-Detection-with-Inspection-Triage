"""
Smoke Test for End-to-End YOLOv8 Training & Inference
=====================================================
Runs a short 1-epoch training cycle on a minimal fixture dataset
to confirm:
1. Ultralytics YOLOv8 training loop executes without crashing on CPU/GPU.
2. Model weights (best.pt) are saved to disk.
3. Inference runs successfully on the produced weights.
"""

import os
import shutil
from pathlib import Path
import numpy as np
import cv2
import yaml
import pytest

from src.train import train_model
from src.predict import load_defect_model, predict_defects
from src.prepare_data import DEFECT_CLASSES


@pytest.fixture(scope="module")
def minimal_training_fixture(tmp_path_factory):
    """
    Create a minimal dataset with 6 images (1 for each class) for train and val splits.
    This fixture allows smoke testing the entire training pipeline in seconds.
    """
    base_dir = tmp_path_factory.mktemp("smoke_dataset")
    img_train = base_dir / "images" / "train"
    img_val = base_dir / "images" / "val"
    lbl_train = base_dir / "labels" / "train"
    lbl_val = base_dir / "labels" / "val"

    for d in [img_train, img_val, lbl_train, lbl_val]:
        d.mkdir(parents=True, exist_ok=True)

    # Generate 6 synthetic images (64x64) and labels
    for i, cls_name in enumerate(DEFECT_CLASSES):
        # Create a small image
        dummy_img = np.full((64, 64, 3), 128, dtype=np.uint8)
        # Draw a synthetic defect mark
        cv2.rectangle(dummy_img, (10, 10), (30, 30), (50, 50, 50), -1)

        img_name = f"{cls_name}_0.jpg"
        lbl_name = f"{cls_name}_0.txt"

        cv2.imwrite(str(img_train / img_name), dummy_img)
        cv2.imwrite(str(img_val / img_name), dummy_img)

        # Label: class_id, xc, yc, w, h
        label_content = f"{i} 0.3125 0.3125 0.3125 0.3125\n"
        with open(lbl_train / lbl_name, "w") as f:
            f.write(label_content)
        with open(lbl_val / lbl_name, "w") as f:
            f.write(label_content)

    # Write data.yaml
    yaml_dict = {
        "path": str(base_dir).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "nc": 6,
        "names": DEFECT_CLASSES
    }
    yaml_path = base_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_dict, f, sort_keys=False)

    return base_dir, yaml_path


class TestTrainingSmoke:

    def test_one_epoch_smoke_training(self, minimal_training_fixture, tmp_path):
        """
        Verify that 1 epoch of training executes cleanly,
        produces a model file, and can be loaded for prediction.
        """
        base_dir, yaml_path = minimal_training_fixture
        smoke_model_dir = tmp_path / "smoke_models"
        smoke_results_dir = tmp_path / "smoke_results"

        # Run 1 epoch smoke training
        saved_model_path = train_model(
            data_yaml=str(yaml_path),
            weights="yolov8n.pt",
            epochs=1,
            imgsz=64,
            batch_size=2,
            seed=42,
            project=str(tmp_path / "smoke_runs"),
            output_model_dir=str(smoke_model_dir),
            results_dir=str(smoke_results_dir)
        )

        assert os.path.exists(saved_model_path), f"Trained weights not found at {saved_model_path}!"
        assert os.path.getsize(saved_model_path) > 1000000, "Saved model file is unexpectedly small."

        # Verify inference using the newly trained weights
        model = load_defect_model(saved_model_path)
        sample_img = np.full((64, 64, 3), 128, dtype=np.uint8)
        res = predict_defects(model, sample_img, conf_threshold=0.1)

        assert "detections" in res
        assert "annotated_image" in res
        assert "num_defects" in res
