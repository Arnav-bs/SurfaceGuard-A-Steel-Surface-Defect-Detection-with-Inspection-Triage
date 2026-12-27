"""
Unit Tests for Model Prediction & Inference Interface
======================================================
Tests:
1. Missing model file raises clear FileNotFoundError with train instructions.
2. Image conversion handling for file paths, PIL Images, and numpy arrays.
3. Prediction output format and dictionary schema validation using a mock/dummy YOLO output.
"""

from pathlib import Path
import numpy as np
from PIL import Image
import pytest

from src.predict import (
    load_defect_model,
    convert_image_to_bgr_array,
    predict_defects
)


class TestPredictModule:

    def test_missing_model_raises_filenotfound(self):
        """Ensure missing model weights raise clear informative error."""
        fake_path = "models/non_existent_weights_123.pt"
        with pytest.raises(FileNotFoundError, match="Trained model weights not found"):
            load_defect_model(fake_path)

    def test_convert_image_from_numpy(self):
        """Test array conversion from grayscale and BGR."""
        gray = np.zeros((100, 100), dtype=np.uint8)
        bgr = convert_image_to_bgr_array(gray)
        assert bgr.shape == (100, 100, 3)

        rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        bgr2 = convert_image_to_bgr_array(rgb)
        assert bgr2.shape == (100, 100, 3)

    def test_convert_image_from_pil(self):
        """Test conversion from PIL Image to BGR numpy array."""
        pil_img = Image.new("RGB", (80, 80), color="blue")
        bgr = convert_image_to_bgr_array(pil_img)
        assert isinstance(bgr, np.ndarray)
        assert bgr.shape == (80, 80, 3)

    def test_convert_image_invalid_type(self):
        """Test that invalid types raise TypeError."""
        with pytest.raises(TypeError):
            convert_image_to_bgr_array(12345)

    def test_prediction_output_structure_with_mock(self):
        """
        Verify that predict_defects returns the exact required schema
        when given a mock model object.
        """
        class MockBox:
            def __init__(self):
                import torch
                self.xyxy = torch.tensor([[10.0, 10.0, 50.0, 60.0]])
                self.conf = torch.tensor([0.88])
                self.cls = torch.tensor([2])  # class 2 = patches

            def __len__(self):
                return 1

        class MockResult:
            def __init__(self):
                self.boxes = MockBox()

        class MockYOLO:
            def __init__(self):
                self.names = {0: "crazing", 1: "inclusion", 2: "patches", 3: "pitted_surface", 4: "rolled-in_scale", 5: "scratches"}

            def predict(self, source, conf, iou, verbose):
                return [MockResult()]

        dummy_img = np.zeros((200, 200, 3), dtype=np.uint8)
        mock_model = MockYOLO()
        out = predict_defects(mock_model, dummy_img)

        assert "detections" in out
        assert "annotated_image" in out
        assert "raw_image" in out
        assert "num_defects" in out
        assert out["num_defects"] == 1

        det = out["detections"][0]
        assert det["class_name"] == "patches"
        assert det["class_id"] == 2
        assert det["confidence"] == 0.88
        assert det["bbox"] == [10.0, 10.0, 50.0, 60.0]
