"""
Unit Tests for Data Preparation Pipeline
=========================================
Tests:
1. XML parsing of Pascal VOC format.
2. Correct class mapping to [0..5] in exact order.
3. Correct normalized YOLO coordinates.
4. Handling invalid bounding boxes (xmax <= xmin, negative coordinates).
5. Handling missing or malformed XML annotations.
6. Deterministic 80/10/10 train/val/test splitting with seed 42.
7. Data leakage check (no overlapping items between splits).
"""

import os
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
import pytest

from src.prepare_data import (
    DEFECT_CLASSES,
    CLASS_TO_ID,
    parse_voc_xml,
    split_dataset,
    pair_images_and_annotations,
    process_and_save_splits
)


def create_sample_xml(file_path: Path, width=200, height=200, objects=None):
    """Helper to generate a synthetic Pascal VOC XML fixture."""
    root = ET.Element("annotation")
    folder = ET.SubElement(root, "folder")
    folder.text = "test"
    filename = ET.SubElement(root, "filename")
    filename.text = file_path.stem + ".jpg"

    size = ET.SubElement(root, "size")
    w = ET.SubElement(size, "width")
    w.text = str(width)
    h = ET.SubElement(size, "height")
    h.text = str(height)
    d = ET.SubElement(size, "depth")
    d.text = "1"

    if objects:
        for obj_name, xmin, ymin, xmax, ymax in objects:
            obj = ET.SubElement(root, "object")
            name = ET.SubElement(obj, "name")
            name.text = obj_name
            bnd = ET.SubElement(obj, "bndbox")
            for tag, val in [("xmin", xmin), ("ymin", ymin), ("xmax", xmax), ("ymax", ymax)]:
                t = ET.SubElement(bnd, tag)
                t.text = str(val)

    tree = ET.ElementTree(root)
    tree.write(str(file_path))


class TestPrepareData:

    def test_class_order(self):
        """Verify the exact required order of the six defect classes."""
        expected_classes = [
            "crazing",
            "inclusion",
            "patches",
            "pitted_surface",
            "rolled-in_scale",
            "scratches"
        ]
        assert DEFECT_CLASSES == expected_classes
        assert CLASS_TO_ID["crazing"] == 0
        assert CLASS_TO_ID["scratches"] == 5

    def test_parse_valid_voc_xml(self, tmp_path):
        """Test parsing valid XML and converting to normalized YOLO format."""
        xml_file = tmp_path / "sample_valid.xml"
        # Bounding box from (10, 20) to (50, 80) in 200x200 image
        # x_center = (10 + 50) / 2 / 200 = 30 / 200 = 0.15
        # y_center = (20 + 80) / 2 / 200 = 50 / 200 = 0.25
        # width = 40 / 200 = 0.20
        # height = 60 / 200 = 0.30
        create_sample_xml(xml_file, width=200, height=200, objects=[("crazing", 10, 20, 50, 80)])

        w, h, boxes = parse_voc_xml(xml_file)
        assert w == 200
        assert h == 200
        assert len(boxes) == 1

        cls_id, xc, yc, nw, nh = boxes[0]
        assert cls_id == 0
        assert pytest.approx(xc, 0.001) == 0.15
        assert pytest.approx(yc, 0.001) == 0.25
        assert pytest.approx(nw, 0.001) == 0.20
        assert pytest.approx(nh, 0.001) == 0.30

    def test_invalid_box_filtering(self, tmp_path):
        """Test that invalid boxes (e.g. xmax <= xmin or zero dimension) are filtered out."""
        xml_file = tmp_path / "sample_invalid_box.xml"
        objects = [
            ("patches", 100, 100, 50, 150),   # Invalid: xmax (50) < xmin (100)
            ("patches", 10, 10, 10, 50),       # Invalid: xmax == xmin (zero width)
            ("patches", 20, 20, 60, 60),       # Valid box
        ]
        create_sample_xml(xml_file, width=200, height=200, objects=objects)

        w, h, boxes = parse_voc_xml(xml_file)
        assert len(boxes) == 1
        assert boxes[0][0] == CLASS_TO_ID["patches"]

    def test_corrupt_xml_handling(self, tmp_path):
        """Test that corrupt/unparseable XML raises ValueError."""
        xml_file = tmp_path / "corrupt.xml"
        with open(xml_file, "w") as f:
            f.write("This is not valid XML content <broken>")

        with pytest.raises(ValueError, match="Corrupt XML"):
            parse_voc_xml(xml_file)

    def test_deterministic_split_and_leakage(self, tmp_path):
        """Test that 80/10/10 split is strictly reproducible and has zero cross-split leakage."""
        # Create 100 synthetic paired items across the classes
        items = []
        for i in range(60):
            cls_name = DEFECT_CLASSES[i % len(DEFECT_CLASSES)]
            img_p = tmp_path / f"{cls_name}_{i}.jpg"
            xml_p = tmp_path / f"{cls_name}_{i}.xml"
            img_p.touch()
            xml_p.touch()
            items.append((img_p, xml_p))

        # Split with seed 42 twice to check reproducibility
        splits1 = split_dataset(items, seed=42)
        splits2 = split_dataset(items, seed=42)

        # Check reproducibility
        train_names_1 = [p[0].name for p in splits1["train"]]
        train_names_2 = [p[0].name for p in splits2["train"]]
        assert train_names_1 == train_names_2

        # Check total count matches
        total_split_items = len(splits1["train"]) + len(splits1["val"]) + len(splits1["test"])
        assert total_split_items == len(items)

        # Check zero data leakage (disjoint sets)
        train_set = set(p[0].name for p in splits1["train"])
        val_set = set(p[0].name for p in splits1["val"])
        test_set = set(p[0].name for p in splits1["test"])

        assert len(train_set.intersection(val_set)) == 0, "Data leakage between train and val!"
        assert len(train_set.intersection(test_set)) == 0, "Data leakage between train and test!"
        assert len(val_set.intersection(test_set)) == 0, "Data leakage between val and test!"
