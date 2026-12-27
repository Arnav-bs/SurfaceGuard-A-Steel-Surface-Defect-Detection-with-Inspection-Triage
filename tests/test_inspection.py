"""
Unit Tests for Inspection Triage & Defect Severity Module
=========================================================
Tests:
1. Bounding box union area with zero boxes (0.0%).
2. Single bounding box area calculation.
3. Two non-overlapping bounding boxes (exact sum of areas).
4. Two completely overlapping bounding boxes (union equals one box area - no double-counting!).
5. Partially overlapping bounding boxes.
6. Inspection priority assignment (Low, Medium, High).
7. Dataset limitation handling (0 defects -> Review Required, never 'Product Passed').
8. Image reliability: blur detection and brightness checks.
"""

import numpy as np
import pytest

from src.inspection import (
    calculate_bounding_box_union_area,
    compute_inspection_triage,
    check_image_reliability
)


class TestInspectionLogic:

    def test_union_area_empty_boxes(self):
        """Zero boxes should result in 0 pixels and 0.0% affected area."""
        pixels, pct = calculate_bounding_box_union_area([], (200, 200))
        assert pixels == 0
        assert pct == 0.0

    def test_union_area_single_box(self):
        """Single 50x50 box in a 100x100 image should cover 2500 pixels (25.0%)."""
        box = [10, 10, 60, 60]  # width=50, height=50 -> 2500 px
        pixels, pct = calculate_bounding_box_union_area([box], (100, 100))
        assert pixels == 2500
        assert pct == 25.0

    def test_union_area_non_overlapping_boxes(self):
        """Two non-overlapping 20x20 boxes in 100x100 image should sum to 800 px (8.0%)."""
        box1 = [0, 0, 20, 20]      # 400 px
        box2 = [50, 50, 70, 70]    # 400 px
        pixels, pct = calculate_bounding_box_union_area([box1, box2], (100, 100))
        assert pixels == 800
        assert pct == 8.0

    def test_union_area_completely_overlapping_boxes(self):
        """
        CRITICAL VIVA TEST:
        Two completely identical/overlapping 50x50 boxes MUST NOT double count.
        Sum of individual areas = 5000 px (50%).
        Union area = 2500 px (25.0%).
        """
        box1 = [10, 10, 60, 60]  # 2500 px
        box2 = [10, 10, 60, 60]  # 2500 px (identical box)
        pixels, pct = calculate_bounding_box_union_area([box1, box2], (100, 100))
        assert pixels == 2500
        assert pct == 25.0

    def test_union_area_partially_overlapping_boxes(self):
        """
        Two 20x20 boxes overlapping by 10x10.
        Box 1: [0, 0, 20, 20] -> 400 px
        Box 2: [10, 10, 30, 30] -> 400 px
        Overlap: [10, 10, 20, 20] -> 100 px
        Union: 400 + 400 - 100 = 700 px (7.0% of 100x100).
        """
        box1 = [0, 0, 20, 20]
        box2 = [10, 10, 30, 30]
        pixels, pct = calculate_bounding_box_union_area([box1, box2], (100, 100))
        assert pixels == 700
        assert pct == 7.0

    def test_triage_zero_defects_limitation(self):
        """
        CRITICAL NON-NEGOTIABLE RULE:
        When 0 defects are detected, priority must be 'Review Required'.
        It must NEVER say 'Product Passed' or 'Defect Free'.
        """
        triage = compute_inspection_triage([], (200, 200))
        assert triage["priority"] == "Review Required"
        assert triage["defect_count"] == 0
        assert "manual inspection still required" in triage["status_message"].lower()
        assert "passed" not in triage["status_message"].lower()
        assert "defect free" not in triage["status_message"].lower()

    def test_triage_low_priority(self):
        """Small defect area (e.g. 2%) with 1 defect should trigger Low Priority."""
        detections = [{
            "defect_id": 1,
            "class_name": "scratches",
            "confidence": 0.85,
            "bbox": [10, 10, 20, 20]  # 100 px in 200x200 (0.25%)
        }]
        triage = compute_inspection_triage(detections, (200, 200))
        assert triage["priority"] == "Low"
        assert triage["defect_count"] == 1
        assert triage["affected_area_percentage"] < 5.0

    def test_triage_high_priority(self):
        """Large defect area (> 20%) should trigger High Priority."""
        detections = [{
            "defect_id": 1,
            "class_name": "patches",
            "confidence": 0.90,
            "bbox": [10, 10, 190, 190]  # 32400 px in 200x200 (81.0%)
        }]
        triage = compute_inspection_triage(detections, (200, 200))
        assert triage["priority"] == "High"
        assert triage["affected_area_percentage"] >= 20.0

    def test_image_reliability_blur(self):
        """A flat/uniform image has 0 edge variance and should be flagged as blurry."""
        flat_img = np.full((200, 200, 3), 128, dtype=np.uint8)
        report = check_image_reliability(flat_img)
        assert report["is_blurry"] is True
        assert report["is_reliable"] is False

    def test_image_reliability_brightness(self):
        """Extremely dark image should trigger under-exposure warning."""
        dark_img = np.full((200, 200, 3), 10, dtype=np.uint8)
        report = check_image_reliability(dark_img)
        assert report["is_poor_lighting"] is True
        assert report["brightness_score"] < 40.0

    def test_image_reliability_corrupt(self):
        """None or empty image should fail gracefully."""
        report = check_image_reliability(None)
        assert report["is_reliable"] is False
        assert "error" in report
