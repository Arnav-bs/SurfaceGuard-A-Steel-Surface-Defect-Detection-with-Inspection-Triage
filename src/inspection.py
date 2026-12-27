

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import cv2


def check_image_reliability(
    image: np.ndarray,
    min_resolution: Tuple[int, int] = (100, 100),
    blur_threshold: float = 50.0,
    brightness_low: float = 40.0,
    brightness_high: float = 220.0
) -> Dict[str, Any]:
  
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        return {
            "is_reliable": False,
            "error": "Corrupt or unreadable image file.",
            "warnings": ["Image cannot be decoded or is empty."],
            "blur_score": 0.0,
            "brightness_score": 0.0,
            "resolution": (0, 0)
        }

    h, w = image.shape[:2]
    warnings = []
    is_reliable = True

    # 1. Resolution Check
    min_w, min_h = min_resolution
    if w < min_w or h < min_h:
        warnings.append(f"Low resolution: {w}x{h} px (recommended minimum: {min_w}x{min_h} px).")
        is_reliable = False

    # Convert to grayscale for blur and brightness analysis
    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif len(image.shape) == 3 and image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        gray = image

    # 2. Blur Check (Laplacian Variance)
    # The Laplacian operator highlights rapid intensity changes (edges).
    # A sharp image has high edge variance; a blurry image has low edge variance.
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    is_blurry = laplacian_var < blur_threshold
    if is_blurry:
        warnings.append(f"Potential blur detected (sharpness score: {laplacian_var:.1f}, threshold: {blur_threshold}).")

    # 3. Brightness / Lighting Check
    mean_brightness = float(np.mean(gray))
    is_poor_lighting = False
    if mean_brightness < brightness_low:
        is_poor_lighting = True
        warnings.append(f"Image is under-exposed/dark (brightness: {mean_brightness:.1f}/255).")
    elif mean_brightness > brightness_high:
        is_poor_lighting = True
        warnings.append(f"Image is over-exposed/washed out (brightness: {mean_brightness:.1f}/255).")

    return {
        "is_reliable": is_reliable and not is_blurry and not is_poor_lighting,
        "is_blurry": is_blurry,
        "is_poor_lighting": is_poor_lighting,
        "blur_score": round(laplacian_var, 2),
        "brightness_score": round(mean_brightness, 2),
        "resolution": (w, h),
        "warnings": warnings,
        "domain_notice": "Validated domain: close-up hot-rolled steel surface imagery."
    }


def calculate_bounding_box_union_area(
    boxes: List[List[float]],
    image_shape: Tuple[int, int]
) -> Tuple[int, float]:
    
    height, width = image_shape[:2]
    if height <= 0 or width <= 0 or not boxes:
        return 0, 0.0

    # Create a 2D binary mask for the surface
    # 0 = clean surface, 1 = defect-affected area
    mask = np.zeros((height, width), dtype=np.uint8)

    for box in boxes:
        x1, y1, x2, y2 = box
        # Clamp coordinates to image boundaries
        x1_clamped = max(0, min(width, int(round(x1))))
        y1_clamped = max(0, min(height, int(round(y1))))
        x2_clamped = max(0, min(width, int(round(x2))))
        y2_clamped = max(0, min(height, int(round(y2))))

        if x2_clamped > x1_clamped and y2_clamped > y1_clamped:
            # Set the union region to 1
            mask[y1_clamped:y2_clamped, x1_clamped:x2_clamped] = 1

    total_pixels = height * width
    affected_pixels = int(np.count_nonzero(mask))
    affected_percentage = (affected_pixels / total_pixels) * 100.0

    return affected_pixels, round(affected_percentage, 2)


def compute_inspection_triage(
    detections: List[Dict[str, Any]],
    image_shape: Tuple[int, int],
    low_area_threshold: float = 5.0,
    high_area_threshold: float = 20.0,
    low_count_threshold: int = 2,
    high_count_threshold: int = 5
) -> Dict[str, Any]:
   
    defect_count = len(detections)
    height, width = image_shape[:2]

    # Extract pixel boxes for union area calculation
    boxes = [d["bbox"] for d in detections if "bbox" in d]
    affected_pixels, affected_area_pct = calculate_bounding_box_union_area(boxes, (height, width))

    # Triage categorization logic
    if defect_count == 0:
        priority = "Review Required"
        badge_color = "secondary"
        status_message = "No known defect detected – manual inspection still required."
        recommendation = (
            "No known surface defect detected with current model confidence. "
            "Because the training dataset (NEU-DET) contains only defect categories without "
            "a certified defect-free baseline class, this steel surface cannot be automatically "
            "certified as defect-free. Route to standard visual QA inspection."
        )
    elif affected_area_pct >= high_area_threshold or defect_count >= high_count_threshold:
        priority = "High"
        badge_color = "danger"
        status_message = f"High inspection priority ({defect_count} defects, {affected_area_pct}% surface affected)."
        recommendation = (
            "Immediate halt / quarantine batch. Significant surface defect coverage detected. "
            "Route to metallurgical analysis and ultrasonic depth testing before processing."
        )
    elif affected_area_pct >= low_area_threshold or defect_count >= low_count_threshold:
        priority = "Medium"
        badge_color = "warning"
        status_message = f"Medium inspection priority ({defect_count} defects, {affected_area_pct}% surface affected)."
        recommendation = (
            "Priority queue for manual defect dimensioning. Surface damage is localized but "
            "exceeds single-defect tolerance. Verify thickness and surface integrity."
        )
    else:
        priority = "Low"
        badge_color = "success"
        status_message = f"Low inspection priority ({defect_count} defect(s), {affected_area_pct}% surface affected)."
        recommendation = (
            "Standard queue for secondary visual check. Minor defect footprint detected. "
            "Assess whether surface grinding or buffing can remediate the defect."
        )

    # Compile defect breakdown
    defect_classes = [d.get("class_name", "unknown") for d in detections]
    unique_classes = sorted(list(set(defect_classes)))
    confidences = [d.get("confidence", 0.0) for d in detections]
    avg_confidence = round(float(np.mean(confidences)), 3) if confidences else 0.0

    return {
        "priority": priority,
        "badge_color": badge_color,
        "defect_count": defect_count,
        "defect_classes": unique_classes,
        "average_confidence": avg_confidence,
        "affected_pixels": affected_pixels,
        "affected_area_percentage": affected_area_pct,
        "total_pixels": height * width,
        "status_message": status_message,
        "recommendation": recommendation,
        "disclaimer": (
            "Notice: Inspection priority is a heuristic sorting triage for quality control, "
            "NOT a certified structural or metallurgical material-damage assessment."
        )
    }
