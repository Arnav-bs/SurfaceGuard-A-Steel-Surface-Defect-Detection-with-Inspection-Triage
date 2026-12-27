

import os
import tempfile
import argparse
from pathlib import Path
from typing import Dict, List, Any, Union, Optional

# Set YOLO config directory to temp directory
cfg_dir = Path(tempfile.gettempdir()) / "ultralytics_cfg"
cfg_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(cfg_dir).replace("\\", "/"))

import numpy as np
import cv2
from PIL import Image

# Exact six defect categories
DEFECT_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

# Color palette for defect classes (BGR format for OpenCV)
CLASS_COLORS = {
    "crazing": (255, 105, 180),        # Pink
    "inclusion": (0, 165, 255),        # Orange
    "patches": (50, 205, 50),          # Lime Green
    "pitted_surface": (255, 215, 0),   # Gold/Yellow
    "rolled-in_scale": (180, 105, 255),# Purple
    "scratches": (0, 215, 255)         # Cyan
}


def load_defect_model(model_path: Union[str, Path] = "models/best.pt"):
   
    from ultralytics import YOLO

    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"\nTrained model weights not found at: '{model_path}'\n"
            "Please train the model first by running:\n"
            "  1. python src/prepare_data.py\n"
            "  2. python src/train.py\n"
            "This ensures real defect detection weights are used rather than an unsuited COCO model."
        )

    return YOLO(str(model_path))


def convert_image_to_bgr_array(image_source: Union[str, Path, np.ndarray, Image.Image]) -> np.ndarray:
    
    if isinstance(image_source, (str, Path)):
        path_str = str(image_source)
        if not os.path.exists(path_str):
            raise FileNotFoundError(f"Image not found at: {path_str}")
        img = cv2.imread(path_str)
        if img is None:
            raise ValueError(f"Could not read/decode image at: {path_str}")
        return img

    elif isinstance(image_source, Image.Image):
        # Convert PIL Image to RGB numpy array, then to BGR
        rgb_arr = np.array(image_source.convert("RGB"))
        return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)

    elif isinstance(image_source, np.ndarray):
        # Ensure proper 3-channel BGR format
        if len(image_source.shape) == 2:
            return cv2.cvtColor(image_source, cv2.COLOR_GRAY2BGR)
        elif len(image_source.shape) == 3 and image_source.shape[2] == 4:
            return cv2.cvtColor(image_source, cv2.COLOR_BGRA2BGR)
        return image_source.copy()

    else:
        raise TypeError(f"Unsupported image source type: {type(image_source)}")


def predict_defects(
    model_or_path: Any,
    image_source: Union[str, Path, np.ndarray, Image.Image],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45
) -> Dict[str, Any]:
    
    # Load model if a path was passed
    if isinstance(model_or_path, (str, Path)):
        model = load_defect_model(model_or_path)
    else:
        model = model_or_path

    # Convert source to standardized BGR numpy array
    raw_bgr = convert_image_to_bgr_array(image_source)
    height, width = raw_bgr.shape[:2]

    # Run YOLOv8 inference
    # Note: verbose=False keeps terminal output clean
    results = model.predict(
        source=raw_bgr,
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False
    )

    detections = []
    annotated_bgr = raw_bgr.copy()

    if results and len(results) > 0:
        result = results[0]
        boxes = result.boxes

        if boxes is not None and len(boxes) > 0:
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy().tolist()  # [xmin, ymin, xmax, ymax]
                conf = float(boxes.conf[i].cpu().numpy())
                cls_idx = int(boxes.cls[i].cpu().numpy())

                # Map class index to class name
                if hasattr(model, "names") and cls_idx in model.names:
                    cls_name = model.names[cls_idx]
                elif 0 <= cls_idx < len(DEFECT_CLASSES):
                    cls_name = DEFECT_CLASSES[cls_idx]
                else:
                    cls_name = f"class_{cls_idx}"

                xmin, ymin, xmax, ymax = xyxy
                box_w = max(0.0, xmax - xmin)
                box_h = max(0.0, ymax - ymin)
                box_area = box_w * box_h
                box_area_pct = (box_area / (width * height)) * 100.0 if (width * height) > 0 else 0.0

                # Normalized coordinates (for reference/export)
                norm_xc = ((xmin + xmax) / 2.0) / width if width > 0 else 0.0
                norm_yc = ((ymin + ymax) / 2.0) / height if height > 0 else 0.0
                norm_w = box_w / width if width > 0 else 0.0
                norm_h = box_h / height if height > 0 else 0.0

                det = {
                    "defect_id": i + 1,
                    "class_name": cls_name,
                    "class_id": cls_idx,
                    "confidence": round(conf, 3),
                    "bbox": [round(xmin, 1), round(ymin, 1), round(xmax, 1), round(ymax, 1)],
                    "bbox_normalized": [round(norm_xc, 4), round(norm_yc, 4), round(norm_w, 4), round(norm_h, 4)],
                    "box_area_pixels": int(round(box_area)),
                    "box_area_percentage": round(box_area_pct, 2)
                }
                detections.append(det)

                # Draw bounding box and label on annotated image
                color = CLASS_COLORS.get(cls_name, (0, 255, 0))
                pt1 = (int(round(xmin)), int(round(ymin)))
                pt2 = (int(round(xmax)), int(round(ymax)))
                cv2.rectangle(annotated_bgr, pt1, pt2, color, 2)

                # Draw label banner
                label_text = f"{cls_name} {conf:.2f}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.45
                thickness = 1
                (text_w, text_h), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)
                label_y = max(int(ymin) - 5, text_h + 4)
                cv2.rectangle(
                    annotated_bgr,
                    (int(xmin), label_y - text_h - 4),
                    (int(xmin) + text_w + 4, label_y + baseline - 2),
                    color,
                    -1
                )
                cv2.putText(
                    annotated_bgr,
                    label_text,
                    (int(xmin) + 2, label_y - 2),
                    font,
                    font_scale,
                    (0, 0, 0),
                    thickness,
                    cv2.LINE_AA
                )

    return {
        "detections": detections,
        "num_defects": len(detections),
        "annotated_image": annotated_bgr,
        "raw_image": raw_bgr,
        "image_shape": (height, width)
    }


def main():
    parser = argparse.ArgumentParser(description="Run SURFACEGUARD defect detection on an image.")
    parser.add_argument("--image", type=str, required=True, help="Path to input image file.")
    parser.add_argument("--model", type=str, default="models/best.pt", help="Path to trained model weights.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="IOU threshold for NMS.")
    parser.add_argument("--save-output", type=str, default=None, help="Optional path to save annotated image.")
    args = parser.parse_args()

    print("=" * 60)
    print("SURFACEGUARD - Defect Detection Inference")
    print("=" * 60)

    try:
        results = predict_defects(
            model_or_path=args.model,
            image_source=args.image,
            conf_threshold=args.conf,
            iou_threshold=args.iou
        )
    except FileNotFoundError as e:
        print(e)
        return

    print(f"\nImage analyzed: {args.image}")
    print(f"Total defects detected: {results['num_defects']}")
    for det in results["detections"]:
        print(f"  - #{det['defect_id']} [{det['class_name']}] Conf: {det['confidence']:.2f} | Box: {det['bbox']}")

    if args.save_output:
        out_path = Path(args.save_output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), results["annotated_image"])
        print(f"\nAnnotated image saved to: {args.save_output}")


if __name__ == "__main__":
    main()
