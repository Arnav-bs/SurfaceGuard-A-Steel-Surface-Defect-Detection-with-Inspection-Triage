"""
SURFACEGUARD - Data Preparation Module
=======================================
This script prepares the NEU-DET steel surface defect dataset for YOLOv8 training.

What this script does:
1. Validates the raw dataset layout (images and XML annotations).
2. Parses Pascal VOC XML bounding-box annotations.
3. Checks for data integrity (invalid boxes, missing annotations, corrupt files).
4. Checks for duplicate images to prevent data leakage across splits.
5. Converts Pascal VOC bounding boxes (xmin, ymin, xmax, ymax) to normalized
   YOLO format (class_id, x_center, y_center, width, height).
6. Creates a deterministic 80/10/10 train/validation/test split using seed 42.
7. Generates the Ultralytics YOLO `data.yaml` configuration file.

Beginner Viva Note:
- Pascal VOC format uses pixel coordinates: (xmin, ymin, xmax, ymax).
- YOLO format uses relative normalized coordinates: (class_id, x_center, y_center, width, height),
  where all values range from 0.0 to 1.0. This makes coordinates independent of image resolution.
"""

import os
import shutil
import hashlib
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import yaml

# Exact six defect categories in the NEU-DET dataset
DEFECT_CLASSES = [
    "crazing",
    "inclusion",
    "patches",
    "pitted_surface",
    "rolled-in_scale",
    "scratches"
]

CLASS_TO_ID = {name: idx for idx, name in enumerate(DEFECT_CLASSES)}
ID_TO_CLASS = {idx: name for idx, name in enumerate(DEFECT_CLASSES)}


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of a file to detect exact duplicate images."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_voc_xml(xml_path: Path) -> Tuple[int, int, List[Tuple[int, float, float, float, float]]]:
    """
    Parse a Pascal VOC XML annotation file and convert bounding boxes to YOLO format.

    Returns:
        width (int): Image width in pixels.
        height (int): Image height in pixels.
        boxes (list): List of tuples (class_id, x_center, y_center, norm_width, norm_height).

    Raises:
        ValueError: If XML structure is invalid or corrupt.
    """
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        raise ValueError(f"Corrupt XML file at {xml_path}: {e}")

    # Extract image dimensions
    size_elem = root.find("size")
    if size_elem is not None:
        width = int(float(size_elem.find("width").text or 200))
        height = int(float(size_elem.find("height").text or 200))
    else:
        # Fallback to standard NEU-DET resolution if missing
        width, height = 200, 200

    if width <= 0 or height <= 0:
        width, height = 200, 200

    yolo_boxes = []
    for obj in root.findall("object"):
        name_elem = obj.find("name")
        if name_elem is None or not name_elem.text:
            continue

        class_name = name_elem.text.strip()
        if class_name not in CLASS_TO_ID:
            # Skip unknown classes or log warning
            continue

        class_id = CLASS_TO_ID[class_name]
        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue

        try:
            xmin = float(bndbox.find("xmin").text)
            ymin = float(bndbox.find("ymin").text)
            xmax = float(bndbox.find("xmax").text)
            ymax = float(bndbox.find("ymax").text)
        except (ValueError, TypeError, AttributeError):
            continue

        # Sanity check: ensure valid bounding box dimensions
        if xmax <= xmin or ymax <= ymin:
            # Invalid box where maximum coordinate is less than or equal to minimum
            continue

        # Clamp coordinates to image boundaries (0 to width, 0 to height)
        xmin = max(0.0, min(float(width), xmin))
        ymin = max(0.0, min(float(height), ymin))
        xmax = max(0.0, min(float(width), xmax))
        ymax = max(0.0, min(float(height), ymax))

        box_w = xmax - xmin
        box_h = ymax - ymin
        if box_w <= 0 or box_h <= 0:
            continue

        # Calculate normalized YOLO coordinates:
        # x_center, y_center, width, height (all normalized to [0, 1])
        x_center = (xmin + box_w / 2.0) / width
        y_center = (ymin + box_h / 2.0) / height
        norm_w = box_w / width
        norm_h = box_h / height

        # Clamp normalized values strictly between 0.0 and 1.0
        x_center = max(0.0, min(1.0, x_center))
        y_center = max(0.0, min(1.0, y_center))
        norm_w = max(0.0, min(1.0, norm_w))
        norm_h = max(0.0, min(1.0, norm_h))

        yolo_boxes.append((class_id, x_center, y_center, norm_w, norm_h))

    return width, height, yolo_boxes


def ensure_raw_layout(raw_dir: Path) -> Tuple[Path, Path]:
    """
    Ensure the raw data directory exists and has images/ and annotations/.
    If raw_dir is empty but data/NEU-DET exists, copy or link files automatically.
    """
    raw_images = raw_dir / "images"
    raw_annos = raw_dir / "annotations"

    raw_images.mkdir(parents=True, exist_ok=True)
    raw_annos.mkdir(parents=True, exist_ok=True)

    # Check if raw directories already contain files
    existing_imgs = list(raw_images.glob("*.[jJ][pP][gG]")) + list(raw_images.glob("*.[pP][nN][gG]"))
    existing_xmls = list(raw_annos.glob("*.[xX][mM][lL]"))

    if len(existing_imgs) == 0:
        # Check if sibling or parent NEU-DET directory exists
        neu_det_dir = raw_dir.parent / "NEU-DET"
        if not neu_det_dir.exists():
            neu_det_dir = Path("data/NEU-DET")

        if neu_det_dir.exists():
            print(f"Found source dataset at {neu_det_dir}. Setting up {raw_dir}...")
            source_imgs = neu_det_dir / "IMAGES"
            source_annos = neu_det_dir / "ANNOTATIONS"

            if source_imgs.exists():
                for img_file in source_imgs.iterdir():
                    if img_file.suffix.lower() in [".jpg", ".jpeg", ".png"]:
                        dest = raw_images / img_file.name
                        if not dest.exists():
                            shutil.copy2(img_file, dest)

            if source_annos.exists():
                for xml_file in source_annos.iterdir():
                    if xml_file.suffix.lower() == ".xml":
                        dest = raw_annos / xml_file.name
                        if not dest.exists():
                            shutil.copy2(xml_file, dest)
            print(f"Copied dataset to {raw_images} and {raw_annos}.")

    return raw_images, raw_annos


def pair_images_and_annotations(
    images_dir: Path, annotations_dir: Path
) -> Tuple[List[Tuple[Path, Path]], List[str]]:
    """
    Find valid pairs of images and their corresponding XML annotation files.
    """
    paired_items = []
    warnings = []

    # Map stems (filenames without extension) to annotation paths
    xml_map = {}
    for xml_file in annotations_dir.glob("*.xml"):
        xml_map[xml_file.stem.lower()] = xml_file

    image_extensions = [".jpg", ".jpeg", ".png"]
    image_files = [f for f in images_dir.iterdir() if f.suffix.lower() in image_extensions]

    seen_hashes = {}
    duplicates_detected = 0

    for img_path in sorted(image_files):
        stem = img_path.stem.lower()

        # Check for image hash to detect duplicate content
        img_hash = compute_file_hash(img_path)
        if img_hash in seen_hashes:
            duplicates_detected += 1
            warnings.append(f"Duplicate image content detected: {img_path.name} duplicates {seen_hashes[img_hash].name}")
            continue
        seen_hashes[img_hash] = img_path

        # Find matching XML
        if stem in xml_map:
            paired_items.append((img_path, xml_map[stem]))
        else:
            warnings.append(f"Missing annotation for image: {img_path.name}")

    if duplicates_detected > 0:
        print(f"Warning: Skipped {duplicates_detected} duplicate image(s) to prevent leakage.")

    return paired_items, warnings


def split_dataset(
    paired_items: List[Tuple[Path, Path]],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
) -> Dict[str, List[Tuple[Path, Path]]]:
    """
    Create a deterministic stratified 80/10/10 train/val/test split.
    Stratifies by the primary defect class (derived from filename prefix or annotation)
    to ensure equal representation of all 6 classes across all three splits.
    """
    import random
    random.seed(seed)

    # Group paired items by class name (NEU-DET naming convention: <class>_<index>.jpg)
    class_groups: Dict[str, List[Tuple[Path, Path]]] = {c: [] for c in DEFECT_CLASSES}
    uncategorized = []

    for img_path, xml_path in paired_items:
        assigned = False
        stem = img_path.stem.lower()
        for c in DEFECT_CLASSES:
            if stem.startswith(c):
                class_groups[c].append((img_path, xml_path))
                assigned = True
                break
        if not assigned:
            uncategorized.append((img_path, xml_path))

    splits: Dict[str, List[Tuple[Path, Path]]] = {"train": [], "val": [], "test": []}

    for c, items in class_groups.items():
        # Sort first for deterministic ordering before shuffling with fixed seed
        items = sorted(items, key=lambda x: x[0].name)
        random.shuffle(items)

        n_total = len(items)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        splits["train"].extend(items[:n_train])
        splits["val"].extend(items[n_train:n_train + n_val])
        splits["test"].extend(items[n_train + n_val:])

    if uncategorized:
        uncategorized = sorted(uncategorized, key=lambda x: x[0].name)
        random.shuffle(uncategorized)
        n_total = len(uncategorized)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        splits["train"].extend(uncategorized[:n_train])
        splits["val"].extend(uncategorized[n_train:n_train + n_val])
        splits["test"].extend(uncategorized[n_train + n_val:])

    return splits


def process_and_save_splits(
    splits: Dict[str, List[Tuple[Path, Path]]],
    output_dir: Path
) -> Dict[str, any]:
    """
    Copy images and write YOLO format labels into output_dir.
    Creates:
      output_dir/images/train, val, test
      output_dir/labels/train, val, test
      output_dir/data.yaml
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "splits": {},
        "class_counts_by_split": {},
        "total_images": 0,
        "total_annotations": 0
    }

    for split_name, items in splits.items():
        img_out = output_dir / "images" / split_name
        lbl_out = output_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        class_counts = {c: 0 for c in DEFECT_CLASSES}
        total_boxes_in_split = 0

        for img_path, xml_path in items:
            # Copy image
            dest_img = img_out / img_path.name
            shutil.copy2(img_path, dest_img)

            # Parse XML and convert to YOLO format
            _, _, yolo_boxes = parse_voc_xml(xml_path)

            # Write YOLO label file (.txt)
            label_file = lbl_out / f"{img_path.stem}.txt"
            with open(label_file, "w") as f:
                for cls_id, xc, yc, nw, nh in yolo_boxes:
                    f.write(f"{cls_id} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}\n")
                    class_counts[ID_TO_CLASS[cls_id]] += 1
                    total_boxes_in_split += 1

        summary["splits"][split_name] = len(items)
        summary["class_counts_by_split"][split_name] = class_counts
        summary["total_images"] += len(items)
        summary["total_annotations"] += total_boxes_in_split

    # Create data.yaml for Ultralytics YOLOv8
    # Using relative paths from project root so it works across machines
    yaml_content = {
        "path": str(output_dir.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(DEFECT_CLASSES),
        "names": DEFECT_CLASSES
    }

    yaml_path = output_dir / "data.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_content, f, sort_keys=False)

    summary["data_yaml"] = str(yaml_path)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Prepare NEU-DET dataset for YOLOv8 training.")
    parser.add_argument("--raw-dir", type=str, default="data/raw", help="Path to raw dataset directory.")
    parser.add_argument("--out-dir", type=str, default="data/processed", help="Path to processed output directory.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic split.")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)

    print("=" * 60)
    print("SURFACEGUARD - Dataset Preparation Pipeline")
    print("=" * 60)

    # 1. Ensure raw layout
    images_dir, annotations_dir = ensure_raw_layout(raw_dir)

    # 2. Pair images and annotations
    paired_items, warnings = pair_images_and_annotations(images_dir, annotations_dir)
    print(f"Successfully paired {len(paired_items)} images with annotations.")
    if warnings:
        print(f"Encountered {len(warnings)} data integrity warnings:")
        for w in warnings[:5]:
            print(f"  - {w}")
        if len(warnings) > 5:
            print(f"  ... and {len(warnings) - 5} more.")

    if len(paired_items) == 0:
        print("\nERROR: No valid image/annotation pairs found!")
        print("Please place the NEU-DET dataset in:")
        print(f"  Images:      {images_dir}")
        print(f"  Annotations: {annotations_dir}")
        print("Or download from: https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database")
        return

    # 3. Deterministic 80/10/10 split
    print(f"\nSplitting dataset (80% train / 10% val / 10% test, seed={args.seed})...")
    splits = split_dataset(paired_items, seed=args.seed)

    for split_name, items in splits.items():
        print(f"  Split '{split_name}': {len(items)} images")

    # 4. Process and export YOLO format
    print(f"\nWriting YOLO format labels and images to {out_dir}...")
    summary = process_and_save_splits(splits, out_dir)

    print("\nDataset preparation completed successfully!")
    print(f"Config saved to: {summary['data_yaml']}")
    print("\nClass distribution per split:")
    for split_name, counts in summary["class_counts_by_split"].items():
        print(f"  [{split_name.upper()}]: {counts}")


if __name__ == "__main__":
    main()
