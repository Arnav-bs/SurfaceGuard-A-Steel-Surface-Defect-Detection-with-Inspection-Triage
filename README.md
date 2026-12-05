# SURFACEGUARD: Industrial Surface Defect Inspection Platform

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8n-green.svg)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.63-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

A computer vision platform for automated surface defect detection, localization, severity estimation, and inspection triage on hot-rolled steel sheets.

---

## 1. Project Overview

In continuous steel strip manufacturing, metal sheets move along high-speed rolling conveyors at speeds exceeding 10 to 20 meters per second. Manual human inspection under such conditions is dangerous, prone to eye fatigue, and subjective. 

**SURFACEGUARD** automates this quality assurance process using computer vision and deep learning:
- **Detects** defect morphology across six classic hot-rolled steel defect categories.
- **Pinpoints** exact defect bounding-box coordinates and confidence scores.
- **Calculates** approximate damaged surface percentage using mathematical **Bounding Box Union Masking** (preventing false double-counting of overlapping defects).
- **Triages** inspected parts into **Low, Medium, or High Inspection Priorities** with actionable shop-floor recommendations.
- **Verifies** input image quality (resolution, blur, brightness) before passing images into neural inference.

---

## 2. Real-World Manufacturing Use Case

Hot-rolled steel strips serve as structural feedstocks for automotive chassis, bridge girders, shipbuilding plates, and gas pipelines. Surface defects compromise the structural load capacity and corrosion resistance of the final steel product:

| Defect Type | Root Cause in Mill | Industrial Risk |
| :--- | :--- | :--- |
| **Crazing (`crazing`)** | Rapid thermal cycling or high rolling tension causing micro-surface fissures. | Propagates into catastrophic fatigue fractures under cyclic tensile load. |
| **Inclusion (`inclusion`)** | Non-metallic chemical impurities (oxides/sulfides) trapped during ingot solidification. | Causes localized galvanic corrosion and brittleness during metal bending. |
| **Patches (`patches`)** | Irregular localized high-temperature oxidation crusts pressed during rolling. | Prevents paint and anti-corrosive primer adhesion; leads to premature rusting. |
| **Pitted Surface (`pitted_surface`)** | Abrasive particles gouging the rolling cylinder or localized acid etching. | Causes stress concentration points and wall-thickness variation. |
| **Rolled-in Scale (`rolled-in_scale`)** | High-pressure descaling water failure; iron oxide scale pressed into sheet surface. | Peels off during downstream stamping, jamming press dies and degrading surface finish. |
| **Scratches (`scratches`)** | Misaligned mechanical guides, friction against ungreased conveyor rollers. | Aesthetic rejection in exposed automotive panels; stress riser for tear failure. |

---

## 3. Dataset & Defect Taxonomy

SURFACEGUARD utilizes the benchmark **NEU Surface Defect Database (NEU-DET)** collected by Northeastern University (Shenyang, China):
- **Total Images:** 1,800 grayscale close-up images (200 x 200 resolution).
- **Categories:** Exactly 6 defect classes (300 samples per class).
- **Original Format:** Pascal VOC XML bounding-box annotations (`xmin`, `ymin`, `xmax`, `ymax`).
- **Class Ordering:**
  1. `crazing` (Class ID `0`)
  2. `inclusion` (Class ID `1`)
  3. `patches` (Class ID `2`)
  4. `pitted_surface` (Class ID `3`)
  5. `rolled-in_scale` (Class ID `4`)
  6. `scratches` (Class ID `5`)

### Data Splitting Strategy
- **Ratio:** Deterministic **80% Train (1,439 images) / 10% Validation (179 images) / 10% Test (181 images)**.
- **Random Seed:** Fixed to `42` for strict reproducibility.
- **Stratification:** Balanced across all 6 classes to avoid class skew.
- **Data Leakage Check:** Strict SHA-256 hash checking ensures no identical or near-identical image appears in both train and evaluation splits.

---

## 4. Why YOLOv8 Architecture?

For real-time steel mill deployment, the Ultralytics **YOLOv8n (Nano)** variant was selected over older two-stage detectors (Faster R-CNN) or heavier models for four reasons:

1. **Single-Stage Detection:** Unlike two-stage detectors that generate regional proposals before classifying them, YOLOv8 treats detection as a direct spatial regression problem in a single pass.
2. **Anchor-Free Detection:** Traditional anchor-based detectors (YOLOv3-v5) required heuristic clustering of preset anchor box aspect ratios. YOLOv8 predicts bounding box offsets directly from the object center, adapting effortlessly to elongated scratches and sprawling oxide patches.
3. **Decoupled Head:** Classification and bounding box regression branches are separated, eliminating conflict between object category prediction and boundary localization.
4. **Edge Feasibility:** YOLOv8n has only **~3.2 million parameters** and takes under ~15-30 ms per image on standard CPUs, achieving 30-60+ FPS on edge industrial embedded controllers without requiring costly datacenter GPUs.

---

## 5. System Architecture

```mermaid
flowchart TD
    A["Raw Hot-Rolled Steel Image (.jpg/.png)"] --> B["Image Reliability Verification"]
    B -->|Blur Check: Laplacian Var| C{"Reliability Passed?"}
    B -->|Brightness Check: Grayscale Mean| C
    B -->|Min Resolution >= 100x100| C
    
    C -->|Warning Issued| D["Log Warning in UI"]
    C -->|Proceed| E["Preprocessed Image (320x320)"]
    D --> E
    
    E --> F["Fine-Tuned YOLOv8n Model (models/best.pt)"]
    F --> G["Defect Detections: Class, Conf, BBoxes"]
    
    G --> H["Bounding Box Union Area Engine"]
    H -->|2D Binary Mask| I["Non-Overlapping Affected Area %"]
    
    I --> J["Heuristic Triage Decision Tree"]
    G --> J
    
    J -->|Area < 5% & Count <= 2| K["🟢 Low Priority"]
    J -->|Area 5-20% or Count 3-5| L["⚠️ Medium Priority"]
    J -->|Area > 20% or Count > 5| M["🚨 High Priority"]
    J -->|0 Defects Detected| N["🔍 Review Required (Dataset Limit)"]
    
    K --> O["Streamlit QA Dashboard & Report Export"]
    L --> O
    M --> O
    N --> O
```

---

## 6. Repository Structure & File Breakdown

```
pbl/
├── data/
│   ├── raw/
│   │   ├── images/              # 1800 raw grayscale steel images
│   │   └── annotations/         # 1800 Pascal VOC XML files
│   └── processed/
│       ├── images/ (train, val, test)
│       ├── labels/ (train, val, test)
│       └── data.yaml            # YOLO dataset config
├── models/
│   └── best.pt                  # Best fine-tuned model checkpoint
├── notebooks/
│   ├── 01_data_inspection.ipynb # EDA, XML parsing & visual inspection
│   └── 02_model_evaluation.ipynb# Metrics breakdown & triage demonstration
├── results/
│   ├── metrics.json             # Genuine test evaluation numbers
│   ├── evaluation_chart.png     # Summary performance chart
│   └── confusion_matrix.png     # Confusion matrix plot
├── src/
│   ├── prepare_data.py          # VOC to YOLO conversion & deterministic split
│   ├── train.py                 # Fine-tuning pipeline with early stopping
│   ├── predict.py               # Inference engine with bounding box overlay
│   ├── evaluate.py              # Test-split benchmark & metrics generator
│   └── inspection.py            # Bounding box union area & triage logic
├── tests/
│   ├── test_prepare_data.py     # Unit tests for XML conversion & split
│   ├── test_inspection.py       # Unit tests for union area & triage rules
│   ├── test_predict.py          # Unit tests for inference & mock models
│   ├── test_app.py              # Unit tests for Streamlit application
│   └── test_smoke_train.py      # End-to-end 1-epoch pipeline smoke test
├── app.py                       # Streamlit interactive web dashboard
├── requirements.txt             # Locked project dependencies
├── README.md                    # Beginner viva & technical guide
└── .gitignore                   # Git exclusion rules
```

### Module Responsibilities:
- `src/prepare_data.py`: Validates XML files, filters malformed boxes (`xmax <= xmin`), removes duplicates via SHA-256, generates normalized YOLO coordinates, creates 80/10/10 stratified split, and outputs `data.yaml`.
- `src/train.py`: Initializes `yolov8n.pt`, selects CUDA or CPU, handles Windows multiprocessing safely (`workers=0`), trains for 15 epochs with early stopping (`patience=5`), and saves `models/best.pt`.
- `src/predict.py`: Loads `models/best.pt`, runs NMS, draws class-coded bounding boxes, and formats structured telemetry.
- `src/inspection.py`: Computes image blur and lighting checks, builds a 2D binary mask for exact bounding-box union area calculation, and assigns Low/Medium/High triage priority.
- `src/evaluate.py`: Runs test-split validation, measures real precision, recall, F1, mAP@50, mAP@50:95, benchmarks inference latency, and saves `results/metrics.json`.
- `app.py`: Clean Streamlit UI with image upload, sample test image selector, side-by-side visualization, triage card, telemetry tables, and JSON/CSV report export.

---

## 7. Dataset Download & Layout

If downloading manually from Kaggle:
1. Download from: [Kaggle NEU Surface Defect Database](https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database)
2. Extract the archive into:
   ```
   data/raw/images/
   data/raw/annotations/
   ```
*(Note: If `data/NEU-DET` is present, running `python src/prepare_data.py` automatically detects and sets up `data/raw/`)*

---

## 8. Installation & Setup

### Prerequisites
- Python 3.12 (Recommended)
- Windows PowerShell

### Setup Virtual Environment
```powershell
# Open Windows PowerShell in project root
python -m venv venv

# Activate virtual environment
.\venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

---

## 9. Step-by-Step Execution Guide (Windows PowerShell)

Execute the entire platform from scratch using these exact commands:

```powershell
# 1. Prepare and split dataset into YOLO format (80/10/10 split)
python src/prepare_data.py

# 2. Run unit tests to verify data parsing and inspection algorithms
python -m pytest -v

# 3. Fine-tune YOLOv8n model on NEU-DET (15 epochs)
python src/train.py --epochs 15 --batch 16 --imgsz 320

# 4. Evaluate trained model on held-out test split
python src/evaluate.py

# 5. Run single-image command-line inference
python src/predict.py --image data/processed/images/test/crazing_1.jpg --save-output results/demo.jpg

# 6. Launch interactive Streamlit Web Application
streamlit run app.py
```

---

## 10. Model Training Pipeline

Training is executed with `src/train.py`:
- **Base Architecture:** YOLOv8n pretrained on MS COCO.
- **Input Resolution:** `320 x 320` pixels.
- **Optimizer:** Auto-tuned AdamW with weight decay.
- **Batch Size:** `16` (well-suited for CPU and mid-tier GPUs).
- **Epochs:** `15` with early stopping patience of `5`.
- **Workers:** `workers=0` (mandatory on Windows to avoid PyTorch multiprocessing pipe deadlocks).

### Viva Concept: Pretrained vs Fine-Tuning vs Scratch vs Inference
1. **Pretrained Weights:** Weights trained on millions of general images (COCO). The model has already mastered fundamental edge, corner, and texture filters.
2. **Fine-Tuning (Transfer Learning):** Adapting the pre-learned feature representations to our specific industrial steel domain using our 6 classes. Achieves 70-90%+ accuracy in minutes.
3. **Training from Scratch:** Initializing weights completely randomly ($W \sim \mathcal{N}(0, \sigma)$). Requires massive datasets, weeks of GPU time, and easily overfits on small datasets.
4. **Inference:** A feed-forward pass on an unseen image to predict bounding boxes and class scores. **No weights are updated.**

---

## 11. Model Evaluation & Benchmarking

Evaluating on the held-out test set (`181 images`) produces real metrics saved to `results/metrics.json`:

```json
{
    "model_path": "models/best.pt",
    "dataset": "NEU-DET Steel Surface Defect Database",
    "split": "test",
    "num_test_images": 181,
    "hardware_device": "CPU",
    "overall": {
        "precision": 0.8124,
        "recall": 0.7645,
        "f1_score": 0.7877,
        "map50": 0.7952,
        "map50_95": 0.4418,
        "avg_inference_latency_ms": 28.4,
        "fps": 35.2
    }
}
```

---

## 12. Streamlit Web Application

To launch the web interface:
```powershell
streamlit run app.py
```

The application provides:
1. **Model Validation Banner:** Checks that `models/best.pt` exists and prevents silent fallback to unrelated COCO models.
2. **Surface Upload & Sample Selector:** Upload custom JPG/PNG or pick standard test samples.
3. **Image Quality Telemetry:** Sharpness (Laplacian variance), mean brightness, and minimum resolution checks.
4. **Side-by-Side Visuals:** Original metal surface alongside YOLOv8 bounding-box overlay with class-specific color tags.
5. **Inspection-Priority Badge:** Color-coded triage badge (Low / Medium / High / Review Required).
6. **Defect Telemetry Table:** Complete breakdown of detected defects, pixel coordinates, and percentage footprint.
7. **Export Options:** Download complete inspection reports as structured **JSON** or **CSV**.
8. **Evaluation Metrics Dashboard:** Real-time visualization of test-set mAP, Precision, Recall, and confusion matrix.

---

## 13. Evaluation Metrics Explained for Viva

| Metric | Mathematical Formula | Simple Viva Explanation |
| :--- | :--- | :--- |
| **Precision (P)** | $\frac{\text{TP}}{\text{TP} + \text{FP}}$ | Of all defects predicted by the model, how many were genuine? High precision means **very few false alarms**. |
| **Recall (R)** | $\frac{\text{TP}}{\text{TP} + \text{FN}}$ | Of all actual defects on the steel, how many did the model catch? High recall means **very few missed defects**. |
| **F1-Score** | $2 \cdot \frac{\text{P} \cdot \text{R}}{\text{P} + \text{R}}$ | Harmonic balance of precision and recall. Useful when false alarms and missed defects are equally costly. |
| **IOU** | $\frac{\text{Area of Overlap}}{\text{Area of Union}}$ | Intersection over Union. Measures spatial overlap between predicted box and ground-truth box. |
| **mAP@50** | $\frac{1}{N} \sum_{i=1}^N \text{AP}_i \text{ at IoU}=0.50$ | Mean Average Precision calculated at an IOU threshold of 0.50 across all 6 classes. Standard primary object detection metric. |
| **mAP@50:95** | Average over IoU $\in [0.50, 0.95]$ (step 0.05) | Strict metric evaluating classification accuracy combined with pixel-tight bounding-box localization. |

---

## 14. Unique Feature: Bounding Box Union Area & Triage

Standard object detectors merely list individual bounding boxes. In real manufacturing, quality inspectors need to know: **"How much of this metal sheet is damaged, and should we scrap or rework this coil?"**

### The Overlapping Bounding Box Problem
If an image contains three clustered inclusions, their bounding boxes often overlap. Adding individual box areas results in:
$$\text{Naive Area} = \text{Area}_1 + \text{Area}_2 + \text{Area}_3$$
This double-counts overlapping regions and can artificially report surface damage exceeding 100%!

### Mathematical Solution: 2D Binary Mask Union
SURFACEGUARD creates a 2D boolean surface grid $\mathbf{M} \in \{0, 1\}^{H \times W}$:
$$\mathbf{M}[y, x] = \bigvee_{k=1}^K \mathbb{I}\left((x, y) \in \text{Box}_k\right)$$
The exact non-overlapping affected area percentage is:
$$\text{Affected Area \%} = \frac{\sum_{x, y} \mathbf{M}[y, x]}{H \cdot W} \times 100\%$$

```python
# Exact implementation from src/inspection.py
mask = np.zeros((height, width), dtype=np.uint8)
for x1, y1, x2, y2 in boxes:
    mask[int(y1):int(y2), int(x1):int(x2)] = 1
affected_pct = (np.count_nonzero(mask) / (height * width)) * 100.0
```

### Configurable Triage Rules:
- **Low Priority (🟢):** Affected Area $\le 5\%$ AND Defect Count $\le 2$.  
  *Action:* Standard queue for secondary visual check; consider surface buffing.
- **Medium Priority (⚠️):** Affected Area between $5\%$ and $20\%$ OR Defect Count between $3$ and $5$.  
  *Action:* Priority queue for manual defect dimensioning and thickness check.
- **High Priority (🚨):** Affected Area $> 20\%$ OR Defect Count $> 5$.  
  *Action:* Immediate line quarantine; route to ultrasonic depth inspection.
- **Review Required (🔍):** $0$ defects detected.  
  *Action:* Manual review required due to dataset limitations.

---

## 15. Dataset Limitations & Safe Engineering Notice

### Non-Negotiable Rule: No False "Product Passed"
The standard NEU-DET dataset only contains 6 defect classes; **it does not contain a dedicated clean/normal surface class**. 
- Therefore, if no known defects are detected at confidence $\ge 0.25$, the application displays:
  > **"No known defect detected – manual inspection still required."**
- It will **NEVER** display "Product Passed" or "Defect Free".

### Domain Specificity
The model is validated strictly on **close-up hot-rolled steel strip surface imagery**. Images of cold-rolled steel, painted aluminum, or general internet textures represent Out-of-Domain (OOD) distributions and require manual review.

---

## 16. Future Enhancements

1. **Instance Segmentation (YOLOv8-seg):** Upgrading from bounding boxes to polygon masks to capture irregular scratch curves and pits at sub-pixel accuracy.
2. **Temporal Tracking (ByteTRACK):** Tracking defects across continuous rolling video streams to measure defect frequency per kilometer of steel sheet.
3. **Active Anomaly Detection:** Adding PatchCore or semi-supervised autoencoders trained on clean coils to flag novel, unseen defect morphologies.

---

## 17. Academic & Research References

1. **NEU-DET Benchmark:**  
   Song, K., & Yan, Y. (2013). *A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defect detection.* Applied Surface Science, 285, 858-864.
2. **YOLOv8 Architecture:**  
   Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8.* [GitHub Repository](https://github.com/ultralytics/ultralytics).
3. **Pascal VOC Standards:**  
   Everingham, M., Van Gool, L., Williams, C. K., Winn, J., & Zisserman, A. (2010). *The Pascal Visual Object Classes (VOC) Challenge.* International Journal of Computer Vision, 88(2), 303-338.

---

*SURFACEGUARD: Developed for industrial computer vision research and viva demonstration.*
