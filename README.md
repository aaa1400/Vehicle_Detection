# Vehicle Detection Using YOLOv8

A practical computer vision project for detecting five types of vehicles using four YOLOv8 model variants.

The project covers dataset preparation, image annotation, dataset splitting, model training, validation, final test evaluation, and performance comparison.

## 1. Project Overview

The objective of this project is to develop and evaluate object detection models capable of identifying five vehicle categories:

1. Car
2. Bicycle
3. Bus
4. Truck
5. Motorcycle

Four YOLOv8 model variants were trained and evaluated under the same principal training configuration:

- YOLOv8n
- YOLOv8s
- YOLOv8m
- YOLOv8l

The experiments were conducted on a CPU-only system. The project emphasizes a documented experimental workflow and transparent reporting of results and limitations.

## 2. Dataset

The final dataset contains **121 images** and **660 annotated objects**.

### Dataset composition

The dataset combines:

- 94 original vehicle images, manually annotated using LabelImg.
- 27 supplementary images selected from the COCO 2017 dataset.

The five object classes use the following class IDs:

| Class ID | Class Name |
|---:|---|
| 0 | Car |
| 1 | Bicycle |
| 2 | Bus |
| 3 | Truck |
| 4 | Motorcycle |

### Dataset split

The dataset was divided into training, validation, and test subsets.

| Subset | Images | Annotated Objects |
|---|---:|---:|
| Training | 85 | 474 |
| Validation | 18 | 91 |
| Test | 18 | 95 |
| **Total** | **121** | **660** |

The split was designed to provide representation of all five classes in each subset.

### Annotation format

Annotations use the YOLO object detection format:

```text
class_id x_center y_center width height
```

Bounding box coordinates are normalized relative to image dimensions.

### Dataset limitations

- The dataset is relatively small, containing only 121 images.
- The class distribution is not perfectly balanced.
- The original image collection has an undocumented source and redistribution license.
- Image sources are correlated with object classes: all Bicycle images originate from COCO, while the minority classes are predominantly represented by COCO images.
- The validation and test subsets are small, so their metrics may be unstable.
- During manual review, 11 ambiguous overlaps between Car, Truck, and Bus annotations were identified and retained rather than modified without sufficient evidence.
- Some small bounding boxes correspond to distant vehicles. These annotations were retained to preserve potentially useful examples.

These limitations should be considered when interpreting model performance and generalization.

## 3. Technologies

The project uses the following tools and technologies:

| Technology | Purpose |
|---|---|
| Python 3.11 | Programming language |
| PyTorch | Deep learning framework |
| Ultralytics YOLOv8 | Object detection models |
| Torchvision | Computer vision utilities |
| LabelImg | Manual image annotation |
| PyYAML | YAML configuration handling |
| Pillow | Image processing |
| Weights & Biases | Experiment tracking (offline mode) |
| Git and GitHub | Version control and project hosting |

## 4. Repository Structure

The repository is organized as follows:

```text
Vehicle_Detection/
|
+-- outputs/
|   +-- report_figures/
|       +-- YOLOv8n_training.png
|       +-- YOLOv8n_confusion.png
|       +-- YOLOv8s_training.png
|       +-- YOLOv8s_confusion.png
|       +-- YOLOv8s_test_predictions.jpg
|       +-- YOLOv8m_training.png
|       +-- YOLOv8m_confusion.png
|       +-- YOLOv8l_training.png
|       +-- YOLOv8l_confusion.png
|
+-- reports/
|   +-- Vehicle_Detection_Report_EN.pdf
|   +-- Vehicle_Detection_Report_FA.pdf
|
+-- 01_inspect_dataset.py
+-- 02_find_duplicates.py
+-- ...
+-- 25_evaluate_models_on_test.py
|
+-- classes.txt
+-- requirements.txt
+-- .gitignore
+-- README.md
```

Additional helper scripts support dataset inspection, COCO image selection, downloading, annotation conversion, license verification, and dataset validation.

The complete dataset, raw images, annotation files, model checkpoints, virtual environments, and training run directories are not included in this repository.

## 5. Installation

### Prerequisites

- Python 3.11
- Git
- Windows, Linux, or macOS
- A compatible PyTorch installation (CPU or GPU)

### Step 1: Clone the repository

```bash
git clone https://github.com/aaa1400/Vehicle_Detection.git
cd Vehicle_Detection
```

### Step 2: Create a virtual environment

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

### Step 3: Upgrade pip

```bash
python -m pip install --upgrade pip
```

### Step 4: Install PyTorch and Torchvision

For CPU-only execution:

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

This command installs the latest compatible CPU builds. It may not install the exact versions used in the original experiments.

For GPU execution, install a compatible PyTorch and Torchvision build according to the official PyTorch installation instructions.

### Step 5: Install project dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Verify the installation

```bash
python -c "import torch, torchvision, ultralytics, yaml, PIL, wandb; print('PyTorch:', torch.__version__); print('Torchvision:', torchvision.__version__); print('Ultralytics:', ultralytics.__version__); print('CUDA available:', torch.cuda.is_available())"
```

### Tested environment

The original experiments were conducted using:

- Python 3.11.4
- Ultralytics 8.4.233
- PyTorch 2.15.0+cpu
- Torchvision 0.29.2+cpu
- CPU-only execution

Exact package versions and hardware differences may affect reproducibility.

## 6. Dataset Configuration

The dataset configuration file is:

```text
dataset/data.yaml
```

The dataset itself is not included in this repository.

To reproduce the experiments, the dataset must be prepared with compatible YOLO annotations and the following directory structure:

```text
dataset/
|
+-- data.yaml
|
+-- images/
|   +-- train/
|   +-- val/
|   +-- test/
|
+-- labels/
    +-- train/
    +-- val/
    +-- test/
```

The configuration file should define the dataset paths and the five class names in the correct class-ID order.

The original image archive must be obtained from its provider. Its redistribution permission has not been established.

COCO data must be obtained from the official COCO source, and its applicable image licenses and attribution requirements must be respected.

## 7. Training Configuration

All four models used the same principal training configuration:

| Parameter | Value |
|---|---:|
| Image size | 320 × 320 |
| Batch size | 2 |
| Maximum epochs | 30 |
| Early stopping patience | 8 |
| Device | CPU |
| Workers | 0 |
| Random seed | 42 |
| Cache | False |
| Deterministic | True |

All models stopped early at epoch 9. The best validation checkpoint for each model was recorded at epoch 1.

### Training scripts

The principal training scripts are:

- `13_train_yolov8n.py`
- `22_train_yolov8s.py`
- `23_train_yolov8m.py`
- `24_train_yolov8l.py`

## 8. Validation Results

The following table reports the validation performance of the four models.

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLOv8n | 0.283 | 0.287 | 0.255 | 0.159 |
| YOLOv8s | 0.614 | 0.452 | **0.485** | **0.241** |
| YOLOv8m | **0.707** | 0.331 | 0.376 | 0.193 |
| YOLOv8l | 0.646 | 0.432 | 0.438 | 0.170 |

YOLOv8s achieved the highest validation mAP50 and mAP50-95 and was therefore selected as the validation-based preferred model.

## 9. Final Test Results

The four trained models were evaluated on the held-out test subset of 18 images.

| Model | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| YOLOv8n | 0.891 | 0.138 | 0.152 | 0.099 |
| YOLOv8s | 0.200 | 0.295 | 0.227 | 0.115 |
| YOLOv8m | 0.443 | **0.424** | **0.361** | **0.149** |
| YOLOv8l | 0.347 | 0.364 | 0.254 | 0.114 |

YOLOv8m achieved the highest test mAP50, mAP50-95, and recall.

The difference between validation and test rankings illustrates the instability associated with the small evaluation subsets and source-related dataset bias.

The test results are reported as a final evaluation. The models were not retuned using the test set.

## 10. Model Complexity

The model complexity comparison is presented below.

| Model | Parameters | GFLOPs |
|---|---:|---:|
| YOLOv8n | 3.13M | 8.6 |
| YOLOv8s | 11.13M | 28.4 |
| YOLOv8m | 25.86M | 78.7 |
| YOLOv8l | 43.63M | 164.8 |

The larger models require substantially more computation, which is an important consideration for CPU-only deployment.

## 11. Visual Results

Training curves, normalized confusion matrices, and test predictions are available in:

```text
outputs/report_figures/
```

### YOLOv8s training results

![YOLOv8s training curves](outputs/report_figures/YOLOv8s_training.png)

### YOLOv8s normalized confusion matrix

![YOLOv8s confusion matrix](outputs/report_figures/YOLOv8s_confusion.png)

### YOLOv8s test predictions

![YOLOv8s test predictions](outputs/report_figures/YOLOv8s_test_predictions.jpg)

Additional training curves and confusion matrices are available for YOLOv8n, YOLOv8m, and YOLOv8l.

## 12. Reproducibility and Limitations

The training scripts and evaluation scripts are included to document the experimental workflow.

Exact reproduction requires access to:

- The original image archive.
- The selected COCO images.
- Their corresponding annotations.
- The original dataset split.
- Compatible software dependencies and model configurations.

The original image collection's provider and redistribution license are undocumented. Consequently, the original images and their annotations are not redistributed with this repository.

The small dataset size, class-source imbalance, limited evaluation subsets, annotation ambiguities, and CPU-only training environment limit the generalizability of the results.

The reported metrics should be interpreted as experimental results rather than production-level performance.

## 13. License and Data Attribution

The repository contains project code and selected result figures.

No license is asserted for third-party images whose redistribution rights have not been established.

The 27 supplementary COCO training images were selected under CC BY 2.0. Appropriate attribution and license notices must be retained when using or redistributing those images or permitted derivatives.

**COCO dataset:**

https://cocodataset.org/

**Creative Commons Attribution 2.0 (CC BY 2.0):**

https://creativecommons.org/licenses/by/2.0/

## 14. Project Reports

The complete project documentation is available in both English and Persian:

- [English Project Report (PDF)](reports/Vehicle_Detection_Report_EN.pdf)
- [گزارش نهایی پروژه به زبان فارسی (PDF)](reports/Vehicle_Detection_Report_FA.pdf)

---

**Project status:** Experimental vehicle detection project completed, with four YOLOv8 variants trained and evaluated.
