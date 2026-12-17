# Vehicle Detection Using YOLOv8

A computer vision project for detecting five types of vehicles using four YOLOv8 model variants: Nano, Small, Medium, and Large.

The project covers dataset preparation, manual annotation, dataset auditing, model training, validation, and final test evaluation.

## 1. Project Overview

The objective is to detect the following five object classes:

| Class ID | Class Name |
|---:|---|
| 0 | Car |
| 1 | Bicycle |
| 2 | Bus |
| 3 | Truck |
| 4 | Motorcycle |

Four YOLOv8 model variants were trained and evaluated under the same experimental configuration.

## 2. Dataset

The final dataset contains 121 images and 660 annotated objects.

| Source | Images |
|---|---:|
| Original vehicle image collection | 94 |
| COCO 2017 supplementary training images | 27 |
| **Total** | **121** |

The original images were supplied as a ZIP archive. They were manually annotated using LabelImg 1.8.6 and exported in YOLO format. The original provider and redistribution license were not documented.

The supplementary COCO images were selected from COCO 2017 Train. All 27 selected images have license ID 4 (CC BY 2.0).

### Dataset split

| Split | Images | Objects |
|---|---:|---:|
| Training | 85 | 474 |
| Validation | 18 | 91 |
| Test | 18 | 95 |
| **Total** | **121** | **660** |

The split was designed to provide representation of all five classes in each subset.

### Dataset limitations

- The dataset is relatively small.
- The class distribution is not perfectly balanced.
- The original image collection has an undocumented source and redistribution license.
- Image sources are correlated with object classes: several minority classes are represented predominantly by COCO images.
- The validation and test subsets are small, so their metrics may be unstable.

These limitations should be considered when interpreting model performance.

## 3. Technologies

- Python 3.11
- Ultralytics YOLOv8 8.4.233
- PyTorch 2.15.0 (CPU)
- LabelImg 1.8.6
- PyYAML
- Pillow
- Weights & Biases (W&B)

Training was performed on CPU because CUDA-compatible GPU acceleration was unavailable.

## 4. Repository Structure


Vehicle_Detection/
+-- dataset/
|   +-- data.yaml
+-- outputs/
|   +-- report_figures/
|   +-- test_evaluation/
+-- 01_inspect_dataset.py
+-- 02_find_duplicates.py
+-- ...
+-- 25_evaluate_models_on_test.py
+-- classes.txt
+-- requirements.txt
+-- .gitignore
+-- README.md


Raw images, annotation files, model checkpoints, virtual environments, and training run directories are not included in this repository.

## 5. Installation

Clone the repository:

```bash
git clone https://github.com/aaa1400/Vehicle_Detection.git
cd Vehicle_Detection
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Dataset Configuration

The dataset configuration is provided in:

`dataset/data.yaml`

The dataset itself is not included in this repository.

To reproduce the experiments, the dataset must be prepared with the same directory structure and compatible annotations:


dataset/
+-- data.yaml
+-- images/
|   +-- train/
|   +-- val/
|   +-- test/
+-- labels/
    +-- train/
    +-- val/
    +-- test/


The original image archive must be obtained from its provider. Its redistribution permission has not been established.

COCO data must be obtained from the official COCO source, and its applicable image licenses and attribution requirements must be respected.

## 7. Training Configuration

All four models used the same principal training configuration:

| Parameter | Value |
|---|---:|
| Image size | 320 x 320 |
| Batch size | 2 |
| Maximum epochs | 30 |
| Early stopping patience | 8 |
| Device | CPU |
| Workers | 0 |
| Random seed | 42 |
| Cache | False |

All models stopped early at epoch 9. The best validation checkpoint for each model was recorded at epoch 1.

### Training scripts

- `13_train_yolov8n.py`
- `22_train_yolov8s.py`
- `23_train_yolov8m.py`
- `24_train_yolov8l.py`

## 8. Validation Results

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

The difference between validation and test rankings illustrates the instability associated with the small evaluation subsets and source-related dataset bias. The test results are reported as a final evaluation; the models were not retuned using the test set.

## 10. Model Complexity

| Model | Parameters | GFLOPs |
|---|---:|---:|
| YOLOv8n | 3.13M | 8.6 |
| YOLOv8s | 11.13M | 28.4 |
| YOLOv8m | 25.86M | 78.7 |
| YOLOv8l | 43.63M | 164.8 |

The larger models require substantially more computation, which is an important consideration for CPU-only deployment.

## 11. Visual Results

Training curves and normalized confusion matrices are available in `outputs/report_figures/`.

### YOLOv8s training results

![YOLOv8s training curves](outputs/report_figures/YOLOv8s_training.png)

### YOLOv8s normalized confusion matrix

![YOLOv8s confusion matrix](outputs/report_figures/YOLOv8s_confusion.png)

### YOLOv8s test predictions

![YOLOv8s test predictions](outputs/report_figures/YOLOv8s_test_predictions.jpg)

Additional plots are available for YOLOv8n, YOLOv8m, and YOLOv8l.

## 12. Reproducibility and Limitations

The training scripts and evaluation scripts are included to document the experimental workflow.

Exact reproduction requires access to the original image archive, the selected COCO images, their annotations, and the same dataset split.

The original image collection's provider and redistribution license are undocumented. Consequently, the original images and their annotations are not redistributed with this repository.

The small dataset size, source-related class bias, and CPU-only training environment limit the generalizability of the results. The reported metrics should be interpreted as experimental results rather than production-level performance.

## 13. License and Data Attribution

The repository contains project code and selected result figures. No license is asserted for third-party images whose redistribution rights have not been established.

The 27 supplementary COCO training images were selected under CC BY 2.0. Appropriate attribution and license notices must be retained when using or redistributing those images or permitted derivatives.

COCO dataset: https://cocodataset.org/

CC BY 2.0: https://creativecommons.org/licenses/by/2.0/

---

**Project status:** Experimental vehicle detection project completed, with four YOLOv8 variants trained and evaluated.
## 14. Project Reports

The complete project documentation is available in both English and Persian:

- [English Project Report (PDF)](reports/Vehicle_Detection_Report_EN.pdf)
- [گزارش نهایی پروژه به زبان فارسی (PDF)](reports/Vehicle_Detection_Report_FA.pdf)
