# EuroSAT Land Use & Land Cover (LULC) Classification with PyTorch

An end-to-end Deep Learning image classification project built in **PyTorch** to classify Sentinel-2 satellite imagery into 10 distinct land-use and land-cover categories using Convolutional Neural Networks (CNNs).

---

## Project Overview

Remote sensing imagery enables automated monitoring of urban expansion, agriculture, deforestation, and water resources. Using the **EuroSAT RGB dataset** (27,000 labeled 64×64 satellite patches across 10 classes), this project follows an iterative engineering workflow:

1. **Exploratory Data Analysis & Reproducible Splitting:** Inspecting class distributions (mild 1 : 1.5 imbalance across 2,000–3,000 samples per class) and splitting data into **70% Train / 15% Validation / 15% Test** sets with a fixed random seed (`42`).
2. **Baseline Architecture:** Training a compact 2-layer CNN to establish a quantitative benchmark exceeding a 70% validation accuracy target.
3. **Targeted Optimization (Leakage-Free):** Addressing baseline overfitting and validation volatility through split-isolated data augmentation (`CustomEuroSATSubset`), `BatchNorm2d`, `Dropout(p=0.3)`, L2 weight decay (`1e-4`), and a `CosineAnnealingLR` scheduler.
4. **Test Set Evaluation & Error Diagnostics:** Evaluating true generalization on 4,050 unseen test images using macro-averaged metrics, a confusion matrix, and qualitative error analysis.

![EuroSAT Sample Images](images/fig1_eurosat_samples.png)

---

## Model Architectures

| Component | Baseline CNN | Optimized CNN |
| :--- | :--- | :--- |
| **Input Shape** | `(3, 64, 64)` RGB | `(3, 64, 64)` RGB |
| **Convolutional Blocks** | 2 × (`Conv2d` → `ReLU` → `MaxPool2d`) | 2 × (`Conv2d` → `BatchNorm2d` → `ReLU` → `MaxPool2d`) |
| **Feature Maps** | `3 → 16 → 32` (`32 × 16 × 16 = 8,192` features) | `3 → 16 → 32` (`32 × 16 × 16 = 8,192` features) |
| **Regularization** | None | `Dropout(p=0.3)` + Weight Decay (`1e-4`) |
| **Data Augmentation** | None | Random Horizontal/Vertical Flips + `±15°` Rotation (Train only) |
| **Optimizer & Schedule** | `Adam (lr=0.001)`, 10 epochs | `Adam (lr=0.001)` + `CosineAnnealingLR`, 15 epochs |

---

## Results & Evaluation

### Quantitative Comparison

| Metric | Baseline Model | Optimized Model |
| :--- | :---: | :---: |
| **Best Validation Accuracy** | **`83.60%`** | **`86.93%`** |
| **Test Overall Accuracy** | — | **`87.16%`** |
| **Test Macro Precision** | — | **`86.82%`** |
| **Test Macro Recall** | — | **`86.86%`** |
| **Test Macro F1-Score** | — | **`86.79%`** |

### Training Dynamics

Adding batch normalization, dropout, and cosine annealing noticeably stabilized validation convergence compared to the unregularized baseline:

| Baseline Learning Curves | Optimized Learning Curves |
| :---: | :---: |
| ![Baseline Curves](images/fig2_baseline_learning_curves.png) | ![Optimized Curves](images/fig3_optimized_learning_curves.png) |

### Confusion Matrix & Qualitative Error Analysis

![Test Set Confusion Matrix](images/fig4_confusion_matrix.png)

**Key Diagnostic Findings:**
* **High-Separability Classes:** Distinct spectral and geometric signatures—such as `Forest`, `SeaLake`, `Industrial`, and `Residential`—achieve high precision and recall.
* **Structural & Spectral Overlap:** Most misclassifications occur between visually similar land-cover types at 64×64 pixel resolution, such as linear infrastructure (`Highway` vs. `River`) or seasonal agricultural land (`AnnualCrop` vs. `PermanentCrop` / `HerbaceousVegetation`).

![Success vs Failure Cases](images/fig5_error_analysis.png)

---

## Repository Structure

```text
eurosat-lulc-classification/
├── data/                                    # Auto-downloaded EuroSAT dataset (git-ignored)
├── images/                                  # Exported high-resolution figures for documentation
│   ├── fig1_eurosat_samples.png
│   ├── fig2_baseline_learning_curves.png
│   ├── fig3_optimized_learning_curves.png
│   ├── fig4_confusion_matrix.png
│   └── fig5_error_analysis.png
├── models/                                  # Saved model weights (.pth, git-ignored)
├── notebooks/
│   └── eurosat_cnn_classification.ipynb     # Full end-to-end PyTorch workflow
├── .gitignore
├── README.md
└── requirements.txt
```
## Getting Started

### 1. Clone the Repository
```bash
git clone [https://github.com/rphogers/eurosat-lulc-classification.git](https://github.com/rphogers/eurosat-lulc-classification.git)
cd eurosat-lulc-classification
```

### 2. Set Up a Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Windows (Command Prompt):
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

> **Note (NVIDIA GPU users):** If `torch.cuda.is_available()` returns `False` after installing `requirements.txt`, install the CUDA-enabled PyTorch build matching your driver (e.g., CUDA 12.8 via the [official PyTorch installation guide](https://pytorch.org/get-started/locally/)).

### 3. Run the Notebook
Open `notebooks/eurosat_cnn_classification.ipynb` in VS Code or Jupyter, select the `.venv` kernel, and run all cells. The EuroSAT dataset will automatically download into `data/` on the first run.
