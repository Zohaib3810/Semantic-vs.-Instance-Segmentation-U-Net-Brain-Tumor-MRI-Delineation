# Semantic-vs.-Instance-Segmentation-U-Net-Brain-Tumor-MRI-Delineation
Reproducible PyTorch U-Net demo for brain tumor MRI segmentation, evaluating high-contrast vs. low-contrast failure cases (Group 3 CV Assignment 3 &amp; 4).
# Semantic vs. Instance Segmentation & U-Net: Brain Tumor MRI Delineation

## Overview

Dense visual scene understanding requires partitioning medical images into semantically meaningful regions at pixel resolution. This repository hosts the reproducible PyTorch/Google Colab live demonstration (`Group3_UNet_Demo.ipynb`) accompanying our technical report and lecture briefing on **Semantic vs. Instance Segmentation & U-Net**.

The notebook demonstrates end-to-end 2D U-Net brain tumor segmentation using pretrained weights from the TCGA Low-Grade Glioma (LGG) dataset (`mateuszbuda/brain-segmentation-pytorch`), evaluating both a high-contrast success case and a low-contrast infiltrative boundary failure case alongside morphological post-processing and GPU latency benchmarking.

---

## Team Members & Contributions (Group 3)

| Member | Enrollment ID | Report Section | Presentation & Demo Role |
| :--- | :--- | :--- | :--- |
| **Hamza Javed** | `01-136232-64` | Section 1.1 & 1.2 (Conceptual Theory) | Part 1A: Segmentation Theory & U-Net Architecture |
| **Umair Zahid** | `01-136232-081` | Section 1.3 & 1.4 (Math & Transfer) | Part 1B: Dice/IoU Losses & Transfer Learning |
| **Obaidullah Shahid** | `01-136232-078` | Section 2.1 & 2.2 (Literature Review) | Part 2: Research Frontier & Benchmark Trade-Offs |
| **Mudassir Sabri** | `01-136232-91` | Section 3.1 – 3.3 (Clinical Case Study) | Part 3A: BraTS MRI Pipeline & Hardware Budgets |
| **Muhammad Zohaib** | `01-136232-076` | Section 4.1 – 4.4 (Implementation & QA) | Part 3B & 4: Live Colab Demo & Failure Mode Analysis |

---

## Repository Contents

* `Group3_UNet_Demo.ipynb` — Self-contained Google Colab / Jupyter Notebook executing U-Net model loading, synthetic multi-channel MRI generation, GPU inference, morphological post-processing, and diagnostic visualization.
* `group3_unet_demo.png` — Generated 2×4 diagnostic dashboard comparing FLAIR inputs, ground-truth reference masks, U-Net predictions, and clinical overlays across standard and low-contrast edge cases.
* `Assignment_3_Written_Report.pdf` — Full technical report covering formal segmentation formulations, U-Net skip connections, Soft Dice/IoU losses, five-paper literature synthesis, and clinical BraTS deployment analysis.
* `Assignment_4_Lecture_Briefing.pptx` — 20-minute lecture slide deck structured across five speaker segments.

---

## Notebook Pipeline Architecture (`Group3_UNet_Demo.ipynb`)

1. **Cell 1 — Model Initialization (`torch.hub`):**  
   Loads the pretrained 2D U-Net (`in_channels=3`, `out_channels=1`, `init_features=32`) trained on TCGA-LGG brain MRI scans onto CUDA (`T4 GPU`) in evaluation mode (`model.eval()`).
2. **Cell 2 — Multi-Channel MRI Slice Generation:**  
   Synthesizes 256×256 axial brain slices containing parenchyma (`0.45`), CSF ventricles (`0.15`), Rician-like scanner noise, and three co-registered channels (Pre-contrast, FLAIR, Post-contrast) normalized via per-channel Z-score standardization:
   * **Case 1 (`standard`):** High-contrast hyperintense lesion (`0.92` intensity, `σ = 0.04`).
   * **Case 2 (`low_contrast`):** Diffuse, faint infiltrative lesion (`0.58` intensity, `σ = 0.08`).
3. **Cell 3 — GPU Inference, Post-Processing & Metrics:**  
   Runs forward inference under `torch.no_grad()`, thresholds probabilities at `τ = 0.5`, applies a 3×3 morphological opening (`scipy.ndimage.binary_opening`) to eliminate isolated false-positive specks, and computes **Dice Similarity Coefficient (DSC)**, **Intersection over Union (IoU)**, and inference latency.
4. **Cell 4 — Diagnostic Visualization:**  
   Renders and exports the side-by-side 2×4 comparison figure (`group3_unet_demo.png`).

---

## Experimental Results (Colab T4 GPU)

| Test Scenario | Dice Score (DSC) | IoU (Jaccard) | Inference Latency | Clinical Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Case 1: Clear Lesion** | `0.9926` | `0.9853` | `1252.06 ms`* | Near-exact boundary delineation on well-defined hyperintense FLAIR lesions. |
| **Case 2: Edge Case (Low Contrast)** | `0.6829` | `0.5185` | `11.26 ms` | Captures tumor core without noisy false positives, but under-segments faint infiltrative margins (`DSC < 0.72`). |

*\*Note: Case 1 latency reflects one-time CUDA/cuDNN kernel initialization on the first forward pass; steady-state slice inference runs in ~11.3 ms (~88 FPS).*

---

## Quick Start

### Run in Google Colab
1. Open `Group3_UNet_Demo.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (optional; falls back cleanly to CPU).
3. Click **Runtime → Run all**.

### Run Locally
```bash
git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
cd <your-repo-name>
pip install torch torchvision numpy scipy matplotlib jupyter
jupyter notebook Group3_UNet_Demo.ipynb
