# GeoFusionNet V2

Official code repository for the manuscript:

> **GeoFusionNet V2: Spatial-Context-Aware Multimodal Classification of Grapevine Leaf Diseases with an Agentic Diagnostic Support Layer**  
> Kalai Selvan G, J Anuradha, Nalini N  
> School of Computer Science and Engineering, Vellore Institute of Technology, Vellore

## Overview

GeoFusionNet V2 is a multimodal deep learning framework that fuses **EfficientNet-B3** RGB leaf-image features (1,536-d) with five structured acquisition-context attributes (latitude, longitude, capture hour, Haversine distance from the sampling-region centroid, and site sampling density; 128-d MLP encoding) through feature-wise sigmoid gating to classify four grapevine categories: **Black Rot**, **Esca**, **Healthy**, and **Leaf Blight**.

A sequential four-agent diagnostic support layer (Agents 1–4) pairs the trained classifier with leak-free Haversine spatial summaries (training records only) and Groq-hosted LLM synthesis (`openai/gpt-oss-120b`, temperature 0.2) to emit structured, non-prescriptive JSON diagnostic reports.

## Dataset

This repository does **not** redistribute the GVLiD images. Download the dataset (3,477 RGB images, 28 vineyard locations) directly from the original *Scientific Data* publication:

* Gayakwad, M. et al. (2026). *Scientific Data*, 13, 245. https://doi.org/10.1038/s41597-026-07431-9

## Key Results Summary

| Evaluation | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) | MCC | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Stratified test split (n = 522) — GeoFusionNet V2 | 89.66 | 88.50 | 89.60 | 0.8683 | All 54 errors: Esca ↔ Leaf Blight |
| Stratified test split (n = 522) — EfficientNet-B3 (image only) | 87.74 | 86.33 | 87.82 | 0.8348 | Exact McNemar vs. V2: *p* = 0.18 |
| Vineyard-grouped 5-fold CV (n = 3,477) — GeoFusionNet V2 | 88.34 ± 1.88 (88.27 pooled) | 86.93 ± 1.94 (86.89 pooled) | 88.32 ± 1.89 (88.26 pooled) | 0.8448 ± 0.0247 | 28 unseen vineyards |
| Vineyard-grouped 5-fold CV (n = 3,477) — EfficientNet-B3 (image only) | 87.68 ± 1.34 (87.66 pooled) | 86.20 ± 1.62 (86.25 pooled) | 87.70 ± 1.31 (87.70 pooled) | 0.8346 ± 0.0181 | Pooled McNemar vs. V2: *p* = 0.2643 |
| Multi-agent evaluation (n = 40 stratified, training-only DB) | 92.5 (Agent 1) | — | — | — | 100% JSON valid & preserved; 40.79 ± 12.17 s/sample |

## Repository Contents (Initial Release)

* Main GeoFusionNet V2 training notebook (70/15/15 stratified split, seed 42)
* `GeoFusionNet_V2_Vineyard_Grouped_5Fold.ipynb` — vineyard-grouped 5-fold CV for GeoFusionNet V2
* `EfficientNetB3_ImageOnly_Grouped_5Fold.ipynb` — identically trained image-only baseline
* `agent_integration.ipynb` — four-agent diagnostic support pipeline and leak-free evaluation
* Vineyard-grouped fold manifest CSV (`image_name, disease, vineyard, held_out_fold`)
* `agent_batch_eval_train_only_40.json` — 40-sample training-only agent evaluation log
* `supp_class_by_hour_table.csv` — class × capture-hour contingency table

> **Staged Release Note:** This initial release contains the core training, cross-validation, and multi-agent notebooks along with split manifests and summary logs. Additional ablation (`A0`–`A5`), comparative backbone (`InceptionV3`, `Xception`, `GeoFusionNet V1`), and plotting scripts—plus model checkpoints—will be added in a subsequent release.

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
(Experiments ran with PyTorch 2.5.1 / CUDA 12.1 on an NVIDIA GeForce RTX 2050.)
2. Download GVLiD from the DOI above and update IMAGE_DIR / CSV_PATH paths at the top of each notebook.
3. For agent_integration.ipynb, set your Groq API key as an environment variable before running:
export GROQ_API_KEY="your_key_here"   # Windows PowerShell: $env:GROQ_API_KEY="your_key_here"
License
Code is released under the MIT License (see LICENSE). The GVLiD dataset remains subject to its original publisher's terms.
