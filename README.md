# 🔍 RATE: RA Tongue Evaluator for Disease Activity Assessment

> 🌟 This repository is the official code repository for the paper ``Rapid and non-invasive assessment of rheumatoid arthritis disease activity and prognosis using a multi-modal deep learning model on tongue images``. 

RATE (RA Tongue Evaluator) is a multi-modal deep learning model that quantitatively assesses Rheumatoid Arthritis (RA) disease activity and predicts treatment response from non-invasively acquired tongue images. This repository provides a reference implementation and guide.

## 🎯 Overview
This study presents RATE, a novel AI framework that transforms standardized tongue images into a robust digital biomarker for RA. The model integrates high-dimensional visual features with engineered physical tongue metrics to predict DAS28 scores, classify disease activity, and forecast EULAR treatment response with high accuracy.

## 🛠️ Technical Stack
- 📝 Data: Proprietary dataset of 2,718 standardized tongue images from RA patients with paired clinical data (DAS28-ESR, DAS28-CRP,SDAI, CDAI).
- 🤖 Core Model: Multi-modal, dual-stream deep learning architecture.
    - Visual Stream: Pre-trained image encoder (ResNet50 or Swin Transformer).
    - Physical Stream: Stacked Residual Feed-forward Network (StackedResFFN) processing 56 tongue features and 48 medicine features. 
    - Fusion: Cross-attention module for adaptive feature integration.
- 🗄️ Prognosis Model: Temporal extension incorporating baseline medication data for predicting treatment response.
- 🧪 Explainability: SHAP (SHapley Additive exPlanations) and Grad-CAM (Gradient-weighted Class Activation Mapping) for model interpretability.



## 👣 Procedure(Conceptual Workflow)
*Note: Due to the sensitive  medical data and the complexity of the preprocessing pipeline, this repository provides a conceptual guide rather than a fully executable script for external datasets.*

Step 1: Image Preprocessing & Feature Engineering

1. Acquire standardized tongue images under controlled lighting.
2. Use ``YOLOX`` for initial tongue detection.
3. Apply [TongueSAM](https://github.com/cshan-github/TongueSAM/tree/main) (a specialized Segment Anything Model) for precise pixel-level segmentation.
4. Perform geometric normalization (centering and cropping).
5. Extract the 56 quantitative physical features (color, texture, shape) from the segmented image.

Step 2: Model Training (Requires Proprietary Data)

1. Load pre-trained image encoder weights (trained on 7,644 external tongue images).
2. Initialize the physical feature stream (StackedResFFN) and fusion module.
3. Fine-tune the entire dual-stream model end-to-end on the paired RA tongue image and clinical score dataset.
4. For the prognosis model, freeze the visual encoder and train the temporal model using sequences of baseline images, features, and medication data.

Step 3: Inference & Interpretation

1. Run a new, preprocessed tongue image through the trained RATE model to predict DAS28-ESR/CRP or disease activity class.
2. Use SHAP to analyze the contribution of each physical feature to the prediction.
3. Generate Grad-CAM heatmaps to visualize which regions of the tongue image were most salient for the model's decision.

## 🤝 Plan
- We are actively working on strategies to share model weights and potentially a simplified demo, subject to ethical approvals and data privacy regulations.
- Future updates may include dataset for research purposes.

## 📬 Contact
For any queries, collaboration requests, or suggestions, please open an issue in this repository.

## Citation
If you find this work useful, please cite our paper:
```Bibtex
@article{your_paper_title,
  title={Rapid and non-invasive assessment of rheumatoid arthritis disease activity and prognosis using a multi-modal deep learning model on tongue images},
  author={Your Name and Co-Authors},
  journal={Journal Name},
  year={2025},
  url={Link to your paper or preprint}
}
```