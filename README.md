# Mosquito Species Classification with CSTP + Vision Transformers

## Project Overview
This project investigates mosquito species classification using Vision Transformers (ViT) enhanced with explicit texture modeling (CSTP-style features).

We classify three mosquito species:
* Culex
* Anopheles
* Aedes

The core idea is to evaluate whether adding handcrafted texture representations (Gabor, LBP, Wavelet, Residual maps) to a Transformer-based model improves classification performance compared to RGB-only models.

## Motivation
Mosquito species often differ in:
* Wing vein patterns
* Body surface micro-texture
* Fine high-frequency details
* Subtle structural cues

Standard RGB models may learn these implicitly, but we explore whether explicit texture encoding (CSTP) can improve accuracy, robustness, and interpretability.

## Dataset (Dataset-4)
There are roughly 1800 test images across 3 classes. The dataset is balanced but not perfectly equal in distribution.

**Test Set Distribution (derived from confusion matrices):**

| Class | Samples |
| :--- | :--- |
| Culex | 665 |
| Anopheles | 534 |
| Aedes | 618 |
| **Total** | **1817** |

**CSV Loading Format:**
```csv
filepath, label
/content/.../culex/img1.jpg,culex
...
```
## Methodology
### CSTP Texture Feature Extraction
For every image, we resize it to 224×224, convert it to grayscale, and compute 4 texture maps:


Channel, Description
Gabor ,Oriented edge responses
LBP,Local Binary Pattern micro-texture
Wavel et,Multi-scale frequency energy
Residual,High-frequency detail


These are stacked as a tensor of shape [4, 224, 224] and saved as .npy files for fast training.
Model Architectures
We trained three model variants:

🔹 A1 — RGB-only ViT (Baseline)

Input: [B, 3, 224, 224]

Architecture: Standard pretrained ViT (Patchify → Transformer → CLS → Linear(3)).

🔹 A2 — Texture-only ViT (CSTP-only)

Input: [B, 4, 224, 224]

Architecture: Same as baseline, but the patch embedding is modified to accept 4 channels. This evaluates pure texture discriminability.

🔹 A3 — Dual-Stream RGB + CSTP Fusion ViT

Inputs: x_rgb: [B, 3, 224, 224] and x_tex: [B, 4, 224, 224]

Pipeline: Patchify RGB to tokens, patchify CSTP to tokens, add CLS tokens and positional embeddings to both.

Fusion: Token-wise concatenation followed by a linear projection (2D → D), then passed through the Transformer encoder and CLS classification head.

Training Setup
Parameter, Value
Backbone, ViT-Base (ImageNet pretrained)
Optimize r ,AdamW
Learning rate,3e-4
Weight decay,0.05
Scheduler,Cosine Annealing
Epochs ,Up to 50
Batch size,32
Loss ,Weighted Cross Entropy
Precision, Mixed Precision (AMP)


Why pretrained?
The dataset is small (~1000 images in the train split). Training a ViT from scratch would lead to severe overfitting. Pretraining provides edge detection priors, texture sensitivity, and stable convergence.


Results (Dataset-4)
Main Comparison
Model, Accuracy, Balanced Acc, Macro-F1
RGB-only ViT,0.9802,0.9801,0.9800
CSTP-only,0.9703,0.9694,0.9698
RGB + CSTP Fusion,0.9686,0.9681,0.9682

Confusion Matrix (RGB-only)
True \ Pred,Culex,Anopheles,Aedes
Culex,655,5,5
Anopheles,4,524,6
Aedes,7,9,602

Ablation Study
A) Core Ablations
Comparing RGB-only, Texture-only, and RGB + CSTP shows that the RGB-only model performed the best.

B) Why did CSTP not improve accuracy?
ViT already learns Gabor-like filters internally.
RGB contains full texture information.
The dataset is relatively clean and easy.
The fusion method used was simple concatenation.
This does not mean CSTP is useless. It suggests that RGB is already sufficient for this specific dataset and that CSTP may improve robustness rather than peak accuracy.

Comparison With Other Papers (Dataset-4)
Model, Accuracy
CNN (Malaria paper baseline),0.6607
EfficientViT-B1,0.9483
Flatten Transformer,0.9923
Our RGB ViT,0.9802
Our CSTP-only,0.9703

Note: The Flatten Transformer achieved the highest score, but without explicit texture modeling.

Interpretation
The texture-only model is strong: Texture clearly matters for classification.
RGB-only model is strongest: Pretrained ViT already learns texture implicitly.
Fusion did not improve: Likely due to redundant information, limited data, and a simple fusion strategy.

Future Improvements
To improve CSTP integration, we propose the following directions:
Gated Fusion: Instead of concatenation, use Z = α * RGB + (1-α) * TEX, learning α per token.
Cross-Attention Fusion: Allow RGB to attend to texture explicitly.
Multi-level Fusion: Fuse at intermediate transformer layers.
Robustness Evaluation: Test under distribution shifts like blur, low light, background changes, and compression, where CSTP is expected to shine.




