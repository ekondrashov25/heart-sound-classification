# Heart Sound Classification: AST vs CNN

Comparative analysis of Audio Spectrogram Transformer (AST) and CNN architectures (ResNet50d, EfficientNet-B0) for heart sound classification on the PhysioNet 2016 dataset.

## Research Summary

This work compares Transformer and CNN architectures on two tasks:
- **Binary classification**: Normal vs Pathological
- **Multiclass classification**: Normal / Benign / MVP / CAD / Other

## Repository Structure

```
├── ast-heart.ipynb        # AST experiments (binary, multiclass, gradual unfreezing)
├── resnet-heart.ipynb     # ResNet50d and EfficientNet-B0 experiments
└── README.md
```

## Notebooks

### `ast-heart.ipynb`
- Data preprocessing pipeline (mel-spectrograms, segmentation)
- AST fine-tuning with frozen encoder
- Gradual unfreezing (last encoder block)
- Attention map visualization
- Binary and multiclass classification

### `resnet-heart.ipynb`
- ResNet50d for binary and multiclass classification
- EfficientNet-B0 for multiclass classification
- GradCAM visualization
- Comparison with AST baselines

## Dataset

[PhysioNet/CinC Challenge 2016](https://physionet.org/content/challenge-2016/1.0.0/) — "Classification of Heart Sound Recordings"

- 3153 recordings across 5 subsets (training-a through training-f)
- Binary labels: Normal / Pathological
- Multiclass labels: Normal / Benign / MVP / CAD / Other

## Main Results

### Binary Classification

| Metric | AST | ResNet50d |
|--------|-----|-----------|
| AUC-ROC | 0.9529 | **0.9844** |
| Sensitivity | **0.9688** | 0.8870 |
| Specificity | 0.8809 | **0.9641** |
| FN | **13** | 47 |
| FP | 146 | **44** |

### Multiclass Classification

| Metric | AST (frozen) | AST (unfreeze n=1) | ResNet50d | EfficientNet-B0 |
|--------|--------------|--------------------|-----------|-----------------|
| AUC-ROC (Macro) | 0.9456 | 0.9502 | **0.9732** | 0.9690 |
| Balanced Accuracy | 0.6656 | 0.7005 | **0.7747** | 0.6978 |

## Requirements

```
torch
transformers
timm
librosa
numpy
pandas
scikit-learn
matplotlib
captum
pytorch-grad-cam
```

## Hardware

All experiments were conducted on Kaggle (Tesla T4 x2, DataParallel).
