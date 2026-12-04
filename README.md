# Medical AI Bias and Fairness

## Overview

Medical AI Bias and Fairness is a deep-learning project that studies how well a lymphoma image-classification model performs across multiple data centers. It focuses on cross-center generalization and robustness to image artifacts that may act as shortcuts during learning.

The project uses a LymphAware model with a morphology feature encoder, a shortcut branch, and an orthogonality-based regularization term. Models are trained on one center and evaluated across all five centers to compare performance under changes in data source.

## Objectives

- Classify lymphoma histopathology images into three classes: **CLL**, **FL**, and **MCL**.
- Organize the images into five simulated centers (CenterA–CenterE).
- Study cross-center performance by training on one center and testing on the others.
- Improve robustness to image artifacts using color and blur augmentation.
- Compare different feature-extraction backbones.

## Dataset

The notebook organizes the dataset into the following structure:

```text
data/
├── CenterA/
│   ├── CLL/
│   ├── FL/
│   └── MCL/
├── CenterB/
│   ├── CLL/
│   ├── FL/
│   └── MCL/
...
└── CenterE/
    ├── CLL/
    ├── FL/
    └── MCL/
```

The dataset-preparation code selects **1,000 images per class for each center**, giving a target of 15,000 images in total (5 centers × 3 classes × 1,000 images). Images are randomly distributed with a fixed seed. These centers are simulated data partitions; they should not be interpreted as five independently collected hospitals unless the source data confirms that.

**Dataset note:** The image dataset is not included in this repository. Use the appropriate dataset source and follow its license and access conditions.

## Methodology

1. **Dataset preparation:** Collect images from the CLL, FL, and MCL folders and distribute them across five centers.
2. **Preprocessing:** Resize images to 224 × 224 pixels and convert them to tensors.
3. **Artifact augmentation:** Apply random color jitter and Gaussian blur during training.
4. **Model:** Extract image features with a CNN or Vision Transformer backbone. The LymphAware architecture includes a morphology encoder, a shortcut branch, and a classifier.
5. **Training objective:** Combine cross-entropy classification loss with an orthogonality regularization term.
6. **Cross-center evaluation:** Train using one center, then evaluate the trained model on each center.

## Models / Backbones

The notebook contains experiments or benchmark code using:

- ResNet18
- ResNet50
- ResNet152
- DenseNet121
- Vision Transformer (ViT-L/16)

The exact experiments completed and their final results should be reported from the outputs generated in your run.

## Evaluation

The notebook computes:

- **Multiclass ROC-AUC (one-vs-rest):** evaluates class-separation performance.
- **Prediction error rate:** the code currently prints this value with the label `FPR`, but calculates it as the percentage of predictions that do not match the true labels. It is therefore an overall error rate, not the conventional false-positive rate.

Compare the metrics across the five centers to identify performance differences. Do not claim that the model is fair or bias-free based on these metrics alone. A full demographic fairness assessment would require suitable subgroup attributes and subgroup-specific evaluation.

## Requirements

The notebook uses:

- Python
- PyTorch
- Torchvision
- timm
- NumPy
- scikit-learn
- Pillow
- tqdm
- Google Colab / Google Drive (for the paths used in the notebook)

Install the main Python dependencies with:

```bash
pip install torch torchvision timm numpy scikit-learn pillow tqdm
```

## How to Run

1. Open the notebook in **Google Colab**.
2. Make the dataset available in your Google Drive.
3. Update `SOURCE_ROOT` and `PROJECT_ROOT` in the dataset-preparation cell to match your Drive folders.
4. Run the dataset-preparation cell to create the five-center directory structure.
5. Check that the expected class folders and image counts are present.
6. Update `data_root_path` and output paths in the training cells if your folder locations differ.
7. Run the selected model benchmark cells.
8. Review the printed cross-center AUC and prediction error results.

A CUDA-enabled GPU is used automatically when available; otherwise, the notebook falls back to the CPU. Large backbones such as ViT-L/16 may require substantial GPU memory and training time.

## Repository Structure

```text
Medical-AI-Bias-and-Fairness/
├── README.md
├── CV1 (1).ipynb
├── data/                  # Keep the dataset outside GitHub or use a suitable data-hosting service
└── outputs/               # Generated model weights, manifests, and results
```

Adjust the structure above to match the files you actually upload. Avoid committing large datasets, model checkpoints, or private patient data to a public repository.

## Limitations

- The five centers are created by randomly distributing images from the available source folders; they do not automatically represent real-world hospitals or demographic groups.
- The notebook's AUC and error-rate metrics assess predictive performance, not all dimensions of algorithmic fairness.
- Results depend on the dataset, train/validation split, selected backbone, training duration, and hardware.
- This project is for academic research and learning only. It is **not intended for clinical diagnosis or medical decision-making**.

## Authors

Add the project team members and affiliations here.

## License

Add the license you choose for this repository. Also ensure that the dataset license permits your intended use and redistribution.
