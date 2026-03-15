# Lung CT Image Classification Using Transfer Learning

This project presents a deep learning-based approach for classifying lung CT images using transfer learning. The main objective is to support automated medical image classification while reducing common problems such as data leakage, shortcut learning, and class imbalance.

## Project Overview
The project uses the IQ-OTHNCCD lung CT image dataset and builds a reproducible PyTorch pipeline for multiple classification tasks:
- Three-class classification: Normal vs Benign vs Malignant
- Binary classification: Normal vs Benign
- Binary classification: Benign vs Malignant

The workflow includes dataset cleaning, duplicate control, preprocessing, model training, evaluation, and result reporting.

## Models Used
- ResNet18
- EfficientNet-B0

## Technologies Used
- Python
- PyTorch
- NumPy
- Pandas
- OpenCV
- Matplotlib
- scikit-learn
- torchvision

## Methodology
- Folder-based dataset loading
- Exact duplicate removal using MD5 hashing
- Near-duplicate removal using perceptual hashing
- Group-level train, validation, and test splitting to reduce leakage
- Shared preprocessing and cached image generation
- Transfer learning with pretrained CNN models
- Data augmentation and class imbalance handling
- Model evaluation using Accuracy, Macro-F1, ROC, PR curves, and confusion matrices

## Key Features
- Reproducible end-to-end training pipeline
- Leakage-aware dataset splitting
- Preprocessing designed to reduce shortcut learning
- Multiple classification tasks for broader evaluation
- Automatic output generation for metrics, plots, and reports
- Qualitative and quantitative analysis of model performance

## Files Included
- `Dissertation_Implementation Code.py` – implementation code
- `Kevin Prajapati_Dissertation Report.pdf` – dissertation report

## Purpose
This project demonstrates practical skills in deep learning, medical image classification, transfer learning, experiment design, and trustworthy model evaluation using lung CT images.
