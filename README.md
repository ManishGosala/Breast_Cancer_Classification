# Breast Cancer Classification — Ultrasound (AlexNet vs GoogLeNet)

This repo contains a Jupyter notebook and assets for a comparative study of **AlexNet** and **GoogLeNet (Inception v1)** on a breast **ultrasound** image classification task (Normal / Benign / Malignant). It includes preprocessing (median filtering, Total Variation denoising) and class balancing/augmentation, plus training logs and final metrics.

> **Key results (from the study)**  
> • GoogLeNet test accuracy **84.49%** (loss **0.42**) vs AlexNet **70.02%** (loss **0.65**).  
> • Validation accuracy: GoogLeNet **74.84%**, AlexNet **67.32%**.  
> • Train accuracy: GoogLeNet **78.72%**, AlexNet **68.79%**.  

---

## Project structure

```
├─ Breast_Cancer_Classification(Research_Paper).ipynb # main notebook
└─ README.md # project documentation
   
```
---

## Dataset

- Breast ultrasound images, 500×500 px, three classes: **Normal (133)**, **Benign (487)**, **Malignant (210)**.  
- Total images reported: **780**.  
- Download the dataset yourself and place it under `data/` in a structure like `data/train`, `data/val`, `data/test` (or adjust the notebook paths accordingly).

The notebook assumes standard PyTorch dataloaders; adjust transforms/paths in the dataset cell if needed.

## Methods (short)

- **Preprocessing:** median filtering, **Total Variation (TV)** denoising; augmentation with rotations/translations; class balancing.  
- **Models:** AlexNet and GoogLeNet from `torchvision.models` (transfer learning-friendly).  
- **Loss/metrics:** cross-entropy loss; accuracy tracked over epochs.


## Reproducing results

- Ensure augmentation and preprocessing cells are executed (**median filter** + **TV denoise**).  
- Use the same split ratios and number of epochs as in the notebook.  
- Compare your Accuracy/Loss curves with the **Study Results** table below.

### Study Results (summary)

| Architecture | Split | Accuracy (%) | Loss |
|--------------|-------|--------------|------|
| **GoogLeNet** | Train | 78.72 | 0.49 |
|              | Val   | 74.84 | 0.64 |
| **AlexNet**  | Train | 68.79 | 0.68 |
|              | Val   | 67.32 | 0.71 |

### Test set

| Architecture | Accuracy (%) | Loss |
|--------------|--------------|------|
| **GoogLeNet** | 84.49 | 0.42 |
| **AlexNet**  | 70.02 | 0.65 |

## Notes

- If you don’t have a GPU, reduce batch size and epochs in the notebook to avoid timeouts.  
- You can switch to transfer learning by unfreezing final layers of AlexNet/GoogLeNet and lowering the learning rate.




