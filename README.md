# Assignment II — Image Processing and Prediction (CIFAR-10)

This repository contains my solution for **Assignment II (Image Processing and Prediction)** using the **CIFAR-10** dataset.  
Two approaches are implemented and compared:

1. **Custom CNN** trained from scratch on CIFAR-10 (32×32 images)
2. **Transfer learning with ResNet-18** (pretrained on ImageNet) + fine-tuning on CIFAR-10

---

## Dataset

- **CIFAR-10** (10 classes): airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- Loaded via `torchvision.datasets.CIFAR10` and stored under `./data/` after download.

---

## Methods (high level)

### 1) Custom CNN (from scratch)
- **Input:** 3×32×32
- **Feature extractor:** 4 convolution blocks (each block has **Conv → BN → ReLU → Conv → BN → ReLU**, plus **MaxPool** in blocks 1–3 and **Dropout2d**)
- **Head:** Global Average Pooling → Linear(256→128) → Dropout → Linear(128→10)
- **Trainable params:** ~1,207,402

### 2) Fine-tuned ResNet-18 (transfer learning)
- Base model: `torchvision.models.resnet18(weights=IMAGENET1K_V1)`
- Replace `fc` with: **Linear(512→256) → ReLU → Dropout → Linear(256→10)**
- **Stage 1:** train only the new head (backbone frozen)  
- **Stage 2:** unfreeze and fine-tune all layers (lower LR for backbone)
- **Trainable params (Stage 1 head):** 133,898 / **Total:** 11,310,410

---

## Data preprocessing / augmentation

### Custom CNN pipeline (32×32)
- RandomCrop(32, padding=4)
- RandomHorizontalFlip
- RandomRotation(15)
- ColorJitter(brightness/contrast/saturation/hue)
- Normalize with CIFAR-10 mean/std

### ResNet-18 pipeline (224×224)
- Resize(224)
- RandomHorizontalFlip
- RandomRotation(15)
- ColorJitter(brightness/contrast/saturation)
- Normalize with CIFAR-10 mean/std

---

## Training setup (as in the notebook)

- Loss: `CrossEntropyLoss(label_smoothing=0.1)`
- Optimizer: **AdamW**
- Scheduler: **CosineAnnealingLR**
- Seeds set for reproducibility: `torch.manual_seed(42)`, `np.random.seed(42)`
- Models are saved when validation accuracy improves:
  - `best_cnn.pth`
  - `best_resnet.pth`

> Note: In the notebook, the **test loader is used as the validation loader** during training (for quick comparison).

---

## Results (weighted-average metrics)

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Custom CNN | 0.8567 | 0.8556 | 0.8567 | 0.8554 |
| Fine-tuned ResNet-18 | 0.9572 | 0.9572 | 0.9572 | 0.9571 |

---

## How to run

### Option A — Run the notebook
1. Install dependencies:
   ```bash
   pip install torch torchvision numpy matplotlib seaborn scikit-learn pandas
   ```
2. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
3. Open and run:
   - `assignment-2.ipynb`

### Option B — Run in Kaggle / Colab
- Upload the notebook and run all cells.
- CIFAR-10 downloads automatically to `./data`.

---

## Repository contents

- `assignment-2.ipynb` — full training + evaluation code (CNN + ResNet-18)
- `Assignment II Image processing and prediction.pdf` — assignment brief
- *(generated after running)* `best_cnn.pth`, `best_resnet.pth` — saved model weights

---

## Notes
- Training ResNet-18 can be slow on CPU; a GPU is recommended.
- If you want a true validation split, split the training set into train/val (instead of using the test set during training).

