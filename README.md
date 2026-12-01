# Does nucleus/cytoplasm segmentation help white blood cell classification?

Course project, Introduction to Deep Learning — Nguyen Minh Phuoc.

On the Raabin-WBC dataset [1] the project:

1. **Classification baseline** — fine-tunes an ImageNet-pretrained ResNet18 to classify five WBC types (basophil, eosinophil, lymphocyte, monocyte, neutrophil).
2. **Segmentation** — trains a U-Net with a ResNet34 encoder to label each pixel as background, cytoplasm or nucleus, on the 1,145 cells with expert masks.
3. **Segmentation → classification** — uses the U-Net to predict masks for every classification image, then retrains the same ResNet18 with three inputs and compares them on the same splits:

| `--input` | What the network sees | Channels |
|---|---|---|
| `rgb` | original image (baseline) | 3 |
| `masked` | image with the background removed | 3 |
| `rgb+mask` | image + nucleus mask + cytoplasm mask | 5 |

## Repository layout

```
src/make_splits.py    build the fixed data splits (already done; output in data/splits/)
src/train_seg.py      train the U-Net                                (step 2)
src/segment_all.py    predict masks for all classification images   (step 2 → 3)
src/train_cls.py      train / validate / test the classifier         (steps 1 and 3, --input)
src/predict.py        load a checkpoint and evaluate it on a split   (testing / inference)
notebooks/colab_train.ipynb   runs everything on Google Colab (T4 GPU)
data/splits/          splits.csv (classification), seg_splits.csv (segmentation)
```

## Setup

```bash
pip install -r requirements.txt
```

**Data.** Download Raabin-WBC [1] (`Train`, `TestA`, `TestB`, `GrTh`) from https://raabindata.com/free-data/ and extract into `data/raw/` so that it contains `Train/`, `TestA/`, `Test-B/` and `GrTh/{Original,Ground Truth}/`, each with one folder per class. The split files in `data/splits/` refer to these paths; do not regenerate them, so results stay comparable.

**Checkpoints.** Trained weights (`results/<run>/best.pt`) are not stored in the repository; running the commands below recreates them.

## Running

All commands run from the repository root.

```bash
# step 2: U-Net (25 epochs, batch 8, AdamW lr 3e-4, cross-entropy + Dice loss)
python src/train_seg.py --epochs 25 --run unet_r34_s0

# step 1: baseline classifier (8 epochs, batch 32, AdamW; epoch 1 head only at lr 1e-3, then full network at lr 1e-4)
python src/train_cls.py --input rgb --epochs 8 --seed 0 --run baseline_resnet18_s0

# step 3: masks for every classification image, then the masked variants
python src/segment_all.py --ckpt results/unet_r34_s0/best.pt
python src/train_cls.py --input masked   --epochs 8 --seed 0 --run masked_resnet18_s0
python src/train_cls.py --input rgb+mask --epochs 8 --seed 0 --run rgbmask_resnet18_s0

# testing / inference with a trained checkpoint
python src/predict.py --run baseline_resnet18_s0 --split testA
```

Quick check of the whole classification pipeline (~1 min): `python src/train_cls.py --limit 20 --epochs 1 --run smoke_cls`.

On Colab, open `notebooks/colab_train.ipynb`, select a T4 GPU and run the cells in order; it expects `wbc_project.zip` (code + splits + raw images) in `MyDrive/WBC_Project/`.

## Results

ResNet18, 8 epochs, three seeds per input (mean ± std).

| Input | TestA accuracy | TestA macro-F1 | TestB accuracy | TestB recall Lym / Neu |
|---|---|---|---|---|
| `rgb` (baseline) | 94.35 ± 0.24 % | 0.922 ± 0.002 | 21.5 ± 5.1 % | 0.23 / 0.21 |
| `masked` | **95.72 ± 0.20 %** | **0.935 ± 0.002** | 26.8 ± 3.3 % | 0.42 / 0.26 |
| `rgb+mask` | 95.46 ± 0.22 % | 0.935 ± 0.001 | 26.8 ± 8.4 % | 0.49 / 0.25 |

Removing the background improves TestA accuracy by about 1.4 points for every seed; adding the nucleus/cytoplasm channels gives no further gain. None of the inputs solves the domain shift to TestB (different microscope and camera). TestB macro-F1 is not reported because only two of the five classes are present.

U-Net (ResNet34 encoder) on the held-out GrTh test cells: Dice 0.97 (nucleus), 0.94 (cytoplasm).

## Outputs

Each run writes to `results/<run>/`:

- `best.pt` — weights of the epoch with the best validation macro-F1 (classifier) or mean cytoplasm/nucleus Dice (U-Net)
- `history.csv` — training loss and validation metrics per epoch
- `metrics.json` — the arguments used and the final results on val / testA / testB (accuracy, macro-F1, per-class precision/recall/F1, confusion matrix), or Dice per class and per cell type for the U-Net
- `cm_<split>.png`, `examples_test.png` — confusion matrices, segmentation examples
- `predict_*.png`, `predictions_<split>.csv` — written by `predict.py`

## Splits

- Classification: official Raabin `Train` split 85/15 into train/val (stratified, seed 0); `TestA` and `TestB` used as given. TestB was captured with a different microscope and camera and contains only lymphocytes and neutrophils.
- Segmentation: GrTh cells that are also classification test images form the segmentation test set; the rest are split 85/15 into train/val, so the U-Net never trains on a classification test cell.

## Reference

[1] Z. M. Kouzehkanan et al., "A large dataset of white blood cells containing cell locations and types, along with segmented nuclei and cytoplasm," *Scientific Reports*, vol. 12, 1123, 2022.
