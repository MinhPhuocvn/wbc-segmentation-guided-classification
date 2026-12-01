"""Train a U-Net to segment WBC nucleus and cytoplasm (Raabin-WBC GrTh subset).

Masks are greyscale JPGs: ~0 background, ~100 nucleus, ~255 cytoplasm (the ~100 region is the
darkest-stained part of the cell in every cell type, i.e. the nucleus).
JPEG compression blurs the levels, so they are thresholded into 3 classes.
Basophil masks contain only the ~255 level: the whole cell is one region, with no separate nucleus.

Reads data/splits/seg_splits.csv (columns: image, mask, label, split).

Example:
    python src/train_seg.py --epochs 25 --run unet_r34
"""
import argparse
import json
import random
import time
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
SEG_CLASSES = ["background", "cytoplasm", "nucleus"]
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def mask_from_grey(grey):
    m = np.zeros(grey.shape, dtype=np.int64)
    m[(grey >= 50) & (grey < 180)] = 2
    m[grey >= 180] = 1
    return m


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SegDataset(Dataset):
    def __init__(self, df, transform):
        self.items = list(zip(df["image"], df["mask"]))
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img_path, mask_path = self.items[i]
        img = np.array(Image.open(ROOT / img_path).convert("RGB"))
        mask = mask_from_grey(np.array(Image.open(ROOT / mask_path).convert("L")))
        out = self.transform(image=img, mask=mask)
        img = torch.from_numpy(out["image"].transpose(2, 0, 1)).float()
        return img, torch.from_numpy(out["mask"]).long()


def build_transforms(img_size):
    norm = A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    train_tf = A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(),
        A.VerticalFlip(),
        A.RandomRotate90(),
        A.Affine(scale=(0.9, 1.1), rotate=(-15, 15), p=0.5),
        A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02, p=0.5),
        norm,
    ])
    eval_tf = A.Compose([A.Resize(img_size, img_size), norm])
    return train_tf, eval_tf


def dice_per_class(pred, target, n_classes, eps=1e-6):
    """Dice per class pooled over all pixels of the given images; nan if absent from pred and target."""
    scores = []
    for c in range(n_classes):
        p, t = pred == c, target == c
        denom = p.sum() + t.sum()
        scores.append(float("nan") if denom == 0 else float((2 * (p & t).sum() + eps) / (denom + eps)))
    return scores


@torch.no_grad()
def evaluate(model, loader, device, labels=None):
    model.eval()
    preds, targets = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(1).cpu())
        targets.append(y)
    preds, targets = torch.cat(preds).numpy(), torch.cat(targets).numpy()
    result = {"dice": dict(zip(SEG_CLASSES, dice_per_class(preds, targets, len(SEG_CLASSES))))}
    if labels is not None:
        result["dice_by_cell_type"] = {
            cell: dict(zip(SEG_CLASSES, dice_per_class(preds[labels == cell], targets[labels == cell],
                                                        len(SEG_CLASSES))))
            for cell in sorted(set(labels))
        }
    return result, preds


def save_examples(loader_ds, preds, df, path, n=6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = np.array([[0, 0, 0], [80, 160, 255], [200, 40, 120]], dtype=np.uint8)
    pick = df.groupby("label").head(2).index[:n]
    fig, axes = plt.subplots(3, len(pick), figsize=(2 * len(pick), 6))
    for col, idx in enumerate(pick):
        pos = df.index.get_loc(idx)
        img = np.array(Image.open(ROOT / df.loc[idx, "image"]).convert("RGB").resize(preds.shape[1:][::-1]))
        _, gt = loader_ds[pos]
        for row, im in enumerate([img, colours[gt.numpy()], colours[preds[pos]]]):
            axes[row, col].imshow(im)
            axes[row, col].axis("off")
        axes[0, col].set_title(df.loc[idx, "label"], fontsize=9)
    for row, name in enumerate(["Image", "Expert mask", "U-Net"]):
        axes[row, 0].text(-0.08, 0.5, name, transform=axes[row, 0].transAxes,
                          rotation=90, va="center", ha="right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/splits/seg_splits.csv")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run", default=None)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    out = ROOT / "results" / (args.run or f"unet_{args.encoder}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / args.csv)
    train_tf, eval_tf = build_transforms(args.img_size)
    dfs = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    datasets = {s: SegDataset(d, train_tf if s == "train" else eval_tf) for s, d in dfs.items()}
    loaders = {s: DataLoader(ds, batch_size=args.bs, shuffle=(s == "train"), num_workers=args.workers,
                             persistent_workers=args.workers > 0)
               for s, ds in datasets.items()}

    model = smp.Unet(args.encoder, encoder_weights="imagenet", classes=len(SEG_CLASSES)).to(device)
    ce = nn.CrossEntropyLoss()
    dice = smp.losses.DiceLoss(mode="multiclass")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(loaders["train"]))

    history, best = [], -1.0
    for epoch in range(args.epochs):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = ce(logits, y) + dice(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(y)
            n += len(y)
        val, _ = evaluate(model, loaders["val"], device)
        fg = np.nanmean([val["dice"]["cytoplasm"], val["dice"]["nucleus"]])
        history.append({"epoch": epoch + 1, "train_loss": total / n, **{f"val_dice_{k}": v for k, v in
                                                                       val["dice"].items()},
                        "seconds": time.time() - t0})
        print(f"epoch {epoch + 1}/{args.epochs} loss={total / n:.4f} "
              f"val dice nuc={val['dice']['nucleus']:.4f} cyto={val['dice']['cytoplasm']:.4f} "
              f"({time.time() - t0:.0f}s)")
        if fg > best:
            best = fg
            torch.save(model.state_dict(), out / "best.pt")

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    metrics = {"args": vars(args)}
    for s in ("val", "test"):
        res, preds = evaluate(model, loaders[s], device, labels=dfs[s]["label"].values)
        metrics[s] = res
        print(f"[{s}] dice: " + ", ".join(f"{k}={v:.4f}" for k, v in res["dice"].items()))
        if s == "test":
            save_examples(datasets[s], preds, dfs[s], out / "examples_test.png")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

