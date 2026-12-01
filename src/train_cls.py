"""Fine-tune an ImageNet-pretrained CNN to classify WBCs into 5 classes.

Reads data/splits/splits.csv (columns: path, label, split) and trains on
split == "train", selects the checkpoint by macro-F1 on "val", then reports
on every other split (e.g. testA, testB).

--input selects what the network sees (step 3 compares the three on the same splits):
    rgb       the original image (baseline)
    masked    the image with the background removed, using the U-Net mask
    rgb+mask  the image plus two extra channels: nucleus and cytoplasm masks (5 input channels)
The masked inputs need the masks from src/segment_all.py.

Example:
    python src/train_cls.py --arch resnet18 --epochs 8 --run baseline_r18
    python src/train_cls.py --input rgb+mask --epochs 8 --run rgbmask_resnet18_s0
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2 as T

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
MASK_DIR = ROOT / "data" / "masks"
IN_CHANS = {"rgb": 3, "masked": 3, "rgb+mask": 5}
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def mask_path_for(path):
    return MASK_DIR / Path(path).relative_to("data/raw").with_suffix(".png")


class WBCDataset(Dataset):
    def __init__(self, df, transform, input_mode="rgb"):
        self.paths = [ROOT / p for p in df["path"]]
        self.mask_paths = [mask_path_for(p) for p in df["path"]]
        self.labels = [CLASSES.index(c) for c in df["label"]]
        self.transform = transform
        self.input_mode = input_mode

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.input_mode == "rgb":
            return self.transform(img), self.labels[i]
        mask = Image.open(self.mask_paths[i]).resize(img.size, Image.NEAREST)
        img, mask = self.transform(img, tv_tensors.Mask(torch.from_numpy(np.array(mask))))
        if self.input_mode == "masked":
            x = img * (mask > 0)
        else:
            x = torch.cat([img, (mask == 2)[None].float(), (mask == 1)[None].float()])
        return x.as_subclass(torch.Tensor), self.labels[i]


def build_transforms(img_size):
    train_tf = T.Compose([
        T.ToImage(),
        T.Resize((img_size, img_size), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
        T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = T.Compose([
        T.ToImage(),
        T.Resize((img_size, img_size), antialias=True),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device))
        ps.append(logits.argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def set_backbone_trainable(model, trainable):
    head = model.get_classifier()
    for p in model.parameters():
        p.requires_grad = trainable
    for p in head.parameters():
        p.requires_grad = True


def save_confusion_png(cm, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm_norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm_norm[i, j] > 0.5 else "black", fontsize=8)
    short = [c[:4] for c in CLASSES]
    ax.set_xticks(range(len(CLASSES)), short)
    ax.set_yticks(range(len(CLASSES)), short)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/splits/splits.csv")
    ap.add_argument("--arch", default="resnet18")
    ap.add_argument("--input", default="rgb", choices=list(IN_CHANS))
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--freeze_epochs", type=int, default=1,
                    help="epochs training only the new head before unfreezing the backbone")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap images per (split, class)")
    ap.add_argument("--run", default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    run = args.run or f"{args.input.replace('+', '')}_{args.arch}_s{args.seed}"
    out = ROOT / "results" / run
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / args.csv)
    if args.limit:
        df = df.sample(frac=1, random_state=0).groupby(["split", "label"]).head(args.limit)
    train_tf, eval_tf = build_transforms(args.img_size)
    loaders = {}
    for split in df["split"].unique():
        sub = df[df["split"] == split]
        loaders[split] = DataLoader(
            WBCDataset(sub, train_tf if split == "train" else eval_tf, args.input),
            batch_size=args.bs, shuffle=(split == "train"),
            num_workers=args.workers, persistent_workers=args.workers > 0)

    counts = df[df["split"] == "train"]["label"].value_counts().reindex(CLASSES).values
    weights = torch.tensor(counts.sum() / (len(CLASSES) * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))

    model = timm.create_model(args.arch, pretrained=True, num_classes=len(CLASSES),
                              in_chans=IN_CHANS[args.input]).to(device)
    print(f"device={device} arch={args.arch} input={args.input} ({IN_CHANS[args.input]} channels) "
          f"train counts={dict(zip(CLASSES, counts.tolist()))}")

    history, best_f1 = [], -1.0
    for epoch in range(args.epochs):
        frozen = epoch < args.freeze_epochs
        if epoch == 0 or epoch == args.freeze_epochs:
            set_backbone_trainable(model, not frozen)
            params = [p for p in model.parameters() if p.requires_grad]
            remaining = args.epochs - epoch
            opt = torch.optim.AdamW(params, lr=args.head_lr if frozen else args.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=(args.freeze_epochs if frozen else remaining) * len(loaders["train"]))

        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(y)
            n += len(y)

        yv, pv = predict(model, loaders["val"], device)
        val_f1 = f1_score(yv, pv, average="macro")
        val_acc = accuracy_score(yv, pv)
        history.append({"epoch": epoch + 1, "train_loss": total / n, "val_acc": val_acc,
                        "val_macro_f1": val_f1, "frozen_backbone": frozen,
                        "seconds": time.time() - t0})
        print(f"epoch {epoch + 1}/{args.epochs} loss={total / n:.4f} "
              f"val_acc={val_acc:.4f} val_macroF1={val_f1:.4f} ({time.time() - t0:.0f}s)")
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), out / "best.pt")

    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))

    metrics = {"args": vars(args), "best_val_macro_f1": best_f1}
    for split, loader in loaders.items():
        if split == "train":
            continue
        y, p = predict(model, loader, device)
        cm = confusion_matrix(y, p, labels=range(len(CLASSES)))
        metrics[split] = {
            "n": int(len(y)),
            "accuracy": accuracy_score(y, p),
            "macro_f1": f1_score(y, p, average="macro"),
            "per_class": classification_report(y, p, labels=range(len(CLASSES)),
                                               target_names=CLASSES, output_dict=True,
                                               zero_division=0),
            "confusion_matrix": cm.tolist(),
        }
        save_confusion_png(cm, f"{args.arch} ({args.input}) — {split}", out / f"cm_{split}.png")
        print(f"[{split}] n={len(y)} acc={metrics[split]['accuracy']:.4f} "
              f"macroF1={metrics[split]['macro_f1']:.4f}")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

