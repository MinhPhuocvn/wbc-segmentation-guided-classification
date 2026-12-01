"""Load a trained WBC classifier and evaluate it on one split (testing / inference).

The model is rebuilt from the settings saved in results/<run>/metrics.json (arch, input, img_size),
so it matches training exactly. Prints accuracy and macro-F1 next to the values recorded at the end
of training, and saves a confusion matrix, example predictions and a per-image CSV.

Example:
    python src/predict.py --run baseline_resnet18_s0 --split testA
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from train_cls import CLASSES, IN_CHANS, WBCDataset, build_transforms, get_device, save_confusion_png

ROOT = Path(__file__).resolve().parents[1]


def save_examples(df, probs, path, n_per_class=3, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pick = df.groupby("label").sample(frac=1, random_state=seed).groupby("label").head(n_per_class)
    cols = n_per_class * 2
    rows = int(np.ceil(len(pick) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(1.8 * cols, 2.1 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (pos, r) in zip(axes.flat, pick.iterrows()):
        k = df.index.get_loc(pos)
        pred = int(probs[k].argmax())
        ax.imshow(Image.open(ROOT / r["path"]).convert("RGB"))
        ax.set_title(f"true {r['label'][:4]}\npred {CLASSES[pred][:4]} ({probs[k, pred]:.2f})", fontsize=8,
                     color="green" if CLASSES[pred] == r["label"] else "red")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="testA")
    ap.add_argument("--csv", default="data/splits/splits.csv")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out = ROOT / "results" / args.run
    saved = json.loads((out / "metrics.json").read_text())
    cfg = saved["args"]
    input_mode = cfg.get("input", "rgb")
    device = get_device()

    model = timm.create_model(cfg["arch"], pretrained=False, num_classes=len(CLASSES),
                              in_chans=IN_CHANS[input_mode]).to(device)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device))
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded {out / 'best.pt'}")
    print(f"arch={cfg['arch']} input={input_mode} ({IN_CHANS[input_mode]} channels) "
          f"params={n_params / 1e6:.1f}M device={device}")

    df = pd.read_csv(ROOT / args.csv)
    df = df[df["split"] == args.split]
    _, eval_tf = build_transforms(cfg["img_size"])
    loader = DataLoader(WBCDataset(df, eval_tf, input_mode), batch_size=args.bs, num_workers=args.workers)
    print(f"split={args.split} images={len(df)}")

    probs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            probs.append(model(x.to(device)).softmax(1).cpu())
            ys.append(y)
    probs, y = torch.cat(probs).numpy(), torch.cat(ys).numpy()
    p = probs.argmax(1)

    acc, mf1 = accuracy_score(y, p), f1_score(y, p, average="macro")
    print(classification_report(y, p, labels=range(len(CLASSES)), target_names=CLASSES, digits=4,
                                zero_division=0))
    print(f"[{args.split}] accuracy={acc:.4f} macroF1={mf1:.4f}")
    if args.split in saved:
        print(f"[{args.split}] recorded at training: accuracy={saved[args.split]['accuracy']:.4f} "
              f"macroF1={saved[args.split]['macro_f1']:.4f}")

    cm = confusion_matrix(y, p, labels=range(len(CLASSES)))
    save_confusion_png(cm, f"{cfg['arch']} ({input_mode}) — {args.split}", out / f"predict_cm_{args.split}.png")
    save_examples(df, probs, out / f"predict_examples_{args.split}.png")
    pd.DataFrame({"path": df["path"].values, "label": df["label"].values,
                  "pred": [CLASSES[i] for i in p], "confidence": probs.max(1)}).to_csv(
        out / f"predictions_{args.split}.csv", index=False)
    print(f"saved predict_cm_{args.split}.png, predict_examples_{args.split}.png, "
          f"predictions_{args.split}.csv in {out}")


if __name__ == "__main__":
    main()
