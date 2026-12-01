"""Run the trained U-Net on every classification image and save its nucleus/cytoplasm mask.

Masks are written as PNG (0 background, 1 cytoplasm, 2 nucleus) under data/masks/, mirroring
data/raw/, and are read by train_cls.py when --input is "masked" or "rgb+mask".
Existing masks are skipped, so an interrupted run can be resumed.

Example:
    python src/segment_all.py --ckpt results/unet_r34_s0/best.pt
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from train_cls import mask_path_for
from train_seg import SEG_CLASSES, build_transforms, get_device

ROOT = Path(__file__).resolve().parents[1]


class ImageList(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = np.array(Image.open(ROOT / self.paths[i]).convert("RGB"))
        x = self.transform(image=img)["image"]
        return torch.from_numpy(x.transpose(2, 0, 1)).float(), i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/splits/splits.csv")
    ap.add_argument("--ckpt", default="results/unet_r34_s0/best.pt")
    ap.add_argument("--encoder", default="resnet34")
    ap.add_argument("--img_size", type=int, default=256)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    device = get_device()
    df = pd.read_csv(ROOT / args.csv)
    todo = [p for p in df["path"] if args.overwrite or not mask_path_for(p).exists()]
    print(f"device={device} images={len(df)} to segment={len(todo)}")

    model = smp.Unet(args.encoder, encoder_weights=None, classes=len(SEG_CLASSES)).to(device)
    model.load_state_dict(torch.load(ROOT / args.ckpt, map_location=device))
    model.eval()
    print(f"loaded U-Net from {args.ckpt}")

    _, eval_tf = build_transforms(args.img_size)
    loader = DataLoader(ImageList(todo, eval_tf), batch_size=args.bs, num_workers=args.workers)
    t0 = time.time()
    with torch.no_grad():
        for b, (x, idx) in enumerate(loader):
            pred = model(x.to(device)).argmax(1).cpu().numpy().astype(np.uint8)
            for m, i in zip(pred, idx.tolist()):
                out = mask_path_for(todo[i])
                out.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(m).save(out)
            if b % 50 == 0:
                print(f"  batch {b + 1}/{len(loader)} ({time.time() - t0:.0f}s)")

    rows = []
    for p, label, split in zip(df["path"], df["label"], df["split"]):
        m = np.array(Image.open(mask_path_for(p)))
        rows.append({"label": label, "split": split, "nucleus": (m == 2).mean(),
                     "cytoplasm": (m == 1).mean(), "no_nucleus": (m == 2).sum() == 0})
    stats = pd.DataFrame(rows)
    print("\nmean fraction of image area, and share of masks with no nucleus pixel:")
    print(stats.groupby(["split", "label"])[["nucleus", "cytoplasm", "no_nucleus"]].mean().round(3))
    print(f"done in {time.time() - t0:.0f}s, masks in {mask_path_for(df['path'].iloc[0]).parents[2]}")


if __name__ == "__main__":
    main()
