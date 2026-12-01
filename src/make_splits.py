"""Build the fixed data splits used by every experiment. Run once; do not regenerate.

splits.csv      classification: official Raabin Train (-> train/val, stratified 85/15),
                TestA (-> testA) and TestB (-> testB). Column in_grth marks cells that
                also have an expert nucleus/cytoplasm mask.
seg_splits.csv  segmentation: the 1,145 GrTh cells. Masked cells that are also classification
                test cells become the segmentation test split; the rest are split 85/15
                (stratified) into train/val, so the U-Net never trains on a classification test cell.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "splits"
CLASSES = ["Basophil", "Eosinophil", "Lymphocyte", "Monocyte", "Neutrophil"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
SEED = 0


def normalise_class(name):
    for c in CLASSES:
        if name.lower().startswith(c.lower()[:4]):
            return c
    return None


def list_images(folder):
    rows = []
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() in IMG_EXT and normalise_class(p.parent.name):
            rows.append({"path": str(p.relative_to(ROOT)),
                         "label": normalise_class(p.parent.name),
                         "file": p.name})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    parts = {}
    for name in ("Train", "TestA", "TestB"):
        folder = next((d for d in RAW.iterdir()
                       if d.is_dir() and d.name.lower().replace("-", "") == name.lower()), None)
        if folder is None:
            raise SystemExit(f"missing {name} folder in {RAW}")
        parts[name] = list_images(folder)

    train, val = train_test_split(parts["Train"], test_size=0.15, stratify=parts["Train"]["label"],
                                  random_state=SEED)
    cls = pd.concat([train.assign(split="train"), val.assign(split="val"),
                     parts["TestA"].assign(split="testA"), parts["TestB"].assign(split="testB")], ignore_index=True)

    gt_root = RAW / "GrTh"
    seg = pd.DataFrame([
        {"image": str(p.relative_to(ROOT)),
         "mask": str((gt_root / "Ground Truth" / p.parent.name / p.name).relative_to(ROOT)),
         "label": normalise_class(p.parent.name), "file": p.name}
        for p in sorted((gt_root / "Original").rglob("*")) if p.suffix.lower() in IMG_EXT
    ])

    cls["in_grth"] = cls["file"].isin(set(seg["file"]))
    test_files = set(cls.loc[cls["split"].isin(["testA", "testB"]), "file"])
    in_cls_test = seg["file"].isin(test_files)
    tr, va = train_test_split(seg[~in_cls_test], test_size=0.15,
                              stratify=seg.loc[~in_cls_test, "label"], random_state=SEED)
    seg = pd.concat([tr.assign(split="train"), va.assign(split="val"),
                     seg[in_cls_test].assign(split="test")], ignore_index=True)

    cls[["path", "label", "split", "in_grth"]].to_csv(OUT / "splits.csv", index=False)
    seg[["image", "mask", "label", "split"]].to_csv(OUT / "seg_splits.csv", index=False)

    print("classification images per split and class:")
    print(pd.crosstab(cls["label"], cls["split"], margins=True))
    print("\nmasked cells also present in a classification split:")
    print(cls[cls["in_grth"]].groupby("split").size())
    print("\nsegmentation images per split and class:")
    print(pd.crosstab(seg["label"], seg["split"], margins=True))


if __name__ == "__main__":
    main()

