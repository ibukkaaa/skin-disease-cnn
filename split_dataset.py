"""
Split the per-class image folders into train / validation / test sets
(70% / 15% / 15%), preserving class subfolders, as required by the project
("Divide the images into training, validation, and testing datasets").
"""
import os
import shutil
import random

random.seed(42)

SRC_DIR = "skin_image_dataset"
DST_DIR = "skin_image_dataset_split"
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}

CLASSES = sorted(os.listdir(SRC_DIR))

if os.path.exists(DST_DIR):
    shutil.rmtree(DST_DIR)

for split in SPLITS:
    for cls in CLASSES:
        os.makedirs(os.path.join(DST_DIR, split, cls), exist_ok=True)

summary = {}
for cls in CLASSES:
    files = sorted(os.listdir(os.path.join(SRC_DIR, cls)))
    random.shuffle(files)
    n = len(files)
    n_train = int(n * SPLITS["train"])
    n_val = int(n * SPLITS["val"])

    train_files = files[:n_train]
    val_files = files[n_train:n_train + n_val]
    test_files = files[n_train + n_val:]

    for split, flist in [("train", train_files), ("val", val_files), ("test", test_files)]:
        for f in flist:
            shutil.copy(os.path.join(SRC_DIR, cls, f), os.path.join(DST_DIR, split, cls, f))

    summary[cls] = (len(train_files), len(val_files), len(test_files))

print(f"{'Class':<22}{'Train':<8}{'Val':<8}{'Test':<8}")
for cls, (tr, va, te) in summary.items():
    print(f"{cls:<22}{tr:<8}{va:<8}{te:<8}")

print(f"\nSplit dataset written to: {DST_DIR}/")
