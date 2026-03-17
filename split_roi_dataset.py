import os
import random
import shutil
from pathlib import Path

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def split_roi_dataset(
    roi_root="dataset/roi",
    src_split="all",
    train_ratio=0.8,
    seed=42,
    copy=True,  # True=copy files, False=move files
):
    roi_root = Path(roi_root)
    src_img = roi_root / src_split / "images"
    src_lab = roi_root / src_split / "labels"

    if not src_img.exists():
        raise FileNotFoundError(f"Missing: {src_img}")
    if not src_lab.exists():
        raise FileNotFoundError(f"Missing: {src_lab}")

    # destination
    dst_train_img = roi_root / "train" / "images"
    dst_train_lab = roi_root / "train" / "labels"
    dst_test_img  = roi_root / "test"  / "images"
    dst_test_lab  = roi_root / "test"  / "labels"

    for p in [dst_train_img, dst_train_lab, dst_test_img, dst_test_lab]:
        ensure_dir(p)

    # gather valid pairs
    exts = {".png", ".jpg", ".jpeg", ".bmp"}
    images = [p for p in src_img.iterdir() if p.suffix.lower() in exts]
    pairs = []
    missing = 0
    for img_path in images:
        lab_path = src_lab / (img_path.stem + ".txt")
        if lab_path.exists():
            pairs.append((img_path, lab_path))
        else:
            missing += 1

    if not pairs:
        raise RuntimeError("No (image,label) pairs found.")
    if missing:
        print(f"[WARN] {missing} images have no label txt; skipped.")

    # shuffle & split
    random.seed(seed)
    random.shuffle(pairs)
    n = len(pairs)
    n_train = int(n * train_ratio)
    train_pairs = pairs[:n_train]
    test_pairs = pairs[n_train:]

    op = shutil.copy2 if copy else shutil.move

    def put(pairs_list, out_img, out_lab):
        for img_path, lab_path in pairs_list:
            op(str(img_path), str(out_img / img_path.name))
            op(str(lab_path), str(out_lab / lab_path.name))

    put(train_pairs, dst_train_img, dst_train_lab)
    put(test_pairs,  dst_test_img,  dst_test_lab)

    print(f"[OK] Total pairs: {n}")
    print(f"[OK] Train: {len(train_pairs)} -> {dst_train_img.parent}")
    print(f"[OK] Test : {len(test_pairs)} -> {dst_test_img.parent}")
    print(f"[NOTE] Source kept: {copy} (copy=True means originals stay in all/)")

if __name__ == "__main__":
    split_roi_dataset(
        roi_root="dataset/roi",
        src_split="all",
        train_ratio=0.8,
        seed=42,
        copy=True
    )
