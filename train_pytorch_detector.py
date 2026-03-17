import os
from pathlib import Path
import time

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.transforms import functional as F
from PIL import Image
from tqdm import tqdm

# ---------- Config ----------
ROI_ROOT = Path("dataset/roi")
TRAIN_DIR = ROI_ROOT / "train"
TEST_DIR  = ROI_ROOT / "test"

NUM_CLASSES = 2  # background + thermal_face

FORCE_CUDA = True  # <- 你要 CUDA 就設 True；若 False 則沒 GPU 就退回 CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BATCH_SIZE = 4
EPOCHS = 30
LR = 1e-3
SEED = 42

# Windows 先用 2，比較不容易卡；Linux/WSL 可用 4
DEFAULT_WORKERS = 2 if os.name == "nt" else 4
NUM_WORKERS = DEFAULT_WORKERS

OUT_DIR = Path("runs/pytorch_detector")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------- Utils ----------
def set_seed(seed=42):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def yolo_to_xyxy(cx, cy, w, h, img_w, img_h):
    # cx,cy,w,h are normalized [0,1]
    x1 = (cx - w / 2.0) * img_w
    y1 = (cy - h / 2.0) * img_h
    x2 = (cx + w / 2.0) * img_w
    y2 = (cy + h / 2.0) * img_h
    # clamp
    x1 = max(0.0, min(img_w - 1.0, x1))
    y1 = max(0.0, min(img_h - 1.0, y1))
    x2 = max(0.0, min(img_w - 1.0, x2))
    y2 = max(0.0, min(img_h - 1.0, y2))
    # ensure valid
    if x2 <= x1: x2 = min(img_w - 1.0, x1 + 1.0)
    if y2 <= y1: y2 = min(img_h - 1.0, y1 + 1.0)
    return [x1, y1, x2, y2]

def cuda_info():
    print(f"[INFO] torch={torch.__version__}")
    print(f"[INFO] cuda_available={torch.cuda.is_available()}")
    print(f"[INFO] torch.version.cuda={torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"[INFO] gpu_count={torch.cuda.device_count()}")
        print(f"[INFO] gpu_0={torch.cuda.get_device_name(0)}")


# ---------- Dataset ----------
class YoloLabelDetectionDataset(Dataset):
    """
    Reads:
      root/images/*.png
      root/labels/*.txt  (YOLO format: cls cx cy w h)
    Produces targets for torchvision detection models.
    """
    def __init__(self, root: Path):
        self.root = Path(root)
        self.img_dir = self.root / "images"
        self.lab_dir = self.root / "labels"

        exts = {".png", ".jpg", ".jpeg", ".bmp"}
        self.images = sorted([p for p in self.img_dir.iterdir() if p.suffix.lower() in exts])

        if not self.images:
            raise RuntimeError(f"No images found under {self.img_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        lab_path = self.lab_dir / (img_path.stem + ".txt")

        # Load image (grayscale) -> convert to RGB (3-ch) for FasterRCNN
        img = Image.open(img_path).convert("L")
        w, h = img.size
        img_rgb = Image.merge("RGB", (img, img, img))

        boxes = []
        labels = []

        if lab_path.exists():
            with open(lab_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    cls, cx, cy, bw, bh = parts
                    # cls not used (you have only one class)
                    cx = float(cx); cy = float(cy); bw = float(bw); bh = float(bh)
                    xyxy = yolo_to_xyxy(cx, cy, bw, bh, w, h)
                    boxes.append(xyxy)
                    labels.append(1)  # 1 = thermal_face

        boxes = torch.tensor(boxes, dtype=torch.float32)
        labels = torch.tensor(labels, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) if boxes.numel() else torch.tensor([]),
            "iscrowd": torch.zeros((labels.shape[0],), dtype=torch.int64) if labels.numel() else torch.tensor([], dtype=torch.int64),
        }

        img_tensor = F.to_tensor(img_rgb)  # float32 [0,1], shape [3,H,W]
        return img_tensor, target

def collate_fn(batch):
    return tuple(zip(*batch))


# ---------- Model ----------
def get_model(num_classes=2):
    # pretrained weights for backbone
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)
    return model


# ---------- Train / Eval ----------
def train_one_epoch(model, loader, optimizer, device, scaler=None, epoch=1, epochs=1):
    model.train()
    total = 0.0

    pbar = tqdm(loader, desc=f"Train {epoch}/{epochs}", leave=False)
    for images, targets in pbar:
        if device == "cuda":
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
        else:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # AMP only on CUDA
        if device == "cuda" and scaler is not None:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        loss_val = float(loss.detach().cpu().item())
        total += loss_val

        pbar.set_postfix({
            "loss": f"{loss_val:.3f}",
            "cls": f"{float(loss_dict.get('loss_classifier', 0.0)):.3f}",
            "box": f"{float(loss_dict.get('loss_box_reg', 0.0)):.3f}",
        })

    return total / max(1, len(loader))


@torch.no_grad()
def eval_loss(model, loader, device, epoch=1, epochs=1):
    # to compute loss we keep train(), but no grad.
    model.train()
    total = 0.0

    pbar = tqdm(loader, desc=f"Eval  {epoch}/{epochs}", leave=False)
    for images, targets in pbar:
        if device == "cuda":
            images = [img.to(device, non_blocking=True) for img in images]
            targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
        else:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())

        loss_val = float(loss.detach().cpu().item())
        total += loss_val
        pbar.set_postfix({"loss": f"{loss_val:.3f}"})

    return total / max(1, len(loader))


def main():
    set_seed(SEED)
    cuda_info()

    # Decide device
    global DEVICE
    if FORCE_CUDA:
        if not torch.cuda.is_available():
            raise RuntimeError("FORCE_CUDA=True but torch.cuda.is_available() is False. Please install CUDA build of PyTorch.")
        DEVICE = "cuda"
    else:
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # Speedups for CUDA
    if DEVICE == "cuda":
        torch.backends.cudnn.benchmark = True

    train_ds = YoloLabelDetectionDataset(TRAIN_DIR)
    test_ds  = YoloLabelDetectionDataset(TEST_DIR)

    pin = (DEVICE == "cuda")
    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin,
        persistent_workers=(NUM_WORKERS > 0),
        collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=pin,
        persistent_workers=(NUM_WORKERS > 0),
        collate_fn=collate_fn
    )

    model = get_model(NUM_CLASSES).to(DEVICE)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=1e-4)

    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

    best = 1e18
    best_path = OUT_DIR / "best.pt"

    print(f"[INFO] device={DEVICE}, train={len(train_ds)}, test={len(test_ds)}")
    print(f"[INFO] workers={NUM_WORKERS}, pin_memory={pin}, batch={BATCH_SIZE}")
    print(f"[INFO] saving to {OUT_DIR}")

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, optimizer, DEVICE, scaler=scaler, epoch=epoch, epochs=EPOCHS)
        te = eval_loss(model, test_loader, DEVICE, epoch=epoch, epochs=EPOCHS)
        dt = time.time() - t0

        print(f"Epoch {epoch:03d}/{EPOCHS} | train_loss={tr:.4f} | test_loss={te:.4f} | {dt:.1f}s")

        if te < best:
            best = te
            torch.save({"model": model.state_dict()}, best_path)
            print(f"[SAVE] best -> {best_path} (test_loss={best:.4f})")

    final_path = OUT_DIR / "final.pt"
    torch.save({"model": model.state_dict()}, final_path)
    print(f"[DONE] final -> {final_path}")


if __name__ == "__main__":
    main()
