import time
import struct
from pathlib import Path

import numpy as np
import cv2
import serial

import torch
import torchvision
from torchvision.transforms import functional as F
from PIL import Image

import mlx  # your existing mlx.py must be importable (same folder or PYTHONPATH)

# =========================
# User settings
# =========================
SERIAL_PORT = "COM3"
BAUD_RATE = 2000000
EMISSIVITY = 0.95

SCALE = 12
FLIP_LR = True

# Thermal visualization (keep consistent with your dataset generation)
HUMAN_LO, HUMAN_HI = 34.0, 38.0
BG_DARKEN = 0.25

# =========================
# V1: background-floating fix + red/blue decision
# =========================
# Keep your temperature emphasis for display, but compute background from a slow EMA
# and (optionally) exclude the ROI region. Then decide blow/not-blow via ΔT.

# Background estimator
V1_BG_PERCENTILE = 50.0     # 50=median, 40~60 ok
V1_BG_EMA_ALPHA = 0.03      # slow background drift tracking (lower = slower)
V1_BG_EXCLUDE_ROI = True    # don't let target ROI bias the background
V1_BG_MIN_PIXELS = 80       # if too few pixels after masking, fallback to all pixels

# Red/Blue rules
V1_SCORE_TRACK_TH = 0.45    # BLUE if score >= this
V1_SCORE_BLOW_TH = 0.65     # can become RED if score >= this and ΔT ok
V1_DELTA_T_ON = 1.5         # RED if ΔT >= this (°C)
V1_DELTA_T_OFF = 1.0        # hysteresis: once RED, stay RED until ΔT < this

# Optional: minimum-hold to avoid rapid toggling when the fan cools the target
V1_BLOW_HOLD_SEC = 1.2

# Model
MODEL_PATH = Path("runs/pytorch_detector/best.pt")
NUM_CLASSES = 2  # background + thermal_face
CONF_TH_INIT = 0.50
DETECT_EVERY_INIT = 1  # 1 = detect every frame

WIN = "MLX90640 Detector (best.pt)"


# =========================
# Helpers (serial / packets)
# =========================
def read_exact(ser: serial.Serial, n: int):
    b = ser.read(n)
    return b if len(b) == n else None


def unpack_u16(payload: bytes):
    n = len(payload) // 2
    return list(struct.unpack("<" + "H" * n, payload))


# =========================
# Thermal -> display gray
# =========================
def temp_to_gray(temp2d: np.ndarray, bg: float) -> np.ndarray:
    """
    Return uint8 gray 24x32 with:
      - auto contrast around background
      - background darken
      - human band boost
      - stable band edges (Canny)
    """
    # Use external background reference (EMA), so contrast doesn't jump when the target
    # enters/leaves the view.
    lo = bg - 6.0
    hi = bg + 18.0
    x = (temp2d - lo) / (hi - lo)
    x = np.clip(x, 0.0, 1.0)
    gray = (x * 255.0).astype(np.uint8)

    if BG_DARKEN < 1.0:
        gray = (gray.astype(np.float32) * (1.0 - BG_DARKEN)).astype(np.uint8)

    band = ((temp2d >= HUMAN_LO) & (temp2d <= HUMAN_HI)).astype(np.uint8) * 255
    center = (HUMAN_LO + HUMAN_HI) * 0.5
    dist = np.abs(temp2d - center)
    half = max(0.1, (HUMAN_HI - HUMAN_LO) * 0.5)
    boost = np.clip(1.0 - dist / half, 0.0, 1.0)
    boost = (boost * 140.0).astype(np.uint8)

    g2 = gray.astype(np.int16)
    g2 += (boost * (band > 0)).astype(np.int16)
    g2 = np.clip(g2, 0, 255).astype(np.uint8)

    k = np.ones((3, 3), np.uint8)
    band2 = cv2.morphologyEx(band, cv2.MORPH_CLOSE, k, iterations=1)
    band2 = cv2.morphologyEx(band2, cv2.MORPH_OPEN, k, iterations=1)
    edges = cv2.Canny(band2, 60, 120)
    g2[edges > 0] = 255

    return g2


class BgTrackerV1:
    """Slow background estimator for 24x32 To frames."""

    def __init__(self,
                 percentile: float = V1_BG_PERCENTILE,
                 ema_alpha: float = V1_BG_EMA_ALPHA):
        self.percentile = float(percentile)
        self.ema_alpha = float(ema_alpha)
        self.bg_ema = None

    def update(self, temp2d: np.ndarray, roi_mask: np.ndarray | None = None) -> float:
        """Return updated bg_ema."""
        if roi_mask is not None and V1_BG_EXCLUDE_ROI:
            vals = temp2d[~roi_mask]
            if vals.size < V1_BG_MIN_PIXELS:
                vals = temp2d.reshape(-1)
        else:
            vals = temp2d.reshape(-1)

        bg = float(np.percentile(vals.astype(np.float32), self.percentile))
        if self.bg_ema is None:
            self.bg_ema = bg
        else:
            a = self.ema_alpha
            self.bg_ema = (1.0 - a) * float(self.bg_ema) + a * bg
        return float(self.bg_ema)


def det_to_roi_mask(temp_shape_hw, det_xyxy, scale: int) -> np.ndarray | None:
    """Convert detection box in display pixels to a boolean mask in thermal grid."""
    if det_xyxy is None:
        return None
    x1, y1, x2, y2, _ = det_xyxy
    H, W = temp_shape_hw
    tx1 = int(np.clip(x1 // scale, 0, W - 1))
    tx2 = int(np.clip(x2 // scale, 0, W - 1))
    ty1 = int(np.clip(y1 // scale, 0, H - 1))
    ty2 = int(np.clip(y2 // scale, 0, H - 1))
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    mask = np.zeros((H, W), dtype=bool)
    mask[ty1:ty2 + 1, tx1:tx2 + 1] = True
    return mask


# =========================
# PyTorch detector
# =========================
def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_model(num_classes: int):
    # weights=None because we will load our checkpoint state_dict.
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes
    )
    return model


def load_detector(model_path: Path, device: str):
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path.resolve()}")

    model = build_model(NUM_CLASSES)
    ckpt = torch.load(model_path, map_location=device)
    if "model" not in ckpt:
        raise RuntimeError("Checkpoint missing key 'model'. Did you save the correct format?")
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def detect_best(model, gray_u8: np.ndarray, device: str, conf_th: float):
    """
    Input: gray_u8 HxW (uint8)
    Output: (x1,y1,x2,y2,score) or None
    """
    img = Image.fromarray(gray_u8).convert("RGB")
    x = F.to_tensor(img).to(device)

    out = model([x])[0]
    if out is None or len(out.get("boxes", [])) == 0:
        return None

    scores = out["scores"].detach().float().cpu().numpy()
    boxes = out["boxes"].detach().float().cpu().numpy()

    i = int(scores.argmax())
    s = float(scores[i])
    if s < conf_th:
        return None

    x1, y1, x2, y2 = boxes[i].tolist()
    return int(x1), int(y1), int(x2), int(y2), s


# =========================
# Main
# =========================
def main():
    device = get_device()
    print(f"[INFO] torch={torch.__version__}")
    print(f"[INFO] cuda_available={torch.cuda.is_available()}")
    print(f"[INFO] device={device}")
    if device == "cuda":
        print(f"[INFO] gpu_0={torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    detector = load_detector(MODEL_PATH, device)
    print(f"[MODEL] loaded: {MODEL_PATH.resolve()}")

    # Runtime knobs (no globals)
    conf_th = float(CONF_TH_INIT)
    detect_every = int(DETECT_EVERY_INIT)

    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.2)
    time.sleep(0.3)
    ser.reset_input_buffer()
    ser.write(b"R")

    ee_ready = False
    frame_idx = 0
    last_det = None

    bgtrk = BgTrackerV1()

    blow_on = False
    blow_until = 0.0

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    try:
        while True:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break

            # ---- packet sync ----
            if ser.read(1) != b"\xAA":
                continue
            if ser.read(1) != b"\x55":
                continue

            header = read_exact(ser, 5)
            if not header:
                continue
            pkg_type, seq, sub, length = struct.unpack("<BBBH", header)
            payload = read_exact(ser, length)
            if not payload:
                continue

            # EEPROM/calibration
            if pkg_type == 0x10:
                words = unpack_u16(payload)
                if len(words) == 832:
                    mlx.setup(words)
                    ee_ready = True
                continue

            # Frame packet
            if pkg_type != 0x01:
                continue

            if not ee_ready:
                if seq % 20 == 0:
                    ser.write(b"R")
                continue

            words = unpack_u16(payload)
            if len(words) != 834:
                continue

            to_flat, ta = mlx.get_to(words, emissivity=EMISSIVITY)
            temp = np.array(to_flat, dtype=np.float32).reshape(24, 32)
            if FLIP_LR:
                temp = np.fliplr(temp)

            # --- background (EMA, optionally excluding previous ROI) ---
            roi_mask_prev = det_to_roi_mask((24, 32), last_det, SCALE)
            bg = bgtrk.update(temp, roi_mask_prev)

            gray24 = temp_to_gray(temp, bg)
            gray = cv2.resize(gray24, (32 * SCALE, 24 * SCALE), interpolation=cv2.INTER_CUBIC)

            # ---- detect ----
            frame_idx += 1
            if detect_every <= 1 or (frame_idx % detect_every) == 0:
                last_det = detect_best(detector, gray, device, conf_th)

            # ---- decide red/blue via score + ΔT (relative to bg) ----
            state = "NONE"
            deltaT = 0.0
            if last_det is not None:
                x1, y1, x2, y2, s = last_det
                tracked = (s >= V1_SCORE_TRACK_TH)

                # Compute ΔT inside current ROI
                roi_mask = det_to_roi_mask((24, 32), last_det, SCALE)
                if roi_mask is not None:
                    roi_vals = temp[roi_mask]
                    if roi_vals.size > 0:
                        deltaT = float(np.max(roi_vals) - bg)

                # Hysteresis + hold
                now = time.time()
                if blow_on:
                    if (deltaT < V1_DELTA_T_OFF) and (now >= blow_until) or (s < V1_SCORE_BLOW_TH):
                        blow_on = False
                else:
                    if tracked and (s >= V1_SCORE_BLOW_TH) and (deltaT >= V1_DELTA_T_ON):
                        blow_on = True
                        blow_until = now + float(V1_BLOW_HOLD_SEC)

                if tracked:
                    state = "RED" if blow_on else "BLUE"

            # ---- draw ----
            vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            if last_det is not None:
                x1, y1, x2, y2, s = last_det
                if state == "RED":
                    color = (0, 0, 255)
                elif state == "BLUE":
                    color = (255, 0, 0)
                else:
                    color = (200, 200, 200)

                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    vis,
                    f"{state} s={s:.2f} dT={deltaT:.1f}C bg={bg:.1f}",
                    (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            cv2.putText(vis, f"device={device}  conf>={conf_th:.2f}  everyN={detect_every}",
                        (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(vis, "Keys: Q/ESC quit | +/- conf | 1..9 everyN",
                        (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(WIN, vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key in (ord("+"), ord("=")):
                conf_th = min(0.95, conf_th + 0.05)
                print(f"[INFO] conf_th={conf_th:.2f}")
            elif key in (ord("-"), ord("_")):
                conf_th = max(0.05, conf_th - 0.05)
                print(f"[INFO] conf_th={conf_th:.2f}")
            elif key in [ord(str(i)) for i in range(1, 10)]:
                detect_every = int(chr(key))
                print(f"[INFO] detect_every={detect_every}")

    finally:
        ser.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
