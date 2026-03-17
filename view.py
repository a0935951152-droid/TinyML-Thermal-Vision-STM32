import os
import time
import struct
import serial
import numpy as np
import cv2
import mlx

# -----------------------
# Serial / sensor settings
# -----------------------
SERIAL_PORT = "COM3"
BAUD_RATE = 2000000
EMISSIVITY = 0.95

# -----------------------
# Visualization settings
# -----------------------
SCALE = 12
FLIP_LR = True

HUMAN_LO, HUMAN_HI = 34.0, 38.0
BG_DARKEN = 0.25

# V1 background-floating (keeps your temperature emphasis but stabilizes bg)
V1_BG_PERCENTILE = 50.0
V1_BG_EMA_ALPHA = 0.03
V1_BG_EXCLUDE_ROI = True
V1_BG_MIN_PIXELS = 80

WIN = "MLX90640 ROI Tracker"

# HUD bar
HUD_H = 64  # top black bar height (px)

# Dataset: store everything here, later split train/test yourself
ROOT = "dataset"
ALL_IMG = os.path.join(ROOT, "all", "images")
ALL_LAB = os.path.join(ROOT, "all", "labels")

CLASS_ID = 0  # single class id

def ensure_dirs():
    os.makedirs(ALL_IMG, exist_ok=True)
    os.makedirs(ALL_LAB, exist_ok=True)

def read_exact(ser, n):
    b = ser.read(n)
    return b if len(b) == n else None

def unpack_u16(payload):
    n = len(payload) // 2
    return list(struct.unpack("<" + "H"*n, payload))

def temp_to_gray(temp2d: np.ndarray, bg: float):
    """Return uint8 gray 24x32 with human band enhanced + edges.

    Note: bg is an external background reference (EMA), so contrast doesn't jump
    when the target ROI enters/leaves the scene.
    """

    lo = bg - 6.0
    hi = bg + 18.0
    x = (temp2d - lo) / (hi - lo)
    x = np.clip(x, 0.0, 1.0)
    gray = (x * 255.0).astype(np.uint8)

    # Darken background
    if BG_DARKEN < 1.0:
        gray = (gray.astype(np.float32) * (1.0 - BG_DARKEN)).astype(np.uint8)

    # Human band boost
    band = ((temp2d >= HUMAN_LO) & (temp2d <= HUMAN_HI)).astype(np.uint8) * 255
    center = (HUMAN_LO + HUMAN_HI) * 0.5
    dist = np.abs(temp2d - center)
    half = max(0.1, (HUMAN_HI - HUMAN_LO) * 0.5)
    boost = np.clip(1.0 - dist / half, 0.0, 1.0)
    boost = (boost * 140.0).astype(np.uint8)

    g2 = gray.astype(np.int16)
    g2 += (boost * (band > 0)).astype(np.int16)
    g2 = np.clip(g2, 0, 255).astype(np.uint8)

    # Stable edges from band
    k = np.ones((3, 3), np.uint8)
    band2 = cv2.morphologyEx(band, cv2.MORPH_CLOSE, k, iterations=1)
    band2 = cv2.morphologyEx(band2, cv2.MORPH_OPEN,  k, iterations=1)
    edges = cv2.Canny(band2, 60, 120)
    g2[edges > 0] = 255

    return g2


class BgTrackerV1:
    def __init__(self, percentile=V1_BG_PERCENTILE, ema_alpha=V1_BG_EMA_ALPHA):
        self.percentile = float(percentile)
        self.ema_alpha = float(ema_alpha)
        self.bg_ema = None

    def update(self, temp2d: np.ndarray, roi_mask: np.ndarray | None = None) -> float:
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


def roi_to_mask(temp_shape_hw, roi_xywh, scale: int) -> np.ndarray | None:
    if roi_xywh is None:
        return None
    x, y, w, h = roi_xywh
    H, W = temp_shape_hw
    tx1 = int(np.clip(x // scale, 0, W - 1))
    tx2 = int(np.clip((x + w) // scale, 0, W - 1))
    ty1 = int(np.clip(y // scale, 0, H - 1))
    ty2 = int(np.clip((y + h) // scale, 0, H - 1))
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    m = np.zeros((H, W), dtype=bool)
    m[ty1:ty2 + 1, tx1:tx2 + 1] = True
    return m

def yolo_line_from_box_xywh(x, y, w, h, img_w, img_h, cls=0):
    cx = (x + w/2.0) / img_w
    cy = (y + h/2.0) / img_h
    ww = w / img_w
    hh = h / img_h
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    ww = max(0.0, min(1.0, ww))
    hh = max(0.0, min(1.0, hh))
    return f"{cls} {cx:.6f} {cy:.6f} {ww:.6f} {hh:.6f}"

def next_index(folder, prefix="img_", ext=".png"):
    return len([f for f in os.listdir(folder) if f.startswith(prefix) and f.endswith(ext)])

def main():
    ensure_dirs()

    bgtrk = BgTrackerV1()

    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.2)
    time.sleep(0.3)
    ser.reset_input_buffer()

    ee_ready = False
    ser.write(b"R")

    last = time.time()
    fps = 0.0

    # current ROI (x,y,w,h) in show_bgr coordinates, or None
    current_roi = None

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    while True:
        # close window => exit
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            break

        # sync header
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

        if pkg_type == 0x10:
            words = unpack_u16(payload)
            if len(words) == 832:
                mlx.setup(words)
                ee_ready = True
            continue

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

        tmin = float(np.min(temp))
        tmax = float(np.max(temp))

        # Build ROI mask in thermal coords (optional) to avoid ROI biasing bg.
        roi_mask = None
        if current_roi is not None:
            x, y, w, h = current_roi
            tx1 = int(np.clip(x // SCALE, 0, 31))
            tx2 = int(np.clip((x + w) // SCALE, 0, 31))
            ty1 = int(np.clip(y // SCALE, 0, 23))
            ty2 = int(np.clip((y + h) // SCALE, 0, 23))
            if tx2 > tx1 and ty2 > ty1:
                roi_mask = np.zeros((24, 32), dtype=bool)
                roi_mask[ty1:ty2 + 1, tx1:tx2 + 1] = True

        bg = bgtrk.update(temp, roi_mask)
        gray = temp_to_gray(temp, bg)
        show_gray = cv2.resize(gray, (32 * SCALE, 24 * SCALE), interpolation=cv2.INTER_CUBIC)
        show_bgr = cv2.cvtColor(show_gray, cv2.COLOR_GRAY2BGR)

        # draw current ROI on display only (not saved to disk)
        if current_roi is not None:
            x, y, w, h = current_roi
            cv2.rectangle(show_bgr, (x, y), (x + w, y + h), (255, 255, 255), 2)

        # update FPS
        now = time.time()
        dt = now - last
        last = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt)

        # HUD
        hud = np.zeros((HUD_H, show_bgr.shape[1], 3), dtype=np.uint8)
        line1 = f"seq={seq} sub={sub} FPS~{fps:.1f}  Ta={ta:.1f}C  BG={bg:.1f}C  min={tmin:.1f} max={tmax:.1f}"
        line2 = "Keys: s=select ROI + save (image+label)   c=clear ROI   q=quit"

        max_chars1 = max(10, int(show_bgr.shape[1] / 12))
        if len(line1) > max_chars1:
            line1 = line1[:max_chars1 - 3] + "..."

        cv2.putText(hud, line1, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(hud, line2, (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1, cv2.LINE_AA)

        canvas = np.vstack([hud, show_bgr])
        cv2.imshow(WIN, canvas)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

        if key == ord("c"):
            current_roi = None

        if key == ord("s"):
            roi = cv2.selectROI(WIN, canvas, fromCenter=False, showCrosshair=True)
            x, y, w, h = [int(v) for v in roi]
            y = y - HUD_H
            if w > 0 and h > 0 and y >= 0:
                current_roi = (x, y, w, h)

                # save "raw" grayscale image (no bbox drawn)
                idx = next_index(ALL_IMG)
                name = f"img_{idx:06d}.png"
                img_path = os.path.join(ALL_IMG, name)
                lab_path = os.path.join(ALL_LAB, name.replace(".png", ".txt"))

                cv2.imwrite(img_path, show_gray)

                H, W = show_gray.shape[:2]
                line = yolo_line_from_box_xywh(x, y, w, h, W, H, cls=CLASS_ID)
                with open(lab_path, "w", encoding="utf-8") as f:
                    f.write(line + "\n")

                print(f"[SAVE] {img_path} + {lab_path}")

    ser.close()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
