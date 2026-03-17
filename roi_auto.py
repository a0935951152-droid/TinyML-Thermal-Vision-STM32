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

WIN = "ROI (TRACK + AUTO SAVE) - MLX90640"

# Dataset output
ROOT = os.path.join("dataset", "roi", "all")
OUT_IMG = os.path.join(ROOT, "images")
OUT_LAB = os.path.join(ROOT, "labels")
OUT_PX  = os.path.join(ROOT, "roi_px")  # optional debug (pixel bbox)


CLASS_ID = 0
SAVE_EVERY_SEC = 1.0


def ensure_dirs():
    os.makedirs(OUT_IMG, exist_ok=True)
    os.makedirs(OUT_LAB, exist_ok=True)
    os.makedirs(OUT_PX, exist_ok=True)


def read_exact(ser, n):
    b = ser.read(n)
    return b if len(b) == n else None


def unpack_u16(payload):
    n = len(payload) // 2
    return list(struct.unpack("<" + "H" * n, payload))


def temp_to_gray(temp2d: np.ndarray):
    """Return uint8 gray 24x32 with human band enhanced + edges."""
    bg = float(np.median(temp2d))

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
    band2 = cv2.morphologyEx(band2, cv2.MORPH_OPEN, k, iterations=1)
    edges = cv2.Canny(band2, 60, 120)
    g2[edges > 0] = 255

    return g2


def make_tracker():
    """CSRT -> KCF -> MOSSE, compatible with cv2.legacy."""
    try:
        if hasattr(cv2, "TrackerCSRT_create"):
            return cv2.TrackerCSRT_create()
        if hasattr(cv2, "TrackerKCF_create"):
            return cv2.TrackerKCF_create()
        if hasattr(cv2, "TrackerMOSSE_create"):
            return cv2.TrackerMOSSE_create()
    except Exception:
        pass

    try:
        if hasattr(cv2, "legacy"):
            if hasattr(cv2.legacy, "TrackerCSRT_create"):
                return cv2.legacy.TrackerCSRT_create()
            if hasattr(cv2.legacy, "TrackerKCF_create"):
                return cv2.legacy.TrackerKCF_create()
            if hasattr(cv2.legacy, "TrackerMOSSE_create"):
                return cv2.legacy.TrackerMOSSE_create()
    except Exception:
        pass

    raise RuntimeError("No supported OpenCV tracker found (CSRT/KCF/MOSSE).")


def yolo_line_from_box_xywh(x, y, w, h, img_w, img_h, cls=0):
    cx = (x + w / 2.0) / img_w
    cy = (y + h / 2.0) / img_h
    ww = w / img_w
    hh = h / img_h
    cx = max(0.0, min(1.0, cx))
    cy = max(0.0, min(1.0, cy))
    ww = max(0.0, min(1.0, ww))
    hh = max(0.0, min(1.0, hh))
    return f"{cls} {cx:.6f} {cy:.6f} {ww:.6f} {hh:.6f}"


def next_index(folder, prefix="img_", ext=".png"):
    # safe enough for your use; if you want faster later we can keep a counter
    return len([f for f in os.listdir(folder) if f.startswith(prefix) and f.endswith(ext)])


def main():
    ensure_dirs()

    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.2)
    time.sleep(0.3)
    ser.reset_input_buffer()

    ee_ready = False
    ser.write(b"R")

    tracker = None
    tracking = False
    bbox = None

    last_save = 0.0  # monotonic seconds

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    while True:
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

        gray = temp_to_gray(temp)
        show_gray = cv2.resize(gray, (32 * SCALE, 24 * SCALE), interpolation=cv2.INTER_CUBIC)
        show_bgr = cv2.cvtColor(show_gray, cv2.COLOR_GRAY2BGR)

        # Update tracker
        if tracking and tracker is not None:
            ok, new_box = tracker.update(show_bgr)
            if ok:
                x, y, w, h = [int(v) for v in new_box]
                bbox = (x, y, w, h)
            else:
                tracking = False
                tracker = None
                bbox = None
                print("[TRACK] lost. Press S to re-select ROI.")

        # Auto-save every second (only when tracking has a bbox)
        now_m = time.monotonic()
        if bbox is not None and (now_m - last_save) >= SAVE_EVERY_SEC:
            last_save = now_m

            x, y, w, h = bbox
            H, W = show_gray.shape[:2]

            idx = next_index(OUT_IMG)
            name = f"img_{idx:06d}.png"
            img_path = os.path.join(OUT_IMG, name)
            lab_path = os.path.join(OUT_LAB, name.replace(".png", ".txt"))
            px_path  = os.path.join(OUT_PX,  name.replace(".png", ".txt"))

            # Save raw image (no bbox drawn)
            cv2.imwrite(img_path, show_gray)

            # YOLO label (normalized)
            line = yolo_line_from_box_xywh(x, y, w, h, W, H, cls=CLASS_ID)
            with open(lab_path, "w", encoding="utf-8") as f:
                f.write(line + "\n")

            # Debug pixel bbox
            with open(px_path, "w", encoding="utf-8") as f:
                f.write(f"{x} {y} {w} {h}\n")

            print(f"[AUTO] {img_path} + {lab_path}")

        # Draw bbox on preview only
        if bbox is not None:
            x, y, w, h = bbox
            cv2.rectangle(show_bgr, (x, y), (x + w, y + h), (255, 255, 255), 2)

        cv2.putText(show_bgr, "Keys: S=select ROI(track+autosave)  C=clear  Q/ESC=quit",
                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(WIN, show_bgr)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            break

        if key == ord("c"):
            tracking = False
            tracker = None
            bbox = None
            print("[TRACK] cleared.")

        if key == ord("s"):
            frame = show_bgr.copy()
            roi = cv2.selectROI(WIN, frame, fromCenter=False, showCrosshair=True)
            x, y, w, h = [int(v) for v in roi]
            if w > 0 and h > 0:
                try:
                    tracker = make_tracker()
                    tracker.init(frame, (x, y, w, h))
                    tracking = True
                    bbox = (x, y, w, h)
                    last_save = 0.0  # so it saves immediately next loop
                    print(f"[TRACK] init bbox={bbox} (auto-save every {SAVE_EVERY_SEC}s)")
                except Exception as e:
                    tracking = False
                    tracker = None
                    bbox = None
                    print(f"[ERROR] tracker init failed: {e}")

    ser.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
