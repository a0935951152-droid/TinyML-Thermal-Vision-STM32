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

WIN = "ROI (TRACK ONLY) - MLX90640"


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
    """
    Robust tracker creation across OpenCV builds.
    Preference: CSRT -> KCF -> MOSSE
    """
    # Try modern API first
    try:
        if hasattr(cv2, "TrackerCSRT_create"):
            return cv2.TrackerCSRT_create()
        if hasattr(cv2, "TrackerKCF_create"):
            return cv2.TrackerKCF_create()
        if hasattr(cv2, "TrackerMOSSE_create"):
            return cv2.TrackerMOSSE_create()
    except Exception:
        pass

    # Try legacy namespace (common on OpenCV 4.x)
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


def main():
    ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0.2)
    time.sleep(0.3)
    ser.reset_input_buffer()

    ee_ready = False
    ser.write(b"R")

    tracker = None
    tracking = False
    bbox = None  # (x,y,w,h) in show coordinates

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)

    while True:
        # window closed => exit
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

        # Draw bbox
        if bbox is not None:
            x, y, w, h = bbox
            cv2.rectangle(show_bgr, (x, y), (x + w, y + h), (255, 255, 255), 2)

        # Simple HUD text (no stacking canvas)
        cv2.putText(show_bgr, "Keys: S=select ROI(track)  C=clear  Q/ESC=quit",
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
            # Use a frozen frame for selectROI to avoid “卡死感”
            frame = show_bgr.copy()
            roi = cv2.selectROI(WIN, frame, fromCenter=False, showCrosshair=True)
            x, y, w, h = [int(v) for v in roi]
            if w > 0 and h > 0:
                try:
                    tracker = make_tracker()
                    tracker.init(frame, (x, y, w, h))
                    tracking = True
                    bbox = (x, y, w, h)
                    print(f"[TRACK] init bbox={bbox}")
                except Exception as e:
                    tracking = False
                    tracker = None
                    bbox = None
                    print(f"[ERROR] tracker init failed: {e}")

    ser.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
