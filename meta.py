import cv2
import numpy as np
import mss
import pytesseract
import time
import sys
import os

# ===================== TESSERACT SETUP (Windows) =====================
def _ensure_tesseract_path():
    """พยายามชี้ path ของ tesseract.exe อัตโนมัติบน Windows"""
    if sys.platform.startswith("win"):
        candidates = [
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        ]
        for p in candidates:
            if os.path.isfile(p):
                pytesseract.pytesseract.tesseract_cmd = p
                return True
        return False
    return True

_HAS_TESS = _ensure_tesseract_path()
try:
    _ = pytesseract.get_tesseract_version()
except Exception as e:
    print("[WARN] Tesseract-OCR ไม่พร้อมใช้งาน:", e)

# =========================== CONFIG ===========================
MONITOR_INDEX = 2
ROI = {"x": 100, "y": 100, "w": 600, "h": 200}
MOVE_STEP = 10
SIZE_STEP = 10
PREVIEW_SIZE = (960, 540)

LANG = "eng"
PSM  = 6                # ใช้โหมด block of text → ยืดหยุ่นกว่า single word
MIN_CONF = 50
SCALE = 2.5             # factor ขยายภาพ
BEEP_COOLDOWN_S = 0.7

PROCESSING_MODE = 0     # 0: OTSU, 1: Adaptive, 2: CLAHE
SHOW_OCR_VIEW = True
HEADER_ONLY = True
HEADER_RATIO = 0.30

MOTION_SKIP = True
DIFF_THRESHOLD = 2.0

# ========================= UTILITIES =========================
def beep():
    try:
        if sys.platform.startswith("win"):
            import winsound
            winsound.Beep(1000, 180)
        else:
            print("\a", end="")
    except Exception:
        pass

def clamp_roi(roi, W, H):
    roi["x"] = max(0, min(roi["x"], W - 1))
    roi["y"] = max(0, min(roi["y"], H - 1))
    roi["w"] = max(20, min(roi["w"], W - roi["x"]))
    roi["h"] = max(20, min(roi["h"], H - roi["y"]))
    return roi

def contains_jurassic(s: str) -> bool:
    return "jurassic" in (s or "").lower()

# ===================== PREPROCESS & OCR =====================
def preprocess_for_ocr(img_bgr, mode=0, force_invert=None):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if mode == 0:
        up = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
        up = cv2.GaussianBlur(up, (3, 3), 0)
        _, th = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif mode == 1:
        up = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
        th = cv2.adaptiveThreshold(up, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    else:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        up = cv2.resize(enhanced, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
        up = cv2.GaussianBlur(up, (3, 3), 0)
        _, th = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # โพลาริตี้อัตโนมัติ
    th_inv = cv2.bitwise_not(th)
    th_use = th if th.mean() > th_inv.mean() else th_inv

    th_use = cv2.morphologyEx(th_use, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    return th_use

def try_ocr(img_bin, base_psm):
    for psm in (base_psm, 7, 8):
        config = f'--oem 1 --psm {psm} --dpi 200'
        try:
            s = pytesseract.image_to_string(img_bin, lang=LANG, config=config).strip()
        except Exception:
            s = ""
        if s:
            return [("string", s, 90, psm, True)]

    for psm in (base_psm, 7, 8):
        config = f'--oem 1 --psm {psm} --dpi 200'
        try:
            d = pytesseract.image_to_data(img_bin, lang=LANG, config=config,
                                          output_type=pytesseract.Output.DICT)
        except Exception:
            d = None
        if d and "text" in d:
            rows = []
            for i in range(len(d["text"])):
                txt = (d["text"][i] or "").strip()
                try:
                    conf = int(float(d["conf"][i]))
                except Exception:
                    conf = -1
                if txt and conf >= MIN_CONF and len(txt) >= 2:
                    rows.append(("data", txt, conf, psm, True,
                                 d["left"][i], d["top"][i], d["width"][i], d["height"][i]))
            if rows:
                return rows
    return []

# ============================ MAIN ============================
mode_names = ["OTSU", "Adaptive", "CLAHE"]

with mss.mss() as sct:
    mon = sct.monitors[MONITOR_INDEX]
    last_beep = 0.0
    frame_count = 0
    prev_gray_small = None

    if not _HAS_TESS:
        print("[HINT] ติดตั้ง Tesseract-OCR และ/หรือแก้ path ให้ถูกต้องก่อนใช้งาน OCR บน Windows")

    while True:
        frame_count += 1
        frame = cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
        H, W = frame.shape[:2]

        ROI = clamp_roi(ROI, W, H)
        x, y, w, h = ROI["x"], ROI["y"], ROI["w"], ROI["h"]
        roi_bgr = frame[y:y+h, x:x+w].copy()

        if HEADER_ONLY:
            h_cut = max(20, int(h * HEADER_RATIO))
            ocr_src_bgr = roi_bgr[0:h_cut, :]
        else:
            ocr_src_bgr = roi_bgr

        mean_absdiff = 0.0
        do_ocr = True
        if MOTION_SKIP:
            gray_small = cv2.resize(cv2.cvtColor(ocr_src_bgr, cv2.COLOR_BGR2GRAY), (120, 60))
            if prev_gray_small is not None:
                mean_absdiff = cv2.absdiff(gray_small, prev_gray_small).mean()
            prev_gray_small = gray_small.copy()
            if mean_absdiff < DIFF_THRESHOLD:
                do_ocr = False

        found_any = False

        if do_ocr:
            ocr_img = preprocess_for_ocr(ocr_src_bgr, PROCESSING_MODE)
            try:
                rows = try_ocr(ocr_img, PSM)
            except Exception as e:
                rows = []
                if frame_count % 60 == 0:
                    print("[OCR ERROR]", e)

            if rows:
                for r in rows:
                    if r[0] == "string" and contains_jurassic(r[1]):
                        print(f"[FOUND] เจอไข่แล้ว! -> '{r[1]}'")
                        found_any = True
                        break
                    elif r[0] == "data" and contains_jurassic(r[1]):
                        lx, ly, lw, lh = r[5], r[6], r[7], r[8]
                        sx, sy, sw, sh = int(lx/SCALE), int(ly/SCALE), int(lw/SCALE), int(lh/SCALE)
                        cv2.rectangle(roi_bgr, (sx, sy), (sx+sw, sy+sh), (0, 255, 0), 2)
                        cv2.putText(roi_bgr, r[1], (sx, max(14, sy-6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                        print(f"[FOUND] เจอไข่แล้ว! -> '{r[1]}' conf={r[2]}")
                        found_any = True
                        break

        frame[y:y+h, x:x+w] = roi_bgr
        border_color = (0, 255, 0) if found_any else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), border_color, 3 if found_any else 2)

        if found_any:
            cv2.putText(frame, "*** เจอไข่แล้ว! Jurassic ***", (x, max(20, y-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            now = time.time()
            if now - last_beep >= BEEP_COOLDOWN_S:
                beep()
                last_beep = now

        preview = cv2.resize(frame, PREVIEW_SIZE)
        cv2.imshow("Fast OCR - Jurassic Detector", preview)

        if SHOW_OCR_VIEW and do_ocr and 'ocr_img' in locals():
            cv2.imshow("OCR view", ocr_img)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key in (ord('w'), ord('W')): ROI["y"] -= MOVE_STEP
        elif key in (ord('s'), ord('S')): ROI["y"] += MOVE_STEP
        elif key in (ord('a'), ord('A')): ROI["x"] -= MOVE_STEP
        elif key in (ord('d'), ord('D')): ROI["x"] += MOVE_STEP
        elif key in (ord('q'), ord('Q')): ROI["w"] += SIZE_STEP; ROI["h"] += SIZE_STEP
        elif key in (ord('e'), ord('E')): ROI["w"] = max(20, ROI["w"] - SIZE_STEP); ROI["h"] = max(20, ROI["h"] - SIZE_STEP)
        elif key >= ord('1') and key <= ord('3'):
            PROCESSING_MODE = key - ord('1')
            print(f"Processing mode: {mode_names[PROCESSING_MODE]}")
        elif key in (ord('r'), ord('R')):
            PSM = {6:7, 7:8, 8:6}[PSM]
            print(f"PSM mode: {PSM}")
        elif key in (ord('t'), ord('T')):
            MIN_CONF = max(30, MIN_CONF - 10)
            print(f"MIN_CONF: {MIN_CONF}")
        elif key in (ord('y'), ord('Y')):
            MIN_CONF = min(90, MIN_CONF + 10)
            print(f"MIN_CONF: {MIN_CONF}")
        elif key in (ord('o'), ord('O')):
            SHOW_OCR_VIEW = not SHOW_OCR_VIEW
            print(f"OCR view: {SHOW_OCR_VIEW}")
        elif key in (ord('h'), ord('H')):
            HEADER_ONLY = not HEADER_ONLY
            print(f"Header-only: {HEADER_ONLY}")

cv2.destroyAllWindows()
