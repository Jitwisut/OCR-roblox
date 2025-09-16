import cv2
import numpy as np
import mss
import pytesseract
import time
import sys
import os
import difflib
import csv
from datetime import datetime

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
ROI = {"x": 100, "y": 100, "w": 600, "h": 200}   # เริ่มต้น
MOVE_STEP = 10
SIZE_STEP = 10
PREVIEW_SIZE = (960, 540)

LANG = "eng"
PSM  = 8                # เริ่มด้วย single word
MIN_CONF = 50
TARGETS = ["jurassic"]  # เติมได้หลายคำ เช่น ["jurassic", "unicorn", "legendary"]
FUZZY_THRESHOLD = 0.72  # 0..1 ยิ่งสูงยิ่งเข้มงวด
BEEP_COOLDOWN_S = 0.7

PROCESSING_MODE = 0     # 0: OTSU, 1: Adaptive, 2: CLAHE
SHOW_OCR_VIEW = True
HEADER_ONLY = True      # อ่านเฉพาะส่วนหัวของ ROI เพื่อตัดตัวเลข/สัญลักษณ์ด้านล่าง
HEADER_RATIO = 0.30     # สัดส่วนส่วนหัว (0..1) ของ ROI เมื่อ HEADER_ONLY=True

# ประหยัดแรงเครื่อง: ข้าม OCR ถ้า ROI ไม่เปลี่ยน (absdiff mean ต่ำกว่าเกณฑ์)
MOTION_SKIP = True
DIFF_THRESHOLD = 2.0    # ยิ่งต่ำยิ่งเข้มงวด

# Logging
ENABLE_LOG = True
LOG_FILE = "ocr_hits_log.csv"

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

def ensure_log_header(path):
    if not os.path.isfile(path):
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "word", "confidence", "psm", "invert", "mode",
                        "roi_x", "roi_y", "roi_w", "roi_h", "header_only", "mean_absdiff"])

def write_log(path, row):
    try:
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(row)
    except Exception as e:
        # ไม่ล้มโปรแกรมถ้าเขียน log ไม่ได้
        if int(time.time()) % 10 == 0:
            print("[LOG WARN]", e)

# ===================== PREPROCESS & MATCH =====================
def preprocess_for_ocr(img_bgr, mode=0, force_invert=True):
    """
    แปลงเป็นขาวดำ → ขยาย → threshold → (optional) invert → ปิดรูรั่วเล็ก ๆ
    ส่งกลับเป็นภาพ "ตัวอักษรดำ พื้นขาว" เพื่อให้ tesseract อ่านถนัด
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if mode == 0:
        up = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        up = cv2.GaussianBlur(up, (3, 3), 0)
        _, th = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif mode == 1:
        up = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        th = cv2.adaptiveThreshold(up, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    else:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        up = cv2.resize(enhanced, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        up = cv2.GaussianBlur(up, (3, 3), 0)
        _, th = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if force_invert:
        th = cv2.bitwise_not(th)

    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    return th

def fuzzy_hit(txt: str, targets, threshold=FUZZY_THRESHOLD):
    t = (txt or "").lower().strip()
    if not t:
        return False
    for target in targets:
        target = target.lower()
        if target in t:
            return True
        if difflib.SequenceMatcher(None, t, target).ratio() >= threshold:
            return True
        # partial 70%
        if len(t) >= 4 and len(target) >= 6:
            min_len = int(len(target) * 0.7)
            for i in range(len(target) - min_len + 1):
                if target[i:i+min_len] in t:
                    return True
    return False

def try_ocr(img_bin, base_psm):
    """
    image_to_string → (ถ้าไม่เจอ) image_to_data
    ลอง PSM ทีละแบบ (8,7,6) แบบประหยัดแรง
    """
    # 1) เร็วสุด: string
    for psm in (base_psm, 7, 6):
        config = f'--oem 1 --psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz --dpi 200'
        try:
            s = pytesseract.image_to_string(img_bin, lang=LANG, config=config).strip()
        except Exception:
            s = ""
        if s:
            return [("string", s, 90, psm, True)]  # True = เราส่งมาหลัง invert แล้ว

    # 2) ลอง data เพื่อได้ bbox + conf
    for psm in (base_psm, 7, 6):
        config = f'--oem 1 --psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz --dpi 200'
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
                    conf = int(d["conf"][i])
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

if ENABLE_LOG:
    ensure_log_header(LOG_FILE)

with mss.mss() as sct:
    mon = sct.monitors[MONITOR_INDEX]
    last_beep = 0.0
    frame_count = 0
    prev_gray_small = None  # สำหรับ motion skip

    if not _HAS_TESS:
        print("[HINT] ติดตั้ง Tesseract-OCR และ/หรือแก้ path ให้ถูกต้องก่อนใช้งาน OCR บน Windows")

    while True:
        frame_count += 1

        # จับภาพทั้งจอ
        frame = cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
        H, W = frame.shape[:2]

        # ROI
        ROI = clamp_roi(ROI, W, H)
        x, y, w, h = ROI["x"], ROI["y"], ROI["w"], ROI["h"]
        roi_bgr = frame[y:y+h, x:x+w].copy()

        # เลือกส่วนที่จะ OCR (เฉพาะส่วนหัวถ้าเปิด HEADER_ONLY)
        if HEADER_ONLY:
            h_cut = max(20, int(h * HEADER_RATIO))
            ocr_src_bgr = roi_bgr[0:h_cut, :]
        else:
            ocr_src_bgr = roi_bgr

        # Motion skip: ลดภาระถ้าภาพนิ่ง
        mean_absdiff = 0.0
        if MOTION_SKIP:
            gray_small = cv2.resize(cv2.cvtColor(ocr_src_bgr, cv2.COLOR_BGR2GRAY), (120, 60))
            if prev_gray_small is not None:
                mean_absdiff = cv2.absdiff(gray_small, prev_gray_small).mean()
            prev_gray_small = gray_small.copy()

        do_ocr = True
        if MOTION_SKIP and prev_gray_small is not None and mean_absdiff < DIFF_THRESHOLD:
            do_ocr = False

        found_any = False
        matched_texts = []  # (txt, conf, bbox or None, psm)
        rows = []

        if do_ocr:
            # Preprocess ให้เป็น "ดำบนขาว"
            ocr_img = preprocess_for_ocr(ocr_src_bgr, PROCESSING_MODE, force_invert=True)

            try:
                rows = try_ocr(ocr_img, PSM)
            except Exception as e:
                rows = []
                if frame_count % 60 == 0:
                    print("[OCR ERROR]", e)
        else:
            ocr_img = None  # ไม่ใช้

        # ตรวจ match + วาด bbox ถ้ามี
        if rows:
            # รวม text ในกรณี string (เร็ว)
            strings = [r[1] for r in rows if r[0] == "string" and r[1]]
            for s in strings:
                if frame_count % 20 == 0:
                    print(f"[OCR] '{s}'")
                if fuzzy_hit(s, TARGETS):
                    found_any = True
                    matched_texts.append((s, 100, None, rows[0][3]))  # psm จากผลแรก
                    break

            # ถ้ายังไม่เจอ ใช้ data ที่มี bbox
            if not found_any:
                for r in rows:
                    if r[0] != "data":
                        continue
                    _, txt, conf, psm_used, inv_used, lx, ly, lw, lh = r
                    if frame_count % 30 == 0:
                        print(f"[OCR-WORD] '{txt}' conf={conf} psm={psm_used}")
                    if fuzzy_hit(txt, TARGETS):
                        found_any = True
                        matched_texts.append((txt, conf, (lx, ly, lw, lh), psm_used))
                        # วาดกรอบบน ROI ที่ใช้ OCR (อย่าลืมสเกลกลับ 2.5x และตำแหน่ง header)
                        sx, sy, sw, sh = int(lx/2.5), int(ly/2.5), int(lw/2.5), int(lh/2.5)
                        # map กลับเข้า roi_bgr:
                        draw_y_offset = 0 if not HEADER_ONLY else 0
                        cv2.rectangle(roi_bgr, (sx, sy+draw_y_offset),
                                      (sx+sw, sy+sh+draw_y_offset), (0, 255, 0), 2)
                        cv2.putText(roi_bgr, txt, (sx, max(14, sy-6)+draw_y_offset),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # วาง ROI กลับ + วาดกรอบ ROI
        frame[y:y+h, x:x+w] = roi_bgr
        border_color = (0, 255, 0) if found_any else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), border_color, 3 if found_any else 2)

        # HUD
        hud1 = f"ROI: {w}x{h} | Mode: {mode_names[PROCESSING_MODE]} | PSM: {PSM} | MIN_CONF: {MIN_CONF}"
        hud2 = "WASD=move  QE=resize  1-3=mode  R=PSM  T/Y=conf  O=ocrView  H=headerOnly  L=logging  ESC=quit"
        hud3 = f"HeaderOnly: {HEADER_ONLY} | Log: {ENABLE_LOG} | DiffMean: {mean_absdiff:.2f}"
        cv2.putText(frame, hud1, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        cv2.putText(frame, hud2, (10, H-28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)
        cv2.putText(frame, hud3, (10, H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

        if found_any:
            cv2.putText(frame, "*** TARGET FOUND! ***", (x, max(20, y-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            now = time.time()
            if now - last_beep >= BEEP_COOLDOWN_S:
                beep()
                last_beep = now

            for (txt, conf, bbox, psm_used) in matched_texts:
                print(f"[FOUND] '{txt}' conf~{conf}% (psm={psm_used})")
                if ENABLE_LOG:
                    write_log(LOG_FILE, [
                        datetime.now().isoformat(timespec="seconds"),
                        txt, conf, psm_used, True, mode_names[PROCESSING_MODE],
                        x, y, w, h, HEADER_ONLY, f"{mean_absdiff:.2f}"
                    ])

        # Preview
        preview = cv2.resize(frame, PREVIEW_SIZE)
        cv2.imshow("Fast OCR - Target Detector", preview)

        if SHOW_OCR_VIEW and do_ocr and ocr_img is not None:
            cv2.imshow("OCR view", ocr_img)
        elif not SHOW_OCR_VIEW:
            try: cv2.destroyWindow("OCR view")
            except: pass

        # Key controls
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        elif key in (ord('w'), ord('W')): ROI["y"] -= MOVE_STEP
        elif key in (ord('s'), ord('S')): ROI["y"] += MOVE_STEP
        elif key in (ord('a'), ord('A')): ROI["x"] -= MOVE_STEP
        elif key in (ord('d'), ord('D')): ROI["x"] += MOVE_STEP
        elif key in (ord('q'), ord('Q')):
            ROI["w"] += SIZE_STEP; ROI["h"] += SIZE_STEP
        elif key in (ord('e'), ord('E')):
            ROI["w"] = max(20, ROI["w"] - SIZE_STEP)
            ROI["h"] = max(20, ROI["h"] - SIZE_STEP)
        elif key >= ord('1') and key <= ord('3'):
            PROCESSING_MODE = key - ord('1')
            print(f"Processing mode: {mode_names[PROCESSING_MODE]}")
        elif key in (ord('r'), ord('R')):  # cycle PSM 6/7/8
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
        elif key in (ord('l'), ord('L')):
            ENABLE_LOG = not ENABLE_LOG
            print(f"Logging: {ENABLE_LOG}")

cv2.destroyAllWindows()
