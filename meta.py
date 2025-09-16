import cv2
import numpy as np
import mss
import pytesseract
import time
import sys
import os
import difflib

# ====== TESSERACT SETUP (Windows) ======
# ระบุ path อัตโนมัติเท่าที่เจอบ่อย ถ้าไม่พบจะข้าม (แต่จะแจ้งเตือน)
def _ensure_tesseract_path():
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
    return True  # mac/linux ส่วนใหญ่มีใน PATH อยู่แล้ว

_has_tess = _ensure_tesseract_path()
try:
    _ = pytesseract.get_tesseract_version()
except Exception as e:
    print("[WARN] ไม่พบ Tesseract-OCR ในเครื่อง/PATH:", e)

# ---------------- CONFIG ----------------
MONITOR_INDEX = 2
ROI = {"x": 100, "y": 100, "w": 600, "h": 200}
MOVE_STEP = 10
SIZE_STEP = 10
PREVIEW_SIZE = (960, 540)

LANG = "eng"
PSM  = 8          # เริ่มด้วย single word
MIN_CONF = 50
TARGETS = ["jurassic"]  # ใช้ lower
FUZZY_THRESHOLD = 0.72  # สัดส่วนความคล้ายขั้นต่ำ (0..1)
BEEP_COOLDOWN_S = 0.7

PROCESSING_MODE = 0   # 0: OTSU, 1: Adaptive, 2: CLAHE
SHOW_OCR_VIEW = True  # เปิดหน้าต่าง OCR preview (ช่วยดีบัก)
# ---------------------------------------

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

def preprocess_for_ocr(img_bgr, mode=0, try_invert=False):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if mode == 0:
        up = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        up = cv2.GaussianBlur(up, (3,3), 0)
        _, th = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif mode == 1:
        up = cv2.resize(gray, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        th = cv2.adaptiveThreshold(up, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 11, 2)
    else:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        up = cv2.resize(enhanced, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        up = cv2.GaussianBlur(up, (3,3), 0)
        _, th = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if try_invert:
        # บาง UI เป็นตัวอักษรขาวบนพื้นทึบ, invert จะช่วยมาก
        th = cv2.bitwise_not(th)
    # เติมความคมเล็กน้อย (dilate/erode) ให้ตัวอักษรชัดขึ้น
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8), iterations=1)
    return th

def fuzzy_hit(txt: str, targets, threshold=FUZZY_THRESHOLD):
    t = txt.lower().strip()
    if not t:
        return False
    for target in targets:
        if target in t:
            return True
        # fuzzy
        ratio = difflib.SequenceMatcher(None, t, target).ratio()
        if ratio >= threshold:
            return True
        # partial check
        if len(t) >= 4 and len(target) >= 6:
            min_len = int(len(target) * 0.7)
            for i in range(len(target) - min_len + 1):
                substr = target[i:i+min_len]
                if substr in t:
                    return True
    return False

def try_ocr(img_bin, base_psm):
    """ลอง OCR แบบเร็ว: image_to_string ก่อน, แล้วค่อย image_to_data เฉพาะกรณีจำเป็น"""
    # ลอง 2 แบบ: ปกติ และ invert อัตโนมัติ ถ้าผลเป็นค่าว่าง
    for inv in (False, True):
        proc = img_bin if not inv else cv2.bitwise_not(img_bin)

        # 1) เร็วสุด: string
        for psm in (base_psm, 7, 6):  # ลองสลับ PSM เล็กน้อย
            config = f'--oem 1 --psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
            try:
                s = pytesseract.image_to_string(proc, lang=LANG, config=config).strip()
            except Exception as e:
                s = ""
            if s:
                return [("string", s, 90, proc, psm, inv)]

        # 2) ค่อยใช้ data เพื่อได้ bbox + conf
        for psm in (base_psm, 7, 6):
            config = f'--oem 1 --psm {psm} -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
            try:
                d = pytesseract.image_to_data(proc, lang=LANG, config=config, output_type=pytesseract.Output.DICT)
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
                        rows.append(("data", txt, conf, proc, psm, inv,
                                     d["left"][i], d["top"][i], d["width"][i], d["height"][i]))
                if rows:
                    return rows  # คืนรายการ match ได้ใช้ bbox ต่อ
    return []

mode_names = ["OTSU", "Adaptive", "CLAHE"]

with mss.mss() as sct:
    mon = sct.monitors[MONITOR_INDEX]
    last_beep = 0.0
    frame_count = 0

    if not _has_tess:
        print("[HINT] ติดตั้ง Tesseract-OCR และ/หรือแก้ path ให้ถูกต้องก่อนใช้งาน OCR บน Windows")

    while True:
        frame_count += 1

        # จับภาพทั้งจอ
        frame = cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
        H, W = frame.shape[:2]
        ROI = clamp_roi(ROI, W, H)
        x, y, w, h = ROI["x"], ROI["y"], ROI["w"], ROI["h"]
        roi_bgr = frame[y:y+h, x:x+w].copy()

        # เตรียมภาพ
        # ลอง both: ไม่ invert ที่ preprocess แล้ว invert ภายหลังใน try_ocr อีกชั้น
        ocr_img = preprocess_for_ocr(roi_bgr, PROCESSING_MODE, try_invert=False)

        found_any = False
        matched_texts = []  # (txt, conf, bbox or None)
        rows = []
        try:
            rows = try_ocr(ocr_img, PSM)
        except Exception as e:
            rows = []
            # พิมพ์แจ้งเพื่อ debug
            if frame_count % 60 == 0:
                print("[OCR ERROR]", e)

        # วาด bbox/ข้อความ และตรวจ match
        box_drawn = False
        if rows:
            # รวมข้อความแบบ string case
            combined_string = []
            for r in rows:
                if r[0] == "string":
                    _, s, conf, proc, psm_used, inv_used = r
                    combined_string.append(s)
            # ถ้ามี string อย่างเดียว ลอง match จากข้อความรวมนั้นก่อน (เร็ว)
            for s in combined_string:
                if s:
                    # debug print ทุกๆ 15 เฟรม
                    if frame_count % 15 == 0:
                        print(f"[OCR] '{s}' (psm mixed)")
                    if fuzzy_hit(s, TARGETS):
                        found_any = True
                        matched_texts.append((s, 100, None))
                        break

            # ถ้ายังไม่เจอ ใช้ผลจาก image_to_data ที่มี bbox
            if not found_any:
                for r in rows:
                    if r[0] != "data":
                        continue
                    _, txt, conf, proc, psm_used, inv_used, lx, ly, lw, lh = r
                    if frame_count % 30 == 0:
                        print(f"[OCR-WORD] '{txt}' conf={conf} psm={psm_used} inv={inv_used}")
                    if fuzzy_hit(txt, TARGETS):
                        found_any = True
                        matched_texts.append((txt, conf, (lx, ly, lw, lh, inv_used)))
                        # วาดกล่อง (scale กลับเพราะขยาย 2.5x)
                        sx, sy, sw, sh = int(lx/2.5), int(ly/2.5), int(lw/2.5), int(lh/2.5)
                        cv2.rectangle(roi_bgr, (sx, sy), (sx+sw, sy+sh), (0,255,0), 2)
                        cv2.putText(roi_bgr, txt, (sx, max(12, sy-6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
                        box_drawn = True

        # ใส่ ROI กลับ + วาดกรอบ ROI
        frame[y:y+h, x:x+w] = roi_bgr
        border_color = (0, 255, 0) if found_any else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), border_color, 3 if found_any else 2)

        # HUD
        cv2.putText(frame, f"ROI: {w}x{h} | Mode: {mode_names[PROCESSING_MODE]} | PSM: {PSM} | MIN_CONF: {MIN_CONF}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
        cv2.putText(frame, "WASD=move, QE=resize, 1-3=mode, R=PSM 6/7/8, T/Y=conf, O=OCR view, ESC=quit",
                    (10, H-15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

        if found_any:
            cv2.putText(frame, "*** JURASSIC FOUND! ***", (x, max(20, y-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            now = time.time()
            if now - last_beep >= BEEP_COOLDOWN_S:
                beep()
                last_beep = now
            for txt, conf, _ in matched_texts:
                print(f"[FOUND] '{txt}' conf~{conf}%")

        # Preview
        preview = cv2.resize(frame, PREVIEW_SIZE)
        cv2.imshow("Fast OCR - Jurassic Detector", preview)

        if SHOW_OCR_VIEW:
            # แสดงภาพหลัง preprocess เพื่อช่วยจูน
            # หมายเหตุ: ถ้าแสดงแล้วกระตุกมาก ปิดด้วยปุ่ม O
            cv2.imshow("OCR view", ocr_img)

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
            if not SHOW_OCR_VIEW:
                try: cv2.destroyWindow("OCR view")
                except: pass

cv2.destroyAllWindows()
