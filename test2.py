import cv2
import numpy as np
import mss
import pytesseract
import time
import sys
from collections import deque
import difflib

# ---------------- CONFIG ----------------
MONITOR_INDEX = 2
ROI = {"x": 100, "y": 100, "w": 600, "h": 200}  # กรอบเริ่มต้น
MOVE_STEP = 10
SIZE_STEP = 10
PREVIEW_SIZE = (960, 540)

LANG = "eng"            # ถ้าเป็นภาษาไทย -> "tha" หรือ "eng+tha"
PSM_LIST = [6, 11, 13, 7, 8]  # ลองหลายโหมด: block, sparse, raw line, single line, single word
MIN_CONF = 50           # ลดลงเล็กน้อยเพื่อให้ติดง่ายขึ้น (เดิม 70)
SCALE = 2.5             # ขยายภาพช่วย OCR
BEEP_COOLDOWN_S = 0.7

TARGETS = ["Jurassic","Golden"]
FUZZY_THRESHOLD = 0.68  # 0..1 ยิ่งต่ำยิ่ง “หยวน” (เดิม 0.72–0.8) -> ปรับให้จับง่ายขึ้น
TEMPORAL_WINDOW_S = 0.8 # โหวตข้อความที่พบในช่วงเวลาสั้นๆ
TEMPORAL_MIN_HITS = 2   # ต้องเจออย่างน้อยกี่ครั้งในหน้าต่างเวลาเพื่อยืนยัน

# ตัวกรองเฟรมเบลอ: ค่าความคมขั้นต่ำ (ปรับ 60–120 ตามจริง)
SHARPNESS_THR = 80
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

# ---------- TEXT MATCHING (ฟัซซี่ + partial) ----------
def _norm_text(s: str) -> str:
    """
    normalize เล็กน้อยกัน OCR เพี้ยน เช่น I/l/1, 0/O, c/e
    """
    t = (s or "").strip().lower()
    t = t.replace("1", "l").replace("|", "l").replace("!", "l")
    t = t.replace("0", "o")
    return t

def fuzzy_hit(txt: str, targets, threshold=FUZZY_THRESHOLD):
    """
    กลไกจับแบบหยวน ๆ:
    - ตรงตัว (substring)
    - difflib ratio >= threshold
    - partial match (>= 70% ของ target)
    """
    t = _norm_text(txt)
    if not t:
        return False
    for target in targets:
        tg = _norm_text(target)
        if tg in t:
            return True
        if difflib.SequenceMatcher(None, t, tg).ratio() >= threshold:
            return True
        # partial: 70% ของ target
        if len(tg) >= 6:
            need = int(len(tg) * 0.7)
            for i in range(0, len(tg) - need + 1):
                if tg[i:i+need] in t:
                    return True
    return False

# ---------- PREPROCESS (คม/คอนทราสต์/โพลาริตี้อัตโนมัติ) ----------
def unsharp(img, k=0.7, sigma=3):
    blur = cv2.GaussianBlur(img, (0,0), sigma)
    return cv2.addWeighted(img, 1+k, blur, -k, 0)

def preprocess_for_ocr(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    up   = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    up   = unsharp(up, 0.7, 3)  # ทำให้ขอบคมขึ้น
    up   = cv2.GaussianBlur(up, (3,3), 0)
    # OTSU
    _, th = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # โพลาริตี้อัตโนมัติ: เลือกพื้นหลังสว่างกว่า
    th_inv = cv2.bitwise_not(th)
    out = th if th.mean() > th_inv.mean() else th_inv
    # ปิดรูรั่วตัวอักษร
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8), iterations=1)
    return out

# ---------- ช่วยวัดความคม ----------
def is_sharp(img_bgr, thr=SHARPNESS_THR):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(g, cv2.CV_64F).var() > thr

# ---------- OCR wrappers ----------
def ocr_data(img_bin, psm, lang=LANG):
    config = f'--oem 1 --psm {psm} --dpi 200'
    try:
        return pytesseract.image_to_data(img_bin, lang=lang, config=config,
                                         output_type=pytesseract.Output.DICT)
    except Exception:
        return None

# ---------- Temporal voting ----------
recent_hits = deque()  # เก็บ (time, text_lower)

def register_hit(text):
    now = time.time()
    recent_hits.append((now, _norm_text(text)))
    # ล้างของเก่า
    while recent_hits and now - recent_hits[0][0] > TEMPORAL_WINDOW_S:
        recent_hits.popleft()

def enough_votes(targets):
    """
    ถ้าในช่วง TEMPORAL_WINDOW_S มีคำที่ฟัซซี่เข้าข่าย >= TEMPORAL_MIN_HITS ให้ถือว่า 'เจอแล้ว'
    """
    cnt = 0
    for _, s in recent_hits:
        if fuzzy_hit(s, targets):
            cnt += 1
    return cnt >= TEMPORAL_MIN_HITS

# ---------------- MAIN ----------------
with mss.mss() as sct:
    mon = sct.monitors[MONITOR_INDEX]
    last_beep = 0.0

    while True:
        # จับภาพทั้งจอ
        frame = cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
        H, W = frame.shape[:2]

        # กันกรอบและตัด ROI
        ROI = clamp_roi(ROI, W, H)
        x, y, w, h = ROI["x"], ROI["y"], ROI["w"], ROI["h"]
        roi_bgr = frame[y:y+h, x:x+w].copy()

        # ข้ามเฟรมที่เบลอมาก ๆ เพื่อไม่เสียเวลา OCR
        if not is_sharp(roi_bgr, SHARPNESS_THR):
            # วาดกรอบแดงปกติ
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            preview = cv2.resize(frame, PREVIEW_SIZE)
            cv2.imshow("OCR Detector (ROI + WASD + OCR)", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == 27: break
            elif key in (ord('w'), ord('W')): ROI["y"] -= MOVE_STEP
            elif key in (ord('s'), ord('S')): ROI["y"] += MOVE_STEP
            elif key in (ord('a'), ord('A')): ROI["x"] -= MOVE_STEP
            elif key in (ord('d'), ord('D')): ROI["x"] += MOVE_STEP
            elif key in (ord('q'), ord('Q')): ROI["w"] += SIZE_STEP; ROI["h"] += SIZE_STEP
            elif key in (ord('e'), ord('E')): ROI["w"] = max(20, ROI["w"] - SIZE_STEP); ROI["h"] = max(20, ROI["h"] - SIZE_STEP)
            continue

        # เตรียมภาพสำหรับ OCR
        ocr_img = preprocess_for_ocr(roi_bgr)

        # ลอง OCR หลาย PSM จนกว่าจะเจอ
        found_any = False
        matched_boxes = []  # (word, conf, (sx,sy,sw,sh))

        for psm in PSM_LIST:
            data = ocr_data(ocr_img, psm, LANG)
            if not data or "text" not in data:
                continue

            for i in range(len(data["text"])):
                raw_txt = data["text"][i]
                if raw_txt is None:
                    continue
                txt = raw_txt.strip()
                try:
                    conf = int(float(data["conf"][i]))
                except (ValueError, TypeError):
                    conf = -1
                if conf < MIN_CONF or txt == "":
                    continue

                # เจอคำที่คล้าย target ไหม (ฟัซซี่)
                if fuzzy_hit(txt, TARGETS, FUZZY_THRESHOLD):
                    # scale กลับ เพราะ OCR image ถูกขยาย SCALE เท่า
                    xw, yw, ww, hh = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
                    sx, sy, sw, sh = int(xw / SCALE), int(yw / SCALE), int(ww / SCALE), int(hh / SCALE)
                    matched_boxes.append((txt, conf, (sx, sy, sw, sh)))
                    register_hit(txt)

            if matched_boxes:
                found_any = True
                break  # ไม่ต้องลอง PSM ต่อถ้าเจอแล้ว

        # วาดผลลัพธ์
        if found_any:
            # ถ้าผ่านโหวต (กันพลาดระหว่างกวาดเร็ว)
            if enough_votes(TARGETS):
                for (txt, conf, (sx, sy, sw, sh)) in matched_boxes:
                    cv2.rectangle(roi_bgr, (sx, sy), (sx+sw, sy+sh), (0, 255, 0), 2)
                    cv2.putText(roi_bgr, f"{txt} ({conf})", (sx, max(14, sy-6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

                # วาง ROI กลับ + ข้อความ + เสียง
                frame[y:y+h, x:x+w] = roi_bgr
                cv2.putText(frame, "TARGET FOUND! (Jurassic)", (x, max(20, y-10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)

                now = time.time()
                if now - last_beep >= BEEP_COOLDOWN_S:
                    beep()
                    last_beep = now

                for txt, conf, _ in matched_boxes:
                    print(f"[FOUND] '{txt}' conf={conf}")
                # กรอบ ROI เขียว
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
            else:
                # ยังไม่ผ่านเกณฑ์โหวต → วาดเหลืองเป็น hint
                for (txt, conf, (sx, sy, sw, sh)) in matched_boxes:
                    cv2.rectangle(roi_bgr, (sx, sy), (sx+sw, sy+sh), (0, 255, 255), 2)
                frame[y:y+h, x:x+w] = roi_bgr
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)
                cv2.putText(frame, "maybe Jurassic... (warming up)", (x, max(20, y-10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
        else:
            # ไม่เจออะไร
            frame[y:y+h, x:x+w] = roi_bgr
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)

        # HUD
        hud = f"ROI x={x} y={y} w={w} h={h} | MIN_CONF={MIN_CONF} | PSMs={PSM_LIST} | LANG={LANG} | FUZZY={FUZZY_THRESHOLD}"
        cv2.putText(frame, hud, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 2)

        # แสดงผล
        preview = cv2.resize(frame, PREVIEW_SIZE)
        cv2.imshow("OCR Detector (ROI + WASD + OCR)", preview)

        # ควบคุมกรอบด้วยคีย์
        key = cv2.waitKey(1) & 0xFF
        if key == 27:                 # ESC
            break
        elif key in (ord('w'), ord('W')):
            ROI["y"] -= MOVE_STEP
        elif key in (ord('s'), ord('S')):
            ROI["y"] += MOVE_STEP
        elif key in (ord('a'), ord('A')):
            ROI["x"] -= MOVE_STEP
        elif key in (ord('d'), ord('D')):
            ROI["x"] += MOVE_STEP
        elif key in (ord('q'), ord('Q')):  # ขยาย
            ROI["w"] += SIZE_STEP
            ROI["h"] += SIZE_STEP
        elif key in (ord('e'), ord('E')):  # ย่อ
            ROI["w"] = max(20, ROI["w"] - SIZE_STEP)
            ROI["h"] = max(20, ROI["h"] - SIZE_STEP)

cv2.destroyAllWindows()
