import cv2
import numpy as np
import mss
import pytesseract
import time
import sys

# ---------------- CONFIG ----------------
MONITOR_INDEX = 2
ROI = {"x": 100, "y": 100, "w": 600, "h": 200}  # กรอบเริ่มต้น
MOVE_STEP = 10
SIZE_STEP = 10
PREVIEW_SIZE = (960, 540)

LANG = "eng"   # ถ้าเป็นภาษาไทย -> "tha" หรือ "eng+tha"
PSM  = 6       # 6 = block of text, 7 = single line, 11 = sparse text
MIN_CONF = 70  # ความมั่นใจขั้นต่ำ
TARGETS = ["Jurassic","Unicorn"]  # คำที่ต้องการจับ
BEEP_COOLDOWN_S = 0.7
# ---------------------------------------

# ถ้าตั้ง PATH ของ tesseract แล้ว ไม่ต้องชี้ path
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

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

def preprocess_for_ocr(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    up   = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    up   = cv2.GaussianBlur(up, (3,3), 0)
    _, th = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th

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

        # เตรียมภาพสำหรับ OCR
        ocr_img = preprocess_for_ocr(roi_bgr)

        config = f'--oem 3 --psm {PSM}'

        # ใช้ image_to_data เพื่อได้ bounding boxes + confidence
        data = pytesseract.image_to_data(
            ocr_img, lang=LANG, config=config,
            output_type=pytesseract.Output.DICT
        )

        found_any = False
        matched_words = []

        for i in range(len(data["text"])):
            txt = data["text"][i].strip()
            try:
                conf = int(data["conf"][i])
            except (ValueError, TypeError):
                conf = -1

            if conf < MIN_CONF or txt == "":
                continue

            # พิกัดกล่อง (scale กลับ เพราะ OCR image ถูกขยาย 2x)
            xw, yw, ww, hh = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            sx, sy, sw, sh = xw/2.0, yw/2.0, ww/2.0, hh/2.0

            cv2.rectangle(roi_bgr, (int(sx), int(sy)), (int(sx+sw), int(sy+sh)), (0, 255, 255), 2)
            cv2.putText(roi_bgr, f"{txt} ({conf})", (int(sx), int(sy) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

            # ตรวจว่าเจอคำเป้าหมายไหม
            if any(target in txt.lower() for target in [t.lower() for t in TARGETS]):
                found_any = True
                matched_words.append((txt, conf))

        # วาง ROI กลับไปบนเฟรมใหญ่ + วาดกรอบ ROI
        frame[y:y+h, x:x+w] = roi_bgr
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)

        cv2.putText(frame, f"ROI x={x} y={y} w={w} h={h} | MIN_CONF={MIN_CONF} | PSM={PSM} | LANG={LANG}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 2)

        if found_any:
            cv2.putText(frame, "TARGET TEXT FOUND!", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 0), 2)
            now = time.time()
            if now - last_beep >= BEEP_COOLDOWN_S:
                beep()
                last_beep = now

            for txt, conf in matched_words:
                print(f"[FOUND] '{txt}' conf={conf}")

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
