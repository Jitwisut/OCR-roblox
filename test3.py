import cv2
import numpy as np
import mss
import pytesseract
import time
import sys

# ------------- CONFIG -------------
MONITOR_INDEX = 2
ROI = {"x": 100, "y": 100, "w": 600, "h": 200}
MOVE_STEP = 10
SIZE_STEP = 10
PREVIEW_SIZE = (960, 540)

SCALE = 2.5                 # ขยายภาพช่วย OCR
MIN_PURPLE_AREA = 250       # พื้นที่สีม่วงขั้นต่ำของกล่อง (ตัด noise)
BEEP_COOLDOWN_S = 0.7
SHOW_MASK = True            # กด M สลับได้
# ----------------------------------

# (ถ้าจำเป็น) ชี้ทางไปยัง tesseract.exe บน Windows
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

def purple_mask(bgr):
    """
    คืนค่า mask ของสีม่วงในสเปก HSV
    ปรับช่วงได้ตามเกม/จอของคุณ
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # ม่วงโทนสว่างอิ่มสี (ลองสองช่วง hue ครอบคลุมม่วงปกติ)
    lower1 = np.array([125,  80,  80], dtype=np.uint8)
    upper1 = np.array([160, 255, 255], dtype=np.uint8)
    mask1 = cv2.inRange(hsv, lower1, upper1)

    # รวมหลายช่วง (ถ้าจอหรือเกมปรับโทน)
    return mask1

def preprocess_char(img_bgr):
    """
    เตรียมภาพสำหรับ OCR ตัวอักษรเดี่ยว (J/j)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    up   = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    up   = cv2.GaussianBlur(up, (3,3), 0)
    _, th = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # auto polarity: พยายามให้ได้ตัวอักษรดำบนพื้นขาว
    inv = cv2.bitwise_not(th)
    out = th if th.mean() > inv.mean() else inv
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8), iterations=1)
    return out

def has_leading_j(img_bgr):
    """
    OCR เฉพาะตัวแรก (J/j) ภายในภาพที่ส่งมา
    คืนค่า (is_j, text_read)
    """
    bin_img = preprocess_char(img_bgr)

    # ลองหลาย PSM ที่เหมาะกับตัวเดี่ยว
    for psm in (8, 10, 13):
        cfg = f'--oem 1 --psm {psm} -c tessedit_char_whitelist=Jj --dpi 200'
        try:
            s = pytesseract.image_to_string(bin_img, lang="eng", config=cfg).strip()
        except Exception:
            s = ""
        if s:
            if s[0].lower() == 'j':
                return True, s
    return False, ""

# ------------- MAIN -------------
with mss.mss() as sct:
    mon = sct.monitors[MONITOR_INDEX]
    last_beep = 0.0

    while True:
        frame = cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
        H, W = frame.shape[:2]

        ROI = clamp_roi(ROI, W, H)
        x, y, w, h = ROI["x"], ROI["y"], ROI["w"], ROI["h"]
        roi_bgr = frame[y:y+h, x:x+w].copy()

        # 1) หาสีม่วงใน ROI
        mask = purple_mask(roi_bgr)
        # ทำความสะอาด mask
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8), iterations=2)

        # 2) หา contour ของกล่องม่วง
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        found_jurassic = False
        best_box = None

        for cnt in contours:
            x0, y0, w0, h0 = cv2.boundingRect(cnt)
            area = w0 * h0
            if area < MIN_PURPLE_AREA:
                continue

            # ออปชัน: คัดเฉพาะบริเวณ "เหนือกึ่งกลาง ROI" (หัวไข่) จะกัน false positive ข้าง ๆ ได้
            # if y0 > h * 0.6:  # เอาคอมเมนต์ออกถ้าต้องการเน้นส่วนหัวจริง ๆ
            #     continue

            # 3) ครอปกล่องม่วงไปดู “ตัวแรกเป็น J/j ไหม”
            crop = roi_bgr[y0:y0+h0, x0:x0+w0]
            is_j, s = has_leading_j(crop)
            if is_j:
                found_jurassic = True
                best_box = (x0, y0, w0, h0)
                # เลือกกล่องแรกที่เจอ หรือจะเลือกกล่องที่ใหญ่สุดก็ได้
                # break
        # ถ้าอยากเลือกกล่องใหญ่สุดที่เป็น J:
        # if not best_box:
        #     # (ตัวอย่างการเลือก max area ในบรรดากล่องที่ผ่าน has_leading_j)

        # 4) วาดผลลัพธ์
        if found_jurassic and best_box is not None:
            bx, by, bw, bh = best_box
            cv2.rectangle(roi_bgr, (bx, by), (bx+bw, by+bh), (0, 255, 0), 2)
            cv2.putText(roi_bgr, "Jurassic!", (bx, max(14, by-6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

            frame[y:y+h, x:x+w] = roi_bgr
            cv2.putText(frame, "*** Jurassic (Purple + J) ***", (x, max(20, y-10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
            # เสียง
            now = time.time()
            if now - last_beep >= BEEP_COOLDOWN_S:
                beep()
                last_beep = now
            print("[FOUND] Jurassic Egg (purple head + leading 'J')")
            # กรอบ ROI เขียว
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 3)
        else:
            frame[y:y+h, x:x+w] = roi_bgr
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,0,255), 2)

        # HUD
        cv2.putText(frame, f"ROI x={x} y={y} w={w} h={h} | SCALE={SCALE} | MIN_PURPLE_AREA={MIN_PURPLE_AREA}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255,255,255), 2)

        # Preview
        preview = cv2.resize(frame, PREVIEW_SIZE)
        cv2.imshow("Jurassic Detector (Purple + J)", preview)

        # Optional: ดู mask ช่วยจูนสี
        if SHOW_MASK:
            mask_vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            mask_vis = cv2.resize(mask_vis, (int(PREVIEW_SIZE[0]*0.4), int(PREVIEW_SIZE[1]*0.4)))
            cv2.imshow("Purple Mask (roi)", mask_vis)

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
        elif key in (ord('m'), ord('M')):
            SHOW_MASK = not SHOW_MASK
            print(f"SHOW_MASK: {SHOW_MASK}")

cv2.destroyAllWindows()
