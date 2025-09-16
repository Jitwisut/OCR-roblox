import cv2
import numpy as np
import mss
import os

# ------------- CONFIG -------------
TEMPLATE_PATH = "uni.png"     # เปลี่ยนเป็นไฟล์รูปไข่ของคุณ
MONITOR_INDEX = 2              # จอหลักใช้ 1 (มีหลายจอค่อยเปลี่ยน)
THRESH = 0.80                  # ค่าเหมือนขั้นต่ำ (กด +/- ปรับได้ระหว่างรัน)
SCALES = [1.0, 0.9, 1.1, 0.8]  # ลองหลายสเกลเบื้องต้น
ROI = {"x": 100, "y": 100, "w": 600, "h": 400}  # กรอบตรวจจับเริ่มต้น
MOVE_STEP = 8                  # ระยะเลื่อนเมื่อกด WASD (พิกเซล)
SIZE_STEP = 10                 # ระยะขยาย/ย่อเมื่อกด Q/E (พิกเซล)
PREVIEW_SIZE = (960, 540)      # ปรับขนาดหน้าต่างแสดงผล (กันภาพซ้อน)
# ----------------------------------

# โหลด template
template_bgr = cv2.imread(TEMPLATE_PATH, cv2.IMREAD_COLOR)
if template_bgr is None:
    raise FileNotFoundError(f"ไม่พบไฟล์: {os.path.abspath(TEMPLATE_PATH)}")

template_gray0 = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
th0, tw0 = template_gray0.shape[:2]

def clamp_roi(roi, W, H):
    """บีบค่า ROI ไม่ให้ออกนอกหน้าจอ"""
    roi["x"] = max(0, min(roi["x"], W - 1))
    roi["y"] = max(0, min(roi["y"], H - 1))
    roi["w"] = max(20, min(roi["w"], W - roi["x"]))
    roi["h"] = max(20, min(roi["h"], H - roi["y"]))
    return roi

with mss.mss() as sct:
    monitor = sct.monitors[MONITOR_INDEX]
    print(f"[INFO] Monitor {MONITOR_INDEX} = {monitor['width']}x{monitor['height']}")
    print(f"[INFO] Template size = {tw0}x{th0}")

    while True:
        # จับภาพทั้งจอ และเตรียม gray
        img = np.array(sct.grab(monitor))
        frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        H, W  = gray.shape[:2]

        # กันกรอบไม่ให้ออกขอบ
        ROI = clamp_roi(ROI, W, H)
        x, y, w, h = ROI["x"], ROI["y"], ROI["w"], ROI["h"]

        roi_gray = gray[y:y+h, x:x+w]
        roi_bgr  = frame[y:y+h, x:x+w].copy()

        best_score = -1.0
        best_box   = None

        # ลองหลายสเกลของ template
        for s in SCALES:
            tw, th = int(tw0 * s), int(th0 * s)
            if tw < 8 or th < 8 or tw > roi_gray.shape[1] or th > roi_gray.shape[0]:
                continue
            templ = cv2.resize(template_gray0, (tw, th), interpolation=cv2.INTER_AREA)

            res = cv2.matchTemplate(roi_gray, templ, cv2.TM_CCOEFF_NORMED)
            _, maxVal, _, maxLoc = cv2.minMaxLoc(res)

            if maxVal > best_score:
                best_score = maxVal
                best_box = (maxLoc[0], maxLoc[1], tw, th)  # พิกัดภายใน ROI

        found = False
        if best_box and best_score >= THRESH:
            bx, by, bw, bh = map(int, best_box)
            cv2.rectangle(roi_bgr, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
            found = True

        # วาง ROI ที่อัปเดตกลับไปในเฟรมหลัก + วาดกรอบ ROI แดง
        frame[y:y+h, x:x+w] = roi_bgr
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)

        # โชว์สถานะ
        cv2.putText(frame, f"THRESH={THRESH:.2f}  MAX={best_score:.3f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,200,255), 2)
        cv2.putText(frame, f"ROI x={x} y={y} w={w} h={h}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        if found:
            cv2.putText(frame, "FOUND!", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

        # แสดงผล (ย่อป้องกันภาพซ้อน)
        preview = cv2.resize(frame, PREVIEW_SIZE)
        cv2.imshow("Roblox Egg Detector (ROI + WASD)", preview)

        # อ่านปุ่มกด
        key = cv2.waitKey(1) & 0xFF
        if key == 27:                     # ESC = ออก
            break
        elif key in (ord('w'), ord('W')): # ขึ้น
            ROI["y"] -= MOVE_STEP
        elif key in (ord('s'), ord('S')): # ลง
            ROI["y"] += MOVE_STEP
        elif key in (ord('a'), ord('A')): # ซ้าย
            ROI["x"] -= MOVE_STEP
        elif key in (ord('d'), ord('D')): # ขวา
            ROI["x"] += MOVE_STEP
        elif key in (ord('q'), ord('Q')): # ขยายกรอบ (สมส่วน)
            ROI["w"] += SIZE_STEP
            ROI["h"] += SIZE_STEP
        elif key in (ord('e'), ord('E')): # ย่อกรอบ (สมส่วน)
            ROI["w"] -= SIZE_STEP
            ROI["h"] -= SIZE_STEP
        elif key == ord('+'):             # เพิ่ม threshold
            THRESH = min(0.99, THRESH + 0.02)
        elif key == ord('-'):             # ลด threshold
            THRESH = max(0.10, THRESH - 0.02)

cv2.destroyAllWindows()
