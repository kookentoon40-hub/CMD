# ============================================================
# face_detect_3.py
# ระบบตรวจจับและจดจำใบหน้า 3 คน ด้วย Webcam
# Face Detection & Recognition for 3 Persons (OpenCV Only)
# ============================================================
# ใช้ OpenCV อย่างเดียว ไม่ต้องลง dlib
# วิธีใช้:
#   1. pip install opencv-contrib-python numpy
#   2. python face_detect_3.py
# ============================================================

import cv2
import numpy as np
import os
import json
import time
import sys
from collections import Counter

# Fix Windows terminal encoding
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

# === ค่าตั้งค่า ===
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
FACES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_data")
MODEL_FILE = os.path.join(FACES_DIR, "trained_model.yml")
LABELS_FILE = os.path.join(FACES_DIR, "labels.json")
SAMPLES_PER_PERSON = 30       # จำนวนภาพตอนลงทะเบียนต่อคน
MAX_PERSONS = 3               # จำนวนคนที่ต้องการจดจำ
CONFIDENCE_THRESHOLD = 65     # ค่ายิ่งต่ำ = เข้มงวดยิ่งขึ้น (LBPH: <50 ดีมาก, <80 ยอมรับได้)

# สีสำหรับแต่ละคน (BGR)
PERSON_COLORS = [
    (0, 255, 0),    # เขียว - คนที่ 1
    (255, 165, 0),  # ส้ม   - คนที่ 2
    (255, 0, 255),  # ม่วง  - คนที่ 3
]
COLOR_UNKNOWN = (0, 0, 255)   # แดง - ไม่รู้จัก
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)


def get_face_detector():
    """สร้าง face detector จาก Haar Cascade ที่มากับ OpenCV"""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        print("[ERROR] ไม่สามารถโหลด Haar Cascade ได้")
        sys.exit(1)
    return detector


def detect_faces(detector, gray_frame):
    """ตรวจจับใบหน้าทั้งหมดในเฟรม"""
    faces = detector.detectMultiScale(
        gray_frame,
        scaleFactor=1.2,
        minNeighbors=6,
        minSize=(80, 80),
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    return faces


def draw_label(frame, text, x, y, bg_color):
    """วาดข้อความพร้อมพื้นหลัง"""
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x, y - th - 10), (x + tw + 10, y), bg_color, cv2.FILLED)
    cv2.putText(frame, text, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_WHITE, 2)


# =======================================================
#                   REGISTRATION MODE
# =======================================================
def register_faces(camera, detector):
    """
    ลงทะเบียนใบหน้า 3 คน
    ถ่ายภาพ grayscale ของใบหน้า เก็บไว้ train model
    """
    os.makedirs(FACES_DIR, exist_ok=True)

    all_face_samples = []   # list of numpy arrays (gray face images)
    all_labels = []         # list of int labels (0, 1, 2)
    label_names = {}        # {0: "ชื่อคนที่1", 1: "ชื่อคนที่2", ...}

    for person_id in range(MAX_PERSONS):
        print(f"\n{'='*55}")
        print(f"  👤 ลงทะเบียนบุคคลที่ {person_id + 1}/{MAX_PERSONS}")
        print(f"{'='*55}")
        name = input(f"  กรุณาใส่ชื่อ (หรือกด Enter เพื่อใช้ 'Person_{person_id+1}'): ").strip()
        if not name:
            name = f"Person_{person_id + 1}"
        label_names[person_id] = name

        print(f"\n  📸 ให้ [{name}] ยืนหน้ากล้อง")
        print(f"     กด SPACE เพื่อเริ่มถ่ายอัตโนมัติ {SAMPLES_PER_PERSON} ภาพ")
        print(f"     หันหน้าหลายมุม (ซ้าย/ขวา/ก้ม/เงย) เพื่อเพิ่มความแม่นยำ")
        print(f"     กด Q เพื่อยกเลิก\n")

        # แสดง preview ก่อนเริ่มถ่าย
        waiting = True
        while waiting:
            ret, frame = camera.read()
            if not ret:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detect_faces(detector, gray)

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), PERSON_COLORS[person_id], 2)

            # Header bar
            cv2.rectangle(frame, (0, 0), (CAMERA_WIDTH, 45), (40, 40, 40), cv2.FILLED)
            cv2.putText(frame, f"Register: {name}  |  Press SPACE to start  |  Q = cancel",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_WHITE, 1)

            cv2.imshow("Face Registration", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                waiting = False
            elif key == ord('q'):
                print("  [!] ยกเลิกการลงทะเบียน")
                cv2.destroyAllWindows()
                return False

        # เริ่มถ่ายภาพอัตโนมัติ
        count = 0
        person_dir = os.path.join(FACES_DIR, name)
        os.makedirs(person_dir, exist_ok=True)

        while count < SAMPLES_PER_PERSON:
            ret, frame = camera.read()
            if not ret:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detect_faces(detector, gray)

            if len(faces) == 1:
                (x, y, w, h) = faces[0]
                face_roi = gray[y:y+h, x:x+w]
                face_resized = cv2.resize(face_roi, (200, 200))

                all_face_samples.append(face_resized)
                all_labels.append(person_id)
                count += 1

                # บันทึกภาพตัวอย่าง
                cv2.imwrite(os.path.join(person_dir, f"sample_{count:02d}.jpg"), face_resized)

                # แสดง progress
                cv2.rectangle(frame, (x, y), (x+w, y+h), PERSON_COLORS[person_id], 3)

                # Progress bar
                progress = count / SAMPLES_PER_PERSON
                bar_w = CAMERA_WIDTH - 40
                cv2.rectangle(frame, (20, CAMERA_HEIGHT - 40),
                              (20 + bar_w, CAMERA_HEIGHT - 15), (50, 50, 50), cv2.FILLED)
                cv2.rectangle(frame, (20, CAMERA_HEIGHT - 40),
                              (20 + int(bar_w * progress), CAMERA_HEIGHT - 15),
                              PERSON_COLORS[person_id], cv2.FILLED)

                print(f"    ✅ [{count}/{SAMPLES_PER_PERSON}]", end="\r")

            elif len(faces) == 0:
                cv2.putText(frame, "No face detected", (10, CAMERA_HEIGHT - 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_UNKNOWN, 2)
            else:
                cv2.putText(frame, "Multiple faces! Only 1 person please", (10, CAMERA_HEIGHT - 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_UNKNOWN, 2)

            # Header
            cv2.rectangle(frame, (0, 0), (CAMERA_WIDTH, 45), (40, 40, 40), cv2.FILLED)
            cv2.putText(frame, f"Capturing {name}: {count}/{SAMPLES_PER_PERSON}  |  Move your head slowly",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_WHITE, 1)

            cv2.imshow("Face Registration", frame)
            key = cv2.waitKey(100) & 0xFF  # 100ms delay ระหว่างภาพ
            if key == ord('q'):
                print("\n  [!] ยกเลิก")
                cv2.destroyAllWindows()
                return False

        print(f"\n  ✅ ลงทะเบียน [{name}] สำเร็จ! ({count} ภาพ)")

    # === Train LBPH Face Recognizer ===
    print(f"\n{'='*55}")
    print("  🧠 กำลัง Train โมเดลจดจำใบหน้า...")

    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=2,
        neighbors=8,
        grid_x=8,
        grid_y=8
    )
    recognizer.train(all_face_samples, np.array(all_labels))
    recognizer.write(MODEL_FILE)

    # บันทึก label mapping
    with open(LABELS_FILE, "w", encoding="utf-8") as f:
        json.dump(label_names, f, ensure_ascii=False, indent=2)

    print(f"  ✅ Train สำเร็จ! บันทึกโมเดลที่: {MODEL_FILE}")
    print(f"\n  📋 สรุปการลงทะเบียน:")
    print(f"  {'─'*40}")
    for pid, pname in label_names.items():
        print(f"  👤 ID {pid}: {pname}")
    print(f"  {'─'*40}")
    print(f"  รวม {len(all_face_samples)} ภาพ จาก {len(label_names)} คน")

    cv2.destroyAllWindows()
    return True


# =======================================================
#                   RECOGNITION MODE
# =======================================================
def recognize_faces(camera, detector):
    """
    จดจำใบหน้าแบบ Real-time
    แสดงชื่อ + ค่า confidence ของแต่ละใบหน้า
    """
    # โหลด model
    if not os.path.exists(MODEL_FILE) or not os.path.exists(LABELS_FILE):
        print("\n  ❌ ไม่พบโมเดล! กรุณาลงทะเบียนใบหน้าก่อน (เลือก 1)")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)

    with open(LABELS_FILE, "r", encoding="utf-8") as f:
        label_names = json.load(f)
    # json keys are strings, convert to int
    label_names = {int(k): v for k, v in label_names.items()}

    print(f"\n{'='*55}")
    print("  🎥 โหมดจดจำใบหน้า - Real-time Recognition")
    print(f"  👥 จดจำได้ {len(label_names)} คน: {', '.join(label_names.values())}")
    print(f"  Confidence Threshold: {CONFIDENCE_THRESHOLD}")
    print(f"{'='*55}")
    print("  กด Q เพื่อออก\n")

    # สถิติ
    stats = {name: {"detected": 0, "total_conf": 0} for name in label_names.values()}
    stats["Unknown"] = {"detected": 0}
    frame_count = 0
    fps_time = time.time()
    fps = 0

    # Switch state simulation (3 สวิตช์)
    switches = {
        "Switch 1 (Living Room)": False,
        "Switch 2 (Kitchen)": False,
        "Switch 3 (Bedroom)": False,
    }
    switch_keys = list(switches.keys())

    # Assign switches to persons
    person_switch_map = {}
    for i, (pid, pname) in enumerate(label_names.items()):
        if i < len(switch_keys):
            person_switch_map[pname] = switch_keys[i]

    # Detection history for voting (reduce false positives)
    history_size = 15
    detection_history = []

    while True:
        ret, frame = camera.read()
        if not ret:
            continue

        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Histogram equalization เพื่อปรับแสง
        gray = cv2.equalizeHist(gray)

        faces = detect_faces(detector, gray)
        current_detections = []

        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, (200, 200))

            # จดจำใบหน้า
            label, confidence = recognizer.predict(face_resized)
            # LBPH confidence = distance (ยิ่งต่ำยิ่งดี)
            # แปลงเป็น % (0=ไม่ตรงเลย, 100=ตรงมาก)
            confidence_pct = max(0, 100 - confidence)

            if confidence < CONFIDENCE_THRESHOLD and label in label_names:
                name = label_names[label]
                color = PERSON_COLORS[label % len(PERSON_COLORS)]
                display_text = f"{name} ({confidence_pct:.0f}%)"
                current_detections.append(name)
                stats[name]["detected"] += 1
                stats[name]["total_conf"] += confidence_pct
            else:
                name = "Unknown"
                color = COLOR_UNKNOWN
                display_text = f"Unknown ({confidence_pct:.0f}%)"
                current_detections.append("Unknown")
                stats["Unknown"]["detected"] += 1

            # วาดกรอบหนา + มุมเน้น
            thickness = 2
            corner_len = 20
            # กรอบหลัก
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, thickness)
            # มุมซ้ายบน
            cv2.line(frame, (x, y), (x + corner_len, y), color, 4)
            cv2.line(frame, (x, y), (x, y + corner_len), color, 4)
            # มุมขวาบน
            cv2.line(frame, (x+w, y), (x+w - corner_len, y), color, 4)
            cv2.line(frame, (x+w, y), (x+w, y + corner_len), color, 4)
            # มุมซ้ายล่าง
            cv2.line(frame, (x, y+h), (x + corner_len, y+h), color, 4)
            cv2.line(frame, (x, y+h), (x, y+h - corner_len), color, 4)
            # มุมขวาล่าง
            cv2.line(frame, (x+w, y+h), (x+w - corner_len, y+h), color, 4)
            cv2.line(frame, (x+w, y+h), (x+w, y+h - corner_len), color, 4)

            # Label ด้านบน
            draw_label(frame, display_text, x, y, color)

        # === Voting System เพื่อลด False Positive ===
        detection_history.append(current_detections)
        if len(detection_history) > history_size:
            detection_history.pop(0)

        # นับจำนวนครั้งที่ตรวจพบแต่ละคนใน history
        confirmed = set()
        # Counter imported at top
        all_names = [n for frame_det in detection_history for n in frame_det]
        counts = Counter(all_names)
        for person_name, cnt in counts.items():
            if person_name != "Unknown" and cnt >= history_size * 0.5:
                confirmed.add(person_name)
                # เปิดสวิตช์ของคนนั้น
                if person_name in person_switch_map:
                    switches[person_switch_map[person_name]] = True

        # ปิดสวิตช์ถ้าไม่เจอคนนั้นใน history
        for pname, sw_name in person_switch_map.items():
            if pname not in confirmed:
                switches[sw_name] = False

        # === Draw UI Overlay ===
        # Header bar
        cv2.rectangle(frame, (0, 0), (CAMERA_WIDTH, 50), (30, 30, 30), cv2.FILLED)
        cv2.putText(frame, "Face Detection & Switch Control", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"Detected: {len(faces)} face(s)", (10, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 255, 150), 1)

        # FPS
        current_time = time.time()
        elapsed = current_time - fps_time
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            frame_count = 0
            fps_time = current_time
        cv2.putText(frame, f"FPS: {fps:.0f}", (CAMERA_WIDTH - 100, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 255, 150), 1)

        # Switch status panel (ด้านขวา)
        panel_x = CAMERA_WIDTH - 240
        panel_y = 60
        cv2.rectangle(frame, (panel_x - 10, panel_y - 5),
                      (CAMERA_WIDTH - 5, panel_y + 30 + len(switches) * 30),
                      (30, 30, 30), cv2.FILLED)
        cv2.rectangle(frame, (panel_x - 10, panel_y - 5),
                      (CAMERA_WIDTH - 5, panel_y + 30 + len(switches) * 30),
                      (80, 80, 80), 1)
        cv2.putText(frame, "Switch Status", (panel_x, panel_y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1)

        for i, (sw_name, sw_state) in enumerate(switches.items()):
            sy = panel_y + 35 + i * 30
            indicator_color = (0, 255, 0) if sw_state else (0, 0, 180)
            state_text = "ON" if sw_state else "OFF"

            # วงกลม indicator
            cv2.circle(frame, (panel_x + 8, sy), 6, indicator_color, cv2.FILLED)
            cv2.putText(frame, f"{sw_name}: {state_text}",
                        (panel_x + 22, sy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_WHITE, 1)

        # Confirmed persons panel (ด้านล่าง)
        bottom_y = CAMERA_HEIGHT - 40
        cv2.rectangle(frame, (0, bottom_y - 5), (CAMERA_WIDTH, CAMERA_HEIGHT), (30, 30, 30), cv2.FILLED)
        if confirmed:
            conf_text = "Confirmed: " + ", ".join(confirmed)
            cv2.putText(frame, conf_text, (10, bottom_y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 200), 1)
        else:
            cv2.putText(frame, "No confirmed person  |  Q=Quit  1/2/3=Toggle switch",
                        (10, bottom_y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

        cv2.imshow("Face Recognition - Switch Control", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1'):
            switches[switch_keys[0]] = not switches[switch_keys[0]]
            print(f"  ⚡ {switch_keys[0]}: {'ON' if switches[switch_keys[0]] else 'OFF'}")
        elif key == ord('2'):
            switches[switch_keys[1]] = not switches[switch_keys[1]]
            print(f"  ⚡ {switch_keys[1]}: {'ON' if switches[switch_keys[1]] else 'OFF'}")
        elif key == ord('3'):
            switches[switch_keys[2]] = not switches[switch_keys[2]]
            print(f"  ⚡ {switch_keys[2]}: {'ON' if switches[switch_keys[2]] else 'OFF'}")

    # แสดงสถิติ
    print(f"\n{'='*55}")
    print("  📊 สถิติการตรวจจับ:")
    print(f"  {'─'*40}")
    for name, s in stats.items():
        if s["detected"] > 0:
            avg_conf = s.get("total_conf", 0) / s["detected"] if "total_conf" in s else 0
            if name != "Unknown":
                print(f"  👤 {name}: ตรวจพบ {s['detected']} ครั้ง (avg confidence: {avg_conf:.0f}%)")
            else:
                print(f"  ❓ Unknown: ตรวจพบ {s['detected']} ครั้ง")
    print(f"  {'─'*40}")

    cv2.destroyAllWindows()


# =======================================================
#                      MAIN MENU
# =======================================================
def main():
    print()
    print("  +===================================================+")
    print("  |  Face Detection & Switch Control System           |")
    print("  |  OpenCV + LBPH Face Recognizer                    |")
    print("  |  Detect & Recognize 3 Faces                       |")
    print("  +===================================================+")

    # เปิดกล้อง
    print(f"\n  📷 กำลังเปิดกล้อง (Camera {CAMERA_INDEX})...")
    camera = cv2.VideoCapture(CAMERA_INDEX)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not camera.isOpened():
        print("  ❌ ไม่สามารถเปิดกล้องได้! ตรวจสอบการเชื่อมต่อ Webcam")
        return
    print("  ✅ เปิดกล้องสำเร็จ")

    detector = get_face_detector()
    print("  ✅ โหลด Face Detector สำเร็จ")

    while True:
        print(f"\n  {'─'*40}")
        print("  เมนูหลัก:")
        print("    1 = ลงทะเบียนใบหน้า 3 คน (Register)")
        print("    2 = เริ่มจดจำใบหน้า + ควบคุมสวิตช์ (Run)")
        print("    3 = ออกจากโปรแกรม (Exit)")
        print(f"  {'─'*40}")
        choice = input("  เลือก (1/2/3): ").strip()

        if choice == "1":
            register_faces(camera, detector)
        elif choice == "2":
            recognize_faces(camera, detector)
        elif choice == "3":
            break
        else:
            print("  ⚠️  กรุณาเลือก 1, 2 หรือ 3")

    camera.release()
    cv2.destroyAllWindows()
    print("\n  🏁 ปิดโปรแกรมเรียบร้อย")


if __name__ == "__main__":
    main()
