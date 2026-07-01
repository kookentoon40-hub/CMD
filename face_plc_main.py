# ============================================================
# face_plc_main.py
# ระบบสแกนใบหน้า 3 คน + ควบคุมไฟผ่าน PLC (30/40/50 Hz)
# Face Recognition + PLC Switch Control for Raspberry Pi 4
# ============================================================
# ฮาร์ดแวร์:
#   - Raspberry Pi 4 Model B
#   - Raspberry Pi Camera 3 (libcamera / Picamera2)
#   - Transmitter x3 (ต่อ GPIO → วงจรกำเนิดความถี่)
#   - Receiver x3 (วงจรกรองความถี่ + สวิตช์ three-way)
#
# การทำงาน:
#   1. กล้องสแกนใบหน้า
#   2. จดจำว่าเป็นใคร (Person 1/2/3)
#   3. ส่งสัญญาณความถี่ผ่านสายไฟ 220V
#      - Person 1 → 30 Hz → ไฟห้องที่ 1
#      - Person 2 → 40 Hz → ไฟห้องที่ 2
#      - Person 3 → 50 Hz → ไฟห้องที่ 3
#
# วิธีใช้:
#   pip install opencv-contrib-python numpy picamera2
#   python face_plc_main.py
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

import plc_config as cfg
from plc_controller import PLCController


def _ts():
    """Debug timestamp"""
    return time.strftime("%H:%M:%S")


# สีสำหรับแต่ละคน (BGR)
PERSON_COLORS = [
    (0, 255, 0),    # เขียว - Person 1 (30 Hz)
    (255, 165, 0),  # ส้ม   - Person 2 (40 Hz)
    (255, 0, 255),  # ม่วง  - Person 3 (50 Hz)
]
COLOR_UNKNOWN = (0, 0, 255)
COLOR_WHITE = (255, 255, 255)


# =============================================================
#                     CAMERA SETUP
# =============================================================
def open_camera():
    """
    เปิดกล้อง - ลอง Picamera2 (Pi Camera 3) ก่อน
    ถ้าไม่ได้ก็ fallback ไปใช้ USB Webcam ผ่าน OpenCV
    """
    camera = None
    use_picamera2 = False

    if cfg.MODE == "raspberry_pi":
        try:
            from picamera2 import Picamera2
            picam = Picamera2()
            preview_config = picam.create_preview_configuration(
                main={"size": (cfg.CAMERA_WIDTH, cfg.CAMERA_HEIGHT),
                      "format": "RGB888"}
            )
            picam.configure(preview_config)
            picam.start()
            time.sleep(1)  # รอกล้อง warm-up
            print("  [CAM] Pi Camera 3 (Picamera2) OK")
            return picam, True
        except Exception as e:
            print(f"  [CAM] Picamera2 ไม่พร้อม: {e}")
            print("  [CAM] ลองใช้ OpenCV VideoCapture แทน...")

    # Fallback: OpenCV (USB webcam หรือ PC)
    camera = cv2.VideoCapture(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.CAMERA_HEIGHT)
    if not camera.isOpened():
        print("  [!] ไม่สามารถเปิดกล้องได้!")
        sys.exit(1)
    print("  [CAM] OpenCV VideoCapture OK")
    return camera, False


def read_frame(camera, use_picamera2):
    """อ่านเฟรมจากกล้อง (รองรับทั้ง Picamera2 และ OpenCV)"""
    if use_picamera2:
        frame = camera.capture_array()
        # Picamera2 ส่งเป็น RGB, OpenCV ใช้ BGR
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        return True, frame
    else:
        return camera.read()


def release_camera(camera, use_picamera2):
    """ปิดกล้อง"""
    if use_picamera2:
        try:
            camera.stop()
        except Exception:
            pass
    else:
        camera.release()


# =============================================================
#                   FACE DETECTOR
# =============================================================
def get_face_detector():
    """สร้าง Haar Cascade face detector"""
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        print("  [!] ไม่สามารถโหลด Haar Cascade ได้!")
        sys.exit(1)
    return detector


def detect_faces(detector, gray_frame):
    """ตรวจจับใบหน้าในเฟรม"""
    return detector.detectMultiScale(
        gray_frame,
        scaleFactor=1.2,
        minNeighbors=6,
        minSize=(80, 80),
        flags=cv2.CASCADE_SCALE_IMAGE
    )


def draw_label(frame, text, x, y, bg_color):
    """วาดข้อความพร้อมพื้นหลัง"""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x, y - th - 10), (x + tw + 10, y), bg_color, cv2.FILLED)
    cv2.putText(frame, text, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_WHITE, 2)


# =============================================================
#              REGISTRATION MODE (ลงทะเบียนใบหน้า)
# =============================================================
def register_faces(camera, use_picamera2, detector):
    """ลงทะเบียนใบหน้า 3 คน ด้วยกล้อง"""
    os.makedirs(cfg.FACES_DIR, exist_ok=True)

    all_samples = []
    all_labels = []
    label_names = {}

    for pid in range(cfg.MAX_PERSONS):
        freq = cfg.PLC_FREQUENCIES[pid]
        print(f"\n{'='*55}")
        print(f"  Register Person {pid+1}/{cfg.MAX_PERSONS} (Freq: {freq} Hz)")
        print(f"{'='*55}")
        name = input(f"  Name (Enter = 'Person_{pid+1}'): ").strip()
        if not name:
            name = f"Person_{pid+1}"
        label_names[pid] = name

        print(f"\n  Let [{name}] stand in front of camera")
        print(f"  Press SPACE to start ({cfg.SAMPLES_PER_PERSON} photos)")
        print(f"  Press Q to cancel\n")

        # Preview loop
        waiting = True
        while waiting:
            ret, frame = read_frame(camera, use_picamera2)
            if not ret:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detect_faces(detector, gray)
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), PERSON_COLORS[pid], 2)

            cv2.rectangle(frame, (0, 0), (cfg.CAMERA_WIDTH, 45), (40, 40, 40), cv2.FILLED)
            cv2.putText(frame, f"Register: {name} ({freq}Hz) | SPACE=Start | Q=Cancel",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1)
            cv2.imshow("Face Registration", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                waiting = False
            elif key == ord('q'):
                print("  [!] Cancelled")
                cv2.destroyAllWindows()
                return False

        # Capture loop
        count = 0
        person_dir = os.path.join(cfg.FACES_DIR, name)
        os.makedirs(person_dir, exist_ok=True)

        while count < cfg.SAMPLES_PER_PERSON:
            ret, frame = read_frame(camera, use_picamera2)
            if not ret:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detect_faces(detector, gray)

            if len(faces) == 1:
                (x, y, w, h) = faces[0]
                face_roi = gray[y:y+h, x:x+w]
                face_resized = cv2.resize(face_roi, (200, 200))
                all_samples.append(face_resized)
                all_labels.append(pid)
                count += 1
                cv2.imwrite(os.path.join(person_dir, f"sample_{count:02d}.jpg"), face_resized)

                cv2.rectangle(frame, (x, y), (x+w, y+h), PERSON_COLORS[pid], 3)
                progress = count / cfg.SAMPLES_PER_PERSON
                bar_w = cfg.CAMERA_WIDTH - 40
                cv2.rectangle(frame, (20, cfg.CAMERA_HEIGHT - 40),
                              (20 + bar_w, cfg.CAMERA_HEIGHT - 15), (50, 50, 50), cv2.FILLED)
                cv2.rectangle(frame, (20, cfg.CAMERA_HEIGHT - 40),
                              (20 + int(bar_w * progress), cfg.CAMERA_HEIGHT - 15),
                              PERSON_COLORS[pid], cv2.FILLED)
                print(f"    [{count}/{cfg.SAMPLES_PER_PERSON}]", end="\r")

            cv2.rectangle(frame, (0, 0), (cfg.CAMERA_WIDTH, 45), (40, 40, 40), cv2.FILLED)
            cv2.putText(frame, f"Capturing {name}: {count}/{cfg.SAMPLES_PER_PERSON} | Move head slowly",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1)
            cv2.imshow("Face Registration", frame)
            key = cv2.waitKey(100) & 0xFF
            if key == ord('q'):
                print("\n  [!] Cancelled")
                cv2.destroyAllWindows()
                return False

        print(f"\n  OK [{name}] registered ({count} photos)")

    # Train LBPH model
    print(f"\n{'='*55}")
    print("  Training face recognition model...")
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=2, neighbors=8, grid_x=8, grid_y=8
    )
    recognizer.train(all_samples, np.array(all_labels))
    recognizer.write(cfg.MODEL_FILE)

    with open(cfg.LABELS_FILE, "w", encoding="utf-8") as f:
        json.dump(label_names, f, ensure_ascii=False, indent=2)

    print(f"  Model saved: {cfg.MODEL_FILE}")
    print(f"\n  Summary:")
    for pid, pname in label_names.items():
        freq = cfg.PLC_FREQUENCIES[pid]
        print(f"    Person {pid+1}: {pname} -> {freq} Hz (GPIO {cfg.GPIO_PINS[pid]})")
    print(f"  Total: {len(all_samples)} images from {len(label_names)} persons")

    cv2.destroyAllWindows()
    return True


# =============================================================
#        RECOGNITION MODE (จดจำ + ควบคุม PLC)
# =============================================================
def recognize_and_control(camera, use_picamera2, detector, plc):
    """จดจำใบหน้าแบบ Real-time + ส่งสัญญาณ PLC ควบคุมไฟ"""

    if not os.path.exists(cfg.MODEL_FILE) or not os.path.exists(cfg.LABELS_FILE):
        print("\n  [!] No model found! Register faces first (option 1)")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(cfg.MODEL_FILE)

    with open(cfg.LABELS_FILE, "r", encoding="utf-8") as f:
        label_names = json.load(f)
    label_names = {int(k): v for k, v in label_names.items()}

    print(f"\n{'='*55}")
    print("  Face Recognition + PLC Control - RUNNING")
    print(f"  Persons: {', '.join(label_names.values())}")
    for pid, name in label_names.items():
        freq = cfg.PLC_FREQUENCIES.get(pid, 0)
        print(f"    {name} -> {freq} Hz")
    print(f"{'='*55}")
    print("  Q=Quit | 1/2/3=Manual toggle\n")

    detection_history = []
    frame_count = 0
    fps_time = time.time()
    fps = 0
    prev_confirmed = set()       # เก็บสถานะเฟรมก่อนหน้า
    status_print_time = time.time()  # พิมพ์สถานะทุก 5 วินาที

    # หมายเหตุ: RPi.GPIO PWM ทำงานใน C-level thread แยกจาก Python
    # ดังนั้น Face Recognition (Python) จะไม่ block หรือทำให้ PWM เพี้ยน
    print(f"  [{_ts()}] [MAIN] Note: PWM runs in separate C thread -> face processing won't affect frequency")

    while True:
        ret, frame = read_frame(camera, use_picamera2)
        if not ret:
            continue

        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = detect_faces(detector, gray)
        current_detections = []

        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, (200, 200))
            label, confidence = recognizer.predict(face_resized)
            confidence_pct = max(0, 100 - confidence)

            if confidence < cfg.CONFIDENCE_THRESHOLD and label in label_names:
                name = label_names[label]
                color = PERSON_COLORS[label % len(PERSON_COLORS)]
                freq = cfg.PLC_FREQUENCIES.get(label, 0)
                display = f"{name} ({confidence_pct:.0f}%) {freq}Hz"
                current_detections.append(label)
            else:
                name = "Unknown"
                color = COLOR_UNKNOWN
                display = f"Unknown ({confidence_pct:.0f}%)"

            # Draw face box with corner highlights
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cl = 20
            cv2.line(frame, (x, y), (x+cl, y), color, 4)
            cv2.line(frame, (x, y), (x, y+cl), color, 4)
            cv2.line(frame, (x+w, y), (x+w-cl, y), color, 4)
            cv2.line(frame, (x+w, y), (x+w, y+cl), color, 4)
            cv2.line(frame, (x, y+h), (x+cl, y+h), color, 4)
            cv2.line(frame, (x, y+h), (x, y+h-cl), color, 4)
            cv2.line(frame, (x+w, y+h), (x+w-cl, y+h), color, 4)
            cv2.line(frame, (x+w, y+h), (x+w, y+h-cl), color, 4)
            draw_label(frame, display, x, y, color)

        # === Voting System ===
        detection_history.append(current_detections)
        if len(detection_history) > cfg.HISTORY_SIZE:
            detection_history.pop(0)

        all_ids = [pid for frame_det in detection_history for pid in frame_det]
        counts = Counter(all_ids)
        confirmed = set()
        for pid, cnt in counts.items():
            if cnt >= cfg.HISTORY_SIZE * cfg.VOTE_THRESHOLD:
                confirmed.add(pid)

        # === ควบคุม PLC ตาม confirmed persons ===
        # เปิด PWM สำหรับใบหน้าที่ยืนยันแล้ว
        newly_on = confirmed - prev_confirmed
        for pid in newly_on:
            freq = cfg.PLC_FREQUENCIES.get(pid, 0)
            pin = cfg.GPIO_PINS.get(pid, "N/A")
            print(f"  [{_ts()}] [MAIN] Face confirmed: {label_names.get(pid, f'P{pid+1}')} -> START PWM {freq} Hz (GPIO {pin})")
            plc.switch_on(pid)

        # หยุด PWM สำหรับใบหน้าที่หายไป
        newly_off = prev_confirmed - confirmed
        for pid in newly_off:
            freq = cfg.PLC_FREQUENCIES.get(pid, 0)
            pin = cfg.GPIO_PINS.get(pid, "N/A")
            print(f"  [{_ts()}] [MAIN] Face lost: {label_names.get(pid, f'P{pid+1}')} -> STOP PWM {freq} Hz (GPIO {pin})")
            plc.stop_pwm(pid)

        prev_confirmed = confirmed.copy()

        # พิมพ์สถานะทุก 5 วินาที (สำหรับ debug หน้างาน)
        now = time.time()
        if now - status_print_time >= 5.0:
            plc.print_status(label_names)
            status_print_time = now

        # === Draw UI ===
        # Header
        cv2.rectangle(frame, (0, 0), (cfg.CAMERA_WIDTH, 50), (30, 30, 30), cv2.FILLED)
        cv2.putText(frame, "Face Recognition + PLC Control", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        cv2.putText(frame, f"Faces: {len(faces)}", (10, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 255, 150), 1)

        # FPS
        elapsed = now - fps_time
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            frame_count = 0
            fps_time = now
        cv2.putText(frame, f"FPS: {fps:.0f}", (cfg.CAMERA_WIDTH - 100, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 255, 150), 1)

        # PLC Status panel (right side)
        panel_x = cfg.CAMERA_WIDTH - 260
        panel_y = 60
        panel_h = 35 + cfg.MAX_PERSONS * 35
        cv2.rectangle(frame, (panel_x - 10, panel_y - 5),
                      (cfg.CAMERA_WIDTH - 5, panel_y + panel_h),
                      (30, 30, 30), cv2.FILLED)
        cv2.rectangle(frame, (panel_x - 10, panel_y - 5),
                      (cfg.CAMERA_WIDTH - 5, panel_y + panel_h),
                      (80, 80, 80), 1)
        cv2.putText(frame, "PLC Switch Status", (panel_x, panel_y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_WHITE, 1)

        for pid in range(cfg.MAX_PERSONS):
            sy = panel_y + 40 + pid * 35
            name = label_names.get(pid, f"Person_{pid+1}")
            freq = cfg.PLC_FREQUENCIES.get(pid, 0)
            is_on = plc.get_state(pid)
            ind_color = (0, 255, 0) if is_on else (0, 0, 180)
            state_text = "ON" if is_on else "OFF"

            cv2.circle(frame, (panel_x + 8, sy), 7, ind_color, cv2.FILLED)
            cv2.putText(frame, f"{name} ({freq}Hz): {state_text}",
                        (panel_x + 22, sy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_WHITE, 1)

        # Bottom bar
        bottom_y = cfg.CAMERA_HEIGHT - 40
        cv2.rectangle(frame, (0, bottom_y - 5), (cfg.CAMERA_WIDTH, cfg.CAMERA_HEIGHT),
                      (30, 30, 30), cv2.FILLED)
        if confirmed:
            names = [label_names.get(pid, f"P{pid+1}") for pid in confirmed]
            cv2.putText(frame, "Confirmed: " + ", ".join(names), (10, bottom_y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 200), 1)
        else:
            cv2.putText(frame, "No confirmed | Q=Quit | 1/2/3=Toggle",
                        (10, bottom_y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)

        cv2.imshow("Face Recognition - PLC Control", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key in [ord('1'), ord('2'), ord('3')]:
            pid = key - ord('1')
            if plc.get_state(pid):
                plc.switch_off(pid)
            else:
                plc.switch_on(pid)

    print(f"  [{_ts()}] [MAIN] Exiting recognition loop...")
    plc.all_off()
    cv2.destroyAllWindows()


# =============================================================
#                       MAIN
# =============================================================
def main():
    print()
    print("  +===================================================+")
    print("  |  Face Recognition + PLC Switch Control             |")
    print("  |  Raspberry Pi 4 + Pi Camera 3                     |")
    print("  |  PLC Frequencies: 30 Hz / 40 Hz / 50 Hz           |")
    print("  +===================================================+")
    print(f"  Mode: {cfg.MODE}")

    # Open camera
    print(f"\n  Opening camera...")
    camera, use_picamera2 = open_camera()

    # Face detector
    detector = get_face_detector()
    print("  Face Detector loaded")

    # PLC Controller
    plc = PLCController()

    try:
        while True:
            print(f"\n  {'─'*40}")
            print("  Menu:")
            print("    1 = Register 3 faces")
            print("    2 = Start recognition + PLC control")
            print("    3 = Exit")
            print(f"  {'─'*40}")
            choice = input("  Choose (1/2/3): ").strip()

            if choice == "1":
                register_faces(camera, use_picamera2, detector)
            elif choice == "2":
                recognize_and_control(camera, use_picamera2, detector, plc)
            elif choice == "3":
                break
            else:
                print("  [!] Please choose 1, 2 or 3")
    finally:
        plc.cleanup()
        release_camera(camera, use_picamera2)
        cv2.destroyAllWindows()
        print("\n  Program closed.")


if __name__ == "__main__":
    main()
