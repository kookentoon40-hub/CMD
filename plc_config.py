# ============================================================
# plc_config.py - ค่าตั้งค่าระบบ PLC Face Recognition
# Power Line Communication Face Recognition Config
# ============================================================

import os

# --- โฟลเดอร์ข้อมูล ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_DIR = os.path.join(BASE_DIR, "face_data")
MODEL_FILE = os.path.join(FACES_DIR, "trained_model.yml")
LABELS_FILE = os.path.join(FACES_DIR, "labels.json")

# --- กล้อง Raspberry Pi Camera 3 ---
# ใช้ Picamera2 (libcamera) สำหรับ Pi Camera 3
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# --- Face Detection ---
MAX_PERSONS = 3
SAMPLES_PER_PERSON = 30
CONFIDENCE_THRESHOLD = 65   # LBPH: ยิ่งต่ำยิ่งเข้มงวด

# --- PLC Frequency Assignment ---
# แต่ละใบหน้า → ความถี่เฉพาะ → ส่งผ่านสายไฟ 220V
# Transmitter จะสร้างสัญญาณความถี่นี้ผ่าน GPIO PWM
PLC_FREQUENCIES = {
    0: 30,   # Person 1 → 30 Hz
    1: 40,   # Person 2 → 40 Hz
    2: 50,   # Person 3 → 50 Hz
}

# --- GPIO Pins (BCM) สำหรับ Transmitter 3 ตัว ---
# แต่ละ pin ต่อกับวงจร Transmitter (วงจรกำเนิดความถี่)
GPIO_PINS = {
    0: 18,   # Person 1 → GPIO 18 (PWM0) → Transmitter 1 → 30 Hz
    1: 19,   # Person 2 → GPIO 19 (PWM1) → Transmitter 2 → 40 Hz
    2: 13,   # Person 3 → GPIO 13        → Transmitter 3 → 50 Hz
}

# --- Voting System ---
HISTORY_SIZE = 15            # จำนวนเฟรมสำหรับ voting
VOTE_THRESHOLD = 0.5         # ต้องเจอ >= 50% ของ history ถึงยืนยัน

# --- โหมดการทำงาน ---
# "simulation" = ทดลองบน PC (ไม่ต้องใช้ GPIO/PiCamera)
# "raspberry_pi" = ใช้งานจริงบน Raspberry Pi 4
MODE = "raspberry_pi"
