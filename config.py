# ============================================================
# config.py - ค่าตั้งค่าระบบจดจำใบหน้าสำหรับควบคุมสวิตช์ไฟฟ้า
# Face Recognition Switch Control System Configuration
# ============================================================

import os

# --- โฟลเดอร์เก็บข้อมูลใบหน้า ---
# Directory to store registered face data
FACES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "registered_faces")

# --- จำนวนใบหน้าที่ต้องการลงทะเบียน ---
# Maximum number of faces to register
MAX_FACES = 3

# --- จำนวนภาพที่ใช้ลงทะเบียนต่อคน ---
# Number of sample images per person for registration
SAMPLES_PER_PERSON = 10

# --- ค่าความแม่นยำในการจดจำใบหน้า ---
# Face recognition tolerance (lower = stricter, 0.6 is default)
# ค่ายิ่งต่ำ ยิ่งเข้มงวด (ลดการจดจำผิดพลาด)
FACE_TOLERANCE = 0.45

# --- ค่ากล้อง ---
# Camera settings
CAMERA_INDEX = 0          # 0 = default webcam
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

# --- จำนวนสวิตช์ที่ควบคุม ---
# Number of switches to control (3 sets for 2-story house)
NUM_SWITCHES = 3

# --- GPIO Pin mapping (สำหรับ Raspberry Pi) ---
# GPIO pins connected to relay/transmitter modules
# ปรับให้ตรงกับวงจรที่ต่อจริง
GPIO_PINS = {
    "switch_1": 17,  # ชั้น 1 - ไฟห้องนั่งเล่น
    "switch_2": 27,  # ชั้น 1 - ไฟห้องครัว
    "switch_3": 22,  # ชั้น 2 - ไฟห้องนอน
}

# --- การกำหนดสิทธิ์การเข้าถึงสวิตช์ ---
# Person-to-switch access mapping
# แต่ละคนสามารถควบคุมสวิตช์ใดได้บ้าง
ACCESS_CONTROL = {
    # "person_name": ["switch_1", "switch_2", "switch_3"]
    # จะถูกตั้งค่าอัตโนมัติเมื่อลงทะเบียนใบหน้า
}

# --- ระยะเวลาแสดงผล (วินาที) ---
# How long to keep switch ON after face detected
SWITCH_ON_DURATION = 5  # วินาที

# --- ค่าสำหรับการตรวจจับใบหน้า ---
# Face detection model: 'hog' (faster, CPU) or 'cnn' (more accurate, GPU)
FACE_DETECTION_MODEL = "hog"

# --- ค่าการ resize ภาพเพื่อเพิ่มความเร็ว ---
# Scale factor for frame processing (0.25 = 1/4 of original size)
FRAME_SCALE = 0.25

# --- สีสำหรับแสดงผล (BGR format) ---
COLORS = {
    "green": (0, 255, 0),      # จดจำได้
    "red": (0, 0, 255),        # ไม่รู้จัก
    "blue": (255, 0, 0),       # กำลังประมวลผล
    "yellow": (0, 255, 255),   # กำลังลงทะเบียน
    "white": (255, 255, 255),  # ข้อความ
}

# --- Running mode ---
# "simulation" = ทดลองบน PC (ไม่ต้องใช้ GPIO)
# "raspberry_pi" = ใช้งานจริงบน Raspberry Pi
MODE = "simulation"
