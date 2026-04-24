# 🏠 ระบบควบคุมสวิตช์ไฟฟ้าด้วยการจดจำใบหน้า
# Face Recognition Switch Control System

## ขอบเขตของระบบ
- ✅ ควบคุมปิด/เปิดสวิตช์ผ่านระบบไฟฟ้า 220V
- ✅ จดจำใบหน้าได้ 3 คน ความผิดพลาดไม่เกิน 10%
- ✅ ควบคุมสวิตช์ไฟฟ้าเฟสเดียว 3 ชุด (บ้าน 2 ชั้น)

## สถาปัตยกรรมระบบ

```
กล้อง Webcam ──→ PC/Raspberry Pi ──→ Transmitter x3 ──→ Receiver + Switch x3 ──→ หลอดไฟ
     │                  │
     │            Face Recognition
     │            (จดจำใบหน้า)
     │                  │
     └──── Video ──→ ตรวจจับ + จดจำ ──→ ควบคุม GPIO ──→ Relay/Transmitter
```

## โครงสร้างไฟล์

```
face_switch_control/
├── config.py              # ค่าตั้งค่าระบบ
├── face_register.py       # ลงทะเบียนใบหน้า 3 คน
├── face_recognizer.py     # ระบบจดจำใบหน้า + ควบคุมสวิตช์ (Main)
├── switch_controller.py   # ควบคุมสวิตช์ (Simulation + GPIO)
├── test_accuracy.py       # ทดสอบความแม่นยำ (<10% error)
├── requirements.txt       # dependencies
└── registered_faces/      # โฟลเดอร์เก็บข้อมูลใบหน้า (สร้างอัตโนมัติ)
```

## วิธีติดตั้ง

### 1. ติดตั้ง Python Dependencies

```bash
# สร้าง virtual environment (แนะนำ)
python -m venv venv
venv\Scripts\activate       # Windows
# source venv/bin/activate  # Linux/Mac/Raspberry Pi

# ติดตั้ง dependencies
pip install opencv-python face-recognition numpy Pillow
```

> **หมายเหตุ**: `face-recognition` ต้องการ `dlib` ซึ่งอาจต้องติดตั้ง
> Visual Studio Build Tools บน Windows
> ถ้าติดตั้ง dlib ไม่ได้ ให้ลอง: `pip install dlib` ก่อน

### 2. ตรวจสอบว่ากล้อง Webcam ใช้ได้

```bash
python -c "import cv2; cap = cv2.VideoCapture(0); print('Camera OK' if cap.isOpened() else 'Camera FAIL'); cap.release()"
```

## วิธีใช้งาน

### ขั้นตอนที่ 1: ลงทะเบียนใบหน้า (ต้องทำก่อน!)

```bash
python face_register.py
```

1. โปรแกรมจะถามชื่อบุคคลที่ 1, 2, 3
2. ให้แต่ละคนยืนหน้ากล้อง
3. กด **SPACE** เพื่อถ่ายภาพ (10 ภาพต่อคน)
4. **หันหน้าหลายมุม** เพื่อเพิ่มความแม่นยำ

### ขั้นตอนที่ 2: ทดสอบความแม่นยำ

```bash
python test_accuracy.py
```

- ทดสอบ 20 เฟรมต่อคน
- แสดงผลว่าผ่านเกณฑ์ 90% หรือไม่

### ขั้นตอนที่ 3: รันระบบจดจำใบหน้า

```bash
python face_recognizer.py
```

**ปุ่มลัด:**
| ปุ่ม | การทำงาน |
|------|----------|
| `1`  | สลับสวิตช์ 1 (ห้องนั่งเล่น) |
| `2`  | สลับสวิตช์ 2 (ห้องครัว) |
| `3`  | สลับสวิตช์ 3 (ห้องนอน) |
| `A`  | เปิดทั้งหมด |
| `O`  | ปิดทั้งหมด |
| `Q`  | ออกจากโปรแกรม |

## การปรับค่าสำคัญ (config.py)

| ค่า | ค่าเริ่มต้น | คำอธิบาย |
|-----|-----------|----------|
| `FACE_TOLERANCE` | 0.45 | ค่ายิ่งต่ำ ยิ่งเข้มงวด (ลด false positive) |
| `SAMPLES_PER_PERSON` | 10 | จำนวนภาพต่อคนตอนลงทะเบียน |
| `FRAME_SCALE` | 0.25 | ย่อภาพเพื่อเพิ่มความเร็ว |
| `FACE_DETECTION_MODEL` | "hog" | "hog" = เร็ว, "cnn" = แม่นกว่า |
| `MODE` | "simulation" | "simulation" หรือ "raspberry_pi" |

## การนำไปใช้กับ Raspberry Pi

1. เปลี่ยน `MODE = "raspberry_pi"` ใน `config.py`
2. ตั้งค่า `GPIO_PINS` ให้ตรงกับ pin ที่ต่อ Transmitter
3. ต่อวงจร Relay/Transmitter ตามแผนผังวงจร
4. รันด้วย: `python face_recognizer.py`
