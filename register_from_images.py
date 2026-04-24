# ============================================================
# register_from_images.py
# ลงทะเบียนใบหน้าจากไฟล์รูปภาพ (ไม่ต้องใช้กล้อง)
# ============================================================
# วิธีใช้:
#   1. สร้างโฟลเดอร์ my_faces/ แล้วใส่รูปแบบนี้:
#
#      my_faces/
#        Somchai/        ← ชื่อคนที่ 1
#          img1.jpg
#          img2.jpg
#        Somsri/         ← ชื่อคนที่ 2
#          img1.jpg
#        Somying/        ← ชื่อคนที่ 3
#          img1.jpg
#
#   2. python register_from_images.py
# ============================================================

import cv2
import numpy as np
import os
import json
import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

# === ค่าตั้งค่า (เหมือน face_detect_3.py) ===
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_DIR = os.path.join(SCRIPT_DIR, "face_data")
MODEL_FILE = os.path.join(FACES_DIR, "trained_model.yml")
LABELS_FILE = os.path.join(FACES_DIR, "labels.json")

# โฟลเดอร์ที่ใส่รูปภาพ
INPUT_DIR = os.path.join(SCRIPT_DIR, "my_faces")

MAX_PERSONS = 3


def main():
    print()
    print("  +===================================================+")
    print("  |  Register Faces from Image Files                  |")
    print("  |  (No webcam needed)                               |")
    print("  +===================================================+")

    # ตรวจสอบโฟลเดอร์ my_faces/
    if not os.path.exists(INPUT_DIR):
        os.makedirs(INPUT_DIR)
        print(f"\n  [!] สร้างโฟลเดอร์ '{INPUT_DIR}' แล้ว")
        print()
        print("  วิธีใช้: ใส่รูปภาพตามโครงสร้างนี้:")
        print()
        print("    my_faces/")
        print("      Somchai/          <- โฟลเดอร์ชื่อคนที่ 1")
        print("        photo1.jpg")
        print("        photo2.jpg")
        print("      Somsri/           <- โฟลเดอร์ชื่อคนที่ 2")
        print("        photo1.jpg")
        print("      Somying/          <- โฟลเดอร์ชื่อคนที่ 3")
        print("        photo1.jpg")
        print()
        print("  แล้วรัน python register_from_images.py อีกครั้ง")
        return

    # อ่านรายชื่อโฟลเดอร์ (= ชื่อคน)
    person_dirs = []
    for entry in sorted(os.listdir(INPUT_DIR)):
        full_path = os.path.join(INPUT_DIR, entry)
        if os.path.isdir(full_path):
            person_dirs.append((entry, full_path))

    if len(person_dirs) == 0:
        print(f"\n  [!] ไม่พบโฟลเดอร์ย่อยใน '{INPUT_DIR}'")
        print("  กรุณาสร้างโฟลเดอร์ชื่อคนแต่ละคน แล้วใส่รูปเข้าไป")
        return

    if len(person_dirs) > MAX_PERSONS:
        print(f"\n  [!] พบ {len(person_dirs)} คน แต่รองรับได้สูงสุด {MAX_PERSONS} คน")
        print(f"  จะใช้แค่ {MAX_PERSONS} คนแรก")
        person_dirs = person_dirs[:MAX_PERSONS]

    # โหลด face detector
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        print("  [ERROR] ไม่สามารถโหลด Haar Cascade ได้")
        return

    os.makedirs(FACES_DIR, exist_ok=True)

    all_face_samples = []
    all_labels = []
    label_names = {}

    print(f"\n  พบ {len(person_dirs)} คน:")
    for i, (name, path) in enumerate(person_dirs):
        print(f"    [{i}] {name} -> {path}")

    print()

    for person_id, (person_name, person_path) in enumerate(person_dirs):
        print(f"  --- Processing: {person_name} ---")
        label_names[person_id] = person_name

        # อ่านรูปทั้งหมดในโฟลเดอร์
        img_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        img_files = [f for f in os.listdir(person_path)
                     if f.lower().endswith(img_extensions)]

        if len(img_files) == 0:
            print(f"    [!] ไม่พบรูปภาพใน {person_path}")
            continue

        face_count = 0
        for img_file in img_files:
            img_path = os.path.join(person_path, img_file)
            img = cv2.imread(img_path)
            if img is None:
                print(f"    [!] อ่านไม่ได้: {img_file}")
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)

            # ตรวจจับใบหน้า
            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60)
            )

            if len(faces) == 0:
                print(f"    [!] ไม่พบใบหน้าใน: {img_file}")
                continue

            # ใช้ใบหน้าแรกที่พบ (ใบหน้าที่ใหญ่ที่สุด)
            # เรียงตามขนาด ใหญ่สุดก่อน
            faces = sorted(faces, key=lambda f: f[2]*f[3], reverse=True)
            (x, y, w, h) = faces[0]

            face_roi = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, (200, 200))

            all_face_samples.append(face_resized)
            all_labels.append(person_id)
            face_count += 1

            # บันทึก face crop
            save_dir = os.path.join(FACES_DIR, person_name)
            os.makedirs(save_dir, exist_ok=True)
            cv2.imwrite(os.path.join(save_dir, f"face_{face_count:02d}.jpg"), face_resized)

            print(f"    [OK] {img_file} -> face detected")

        print(f"    Total faces for {person_name}: {face_count}")
        print()

    if len(all_face_samples) == 0:
        print("  [ERROR] ไม่พบใบหน้าจากรูปภาพใดเลย!")
        return

    # === Train LBPH ===
    print("  Training LBPH model...")
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=2,
        neighbors=8,
        grid_x=8,
        grid_y=8
    )
    recognizer.train(all_face_samples, np.array(all_labels))
    recognizer.write(MODEL_FILE)

    with open(LABELS_FILE, "w", encoding="utf-8") as f:
        json.dump(label_names, f, ensure_ascii=False, indent=2)

    print(f"  [OK] Model saved: {MODEL_FILE}")
    print(f"  [OK] Labels saved: {LABELS_FILE}")
    print()
    print("  +-------------------------------------------+")
    print("  |  Registration Complete!                   |")
    print("  +-------------------------------------------+")
    for pid, pname in label_names.items():
        print(f"    Person {pid}: {pname}")
    print(f"    Total images: {len(all_face_samples)}")
    print()
    print("  Next step: python face_detect_3.py -> select 2 (Run)")
    print()


if __name__ == "__main__":
    main()
