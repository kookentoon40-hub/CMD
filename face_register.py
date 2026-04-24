# ============================================================
# face_register.py - ลงทะเบียนใบหน้า 3 คน
# Face Registration Script
# ============================================================
# วิธีใช้: python face_register.py
# โปรแกรมจะให้ลงทะเบียนใบหน้าทีละคน จำนวน 3 คน
# โดยถ่ายภาพใบหน้าคนละ 10 ภาพ เพื่อสร้าง face encoding
# ============================================================

import cv2
import face_recognition
import numpy as np
import os
import pickle
import time
import config


def create_directories():
    """สร้างโฟลเดอร์สำหรับเก็บข้อมูลใบหน้า"""
    if not os.path.exists(config.FACES_DIR):
        os.makedirs(config.FACES_DIR)
        print(f"📁 สร้างโฟลเดอร์: {config.FACES_DIR}")


def register_face(person_name, camera):
    """
    ลงทะเบียนใบหน้า 1 คน
    ถ่ายภาพหลายมุม เพื่อเพิ่มความแม่นยำ
    """
    person_dir = os.path.join(config.FACES_DIR, person_name)
    if not os.path.exists(person_dir):
        os.makedirs(person_dir)

    encodings = []
    sample_count = 0

    print(f"\n{'='*50}")
    print(f"📸 กำลังลงทะเบียน: {person_name}")
    print(f"   ต้องการ {config.SAMPLES_PER_PERSON} ภาพ")
    print(f"   กด SPACE เพื่อถ่ายภาพ | กด Q เพื่อยกเลิก")
    print(f"   *** หันหน้าหลายมุม เพื่อความแม่นยำ ***")
    print(f"{'='*50}")

    while sample_count < config.SAMPLES_PER_PERSON:
        ret, frame = camera.read()
        if not ret:
            print("❌ ไม่สามารถอ่านภาพจากกล้องได้")
            break

        # ตรวจจับใบหน้าในเฟรม
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame, model=config.FACE_DETECTION_MODEL)

        # วาดกรอบรอบใบหน้าที่ตรวจพบ
        display_frame = frame.copy()
        for (top, right, bottom, left) in face_locations:
            cv2.rectangle(display_frame, (left, top), (right, bottom),
                         config.COLORS["yellow"], 2)

        # แสดงข้อมูล
        cv2.putText(display_frame, f"Registering: {person_name}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                   config.COLORS["yellow"], 2)
        cv2.putText(display_frame, f"Samples: {sample_count}/{config.SAMPLES_PER_PERSON}",
                   (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                   config.COLORS["white"], 2)

        if len(face_locations) == 0:
            cv2.putText(display_frame, "No face detected - please face the camera",
                       (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                       config.COLORS["red"], 2)
        elif len(face_locations) > 1:
            cv2.putText(display_frame, "Multiple faces! Only 1 person please",
                       (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                       config.COLORS["red"], 2)
        else:
            cv2.putText(display_frame, "Press SPACE to capture",
                       (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                       config.COLORS["green"], 2)

        cv2.imshow("Face Registration", display_frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("❌ ยกเลิกการลงทะเบียน")
            return None

        if key == ord(' ') and len(face_locations) == 1:
            # เอา face encoding
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
            if len(face_encodings) > 0:
                encodings.append(face_encodings[0])
                sample_count += 1

                # บันทึกภาพตัวอย่าง
                img_path = os.path.join(person_dir, f"sample_{sample_count}.jpg")
                cv2.imwrite(img_path, frame)

                print(f"   ✅ ถ่ายภาพที่ {sample_count}/{config.SAMPLES_PER_PERSON}")

                # แสดง flash effect
                flash = display_frame.copy()
                cv2.rectangle(flash, (0, 0),
                            (config.CAMERA_WIDTH, config.CAMERA_HEIGHT),
                            config.COLORS["green"], 10)
                cv2.imshow("Face Registration", flash)
                cv2.waitKey(300)

    if len(encodings) > 0:
        # บันทึก face encodings
        encoding_path = os.path.join(person_dir, "encodings.pkl")
        with open(encoding_path, "wb") as f:
            pickle.dump(encodings, f)
        print(f"✅ ลงทะเบียน {person_name} สำเร็จ! ({len(encodings)} ภาพ)")
        return encodings
    else:
        print(f"❌ ไม่สามารถลงทะเบียน {person_name} ได้")
        return None


def main():
    print("=" * 60)
    print("🏠 ระบบลงทะเบียนใบหน้า - Face Switch Control System")
    print("   สำหรับควบคุมสวิตช์ไฟฟ้า 220V ด้วยการจดจำใบหน้า")
    print("=" * 60)

    create_directories()

    # เปิดกล้อง
    print(f"\n📷 กำลังเปิดกล้อง (Camera Index: {config.CAMERA_INDEX})...")
    camera = cv2.VideoCapture(config.CAMERA_INDEX)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)

    if not camera.isOpened():
        print("❌ ไม่สามารถเปิดกล้องได้! กรุณาตรวจสอบการเชื่อมต่อกล้อง")
        return

    print("✅ เปิดกล้องสำเร็จ")

    # ลงทะเบียนทีละคน
    all_data = {}
    for i in range(config.MAX_FACES):
        print(f"\n--- บุคคลที่ {i+1}/{config.MAX_FACES} ---")
        name = input(f"🔤 กรุณาใส่ชื่อบุคคลที่ {i+1} (หรือ 'skip' เพื่อข้าม): ").strip()

        if name.lower() == 'skip':
            print(f"⏭️  ข้ามบุคคลที่ {i+1}")
            continue

        if name == '':
            name = f"Person_{i+1}"

        encodings = register_face(name, camera)
        if encodings is not None:
            all_data[name] = encodings

            # กำหนดสิทธิ์เริ่มต้น - ทุกคนควบคุมได้ทุกสวิตช์
            config.ACCESS_CONTROL[name] = list(config.GPIO_PINS.keys())

    # บันทึกข้อมูลรวม
    if all_data:
        master_path = os.path.join(config.FACES_DIR, "all_faces.pkl")
        with open(master_path, "wb") as f:
            pickle.dump(all_data, f)
        print(f"\n✅ บันทึกข้อมูลใบหน้าทั้งหมด {len(all_data)} คน")

        # บันทึก access control
        access_path = os.path.join(config.FACES_DIR, "access_control.pkl")
        with open(access_path, "wb") as f:
            pickle.dump(config.ACCESS_CONTROL, f)

        print("\n📋 สรุปการลงทะเบียน:")
        print("-" * 40)
        for name, encs in all_data.items():
            print(f"   👤 {name}: {len(encs)} ภาพ")
        print("-" * 40)
    else:
        print("\n⚠️  ไม่มีการลงทะเบียนใบหน้า")

    camera.release()
    cv2.destroyAllWindows()
    print("\n🏁 จบการลงทะเบียน")


if __name__ == "__main__":
    main()
