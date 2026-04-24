# ============================================================
# test_accuracy.py - ทดสอบความแม่นยำของระบบ
# Accuracy Test Script
# ============================================================
# วิธีใช้: python test_accuracy.py
# ทดสอบว่าระบบจดจำใบหน้าได้ถูกต้องเกิน 90% หรือไม่
# (ความผิดพลาดไม่เกิน 10% ตามข้อกำหนด)
# ============================================================

import cv2
import face_recognition
import numpy as np
import os
import pickle
import time
import config


def load_known_faces():
    """โหลดข้อมูลใบหน้าที่ลงทะเบียนไว้"""
    master_path = os.path.join(config.FACES_DIR, "all_faces.pkl")

    if not os.path.exists(master_path):
        print("❌ ไม่พบข้อมูลใบหน้า!")
        print("   กรุณาลงทะเบียนก่อนด้วย: python face_register.py")
        return None, None

    with open(master_path, "rb") as f:
        all_data = pickle.load(f)

    known_encodings = []
    known_names = []

    for name, encodings in all_data.items():
        for enc in encodings:
            known_encodings.append(enc)
            known_names.append(name)

    return known_encodings, known_names


def run_accuracy_test():
    """
    ทดสอบความแม่นยำ
    - ให้แต่ละคนยืนหน้ากล้อง
    - ทดสอบ 20 เฟรมต่อคน
    - คำนวณ accuracy
    """
    print("=" * 60)
    print("📊 ทดสอบความแม่นยำระบบจดจำใบหน้า")
    print("   เป้าหมาย: ความผิดพลาดไม่เกิน 10%")
    print("=" * 60)

    known_encodings, known_names = load_known_faces()
    if known_encodings is None:
        return

    unique_names = list(set(known_names))
    print(f"\n👥 บุคคลที่ลงทะเบียน: {', '.join(unique_names)}")

    camera = cv2.VideoCapture(config.CAMERA_INDEX)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)

    if not camera.isOpened():
        print("❌ ไม่สามารถเปิดกล้องได้!")
        return

    test_frames = 20  # จำนวนเฟรมทดสอบต่อคน
    results = {}

    for person_name in unique_names:
        print(f"\n{'='*50}")
        print(f"🧪 ทดสอบ: {person_name}")
        print(f"   ให้ {person_name} ยืนหน้ากล้อง")
        input(f"   กด Enter เมื่อพร้อม...")

        correct = 0
        wrong = 0
        not_detected = 0

        for i in range(test_frames):
            ret, frame = camera.read()
            if not ret:
                continue

            # จดจำใบหน้า
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            small_frame = cv2.resize(rgb_frame, (0, 0),
                                    fx=config.FRAME_SCALE,
                                    fy=config.FRAME_SCALE)

            face_locations = face_recognition.face_locations(
                small_frame, model=config.FACE_DETECTION_MODEL
            )
            face_encodings = face_recognition.face_encodings(small_frame, face_locations)

            if len(face_encodings) == 0:
                not_detected += 1
                status = "❓ ไม่พบใบหน้า"
            else:
                face_encoding = face_encodings[0]
                matches = face_recognition.compare_faces(
                    known_encodings, face_encoding,
                    tolerance=config.FACE_TOLERANCE
                )
                face_distances = face_recognition.face_distance(
                    known_encodings, face_encoding
                )

                if True in matches:
                    best_match_index = np.argmin(face_distances)
                    detected_name = known_names[best_match_index]

                    if detected_name == person_name:
                        correct += 1
                        status = f"✅ ถูกต้อง ({detected_name})"
                    else:
                        wrong += 1
                        status = f"❌ ผิด (ตรวจพบ: {detected_name})"
                else:
                    wrong += 1
                    status = "❌ ไม่รู้จัก (Unknown)"

            print(f"   เฟรม {i+1}/{test_frames}: {status}")

            # แสดงภาพ
            cv2.putText(frame, f"Testing: {person_name} - Frame {i+1}/{test_frames}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                       config.COLORS["white"], 2)
            cv2.imshow("Accuracy Test", frame)
            cv2.waitKey(200)  # รอ 200ms ระหว่างเฟรม

        total_valid = correct + wrong
        accuracy = (correct / total_valid * 100) if total_valid > 0 else 0
        error_rate = 100 - accuracy

        results[person_name] = {
            "correct": correct,
            "wrong": wrong,
            "not_detected": not_detected,
            "accuracy": accuracy,
            "error_rate": error_rate
        }

        print(f"\n   📊 ผลทดสอบ {person_name}:")
        print(f"      ถูกต้อง: {correct}/{total_valid}")
        print(f"      ผิดพลาด: {wrong}/{total_valid}")
        print(f"      ไม่พบใบหน้า: {not_detected}")
        print(f"      ความแม่นยำ: {accuracy:.1f}%")
        print(f"      ความผิดพลาด: {error_rate:.1f}%")

    # สรุปผลรวม
    print(f"\n{'='*60}")
    print("📊 สรุปผลทดสอบทั้งหมด")
    print(f"{'='*60}")

    total_correct = sum(r["correct"] for r in results.values())
    total_wrong = sum(r["wrong"] for r in results.values())
    total_valid = total_correct + total_wrong
    overall_accuracy = (total_correct / total_valid * 100) if total_valid > 0 else 0
    overall_error = 100 - overall_accuracy

    print(f"\n{'ชื่อ':<15} {'ถูก':>5} {'ผิด':>5} {'แม่นยำ':>10} {'ผิดพลาด':>10} {'ผล':>8}")
    print("-" * 60)

    for name, r in results.items():
        pass_fail = "✅ ผ่าน" if r["error_rate"] <= 10 else "❌ ไม่ผ่าน"
        print(f"{name:<15} {r['correct']:>5} {r['wrong']:>5} "
              f"{r['accuracy']:>8.1f}% {r['error_rate']:>8.1f}% {pass_fail:>8}")

    print("-" * 60)
    print(f"{'รวม':<15} {total_correct:>5} {total_wrong:>5} "
          f"{overall_accuracy:>8.1f}% {overall_error:>8.1f}%")

    if overall_error <= 10:
        print(f"\n🎉 ผลรวม: ✅ ผ่านเกณฑ์! (ผิดพลาด {overall_error:.1f}% ≤ 10%)")
    else:
        print(f"\n⚠️  ผลรวม: ❌ ไม่ผ่านเกณฑ์ (ผิดพลาด {overall_error:.1f}% > 10%)")
        print("   💡 แนะนำ: ลงทะเบียนใบหน้าใหม่ หรือปรับค่า FACE_TOLERANCE ใน config.py")

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_accuracy_test()
