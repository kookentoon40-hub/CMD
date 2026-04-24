# ============================================================
# face_recognizer.py - ระบบจดจำใบหน้าและควบคุมสวิตช์ (Main Program)
# Face Recognition & Switch Control - Main Application
# ============================================================
# วิธีใช้: python face_recognizer.py
# *** ต้องลงทะเบียนใบหน้าก่อนด้วย face_register.py ***
# ============================================================

import cv2
import face_recognition
import numpy as np
import os
import pickle
import time
from collections import Counter
import config
from switch_controller import SwitchController


class FaceRecognizer:
    """
    ระบบจดจำใบหน้าแบบ Real-time
    - โหลด face encodings ที่ลงทะเบียนไว้
    - ตรวจจับและจดจำใบหน้าจากกล้อง
    - ควบคุมสวิตช์ตามใบหน้าที่จดจำได้
    """

    def __init__(self):
        self.known_encodings = []
        self.known_names = []
        self.access_control = {}
        self.switch_ctrl = SwitchController()
        self.detection_history = []  # เก็บประวัติการตรวจจับเพื่อลด false positive
        self.frame_count = 0
        self.process_every_n_frames = 4  # ประมวลผลทุก 4 เฟรม เพื่อเพิ่มความเร็ว

    def load_faces(self):
        """โหลดข้อมูลใบหน้าที่ลงทะเบียนไว้"""
        master_path = os.path.join(config.FACES_DIR, "all_faces.pkl")

        if not os.path.exists(master_path):
            print("❌ ไม่พบข้อมูลใบหน้า!")
            print("   กรุณาลงทะเบียนก่อนด้วย: python face_register.py")
            return False

        with open(master_path, "rb") as f:
            all_data = pickle.load(f)

        for name, encodings in all_data.items():
            for enc in encodings:
                self.known_encodings.append(enc)
                self.known_names.append(name)

        # โหลดสิทธิ์การเข้าถึง
        access_path = os.path.join(config.FACES_DIR, "access_control.pkl")
        if os.path.exists(access_path):
            with open(access_path, "rb") as f:
                self.access_control = pickle.load(f)

        print(f"✅ โหลดข้อมูลใบหน้า {len(all_data)} คน สำเร็จ")
        for name in all_data:
            switches = self.access_control.get(name, [])
            print(f"   👤 {name} → สวิตช์: {', '.join(switches)}")

        return True

    def recognize_frame(self, frame):
        """
        จดจำใบหน้าในเฟรม
        Returns: list of (name, location) tuples
        """
        # ย่อภาพเพื่อเพิ่มความเร็ว
        small_frame = cv2.resize(frame, (0, 0),
                                fx=config.FRAME_SCALE,
                                fy=config.FRAME_SCALE)
        rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        # ตรวจจับใบหน้า
        face_locations = face_recognition.face_locations(
            rgb_small, model=config.FACE_DETECTION_MODEL
        )
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        results = []
        for face_encoding, face_location in zip(face_encodings, face_locations):
            # เปรียบเทียบกับใบหน้าที่ลงทะเบียน
            matches = face_recognition.compare_faces(
                self.known_encodings, face_encoding,
                tolerance=config.FACE_TOLERANCE
            )
            name = "Unknown"

            if True in matches:
                # ใช้ face distance เพื่อหาใบหน้าที่ใกล้เคียงที่สุด
                face_distances = face_recognition.face_distance(
                    self.known_encodings, face_encoding
                )
                best_match_index = np.argmin(face_distances)

                if matches[best_match_index]:
                    name = self.known_names[best_match_index]
                    confidence = 1 - face_distances[best_match_index]
                else:
                    confidence = 0
            else:
                confidence = 0

            # ขยายพิกัดกลับเป็นขนาดจริง
            scale = int(1 / config.FRAME_SCALE)
            top, right, bottom, left = face_location
            top *= scale
            right *= scale
            bottom *= scale
            left *= scale

            results.append({
                "name": name,
                "location": (top, right, bottom, left),
                "confidence": confidence if name != "Unknown" else 0
            })

        return results

    def process_recognition(self, recognized_faces):
        """
        ประมวลผลการจดจำและควบคุมสวิตช์
        ใช้ voting system เพื่อลด false positive
        """
        current_names = [f["name"] for f in recognized_faces if f["name"] != "Unknown"]

        # เก็บประวัติ 10 เฟรมล่าสุด
        self.detection_history.append(current_names)
        if len(self.detection_history) > 10:
            self.detection_history.pop(0)

        # นับจำนวนครั้งที่ตรวจพบในช่วง 10 เฟรมที่ผ่านมา
        all_detections = []
        for names in self.detection_history:
            all_detections.extend(names)

        detection_counts = Counter(all_detections)

        # ถ้าตรวจพบ >= 6/10 ครั้ง → ยืนยันว่าเป็นคนนั้นจริง
        confirmed_persons = []
        for name, count in detection_counts.items():
            if count >= 6:
                confirmed_persons.append(name)

        # ควบคุมสวิตช์ตามคนที่ยืนยันแล้ว
        for person in confirmed_persons:
            allowed_switches = self.access_control.get(person, [])
            for switch_name in allowed_switches:
                if not self.switch_ctrl.get_state(switch_name):
                    self.switch_ctrl.set_switch(switch_name, True)
                    print(f"💡 {person} → เปิด {switch_name}")

        return confirmed_persons

    def draw_overlay(self, frame, recognized_faces, confirmed_persons):
        """วาด overlay บนภาพ"""
        # วาดกรอบรอบใบหน้า
        for face in recognized_faces:
            top, right, bottom, left = face["location"]
            name = face["name"]
            confidence = face["confidence"]

            if name == "Unknown":
                color = config.COLORS["red"]
                label = "Unknown"
            elif name in confirmed_persons:
                color = config.COLORS["green"]
                label = f"{name} ({confidence:.0%})"
            else:
                color = config.COLORS["blue"]
                label = f"{name}? ({confidence:.0%})"

            # กรอบใบหน้า
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

            # พื้นหลังชื่อ
            cv2.rectangle(frame, (left, bottom - 30), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, label, (left + 6, bottom - 8),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                       config.COLORS["white"], 1)

        # แสดงสถานะสวิตช์
        status_lines = self.switch_ctrl.get_status_display()
        y_offset = 30
        cv2.putText(frame, "Switch Status:", (10, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                   config.COLORS["white"], 2)

        for i, line in enumerate(status_lines):
            y_offset += 28
            # เปลี่ยนสีตามสถานะ
            switch_name = list(config.GPIO_PINS.keys())[i]
            is_on = self.switch_ctrl.get_state(switch_name)
            color = config.COLORS["green"] if is_on else config.COLORS["red"]
            cv2.putText(frame, line, (10, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # แสดงจำนวนคนที่ยืนยันแล้ว
        y_offset += 40
        cv2.putText(frame, f"Confirmed: {', '.join(confirmed_persons) if confirmed_persons else 'None'}",
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                   config.COLORS["yellow"], 2)

        # แสดงคำแนะนำ
        h = frame.shape[0]
        cv2.putText(frame, "Keys: 1/2/3=Toggle Switch | A=All ON | O=All OFF | Q=Quit",
                   (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                   config.COLORS["white"], 1)

        return frame

    def run(self):
        """รันระบบจดจำใบหน้าและควบคุมสวิตช์"""
        print("\n" + "=" * 60)
        print("🏠 ระบบจดจำใบหน้า - Face Switch Control System")
        print("   ควบคุมสวิตช์ไฟฟ้า 220V ด้วยการจดจำใบหน้า")
        print("=" * 60)

        # โหลดข้อมูลใบหน้า
        if not self.load_faces():
            return

        # เปิดกล้อง
        print(f"\n📷 กำลังเปิดกล้อง...")
        camera = cv2.VideoCapture(config.CAMERA_INDEX)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)

        if not camera.isOpened():
            print("❌ ไม่สามารถเปิดกล้องได้!")
            return

        print("✅ เปิดกล้องสำเร็จ - ระบบพร้อมทำงาน")
        print("\n📌 คำแนะนำ:")
        print("   1, 2, 3 = สลับสวิตช์ด้วยมือ")
        print("   A = เปิดทั้งหมด | O = ปิดทั้งหมด")
        print("   Q = ออกจากโปรแกรม")

        confirmed_persons = []
        recognized_faces = []
        fps_time = time.time()
        fps = 0

        try:
            while True:
                ret, frame = camera.read()
                if not ret:
                    print("❌ ไม่สามารถอ่านภาพจากกล้องได้")
                    break

                self.frame_count += 1

                # ประมวลผลทุก N เฟรม เพื่อเพิ่มความเร็ว
                if self.frame_count % self.process_every_n_frames == 0:
                    recognized_faces = self.recognize_frame(frame)
                    confirmed_persons = self.process_recognition(recognized_faces)

                # คำนวณ FPS
                current_time = time.time()
                if current_time - fps_time >= 1.0:
                    fps = self.frame_count / (current_time - fps_time)
                    self.frame_count = 0
                    fps_time = current_time

                # วาด overlay
                display = self.draw_overlay(frame, recognized_faces, confirmed_persons)
                cv2.putText(display, f"FPS: {fps:.1f}",
                           (frame.shape[1] - 120, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                           config.COLORS["white"], 2)

                cv2.imshow("Face Switch Control System", display)

                # จัดการ keyboard input
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('1'):
                    self.switch_ctrl.toggle_switch("switch_1")
                elif key == ord('2'):
                    self.switch_ctrl.toggle_switch("switch_2")
                elif key == ord('3'):
                    self.switch_ctrl.toggle_switch("switch_3")
                elif key == ord('a'):
                    self.switch_ctrl.all_on()
                elif key == ord('o'):
                    self.switch_ctrl.all_off()

        except KeyboardInterrupt:
            print("\n⚠️  ได้รับ Ctrl+C - กำลังปิดโปรแกรม...")

        finally:
            self.switch_ctrl.cleanup()
            camera.release()
            cv2.destroyAllWindows()
            print("🏁 ปิดโปรแกรมเรียบร้อย")


def main():
    recognizer = FaceRecognizer()
    recognizer.run()


if __name__ == "__main__":
    main()
