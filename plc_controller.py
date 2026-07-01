# ============================================================
# plc_controller.py - ควบคุมวงจร PLC Transmitter
# PLC Frequency Controller for Power Line Communication
# ============================================================
# ส่งสัญญาณความถี่ 30/40/50 Hz ผ่าน GPIO → Transmitter
# เพื่อควบคุม Receiver + สวิตช์ไฟห้องแต่ละคน
# ============================================================
#
# หมายเหตุสำคัญเรื่อง PWM กับ Face Recognition:
#   RPi.GPIO ใช้ C-level thread สำหรับ Software PWM
#   ดังนั้น Python code (Face Recognition) จะไม่ block
#   หรือทำให้ความถี่ PWM เพี้ยน เพราะทำงานคนละ thread กัน
#   GPIO 18/19 รองรับ Hardware PWM ซึ่งแม่นยำยิ่งขึ้น
# ============================================================

import time
import plc_config as cfg


def _timestamp():
    """สร้าง timestamp สำหรับ debug log"""
    return time.strftime("%H:%M:%S")


class PLCController:
    """
    ควบคุมวงจร Transmitter 3 ตัว ผ่าน GPIO PWM
    แต่ละ Transmitter ส่งความถี่ต่างกัน (30/40/50 Hz)
    ผ่านสายไฟ 220V ไปยัง Receiver ที่กรองความถี่ตรง
    """

    def __init__(self):
        self.switch_states = {i: False for i in range(cfg.MAX_PERSONS)}
        self.pwm_objects = {}
        self.gpio_available = False

        print(f"  [{_timestamp()}] [PLC] Initializing PLCController...")
        print(f"  [{_timestamp()}] [PLC] Mode: {cfg.MODE}")

        if cfg.MODE == "raspberry_pi":
            self._init_gpio()
        else:
            print(f"  [{_timestamp()}] [PLC] === SIMULATION MODE ===")
            print(f"  [{_timestamp()}] [PLC] GPIO ไม่ได้เชื่อมต่อ (จำลองสถานะเท่านั้น)")

        # แสดง frequency map
        for pid in range(cfg.MAX_PERSONS):
            freq = cfg.PLC_FREQUENCIES.get(pid, 0)
            pin = cfg.GPIO_PINS.get(pid, "N/A")
            print(f"  [{_timestamp()}] [PLC] Person {pid+1} -> {freq} Hz -> GPIO {pin}")

    def _init_gpio(self):
        """ตั้งค่า GPIO PWM สำหรับ Raspberry Pi 4"""
        try:
            import RPi.GPIO as GPIO
            self.GPIO = GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)

            for person_id, pin in cfg.GPIO_PINS.items():
                freq = cfg.PLC_FREQUENCIES[person_id]
                GPIO.setup(pin, GPIO.OUT)
                GPIO.output(pin, GPIO.LOW)
                # สร้าง PWM object ด้วยความถี่ที่กำหนด
                pwm = GPIO.PWM(pin, freq)
                self.pwm_objects[person_id] = pwm
                print(f"  [{_timestamp()}] [GPIO] Pin {pin} setup OK -> PWM {freq} Hz ready")

            self.gpio_available = True
            print(f"  [{_timestamp()}] [GPIO] PLC Controller พร้อมใช้งาน (Hardware PWM)")

        except ImportError:
            print(f"  [{_timestamp()}] [GPIO] RPi.GPIO ไม่พบ -> fallback simulation")
            cfg.MODE = "simulation"
        except Exception as e:
            print(f"  [{_timestamp()}] [GPIO] Error: {e} -> fallback simulation")
            cfg.MODE = "simulation"

    # ---------------------------------------------------------
    #  เปิด / ปิด สัญญาณ PWM
    # ---------------------------------------------------------

    def switch_on(self, person_id):
        """เปิดไฟ: เริ่มส่ง PWM ที่ความถี่กำหนด"""
        if person_id not in self.switch_states:
            return
        if self.switch_states[person_id]:
            return  # เปิดอยู่แล้ว ไม่ต้องสั่งซ้ำ

        self.switch_states[person_id] = True
        freq = cfg.PLC_FREQUENCIES.get(person_id, 0)
        pin = cfg.GPIO_PINS.get(person_id, "N/A")

        if self.gpio_available and person_id in self.pwm_objects:
            self.pwm_objects[person_id].start(50)  # duty cycle 50%
            print(f"  [{_timestamp()}] [PLC] >>> START PWM | Person {person_id+1} | {freq} Hz | GPIO {pin} | duty=50%")
        else:
            print(f"  [{_timestamp()}] [SIM] >>> START PWM | Person {person_id+1} | {freq} Hz | GPIO {pin}")

    def switch_off(self, person_id):
        """ปิดไฟ: หยุดส่ง PWM"""
        if person_id not in self.switch_states:
            return
        if not self.switch_states[person_id]:
            return  # ปิดอยู่แล้ว ไม่ต้องสั่งซ้ำ

        self.switch_states[person_id] = False
        freq = cfg.PLC_FREQUENCIES.get(person_id, 0)
        pin = cfg.GPIO_PINS.get(person_id, "N/A")

        if self.gpio_available and person_id in self.pwm_objects:
            self.pwm_objects[person_id].stop()
            print(f"  [{_timestamp()}] [PLC] <<< STOP  PWM | Person {person_id+1} | {freq} Hz | GPIO {pin}")
        else:
            print(f"  [{_timestamp()}] [SIM] <<< STOP  PWM | Person {person_id+1} | {freq} Hz | GPIO {pin}")

    def stop_pwm(self, person_id):
        """
        หยุดส่งสัญญาณ PWM ของคนที่ระบุ
        ใช้เมื่อกล้องไม่พบใบหน้าของคนนั้นแล้ว
        """
        if person_id not in self.switch_states:
            print(f"  [{_timestamp()}] [PLC] stop_pwm: person_id {person_id} ไม่ถูกต้อง")
            return

        freq = cfg.PLC_FREQUENCIES.get(person_id, 0)
        pin = cfg.GPIO_PINS.get(person_id, "N/A")

        if self.gpio_available and person_id in self.pwm_objects:
            self.pwm_objects[person_id].stop()

        was_on = self.switch_states[person_id]
        self.switch_states[person_id] = False

        if was_on:
            print(f"  [{_timestamp()}] [PLC] <<< STOP  PWM (no face) | Person {person_id+1} | {freq} Hz | GPIO {pin}")

    def stop_all_pwm(self):
        """หยุดสัญญาณ PWM ทั้งหมด (เมื่อไม่พบใบหน้าใดเลย)"""
        any_stopped = False
        for pid in range(cfg.MAX_PERSONS):
            if self.switch_states[pid]:
                self.stop_pwm(pid)
                any_stopped = True
        if any_stopped:
            print(f"  [{_timestamp()}] [PLC] === ALL PWM STOPPED (no face detected) ===")

    def set_switch(self, person_id, state):
        """ตั้งค่าสวิตช์ True=ON, False=OFF"""
        if state:
            self.switch_on(person_id)
        else:
            self.stop_pwm(person_id)

    # ---------------------------------------------------------
    #  สถานะ
    # ---------------------------------------------------------

    def get_state(self, person_id):
        return self.switch_states.get(person_id, False)

    def get_all_states(self):
        return dict(self.switch_states)

    def print_status(self, label_names=None):
        """แสดงสถานะปัจจุบันทั้งหมดออก Terminal"""
        print(f"  [{_timestamp()}] [PLC] --- Current Status ---")
        for pid in range(cfg.MAX_PERSONS):
            name = (label_names or {}).get(pid, f"Person_{pid+1}")
            freq = cfg.PLC_FREQUENCIES.get(pid, 0)
            pin = cfg.GPIO_PINS.get(pid, "N/A")
            state = "ON (sending)" if self.switch_states.get(pid, False) else "OFF"
            print(f"  [{_timestamp()}] [PLC]   {name}: {state} | {freq} Hz | GPIO {pin}")
        print(f"  [{_timestamp()}] [PLC] -------------------------")

    # ---------------------------------------------------------
    #  Cleanup
    # ---------------------------------------------------------

    def all_off(self):
        """ปิดสวิตช์ทั้งหมด"""
        for pid in range(cfg.MAX_PERSONS):
            self.stop_pwm(pid)

    def cleanup(self):
        """
        ทำความสะอาด GPIO เมื่อจบโปรแกรม
        - หยุด PWM ทุกช่อง
        - คืน GPIO pins กลับสู่สถานะปกติ
        """
        print(f"  [{_timestamp()}] [PLC] Cleanup: stopping all PWM signals...")

        # หยุด PWM ทุกตัว
        for pid in range(cfg.MAX_PERSONS):
            freq = cfg.PLC_FREQUENCIES.get(pid, 0)
            pin = cfg.GPIO_PINS.get(pid, "N/A")
            if self.gpio_available and pid in self.pwm_objects:
                try:
                    self.pwm_objects[pid].stop()
                except Exception:
                    pass
            self.switch_states[pid] = False
            print(f"  [{_timestamp()}] [PLC]   Person {pid+1} ({freq} Hz, GPIO {pin}) -> STOPPED")

        # คืน GPIO
        if self.gpio_available:
            try:
                self.GPIO.cleanup()
                print(f"  [{_timestamp()}] [GPIO] GPIO.cleanup() OK - pins released")
            except Exception as e:
                print(f"  [{_timestamp()}] [GPIO] GPIO.cleanup() error: {e}")

        print(f"  [{_timestamp()}] [PLC] Cleanup completed.")

    def get_status_text(self, label_names):
        """สร้างข้อความสถานะสำหรับแสดงบนหน้าจอ"""
        lines = []
        for pid in range(cfg.MAX_PERSONS):
            name = label_names.get(pid, f"Person_{pid+1}")
            freq = cfg.PLC_FREQUENCIES.get(pid, 0)
            state = "ON" if self.switch_states.get(pid, False) else "OFF"
            lines.append(f"{name} ({freq}Hz): {state}")
        return lines
