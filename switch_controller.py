# ============================================================
# switch_controller.py - ควบคุมสวิตช์ไฟฟ้า
# Switch Controller Module (Simulation + Raspberry Pi GPIO)
# ============================================================

import time
import config

class SwitchController:
    """
    ควบคุมสวิตช์ไฟฟ้า 3 ชุด
    - Simulation mode: แสดงสถานะบนหน้าจอ
    - Raspberry Pi mode: ควบคุมผ่าน GPIO → Relay → Transmitter
    """

    def __init__(self):
        self.switch_states = {}
        self.last_triggered = {}

        # สร้างสถานะเริ่มต้นสำหรับแต่ละสวิตช์
        for switch_name in config.GPIO_PINS:
            self.switch_states[switch_name] = False  # OFF
            self.last_triggered[switch_name] = 0

        if config.MODE == "raspberry_pi":
            self._init_gpio()
        else:
            print("=" * 50)
            print("🔌 โหมดจำลอง (Simulation Mode)")
            print("   ไม่ได้เชื่อมต่อ GPIO จริง")
            print("   สถานะสวิตช์จะแสดงบนหน้าจอ")
            print("=" * 50)

    def _init_gpio(self):
        """ตั้งค่า GPIO สำหรับ Raspberry Pi"""
        try:
            import RPi.GPIO as GPIO
            self.GPIO = GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)

            for switch_name, pin in config.GPIO_PINS.items():
                GPIO.setup(pin, GPIO.OUT)
                GPIO.output(pin, GPIO.LOW)  # เริ่มต้น OFF
                print(f"✅ GPIO Pin {pin} ({switch_name}) initialized")

        except ImportError:
            print("⚠️  RPi.GPIO not found - switching to simulation mode")
            config.MODE = "simulation"
        except Exception as e:
            print(f"⚠️  GPIO Error: {e} - switching to simulation mode")
            config.MODE = "simulation"

    def toggle_switch(self, switch_name):
        """สลับสถานะสวิตช์ (ON ↔ OFF)"""
        if switch_name not in self.switch_states:
            print(f"❌ ไม่พบสวิตช์: {switch_name}")
            return False

        current_time = time.time()
        # ป้องกันการกดซ้ำเร็วเกินไป (debounce 2 วินาที)
        if current_time - self.last_triggered.get(switch_name, 0) < 2:
            return self.switch_states[switch_name]

        self.switch_states[switch_name] = not self.switch_states[switch_name]
        self.last_triggered[switch_name] = current_time

        new_state = self.switch_states[switch_name]
        state_text = "🟢 ON" if new_state else "🔴 OFF"

        if config.MODE == "raspberry_pi":
            pin = config.GPIO_PINS[switch_name]
            self.GPIO.output(pin, self.GPIO.HIGH if new_state else self.GPIO.LOW)
            print(f"⚡ {switch_name} (GPIO {pin}): {state_text}")
        else:
            print(f"⚡ {switch_name}: {state_text} (simulation)")

        return new_state

    def set_switch(self, switch_name, state):
        """ตั้งค่าสวิตช์ตรงๆ (True = ON, False = OFF)"""
        if switch_name not in self.switch_states:
            return False

        if self.switch_states[switch_name] == state:
            return state  # ไม่ต้องเปลี่ยน

        return self.toggle_switch(switch_name)

    def get_state(self, switch_name):
        """ดูสถานะสวิตช์"""
        return self.switch_states.get(switch_name, False)

    def get_all_states(self):
        """ดูสถานะสวิตช์ทั้งหมด"""
        return dict(self.switch_states)

    def all_off(self):
        """ปิดสวิตช์ทั้งหมด"""
        for switch_name in self.switch_states:
            self.set_switch(switch_name, False)
        print("🔴 ปิดสวิตช์ทั้งหมดแล้ว")

    def all_on(self):
        """เปิดสวิตช์ทั้งหมด"""
        for switch_name in self.switch_states:
            self.set_switch(switch_name, True)
        print("🟢 เปิดสวิตช์ทั้งหมดแล้ว")

    def cleanup(self):
        """ทำความสะอาด GPIO เมื่อจบโปรแกรม"""
        self.all_off()
        if config.MODE == "raspberry_pi":
            try:
                self.GPIO.cleanup()
                print("✅ GPIO cleanup completed")
            except:
                pass

    def get_status_display(self):
        """สร้างข้อความแสดงสถานะสำหรับ overlay บนภาพ"""
        lines = []
        switch_labels = {
            "switch_1": "Floor 1 - Living Room",
            "switch_2": "Floor 1 - Kitchen",
            "switch_3": "Floor 2 - Bedroom",
        }
        for switch_name, state in self.switch_states.items():
            label = switch_labels.get(switch_name, switch_name)
            icon = "ON " if state else "OFF"
            lines.append(f"{label}: {icon}")
        return lines
