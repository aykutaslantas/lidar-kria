"""
Adim 1: XM430-W210-T ile haberlesme testi.
Motor HAREKET ETMEZ. Sadece ping atar, registerlari okur ve LED'i yakip sondurur.

Calistirmadan once:
  - DYNAMIXEL Wizard'i KAPATIN (ayni portu iki program ayni anda kullanamaz)
  - Motorun 12V beslemesi acik olsun
  - Asagidaki PORT degerini kendi COM portunuzla degistirin
"""

import time
from dynamixel_sdk import PortHandler, PacketHandler, COMM_SUCCESS

# ---------------- Ayarlar ----------------
PORT = "COM3"        # Windows: Aygit Yoneticisi > Baglanti noktalari. Linux: "/dev/ttyUSB0"
BAUDRATE = 57600     # Fabrika ayari
MOTOR_ID = 1         # Fabrika ayari
PROTOCOL = 2.0

# ---------------- Control Table adresleri (XM430) ----------------
ADDR_MODEL_NUMBER      = 0    # 2 byte
ADDR_OPERATING_MODE    = 11   # 1 byte
ADDR_TORQUE_ENABLE     = 64   # 1 byte
ADDR_LED               = 65   # 1 byte
ADDR_HW_ERROR_STATUS   = 70   # 1 byte
ADDR_PRESENT_POSITION  = 132  # 4 byte (isaretli)
ADDR_PRESENT_VOLTAGE   = 144  # 2 byte, birim 0.1 V
ADDR_PRESENT_TEMP      = 146  # 1 byte, birim 1 derece C

OPERATING_MODES = {0: "Akim", 1: "Hiz", 3: "Pozisyon", 4: "Extended Pozisyon",
                   5: "Akim tabanli Pozisyon", 16: "PWM"}


def kontrol(packet, sonuc, hata, islem):
    """Haberlesme veya motor hatasi varsa ekrana yazar."""
    if sonuc != COMM_SUCCESS:
        print(f"[HATA] {islem}: {packet.getTxRxResult(sonuc)}")
        return False
    if hata != 0:
        print(f"[MOTOR HATASI] {islem}: {packet.getRxPacketError(hata)}")
    return True


def isaretli_32(deger):
    """4 byte'lik okumayi isaretli tam sayiya cevirir (negatif pozisyonlar icin)."""
    return deger - (1 << 32) if deger >= (1 << 31) else deger


def main():
    port = PortHandler(PORT)
    packet = PacketHandler(PROTOCOL)

    if not port.openPort():
        print(f"{PORT} acilamadi. Port adi dogru mu? Wizard kapali mi?")
        return
    if not port.setBaudRate(BAUDRATE):
        print("Baudrate ayarlanamadi.")
        port.closePort()
        return
    print(f"{PORT} acildi, baudrate {BAUDRATE}")

    try:
        # 1) Ping
        model, sonuc, hata = packet.ping(port, MOTOR_ID)
        if not kontrol(packet, sonuc, hata, "Ping"):
            print("Motor bulunamadi. 12V acik mi, ID ve baudrate dogru mu?")
            return
        print(f"Motor bulundu! ID={MOTOR_ID}, model numarasi={model} (XM430-W210 = 1030)")

        # 2) Registerlari oku
        mod, s, h = packet.read1ByteTxRx(port, MOTOR_ID, ADDR_OPERATING_MODE)
        if kontrol(packet, s, h, "Operating Mode"):
            print(f"Operating Mode : {mod} ({OPERATING_MODES.get(mod, 'bilinmiyor')})")

        tork, s, h = packet.read1ByteTxRx(port, MOTOR_ID, ADDR_TORQUE_ENABLE)
        if kontrol(packet, s, h, "Torque Enable"):
            print(f"Torque Enable  : {tork}")

        poz, s, h = packet.read4ByteTxRx(port, MOTOR_ID, ADDR_PRESENT_POSITION)
        if kontrol(packet, s, h, "Present Position"):
            poz = isaretli_32(poz)
            print(f"Pozisyon       : {poz} adim  (~{poz * 360 / 4096:.1f} derece)")

        volt, s, h = packet.read2ByteTxRx(port, MOTOR_ID, ADDR_PRESENT_VOLTAGE)
        if kontrol(packet, s, h, "Present Input Voltage"):
            print(f"Besleme        : {volt / 10:.1f} V")

        sicaklik, s, h = packet.read1ByteTxRx(port, MOTOR_ID, ADDR_PRESENT_TEMP)
        if kontrol(packet, s, h, "Present Temperature"):
            print(f"Sicaklik       : {sicaklik} C")

        hw, s, h = packet.read1ByteTxRx(port, MOTOR_ID, ADDR_HW_ERROR_STATUS)
        if kontrol(packet, s, h, "Hardware Error Status"):
            print(f"Donanim hatasi : {'yok' if hw == 0 else bin(hw)}")

        # 3) LED'i 3 kez yak-sondur
        print("LED yanip sonuyor...")
        for _ in range(3):
            packet.write1ByteTxRx(port, MOTOR_ID, ADDR_LED, 1)
            time.sleep(0.3)
            packet.write1ByteTxRx(port, MOTOR_ID, ADDR_LED, 0)
            time.sleep(0.3)

        # 4) Elle cevirip pozisyonu izleme (tork kapaliysa)
        if tork == 0:
            print("\nMotoru elle cevirin, 5 saniye boyunca pozisyon okunacak...")
            bitis = time.time() + 5
            while time.time() < bitis:
                poz, s, h = packet.read4ByteTxRx(port, MOTOR_ID, ADDR_PRESENT_POSITION)
                if s == COMM_SUCCESS:
                    poz = isaretli_32(poz)
                    print(f"\r  Pozisyon: {poz:6d} adim  ({poz * 360 / 4096:7.1f} derece)", end="")
                time.sleep(0.05)
            print()

        print("\nTest tamam.")
    finally:
        port.closePort()


if __name__ == "__main__":
    main()
