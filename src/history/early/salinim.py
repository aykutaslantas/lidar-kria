"""
Adim 2: Lidar tick'i zamanlayiciyla taklit edilerek 180 derece salinim.

Her "tick"te (lidar bir turu bitirdiginde):
  1) Motorun su anki pozisyonu okunur  -> biten lidar turu bu aciyla etiketlenir
  2) Motor bir adim (64 encoder adimi = 5.625 derece) ilerletilir
  3) Uca gelince yon degisir (0 -> 180 -> 0 ...)

Lidar geldiginde degisecek tek sey: zamanlayici yerine lidar tick'inde
tarayici.adim_at() cagirmak.

Calistirmadan once: Wizard KAPALI, 12V ACIK, motor serbestce donebilir durumda.
Durdurmak icin: Ctrl+C
"""

import csv
import time
from dynamixel_sdk import PortHandler, PacketHandler, COMM_SUCCESS

# ---------------- Baglanti ----------------
PORT = "COM4"
BAUDRATE = 57600
MOTOR_ID = 0

# ---------------- Tarama ayarlari ----------------
ADIM = 64              # encoder adimi / tick  (64 * 360/4096 = 5.625 derece)
ADIM_SAYISI = 32       # supurme basina adim (32 * 5.625 = 180 derece)
BASLANGIC = 1024       # supurmenin baslangic pozisyonu (~90 derece). Bitis = 1024 + 2048 = 3072
LIDAR_HZ = 7.0         # YDLIDAR X2 tipik tur frekansi -> tick araligi ~143 ms
SUPURME = 2            # kac supurme yapilsin (2 = 0->180->0). Sonsuz icin None

# Hareket profili. Adimin bir sonraki tick'ten ONCE bitmesi lazim.
PROFILE_VELOCITY = 200       # birim 0.229 rpm  -> ~46 rpm
PROFILE_ACCELERATION = 300   # birim 214.577 rev/min^2
TOLERANS = 3                 # hedefe bu kadar adim yaklasinca "oturdu" sayilir

LOG_DOSYASI = "tarama_log.csv"

# ---------------- Control Table (XM430) ----------------
ADDR_OPERATING_MODE = 11
ADDR_TORQUE_ENABLE = 64
ADDR_HW_ERROR_STATUS = 70
ADDR_PROFILE_ACCELERATION = 108
ADDR_PROFILE_VELOCITY = 112
ADDR_GOAL_POSITION = 116
ADDR_PRESENT_POSITION = 132

MOD_POZISYON = 3


def isaretli_32(deger):
    return deger - (1 << 32) if deger >= (1 << 31) else deger


def derece(poz):
    return poz * 360.0 / 4096


class Motor:
    """DYNAMIXEL SDK cagrilarini saran basit sinif."""

    def __init__(self, port_adi, baud, motor_id):
        self.id = motor_id
        self.port = PortHandler(port_adi)
        self.packet = PacketHandler(2.0)
        if not self.port.openPort():
            raise RuntimeError(f"{port_adi} acilamadi. Wizard kapali mi?")
        if not self.port.setBaudRate(baud):
            raise RuntimeError("Baudrate ayarlanamadi.")

    # Ara sira kaybolan cevap paketleri icin tekrar deneme sayisi
    DENEME = 3
    hata_sayaci = 0   # toplam kac kez tekrar denemek gerekti

    def _calistir(self, fonk, islem):
        """
        SDK cagrisini calistirir. Cevap paketi gelmezse (zaman asimi, gurultu)
        birkac kez tekrar dener; hepsi basarisizsa hata firlatir.
        fonk() -> (sonuc, hata) veya (deger, sonuc, hata) dondurur.
        """
        for deneme in range(1, self.DENEME + 1):
            cikti = fonk()
            sonuc, hata = cikti[-2], cikti[-1]
            if sonuc == COMM_SUCCESS:
                if hata != 0:
                    print(f"[MOTOR UYARISI] {islem}: {self.packet.getRxPacketError(hata)}")
                return cikti[0] if len(cikti) == 3 else None
            Motor.hata_sayaci += 1
            print(f"[UYARI] {islem}: {self.packet.getTxRxResult(sonuc)} "
                  f"(deneme {deneme}/{self.DENEME})")
            time.sleep(0.005)
        raise RuntimeError(f"{islem}: {self.DENEME} denemede de cevap alinamadi. "
                           f"12V kaynak akim limitine dayaniyor mu? Kablolar saglam mi?")

    def yaz1(self, adres, deger, islem=""):
        self._calistir(lambda: self.packet.write1ByteTxRx(self.port, self.id, adres, deger),
                       islem or f"yaz1 @{adres}")

    def yaz4(self, adres, deger, islem=""):
        self._calistir(lambda: self.packet.write4ByteTxRx(self.port, self.id, adres,
                                                          deger & 0xFFFFFFFF),
                       islem or f"yaz4 @{adres}")

    def oku1(self, adres, islem=""):
        return self._calistir(lambda: self.packet.read1ByteTxRx(self.port, self.id, adres),
                              islem or f"oku1 @{adres}")

    def pozisyon(self):
        d = self._calistir(lambda: self.packet.read4ByteTxRx(self.port, self.id,
                                                             ADDR_PRESENT_POSITION),
                           "Present Position")
        return isaretli_32(d)

    def git(self, hedef):
        self.yaz4(ADDR_GOAL_POSITION, hedef, "Goal Position")

    def hazirla(self):
        # Mod ve EEPROM ayarlari sadece tork kapaliyken yazilabilir
        self.yaz1(ADDR_TORQUE_ENABLE, 0, "Torque OFF")
        if self.oku1(ADDR_OPERATING_MODE) != MOD_POZISYON:
            self.yaz1(ADDR_OPERATING_MODE, MOD_POZISYON, "Operating Mode")
        self.yaz4(ADDR_PROFILE_ACCELERATION, PROFILE_ACCELERATION, "Profile Acceleration")
        self.yaz4(ADDR_PROFILE_VELOCITY, PROFILE_VELOCITY, "Profile Velocity")
        self.yaz1(ADDR_TORQUE_ENABLE, 1, "Torque ON")

    def bekle_hedefe(self, hedef, zaman_asimi=5.0):
        bitis = time.perf_counter() + zaman_asimi
        while time.perf_counter() < bitis:
            if abs(self.pozisyon() - hedef) <= TOLERANS:
                return True
            time.sleep(0.01)
        return False

    def kapat(self):
        self.port.closePort()


class Tarayici:
    """
    'Divider' mantigi: her tick'te sayac bir artar/azalir.
    k = 0 .. ADIM_SAYISI arasinda yukari-asagi sayan sayac.
    """

    def __init__(self, motor):
        self.motor = motor
        self.k = 0
        self.yon = +1
        self.supurme_no = 0

    @property
    def hedef(self):
        return BASLANGIC + self.k * ADIM

    def baslangica_git(self):
        self.motor.git(self.hedef)
        if not self.motor.bekle_hedefe(self.hedef):
            raise RuntimeError("Baslangic pozisyonuna ulasilamadi.")

    def adim_at(self):
        """Lidar tick'inde cagrilir. Biten turun etiket acisini ve yeni hedefi dondurur."""
        etiket = self.motor.pozisyon()        # biten lidar turu bu aciyla alindi
        sonraki = self.k + self.yon
        if sonraki < 0 or sonraki > ADIM_SAYISI:  # uca gelindi -> yon degistir
            self.yon = -self.yon
            self.supurme_no += 1
            sonraki = self.k + self.yon
        self.k = sonraki
        self.motor.git(self.hedef)
        return etiket, self.hedef


def main():
    periyot = 1.0 / LIDAR_HZ
    motor = Motor(PORT, BAUDRATE, MOTOR_ID)
    try:
        motor.hazirla()
        tarayici = Tarayici(motor)
        print(f"Baslangica gidiliyor: {tarayici.hedef} ({derece(tarayici.hedef):.1f} derece)")
        tarayici.baslangica_git()

        print(f"Tick araligi {periyot*1000:.0f} ms, adim {derece(ADIM):.3f} derece, "
              f"supurme {derece(ADIM*ADIM_SAYISI):.0f} derece. Durdurmak icin Ctrl+C\n")
        print(f"{'tick':>5} {'sup':>3} {'etiket(adim)':>12} {'etiket(der)':>11} "
              f"{'yeni hedef':>10} {'oturma ms':>9}")

        with open(LOG_DOSYASI, "w", newline="") as f:
            log = csv.writer(f)
            log.writerow(["tick", "zaman_s", "supurme", "etiket_adim", "etiket_derece",
                          "yeni_hedef", "oturma_ms"])

            t0 = time.perf_counter()
            sonraki_tick = t0 + periyot
            tick = 0
            gecikme_uyarisi = 0

            while SUPURME is None or tarayici.supurme_no < SUPURME:
                # ---- Tick'i bekle (lidar gelince burasi lidar sinyali olacak) ----
                while time.perf_counter() < sonraki_tick:
                    time.sleep(0.001)
                tick_zamani = time.perf_counter()
                sonraki_tick += periyot   # birikmeyen zamanlama

                # ---- Tick geldi: adim at ----
                etiket, hedef = tarayici.adim_at()

                # ---- Bir sonraki tick'e kadar hedefe ne zaman oturdugunu olc ----
                oturma_ms = None
                while time.perf_counter() < sonraki_tick - 0.005:
                    if abs(motor.pozisyon() - hedef) <= TOLERANS:
                        oturma_ms = (time.perf_counter() - tick_zamani) * 1000
                        break
                    time.sleep(0.002)   # hatti surekli mesgul etmeyelim

                if oturma_ms is None:
                    gecikme_uyarisi += 1

                tick += 1
                oturma_str = f"{oturma_ms:.0f}" if oturma_ms is not None else "YETISMEDI"
                print(f"{tick:5d} {tarayici.supurme_no:3d} {etiket:12d} {derece(etiket):11.2f} "
                      f"{hedef:10d} {oturma_str:>9}")
                log.writerow([tick, f"{tick_zamani - t0:.4f}", tarayici.supurme_no, etiket,
                              f"{derece(etiket):.3f}", hedef,
                              f"{oturma_ms:.1f}" if oturma_ms is not None else ""])

        print(f"\nBitti. {tick} tick, {gecikme_uyarisi} tanesinde motor tick'e yetismedi.")
        print(f"Haberlesme tekrar denemesi: {Motor.hata_sayaci}")
        print(f"Log: {LOG_DOSYASI}")

    except KeyboardInterrupt:
        print("\nKullanici durdurdu.")
    finally:
        # Tork acik birakiliyor ki lidar oldugu yerde dursun. Kapatmak icin Wizard'i kullanin.
        motor.kapat()


if __name__ == "__main__":
    main()
