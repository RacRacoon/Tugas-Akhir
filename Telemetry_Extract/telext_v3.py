"""
telext_v3.py
Merekam telemetri BeamNG.drive ke CSV, HANYA besaran yang juga terbaca dari
port OBD-II mobil uji (hasil pemindaian ELM327, 2 Des 2026):

    kolom CSV    sumber BeamNG (OutGauge)        padanan OBD-II (mode 01)
    ---------    ----------------------------    -------------------------------------
    speed_kmh    speed (m/s) x 3,6, DIBULATKAN   PID 0D  Kecepatan Kendaraan (km/jam bulat)
    rpm          rpm                             PID 0C  Putaran Mesin
    pedal_gas    throttle (input pedal 0..1)x100 PID 49  Posisi Pedal Akselerator D
                                                 (cadangan 4A), dikoreksi ke 0..100 %

accel_ms2 TIDAK direkam: dihitung di Dataset.py dari selisih speed_kmh yang
sudah dibulatkan (sama seperti di mobil, karena OBD-II tidak punya PID
akselerasi). Kelas AccelEstimator di bawah dipakai telemetry.py untuk
menghitungnya secara live dengan aturan yang sama.

Beda dari telext_v2.py:
  - MotionSim (akselerasi lateral, laju yaw, estimasi kemudi) DIHAPUS: tidak
    ada padanannya di OBD-II mobil uji.
  - gear (PID A4) dan pedal rem tidak didukung mobil uji, jadi tidak direkam.
  - speed_kmh dibulatkan ke 1 km/jam supaya resolusinya sama dengan PID 0D.
  - kolom 'throttle' diganti nama 'pedal_gas' supaya tidak tertukar dengan
    PID 11 (posisi katup throttle yang diatur ECU, bukan injakan pedal).

Aktifkan di BeamNG.drive: Options > Other > Protocols > OutGauge,
IP 127.0.0.1, port 4444.
"""

import csv
import os
import select
import socket
import struct
import sys
import time
from collections import deque

# ============================================================
# KONFIGURASI
# ============================================================
OUTGAUGE_ADDR    = ('127.0.0.1', 4444)
CSV_FILE         = 'Extracted_v3.csv'
RATE_HZ          = 10.0    # sama dengan laju aliran data OBD-II (10,3 Hz terukur)
STALE_S          = 0.5     # paket lebih tua dari ini dianggap tidak ada
OUTGAUGE_MIN_LEN = 52      # sampai field throttle (offset 48 + 4)

SPEED_RES_KMH = 1.0        # resolusi PID 0D
ACCEL_MA_LEN  = 3          # m pada Persamaan moving average (Tabel hyperparameter)
ACCEL_CLIP    = 15.0       # m/s^2

FIELDS = ['timestamp', 'car', 'speed_kmh', 'rpm', 'pedal_gas']


# ============================================================
# FITUR (dipakai bersama oleh perekam & telemetry.py)
# ============================================================
def quantize_speed(speed_kmh: float) -> float:
    """Bulatkan kecepatan ke resolusi PID 0D (1 km/jam)."""
    return float(round(speed_kmh / SPEED_RES_KMH) * SPEED_RES_KMH)


class AccelEstimator:
    """
    Akselerasi longitudinal dari selisih kecepatan, aturan SAMA dengan
    Dataset.add_accel_from_speed() dan OBDPoller._update_accel():
        a_i = (v_i - v_{i-1}) / (t_i - t_{i-1}),  v dalam m/s (sudah dibulatkan)
        accel = rata-rata ACCEL_MA_LEN nilai a terakhir, di-clip +-ACCEL_CLIP
    """

    def __init__(self, ma_len: int = ACCEL_MA_LEN, clip: float = ACCEL_CLIP):
        self.hist = deque(maxlen=ma_len)
        self.clip = clip
        self.prev = None   # (v m/s, t)

    def reset(self):
        self.hist.clear()
        self.prev = None

    def update(self, speed_kmh: float, t: float) -> float:
        v = speed_kmh / 3.6
        if self.prev is not None:
            dt = t - self.prev[1]
            if dt > 1e-3:
                self.hist.append((v - self.prev[0]) / dt)
        self.prev = (v, t)
        a = sum(self.hist) / len(self.hist) if self.hist else 0.0
        return max(-self.clip, min(self.clip, a))

    @property
    def ready(self) -> bool:
        return len(self.hist) == self.hist.maxlen


# ============================================================
# PARSER
# ============================================================
def parse_outgauge(data: bytes) -> dict:
    car_name = data[4:8].decode('ascii', errors='ignore').strip('\x00')
    speed_ms = struct.unpack_from('<f', data, 12)[0]
    rpm      = struct.unpack_from('<f', data, 16)[0]
    pedal    = struct.unpack_from('<f', data, 48)[0]   # OutGauge 'throttle' = input pedal gas 0..1
    return {
        'car':       car_name,
        'speed_kmh': quantize_speed(speed_ms * 3.6),
        'rpm':       int(rpm),
        'pedal_gas': round(min(max(pedal, 0.0), 1.0) * 100.0, 2),
    }


def make_socket(addr) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(addr)
    s.setblocking(False)
    return s


# ============================================================
# REKAM
# ============================================================
def check_header(path: str):
    """Hentikan jika CSV lama punya skema kolom berbeda (hindari file campur)."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return
    with open(path, newline='') as f:
        header = next(csv.reader(f), [])
    if header != FIELDS:
        sys.exit(f'Header {path} beda dengan skema v3 {FIELDS}. Pakai nama file lain atau hapus file lama.')


def record(csv_file: str = CSV_FILE):
    check_header(csv_file)
    g_sock = make_socket(OUTGAUGE_ADDR)

    interval  = 1.0 / RATE_HZ
    latest_g  = None
    t_g       = 0.0
    next_tick = time.perf_counter() + interval
    saved = skipped = 0
    is_new = not os.path.isfile(csv_file) or os.path.getsize(csv_file) == 0

    print(f'Recording ke {csv_file} ({RATE_HZ:.0f} Hz, kolom {FIELDS}). Ctrl+C untuk berhenti.\n')

    with open(csv_file, mode='a', newline='', buffering=1) as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if is_new:
            writer.writeheader()

        try:
            while True:
                timeout = max(0.0, next_tick - time.perf_counter())
                ready, _, _ = select.select([g_sock], [], [], timeout)
                if ready:
                    raw, _ = g_sock.recvfrom(1024)
                    if len(raw) >= OUTGAUGE_MIN_LEN:
                        latest_g, t_g = parse_outgauge(raw), time.perf_counter()

                now = time.perf_counter()
                if now < next_tick:
                    continue
                next_tick = now + interval if now - next_tick > interval else next_tick + interval

                if latest_g is None or now - t_g > STALE_S:
                    skipped += 1
                    print(f'\rMenunggu OutGauge... (dilewati: {skipped})', end='', flush=True)
                    continue

                row = {'timestamp': round(time.time(), 6), **latest_g}
                writer.writerow(row)
                saved += 1
                print(f"\rSAVED {saved:>6} | {row['speed_kmh']:>4.0f} km/h"
                      f" | RPM {row['rpm']:>5d} | PEDAL {row['pedal_gas']:>5.1f}%",
                      end='', flush=True)

        except KeyboardInterrupt:
            print(f'\nBerhenti. {saved} baris tersimpan di {csv_file}.')
        finally:
            g_sock.close()


if __name__ == '__main__':
    record(sys.argv[1] if len(sys.argv) > 1 else CSV_FILE)
