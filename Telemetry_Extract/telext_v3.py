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

Pemakaian (satu perintah = satu sesi = satu file baru, tidak pernah menimpa):
    python Telemetry_Extract/telext_v3.py normal --driver rakan
    python Telemetry_Extract/telext_v3.py racing --driver budi
-> training/rekaman/<kelas>/<kelas>_<pengemudi>_<YYYYmmdd_HHMMSS>.csv
"""

import csv
import os
import select
import socket
import struct
import time
from collections import deque

# ============================================================
# KONFIGURASI
# ============================================================
OUTGAUGE_ADDR    = ('127.0.0.1', 4444)
RATE_HZ          = 10.0    # sama dengan laju aliran data OBD-II (10,3 Hz terukur)
STALE_S          = 0.5     # paket lebih tua dari ini dianggap tidak ada
OUTGAUGE_MIN_LEN = 52      # sampai field throttle (offset 48 + 4)

SPEED_RES_KMH = 1.0        # resolusi PID 0D
ACCEL_MA_LEN  = 3          # m pada Persamaan moving average (Tabel hyperparameter)
ACCEL_CLIP    = 15.0       # m/s^2
GAP_S         = 1.0        # jeda > ini = segmen baru (sama dengan Dataset.GAP_S)
MIN_SPEED_KMH = 8.0        # default bila features.json lama tidak memuatnya

# Deteksi tabrakan (hanya peringatan di akhir rekaman, tidak mengubah data).
# Rem darurat BeamNG terukur sampai ~-18 m/s^2 (turun <=23 km/jam dalam 0,3 s,
# termasuk lonjakan roda terkunci), jadi batas clip akselerasi TIDAK bisa
# dipakai. Benturan = kecepatan anjlok jauh lebih cepat dari rem mana pun.
CRASH_DROP_KMH = 35.0      # turun >= ini ...
CRASH_TICKS    = 3         # ... dalam <= 3 tick (0,3 s) = ~-32 m/s^2 (> 3 g)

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
    Jeda > GAP_S (atau waktu mundur) = segmen baru: riwayat dikosongkan,
    sama seperti Dataset.assign_segments() memulai segmen baru.
    """

    def __init__(self, ma_len: int = ACCEL_MA_LEN, clip: float = ACCEL_CLIP,
                 gap_s: float = GAP_S):
        self.hist = deque(maxlen=ma_len)
        self.clip = clip
        self.gap_s = gap_s
        self.prev = None   # (v m/s, t)

    def reset(self):
        self.hist.clear()
        self.prev = None

    def update(self, speed_kmh: float, t: float) -> float:
        v = speed_kmh / 3.6
        if self.prev is not None:
            dt = t - self.prev[1]
            if dt <= 0 or dt > self.gap_s:
                self.hist.clear()
            elif dt > 1e-3:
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
# REKAM: satu file per sesi, nama otomatis, tidak pernah menimpa
# ============================================================
def safe_name(text: str) -> str:
    """Nama pengemudi aman untuk nama file: huruf kecil, angka, dan '-'."""
    cleaned = ''.join(ch if ch.isalnum() else '-' for ch in text.strip().lower())
    return '-'.join(part for part in cleaned.split('-') if part) or 'tanpa-nama'


def session_path(out_dir: str, label: str, driver: str) -> str:
    """training/rekaman/<label>/<label>_<driver>_<YYYYmmdd_HHMMSS>.csv"""
    folder = os.path.join(out_dir, label)
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{label}_{safe_name(driver)}_{time.strftime('%Y%m%d_%H%M%S')}.csv")


def record(csv_file: str, duration: float = 0.0):
    g_sock = make_socket(OUTGAUGE_ADDR)

    interval  = 1.0 / RATE_HZ
    latest_g  = None
    t_g       = 0.0
    t_start   = time.perf_counter()
    next_tick = t_start + interval
    saved = skipped = 0

    # Ringkasan pengereman + cek tabrakan (lihat CRASH_DROP_KMH)
    accel_est   = AccelEstimator()
    max_decel   = 0.0
    crash_marks = []        # (detik sejak mulai, kecepatan sebelum anjlok)
    in_crash    = False
    speed_hist  = deque(maxlen=CRASH_TICKS + 1)

    print(f'Sesi baru: {csv_file}')
    print(f'{RATE_HZ:.0f} Hz, kolom {FIELDS}. Ctrl+C untuk berhenti.\n')

    # mode 'x' = gagal kalau file sudah ada, jadi rekaman lama tidak mungkin tertimpa
    with open(csv_file, mode='x', newline='', buffering=1) as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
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
                if duration and now - t_start >= duration:
                    break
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

                a = accel_est.update(row['speed_kmh'], row['timestamp'])
                if accel_est.ready:
                    max_decel = min(max_decel, a)
                if not accel_est.hist:          # jeda > GAP_S: jangan bandingkan lintas jeda
                    speed_hist.clear()
                speed_hist.append(row['speed_kmh'])
                crash_now = max(speed_hist) - row['speed_kmh'] >= CRASH_DROP_KMH
                if crash_now and not in_crash:
                    crash_marks.append((now - t_start, max(speed_hist)))
                in_crash = crash_now
                print(f"\rSAVED {saved:>6} | {saved / RATE_HZ / 60:5.1f} mnt | {row['speed_kmh']:>4.0f} km/h"
                      f" | RPM {row['rpm']:>5d} | PEDAL {row['pedal_gas']:>5.1f}%",
                      end='', flush=True)

        except KeyboardInterrupt:
            pass
        finally:
            g_sock.close()

    if saved == 0:
        os.remove(csv_file)
        print('\nTidak ada data tersimpan, file sesi dihapus.')
    else:
        print(f'\nBerhenti. {saved} baris (~{saved / RATE_HZ / 60:.1f} menit) tersimpan di {csv_file}.')
        print(f'Perlambatan terbesar: {max_decel:.1f} m/s^2 (dibatasi +-{ACCEL_CLIP:g}; rem darurat boleh menyentuh batas ini).')
        if crash_marks:
            where = ', '.join(f'detik {t:.0f} (dari {v:.0f} km/jam)' for t, v in crash_marks)
            print(f'KEMUNGKINAN TABRAKAN: kecepatan anjlok seketika di {where}.')
            print('Kalau benar tabrakan, pindahkan file ini ke training/rekaman/_buang/.')
        else:
            print('Tidak ada tanda tabrakan. Sesi aman dipakai.')


def main():
    import argparse
    default_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                '..', 'training', 'rekaman'))
    ap = argparse.ArgumentParser(description='Rekam satu sesi BeamNG (OutGauge) ke file CSV baru.')
    ap.add_argument('label', choices=['normal', 'racing'], help='kelas sesi ini')
    ap.add_argument('--driver', required=True, help='nama pengemudi, mis. rakan')
    ap.add_argument('--out-dir', default=default_dir, help=f'folder rekaman (default {default_dir})')
    ap.add_argument('--duration', type=float, default=0.0, help='berhenti otomatis setelah N detik (0 = sampai Ctrl+C)')
    args = ap.parse_args()
    record(session_path(args.out_dir, args.label, args.driver), args.duration)


if __name__ == '__main__':
    main()
