"""
telext_v3.py
Merekam telemetri BeamNG.drive ke CSV: besaran yang juga terbaca dari port
OBD-II mobil uji (hasil pemindaian ELM327, 2 Des 2026) ditambah akselerasi
lateral dan laju yaw dari MotionSim (padanan IMU ponsel).

    kolom CSV    sumber BeamNG (OutGauge)        padanan OBD-II (mode 01)
    ---------    ----------------------------    -------------------------------------
    speed_kmh    speed (m/s) x 3,6, DIBULATKAN   PID 0D  Kecepatan Kendaraan (km/jam bulat)
    rpm          rpm                             PID 0C  Putaran Mesin
    pedal_gas    throttle (input pedal 0..1)x100 PID 49  Posisi Pedal Akselerator D
                                                 (cadangan 4A), dikoreksi ke 0..100 %

Ditambah dua besaran dari MotionSim (port 4123), padanan IMU ponsel di mobil
(IMU_Ponsel/imu_ponsel.py):

    accel_lat    MotionSim acc lateral (m/s^2)   akselerometer ponsel, sumbu samping
    yaw_rate     MotionSim yawVel (rad/s)        giroskop ponsel, sumbu vertikal

Tanda keduanya POSITIF SAAT BELOK KIRI (sama dengan IMU ponsel, ISO 8855).
Verifikasi sekali dengan --probe sambil belok kiri; kalau negatif, ubah
LAT_SIGN / YAW_SIGN SEBELUM merekam dataset. Keduanya dihaluskan dengan filter
lolos-rendah orde 1 (fc = IMU_FC_HZ) per paket, sama seperti IMU di mobil,
lalu dicuplik 10 Hz. Pakai --tanpa-motionsim untuk merekam OutGauge saja.

accel_ms2 TIDAK direkam: dihitung di Dataset.py dari selisih speed_kmh yang
sudah dibulatkan (sama seperti di mobil, karena OBD-II tidak punya PID
akselerasi). Kelas AccelEstimator di bawah dipakai telemetry.py untuk
menghitungnya secara live dengan aturan yang sama.

Beda dari telext_v2.py:
  - Estimasi kemudi dan akselerasi longitudinal MotionSim tidak direkam.
  - gear (PID A4) dan pedal rem tidak didukung mobil uji, jadi tidak direkam.
  - speed_kmh dibulatkan ke 1 km/jam supaya resolusinya sama dengan PID 0D.
  - kolom 'throttle' diganti nama 'pedal_gas' supaya tidak tertukar dengan
    PID 11 (posisi katup throttle yang diatur ECU, bukan injakan pedal).

Aktifkan di BeamNG.drive: Options > Other > Protocols > OutGauge (IP 127.0.0.1,
port 4444) DAN MotionSim (IP 127.0.0.1, port 4123).

Cek tanda MotionSim (sekali saja):
    python Telemetry_Extract/telext_v3.py --probe

Pemakaian (satu perintah = satu sesi = satu file baru, tidak pernah menimpa):
    python Telemetry_Extract/telext_v3.py normal --driver rakan
    python Telemetry_Extract/telext_v3.py racing --driver budi
-> training/rekaman/<kelas>/<kelas>_<pengemudi>_<YYYYmmdd_HHMMSS>.csv
"""

import csv
import math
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
MOTIONSIM_ADDR   = ('127.0.0.1', 4123)
RATE_HZ          = 10.0    # sama dengan laju aliran data OBD-II (10,3 Hz terukur)
STALE_S          = 0.5     # paket lebih tua dari ini dianggap tidak ada
OUTGAUGE_MIN_LEN = 52      # sampai field throttle (offset 48 + 4)

# MotionSim: "BNG1" + 21 float (pos, vel, acc, up, ang, ang_vel, ang_acc), 88 byte.
# Probe Okt 2026: acc dalam frame mobil, accY = longitudinal (+ saat gas),
# accX = lateral; ang_vel[2] = laju yaw (rad/s), bertanda sama dengan accX.
MOTIONSIM_MAGIC   = b'BNG1'
MOTIONSIM_MIN_LEN = 88
LAT_AXIS, LAT_SIGN = 0, 1.0   # ubah SIGN ke -1.0 bila --probe menunjukkan negatif saat belok kiri
YAW_AXIS, YAW_SIGN = 2, 1.0
IMU_FC_HZ          = 2.0      # sama dengan --fc default IMU_Ponsel/imu_ponsel.py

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

FIELDS_OUTGAUGE = ['timestamp', 'car', 'speed_kmh', 'rpm', 'pedal_gas']
FIELDS = FIELDS_OUTGAUGE + ['accel_lat', 'yaw_rate']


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


def is_motionsim(data: bytes) -> bool:
    return len(data) >= MOTIONSIM_MIN_LEN and data[:4] == MOTIONSIM_MAGIC


def unpack_motionsim(data: bytes) -> dict:
    v = struct.unpack_from('<21f', data, 4)
    names = ('pos', 'vel', 'acc', 'up', 'ang', 'ang_vel', 'ang_acc')
    return {n: v[i * 3:i * 3 + 3] for i, n in enumerate(names)}


class LowPass:
    """Filter lolos-rendah orde 1 per paket, rumus sama dengan ImuProcessor di mobil."""

    def __init__(self, fc_hz: float = IMU_FC_HZ):
        self.fc = fc_hz
        self.y = None
        self.t = None

    def update(self, x: float, t: float) -> float:
        if self.y is None or self.t is None or not (0.0 < t - self.t < 0.5):
            self.y = x                      # awal / setelah jeda: mulai dari nilai sekarang
        else:
            k = 1.0 - math.exp(-2.0 * math.pi * self.fc * (t - self.t))
            self.y += k * (x - self.y)
        self.t = t
        return self.y


class MotionSimReader:
    """Akselerasi lateral & laju yaw dari paket MotionSim, sudah difilter."""

    def __init__(self, fc_hz: float = IMU_FC_HZ):
        self.f_lat = LowPass(fc_hz)
        self.f_yaw = LowPass(fc_hz)

    def update(self, data: bytes, t: float) -> dict:
        m = unpack_motionsim(data)
        lat = LAT_SIGN * m['acc'][LAT_AXIS]
        yaw = YAW_SIGN * m['ang_vel'][YAW_AXIS]
        return {
            'accel_lat': round(self.f_lat.update(lat, t), 4),
            'yaw_rate':  round(self.f_yaw.update(yaw, t), 5),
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


def record(csv_file: str, duration: float = 0.0, motionsim: bool = True):
    g_sock = make_socket(OUTGAUGE_ADDR)
    s_sock = make_socket(MOTIONSIM_ADDR) if motionsim else None
    socks = [g_sock] + ([s_sock] if s_sock else [])
    fields = FIELDS if motionsim else FIELDS_OUTGAUGE
    ms_reader = MotionSimReader()
    latest_s, t_s = None, 0.0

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
    print(f'{RATE_HZ:.0f} Hz, kolom {fields}. Ctrl+C untuk berhenti.\n')

    # mode 'x' = gagal kalau file sudah ada, jadi rekaman lama tidak mungkin tertimpa
    with open(csv_file, mode='x', newline='', buffering=1) as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        try:
            while True:
                timeout = max(0.0, next_tick - time.perf_counter())
                ready, _, _ = select.select(socks, [], [], timeout)
                for s in ready:
                    raw, _ = s.recvfrom(1024)
                    t_now = time.perf_counter()
                    if s is g_sock and len(raw) >= OUTGAUGE_MIN_LEN:
                        latest_g, t_g = parse_outgauge(raw), t_now
                    elif s is s_sock and is_motionsim(raw):
                        latest_s, t_s = ms_reader.update(raw, t_now), t_now

                now = time.perf_counter()
                if duration and now - t_start >= duration:
                    break
                if now < next_tick:
                    continue
                next_tick = now + interval if now - next_tick > interval else next_tick + interval

                waiting = []
                if latest_g is None or now - t_g > STALE_S:
                    waiting.append('OutGauge')
                if motionsim and (latest_s is None or now - t_s > STALE_S):
                    waiting.append('MotionSim (port 4123)')
                if waiting:
                    skipped += 1
                    print(f"\rMenunggu {' + '.join(waiting)}... (dilewati: {skipped})", end='', flush=True)
                    continue

                row = {'timestamp': round(time.time(), 6), **latest_g, **(latest_s if motionsim else {})}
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
                ms_txt = (f" | LAT {row['accel_lat']:+5.2f} | YAW {row['yaw_rate']:+6.3f}" if motionsim else '')
                print(f"\rSAVED {saved:>6} | {saved / RATE_HZ / 60:5.1f} mnt | {row['speed_kmh']:>4.0f} km/h"
                      f" | RPM {row['rpm']:>5d} | PEDAL {row['pedal_gas']:>5.1f}%{ms_txt}   ",
                      end='', flush=True)

        except KeyboardInterrupt:
            pass
        finally:
            g_sock.close()
            if s_sock:
                s_sock.close()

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


def probe():
    """Tampilkan accel_lat & yaw_rate tiap 0,5 s untuk mengecek tanda."""
    g_sock, s_sock = make_socket(OUTGAUGE_ADDR), make_socket(MOTIONSIM_ADDR)
    reader = MotionSimReader()
    speed, ms, last = None, None, 0.0
    print('PROBE MotionSim. Belok KIRI beberapa detik: LAT dan YAW harus POSITIF.')
    print('Lalu belok KANAN: keduanya negatif. Kalau terbalik, ubah LAT_SIGN / YAW_SIGN di file ini.')
    print('Ctrl+C untuk berhenti.\n')
    try:
        while True:
            ready, _, _ = select.select([g_sock, s_sock], [], [], 0.2)
            for s in ready:
                raw, _ = s.recvfrom(1024)
                now = time.perf_counter()
                if s is g_sock and len(raw) >= OUTGAUGE_MIN_LEN:
                    speed = parse_outgauge(raw)['speed_kmh']
                elif s is s_sock and is_motionsim(raw):
                    ms = reader.update(raw, now)
            now = time.perf_counter()
            if now - last >= 0.5:
                last = now
                if ms is None:
                    print('\rBelum ada paket MotionSim di port 4123. Sudah diaktifkan di BeamNG?', end='', flush=True)
                    continue
                v = speed if speed is not None else float('nan')
                arah = 'KIRI' if ms['yaw_rate'] > 0.05 else 'KANAN' if ms['yaw_rate'] < -0.05 else 'lurus'
                print(f"\r{v:5.0f} km/h | LAT {ms['accel_lat']:+6.2f} m/s2 | YAW {ms['yaw_rate']:+6.3f} rad/s"
                      f" | v*yaw {v / 3.6 * ms['yaw_rate']:+6.2f} | terbaca: {arah:<5}", end='', flush=True)
    except KeyboardInterrupt:
        print('\nProbe selesai.')
    finally:
        g_sock.close()
        s_sock.close()


def main():
    import argparse
    default_dir = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                '..', 'training', 'rekaman'))
    ap = argparse.ArgumentParser(description='Rekam satu sesi BeamNG (OutGauge) ke file CSV baru.')
    ap.add_argument('label', nargs='?', choices=['normal', 'racing'], help='kelas sesi ini')
    ap.add_argument('--driver', help='nama pengemudi, mis. rakan')
    ap.add_argument('--tanpa-motionsim', action='store_true',
                    help='rekam OutGauge saja (tanpa accel_lat & yaw_rate)')
    ap.add_argument('--probe', action='store_true',
                    help='cek tanda MotionSim: belok kiri, accel_lat & yaw_rate harus positif')
    ap.add_argument('--out-dir', default=default_dir, help=f'folder rekaman (default {default_dir})')
    ap.add_argument('--duration', type=float, default=0.0, help='berhenti otomatis setelah N detik (0 = sampai Ctrl+C)')
    args = ap.parse_args()
    if args.probe:
        probe()
        return
    if not args.label or not args.driver:
        ap.error('label (normal/racing) dan --driver wajib diisi untuk merekam')
    record(session_path(args.out_dir, args.label, args.driver), args.duration,
           motionsim=not args.tanpa_motionsim)


if __name__ == '__main__':
    main()
