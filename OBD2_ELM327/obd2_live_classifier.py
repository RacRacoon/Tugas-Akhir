"""
obd2_live_classifier.py
Pembacaan OBD-II ELM327 secara terus-menerus + klasifikasi gaya berkendara real-time.

Alur:
  1. Thread POLLER membaca PID inti (0D kecepatan, 0C RPM, 49 posisi pedal
     akselerator) secepat mungkin lewat Bluetooth dan menyimpan nilai terakhir
     beserta waktunya. PID 04 (beban mesin) ikut dibaca tiap EXTRA_EVERY siklus
     HANYA untuk direkam (bukan masukan model: BeamNG tidak menyediakannya).
  2. Thread UTAMA mencuplik nilai terakhir itu pada laju TETAP (`--rate`, default
     10 Hz = sama dengan RATE_HZ data simulator saat training), mengoreksi pedal
     ke 0..100 %, membentuk satu baris fitur, menyimpannya ke CSV, dan mengisi
     sliding window model.
  3. Bila model tersedia DAN semua fiturnya bisa dihasilkan dari OBD, window
     diprediksi tiap `--predict-every` tick, skor dihaluskan (moving average)
     lalu diberi histeresis NORMAL <-> RACING (sama seperti
     Driving_Style_Classification/telemetry.py).
  4. Bila fitur model tidak tersedia di OBD, atau pedal belum dikalibrasi,
     program tetap jalan dalam MODE LOG SAJA (data mobil asli tetap direkam).

Fitur model (sama persis dengan training/Dataset.py):
  speed_kmh   PID 0D (km/jam bulat)
  rpm         PID 0C
  pedal_gas   PID 49 posisi pedal akselerator D (cadangan 4A, 5A), dikoreksi:
                pedal_gas = (P - Pmin) / (Pmax - Pmin) x 100 %, clip 0..100
              Pmin/Pmax dari pedal_calibration.json (lihat --calibrate-pedal).
              PID 11 (posisi KATUP throttle, diatur ECU) bukan kedalaman pedal,
              jadi tidak dipilih otomatis.
  accel_ms2   selisih kecepatan PID 0D / dt, rata-rata bergerak m=3, clip +-15

Semua aturan fitur (urutan fitur, resolusi kecepatan, m, batas clip, jeda
segmen, kecepatan minimum, laju cuplik) dibaca dari Models/features.json yang
ditulis training.py, jadi selalu sama dengan data latih model. Di bawah
min_speed_kmh (8 km/jam) model tidak memprediksi (data itu dibuang saat
training); label terakhir ditahan dan jendela diisi ulang setelah mobil jalan.

IMU ponsel (--imu): imu_ponsel.py ikut dijalankan di proses ini. Buka alamat yang
dicetak di Chrome HP, tekan Mulai. Akselerasi lateral (accel_lat, m/s2, + saat
belok kiri) dan laju yaw (yaw_rate, rad/s, + saat belok kiri) direkam di CSV
pada tick yang sama dengan data OBD. Kalibrasi: mobil diam ~3 s, lalu arah maju
dicari saat OBD menunjukkan mobil berakselerasi (--imu-maju gerak). Kedua fitur
masuk model hanya bila features.json model memintanya.

Contoh:
  python OBD2_ELM327/obd2_live_classifier.py --bt-mac 00:1D:A5:0B:24:E2 --imu --label normal
  python OBD2_ELM327/obd2_live_classifier.py --bt-mac 00:1D:A5:0B:24:E2 --calibrate-pedal
  python OBD2_ELM327/obd2_live_classifier.py --bt-mac 00:1D:A5:0B:24:E2 --label normal
  python OBD2_ELM327/obd2_live_classifier.py --mock --pedal-min 0 --pedal-max 100   # uji tanpa mobil
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
from typing import Dict, List, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from elm327_bluetooth import ELM327Session, discover_windows_endpoints  # noqa: E402
from obd2_pid_scanner import build_transport_from_args, print_discovered_endpoints  # noqa: E402
from pid_catalog import decode_pid_value, parse_mode01_frames  # noqa: E402

_IMU_DIR = os.path.normpath(os.path.join(_HERE, "..", "IMU_Ponsel"))
if _IMU_DIR not in sys.path:
    sys.path.insert(0, _IMU_DIR)

MODELS_DIR = os.path.normpath(os.path.join(_HERE, "..", "Models"))
LOG_DIR = os.path.join(_HERE, "drive_logs")
PEDAL_CAL_PATH = os.path.join(_HERE, "pedal_calibration.json")

# Fitur model -> PID sumber. pedal_gas dari PEDAL_CANDIDATES, accel_ms2 dari speed_kmh.
CORE_PID = {"speed_kmh": 0x0D, "rpm": 0x0C}
PEDAL_CANDIDATES = (0x49, 0x4A, 0x5A)
OBD_FEATURES = ("speed_kmh", "rpm", "pedal_gas", "accel_ms2")
IMU_FEATURES = ("accel_lat", "yaw_rate")   # nama kolom sama dengan perekam MotionSim (telext_v2)

# Dibaca jarang & hanya direkam (bukan masukan model).
EXTRA_PID = {"engine_load": 0x04}
EXTRA_EVERY = 5         # 1x tiap 5 siklus (~2 Hz) supaya fitur inti tetap ~10 Hz

# Nilai pedal mentah saat idle dari pemindaian 2 Des 2026 (Tabel obd-parameter).
DEFAULT_PEDAL_MIN = {0x49: 15.69, 0x4A: 31.76}

# Nilai cadangan bila Models/features.json tidak ada / model lama. Nilai yang
# dipakai sebenarnya dibaca dari features.json (lihat load_feature_spec).
DEFAULT_SPEC = {
    "accel_ma_len": 3,      # m pada moving average akselerasi
    "accel_clip": 15.0,     # m/s^2
    "speed_res_kmh": 1.0,   # resolusi PID 0D
    "gap_s": 1.0,           # jeda > ini = segmen baru (Dataset.GAP_S)
    "min_speed_kmh": 8.0,   # di bawah ini tidak diprediksi (Dataset.MIN_SPEED_KMH)
    "rate_hz": 10.0,
}
QUERY_TIMEOUT_S = 1.2
MAX_FAILS_BEFORE_RECONNECT = 25


# ==============================================================================
# SPESIFIKASI FITUR (dari training)
# ==============================================================================
def load_feature_spec(model_dir: str) -> Tuple[Dict[str, float], str]:
    """Aturan fitur dari features.json; kunci yang tidak ada memakai DEFAULT_SPEC."""
    spec = dict(DEFAULT_SPEC)
    path = os.path.join(model_dir, "features.json")
    if not os.path.exists(path):
        return spec, "default (features.json tidak ada)"
    with open(path) as f:
        cfg = json.load(f)
    for key in ("accel_ma_len", "speed_res_kmh", "gap_s", "min_speed_kmh", "rate_hz"):
        if cfg.get(key) is not None:
            spec[key] = cfg[key]
    clip = cfg.get("clip_specs", {}).get("accel_ms2")
    if clip is not None:
        spec["accel_clip"] = clip
    spec["accel_ma_len"] = int(spec["accel_ma_len"])
    missing = [k for k in ("accel_ma_len", "speed_res_kmh", "gap_s", "min_speed_kmh") if k not in cfg]
    return spec, path + (f" (default untuk {missing})" if missing else "")


def quantize_speed(speed_kmh: float, res: float) -> float:
    return float(round(speed_kmh / res) * res)


# ==============================================================================
# KALIBRASI PEDAL
# ==============================================================================
def load_pedal_cal(pid: int) -> Dict[str, float]:
    if not os.path.exists(PEDAL_CAL_PATH):
        return {}
    with open(PEDAL_CAL_PATH) as f:
        return json.load(f).get(f"{pid:02X}", {})


def save_pedal_cal(pid: int, pmin: float, pmax: float) -> None:
    data = {}
    if os.path.exists(PEDAL_CAL_PATH):
        with open(PEDAL_CAL_PATH) as f:
            data = json.load(f)
    data[f"{pid:02X}"] = {"min": round(pmin, 2), "max": round(pmax, 2),
                          "date": datetime.now().isoformat(timespec="seconds")}
    with open(PEDAL_CAL_PATH, "w") as f:
        json.dump(data, f, indent=2)


def correct_pedal(raw: float, pmin: float, pmax: float) -> float:
    """theta = (P - Pmin) / (Pmax - Pmin) x 100 %, dibatasi 0..100 (Pers. koreksi pedal)."""
    return max(0.0, min(100.0, (raw - pmin) / (pmax - pmin) * 100.0))


# ==============================================================================
# POLLER: baca PID terus-menerus di thread terpisah
# ==============================================================================
class OBDPoller(threading.Thread):
    def __init__(self, session: ELM327Session, pid_map: Dict[str, int],
                 extra_map: Dict[str, int], fast_suffix: bool, spec: Dict[str, float]) -> None:
        super().__init__(daemon=True, name="OBDPoller")
        self.session = session
        self.pid_map = pid_map                # nama -> PID, dibaca tiap siklus
        self.extra_map = extra_map            # nama -> PID, dibaca tiap EXTRA_EVERY siklus
        self.fast_suffix = fast_suffix
        self.lock = threading.Lock()
        self.latest: Dict[str, Tuple[float, float]] = {}  # nama -> (nilai, waktu perf_counter)
        self.stop_event = threading.Event()
        self.cycles = 0
        self.cycle_hz = 0.0
        self.consecutive_fails = 0
        self.status = "OK"

        self.speed_res = float(spec["speed_res_kmh"])
        self.accel_clip = float(spec["accel_clip"])
        self.gap_s = float(spec["gap_s"])
        self._prev_speed: Optional[Tuple[float, float]] = None   # (m/s, t)
        self._accel_ma: deque = deque(maxlen=int(spec["accel_ma_len"]))

    def snapshot(self) -> Dict[str, Tuple[float, float]]:
        with self.lock:
            return dict(self.latest)

    @property
    def accel_ready(self) -> bool:
        """True bila sudah ada m selisih kecepatan (di training, baris sebelum ini dibuang)."""
        return len(self._accel_ma) == self._accel_ma.maxlen

    def _read_pid(self, pid: int) -> Optional[float]:
        cmd = f"01{pid:02X}" + ("1" if self.fast_suffix else "")
        raw, _ = self.session.query_raw(cmd, timeout_s=QUERY_TIMEOUT_S)
        frames = parse_mode01_frames(raw, pid)
        if not frames:
            return None
        val, _ = decode_pid_value(pid, frames[0][1])
        return float(val) if isinstance(val, (int, float)) else None

    def _update_accel(self, speed_kmh: float, t: float) -> None:
        # Aturan sama dengan Dataset.add_accel_from_speed(): jeda > gap_s = segmen baru.
        v = speed_kmh / 3.6
        if self._prev_speed is not None:
            dt = t - self._prev_speed[1]
            if dt <= 0 or dt > self.gap_s:
                self._accel_ma.clear()
            elif dt > 1e-3:
                self._accel_ma.append((v - self._prev_speed[0]) / dt)
        self._prev_speed = (v, t)
        a = sum(self._accel_ma) / len(self._accel_ma) if self._accel_ma else 0.0
        a = max(-self.accel_clip, min(self.accel_clip, a))
        with self.lock:
            self.latest["accel_ms2"] = (a, t)

    def _reconnect(self) -> None:
        self.status = "RECONNECT"
        while not self.stop_event.is_set():
            try:
                try:
                    self.session.close()
                except Exception:
                    pass
                self.session.initialize()
                self.session.set_headers(False)
                self._prev_speed = None
                self._accel_ma.clear()
                self.consecutive_fails = 0
                self.status = "OK"
                return
            except Exception as exc:
                self.status = f"RECONNECT GAGAL ({exc.__class__.__name__}), coba lagi..."
                self.stop_event.wait(2.0)

    def run(self) -> None:
        last = time.perf_counter()
        while not self.stop_event.is_set():
            ok_cycle = True
            to_read = dict(self.pid_map)
            if self.extra_map and self.cycles % EXTRA_EVERY == 0:
                to_read.update(self.extra_map)
            for name, pid in to_read.items():
                try:
                    val = self._read_pid(pid)
                except Exception:
                    val = None
                t = time.perf_counter()
                if val is None:
                    if name in self.pid_map:
                        ok_cycle = False
                    continue
                if name == "speed_kmh":
                    val = quantize_speed(val, self.speed_res)
                with self.lock:
                    self.latest[name] = (val, t)
                if name == "speed_kmh":
                    self._update_accel(val, t)

            self.consecutive_fails = 0 if ok_cycle else self.consecutive_fails + 1
            if self.consecutive_fails >= MAX_FAILS_BEFORE_RECONNECT:
                self._reconnect()

            now = time.perf_counter()
            self.cycles += 1
            inst = 1.0 / max(1e-3, now - last)
            self.cycle_hz = inst if self.cycle_hz == 0 else 0.9 * self.cycle_hz + 0.1 * inst
            last = now


# ==============================================================================
# DETEKSI PID & SUFFIX
# ==============================================================================
def read_pid_once(session: ELM327Session, pid: int, timeout_s: float = 2.0) -> Optional[float]:
    raw, _ = session.query_raw(f"01{pid:02X}", timeout_s=timeout_s)
    frames = parse_mode01_frames(raw, pid)
    if not frames:
        return None
    val, _ = decode_pid_value(pid, frames[0][1])
    return float(val) if isinstance(val, (int, float)) else None


def probe_pid(session: ELM327Session, pid: int) -> bool:
    return read_pid_once(session, pid) is not None


def choose_pedal_pid(session: ELM327Session, forced: Optional[str]) -> Optional[int]:
    if forced:
        pid = int(forced, 16)
        if pid not in PEDAL_CANDIDATES:
            print(f"[!] PID {pid:02X} bukan PID posisi pedal akselerator; dipakai hanya untuk perbandingan.")
        return pid if probe_pid(session, pid) else None
    for pid in PEDAL_CANDIDATES:
        if probe_pid(session, pid):
            return pid
    return None


def test_fast_suffix(session: ELM327Session) -> bool:
    raw, _ = session.query_raw("010D1", timeout_s=1.5)
    return len(parse_mode01_frames(raw, 0x0D)) > 0


def calibrate_pedal(session: ELM327Session, pid: int, seconds: float) -> None:
    """
    Kalibrasi Pmin/Pmax pedal (kunci kontak ON, mesin MATI, sesuai Bab 3):
    lepas pedal beberapa detik, lalu injak penuh sampai mentok, lalu lepas.
    """
    print(f"\n[KALIBRASI] PID {pid:02X} selama {seconds:.0f} s.")
    print("  1) Lepas pedal gas.  2) Injak PENUH sampai mentok ~2 detik.  3) Lepas lagi.\n")
    lo, hi, n = float("inf"), float("-inf"), 0
    t_end = time.perf_counter() + seconds
    while time.perf_counter() < t_end:
        val = read_pid_once(session, pid, timeout_s=1.0)
        if val is None:
            continue
        n += 1
        lo, hi = min(lo, val), max(hi, val)
        print(f"\r  sisa {t_end - time.perf_counter():4.1f} s | P = {val:6.2f} % | min {lo:6.2f} | maks {hi:6.2f}   ",
              end="", flush=True)
    print()
    if n == 0 or hi - lo < 10.0:
        sys.exit(f"[ERROR] Rentang pedal terlalu kecil ({lo:.2f}..{hi:.2f}). Ulangi dan injak pedal sampai penuh.")
    save_pedal_cal(pid, lo, hi)
    print(f"[+] Tersimpan ke {PEDAL_CAL_PATH}: PID {pid:02X} Pmin={lo:.2f} %, Pmax={hi:.2f} %")


# ==============================================================================
# MODEL (TensorFlow di-import lazy agar mode log tetap jalan tanpa TF)
# ==============================================================================
class StyleClassifier:
    def __init__(self, model_dir: str, features_override: Optional[List[str]],
                 smoothing: int, thr_racing: float, thr_normal: float) -> None:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import joblib
        import numpy as np
        import tensorflow as tf

        self.np = np
        self.tf = tf
        self.model = tf.keras.models.load_model(os.path.join(model_dir, "driver_style_model.h5"), compile=False)
        # tf.function: ~10 ms per jendela vs ratusan ms bila dipanggil eager.
        self._infer = tf.function(
            lambda x: self.model(x, training=False),
            input_signature=[tf.TensorSpec(shape=(1, None, None), dtype=tf.float32)],
            reduce_retracing=True,
        )
        self.scaler = joblib.load(os.path.join(model_dir, "scaler.bin"))

        cfg_path = os.path.join(model_dir, "features.json")
        cfg = {}
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                cfg = json.load(f)
        self.features: List[str] = features_override or cfg.get("features", [])
        if not self.features:
            raise ValueError(
                f"Daftar fitur model tidak diketahui: {cfg_path} tidak ada. "
                "Jalankan ulang training.py (menulis features.json) atau beri --features."
            )
        self.rate_hz = cfg.get("rate_hz")
        self.window = int(self.model.input_shape[1])
        n_feat = int(self.model.input_shape[2])
        if n_feat != len(self.features):
            raise ValueError(f"Model butuh {n_feat} fitur, tapi daftar fitur berisi {len(self.features)}: {self.features}")

        clip = cfg.get("clip_specs", {})
        self.clip_idx = {self.features.index(c): lim for c, lim in clip.items() if c in self.features}
        self.buffer: deque = deque(maxlen=self.window)
        self.history: deque = deque(maxlen=smoothing)
        self.thr_racing, self.thr_normal = thr_racing, thr_normal
        self.style = "NORMAL"
        self.classes = None
        enc_path = os.path.join(model_dir, "label_encoder.bin")
        if os.path.exists(enc_path):
            self.classes = list(joblib.load(enc_path).classes_)

    def push(self, row: Dict[str, float]) -> None:
        vals = [float(row[name]) for name in self.features]
        for idx, lim in self.clip_idx.items():
            vals[idx] = max(-lim, min(lim, vals[idx]))
        self.buffer.append(vals)

    @property
    def ready(self) -> bool:
        return len(self.buffer) >= self.window

    def predict(self) -> Tuple[float, float, str]:
        np = self.np
        arr = np.asarray(self.buffer, dtype=np.float32)
        x = self.scaler.transform(arr).reshape(1, self.window, len(self.features)).astype(np.float32)
        raw = float(self._infer(self.tf.constant(x)).numpy()[0][0])
        self.history.append(raw)
        smoothed = float(np.mean(self.history))
        if self.style == "NORMAL" and smoothed > self.thr_racing:
            self.style = "RACING"
        elif self.style == "RACING" and smoothed < self.thr_normal:
            self.style = "NORMAL"
        return raw, smoothed, self.style


# ==============================================================================
# IMU PONSEL
# ==============================================================================
def start_imu(args: argparse.Namespace):
    """Jalankan server halaman HP (+ UDP) dari IMU_Ponsel/imu_ponsel.py di thread."""
    import ssl
    import imu_ponsel as ip

    proc = ip.ImuProcessor(args.imu_maju, args.imu_fc, args.imu_diam, args.balik_yaw)
    ips = ip.local_ips()
    try:
        httpd = ip.QuietServer(("0.0.0.0", args.imu_port), ip.make_handler(proc))
    except OSError:
        sys.exit(f"[ERROR] Port {args.imu_port} sedang dipakai (imu_ponsel.py masih jalan?). "
                 "Tutup dulu atau pakai --imu-port lain.")
    scheme = "http"
    if not args.imu_http:
        cert_p, key_p = ip.ensure_cert(os.path.join(_IMU_DIR, "cert"), ips)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert_p, key_p)
        httpd.ssl_ctx = ctx
        scheme = "https"
    threading.Thread(target=httpd.serve_forever, daemon=True, name="IMUServer").start()
    if args.imu_udp_port:
        threading.Thread(target=ip.udp_loop, args=(proc, args.imu_udp_port, False),
                         daemon=True, name="IMUUdp").start()
    urls = [f"{scheme}://{i}:{args.imu_port}" for i in (ips or ["<IP-laptop>"])]
    print("[i] IMU ponsel aktif. Buka di Chrome HP sekarang supaya kalibrasi diam jalan selagi OBD tersambung:")
    for u in urls:
        print(f"      {u}")
    return proc, httpd, urls


# ==============================================================================
# MAIN
# ==============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pembacaan OBD-II terus-menerus + klasifikasi gaya berkendara real-time.")
    g = p.add_argument_group("Koneksi (sama dengan obd2_pid_scanner.py)")
    g.add_argument("--list", action="store_true", help="Tampilkan COM port & perangkat Bluetooth lalu keluar.")
    g.add_argument("--port", type=str, help="Virtual COM Port Bluetooth (contoh: COM4).")
    g.add_argument("--baud", type=int, default=None)
    g.add_argument("--bt-mac", type=str, help="MAC Bluetooth ELM327 (RFCOMM langsung).")
    g.add_argument("--bt-channel", type=int, default=None)
    g.add_argument("--ble", nargs="?", const="AUTO", default=None)
    g.add_argument("--tcp", type=str, default=None)
    g.add_argument("--mock", action="store_true", help="Simulator ECU (tanpa mobil).")

    c = p.add_argument_group("Pedal gas (PID 49)")
    c.add_argument("--pedal-pid", "--throttle-pid", dest="pedal_pid", type=str, default=None,
                   help="Paksa PID pedal (hex, mis. 49 / 4A / 5A). Default: otomatis 49 -> 4A -> 5A.")
    c.add_argument("--calibrate-pedal", action="store_true",
                   help="Ukur Pmin/Pmax pedal (kontak ON, mesin mati), simpan ke pedal_calibration.json, lalu keluar.")
    c.add_argument("--cal-seconds", type=float, default=10.0)
    c.add_argument("--pedal-min", type=float, default=None, help="Override Pmin (%%) koreksi pedal.")
    c.add_argument("--pedal-max", type=float, default=None, help="Override Pmax (%%) koreksi pedal.")

    s = p.add_argument_group("Sampling & model")
    s.add_argument("--rate", type=float, default=10.0, help="Laju cuplik tetap (Hz). HARUS sama dengan laju data training (default 10).")
    s.add_argument("--stale", type=float, default=0.6, help="Batas umur nilai PID (detik) sebelum dianggap basi.")
    s.add_argument("--no-engine-load", action="store_true", help="Jangan baca/rekam PID 04 (beban mesin).")
    s.add_argument("--model-dir", type=str, default=MODELS_DIR)
    s.add_argument("--features", type=str, default=None, help="Override daftar fitur model (urut, dipisah koma).")
    s.add_argument("--no-model", action="store_true", help="Mode log saja, tanpa memuat model.")
    s.add_argument("--predict-every", type=int, default=3, help="Prediksi tiap N tick (default 3 = ~0,3 s @10 Hz).")
    s.add_argument("--smoothing", type=int, default=15)
    s.add_argument("--thr-racing", type=float, default=0.85)
    s.add_argument("--thr-normal", type=float, default=0.50)

    m = p.add_argument_group("IMU ponsel (akselerasi lateral & laju yaw)")
    m.add_argument("--imu", action="store_true", help="Jalankan penerima IMU ponsel dan rekam accel_lat & yaw_rate.")
    m.add_argument("--imu-port", type=int, default=8443, help="Port halaman web untuk HP (default 8443).")
    m.add_argument("--imu-http", action="store_true", help="Sajikan HTTP biasa, bukan HTTPS (perlu flag Chrome).")
    m.add_argument("--imu-udp-port", type=int, default=5555, help="Port UDP untuk aplikasi pengirim; 0 = mati.")
    m.add_argument("--imu-maju", default="gerak", choices=["gerak", "x", "-x", "y", "-y", "z", "-z"],
                   help="Arah maju: 'gerak' (dari akselerasi, dikonfirmasi OBD) atau sumbu ponsel.")
    m.add_argument("--imu-fc", type=float, default=2.0, help="Frekuensi potong filter lolos-rendah IMU (Hz).")
    m.add_argument("--imu-diam", type=float, default=3.0, help="Lama kalibrasi diam IMU (detik).")
    m.add_argument("--balik-yaw", action="store_true", help="Balik tanda laju yaw bila uji tanda gagal.")

    o = p.add_argument_group("Rekaman")
    o.add_argument("--label", type=str, default="", help="Label ground-truth sesi ini (mis. normal / racing) untuk ditulis ke CSV.")
    o.add_argument("--no-log", action="store_true", help="Jangan simpan CSV.")
    o.add_argument("--duration", type=float, default=0.0, help="Berhenti otomatis setelah N detik (0 = sampai Ctrl+C).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.list:
        print_discovered_endpoints(discover_windows_endpoints())
        return

    # --- Model (dimuat dulu agar error konfigurasi ketahuan sebelum konek ke mobil) ---
    clf: Optional[StyleClassifier] = None
    model_note = "dinonaktifkan (--no-model)"
    if not args.no_model and not args.calibrate_pedal:
        try:
            override = [f.strip() for f in args.features.split(",")] if args.features else None
            print("[*] Memuat model ...")
            clf = StyleClassifier(args.model_dir, override, args.smoothing, args.thr_racing, args.thr_normal)
            available = OBD_FEATURES + (IMU_FEATURES if args.imu else ())
            missing = [f for f in clf.features if f not in available]
            if missing:
                hint = (" Jalankan dengan --imu." if not args.imu and all(f in OBD_FEATURES + IMU_FEATURES for f in missing)
                        else f" Latih ulang model dengan fitur {list(OBD_FEATURES + IMU_FEATURES)}.")
                model_note = f"MODE LOG SAJA - fitur model {missing} tidak tersedia.{hint}"
                clf = None
            else:
                model_note = f"aktif | window={clf.window} | fitur={clf.features}"
                if clf.rate_hz and abs(clf.rate_hz - args.rate) > 1e-6:
                    print(f"[!] Model dilatih pada {clf.rate_hz} Hz tetapi --rate {args.rate} Hz.")
        except Exception as exc:
            model_note = f"MODE LOG SAJA - model gagal dimuat: {exc}"
            clf = None
    spec, spec_src = load_feature_spec(args.model_dir)
    min_speed = float(spec["min_speed_kmh"])
    if not args.calibrate_pedal:
        print(f"[i] Model: {model_note}")
        print(f"[i] Aturan fitur dari {spec_src}: resolusi {spec['speed_res_kmh']:g} km/jam, "
              f"akselerasi MA m={spec['accel_ma_len']} clip +-{spec['accel_clip']:g}, "
              f"jeda segmen {spec['gap_s']:g} s, prediksi hanya >= {min_speed:g} km/jam")

    imu = None
    imu_httpd = None
    imu_urls: List[str] = []
    if args.imu and not args.calibrate_pedal:
        imu, imu_httpd, imu_urls = start_imu(args)

    transport = build_transport_from_args(args)
    session = ELM327Session(transport=transport, enable_headers=False)
    poller: Optional[OBDPoller] = None
    log_file = None

    try:
        print(f"[*] Menghubungkan: {transport.description} ...")
        meta = session.initialize()
        session.set_headers(False)
        print(f"[+] Terhubung | {meta.elm_version} | Protokol: {meta.obd_protocol} | Aki: {meta.battery_voltage}")

        pedal_pid = choose_pedal_pid(session, args.pedal_pid)
        if pedal_pid is None:
            sys.exit("[ERROR] Tidak ada PID posisi pedal akselerator (49/4A/5A) yang menjawab.")

        if args.calibrate_pedal:
            calibrate_pedal(session, pedal_pid, args.cal_seconds)
            return

        # --- Koreksi pedal ---
        cal = load_pedal_cal(pedal_pid)
        pmin = args.pedal_min if args.pedal_min is not None else cal.get("min", DEFAULT_PEDAL_MIN.get(pedal_pid))
        pmax = args.pedal_max if args.pedal_max is not None else cal.get("max")
        if pmin is None or pmax is None or pmax - pmin < 10.0:
            print(f"[!] Pedal PID {pedal_pid:02X} belum dikalibrasi (Pmin={pmin}, Pmax={pmax}). "
                  "Jalankan --calibrate-pedal atau beri --pedal-max.")
            if clf:
                print("[!] Skala pedal tidak diketahui -> klasifikasi dimatikan, MODE LOG SAJA.")
                clf = None
            pmin = pmax = None
        else:
            print(f"[i] Pedal PID {pedal_pid:02X}: pedal_gas = (P - {pmin:.2f}) / ({pmax:.2f} - {pmin:.2f}) x 100 %")

        pid_map: Dict[str, int] = {**CORE_PID, "pedal_gas_raw": pedal_pid}
        extra_map: Dict[str, int] = {}
        if not args.no_engine_load:
            for name, pid in EXTRA_PID.items():
                if probe_pid(session, pid):
                    extra_map[name] = pid
                else:
                    print(f"[!] PID {pid:02X} ({name}) tidak didukung mobil ini, dilewati.")

        fast = test_fast_suffix(session)
        print("[i] PID dibaca: " + ", ".join(f"{n}=01{p:02X}" for n, p in pid_map.items())
              + "".join(f", {n}=01{p:02X} (tiap {EXTRA_EVERY} siklus, rekam saja)" for n, p in extra_map.items())
              + f" | akhiran cepat '1': {'ya' if fast else 'tidak'}")

        imu_cols = ["accel_lat", "yaw_rate", "accel_long_imu", "imu_status"] if imu else []
        columns = (["timestamp", "t_rel", "speed_kmh", "rpm", "pedal_gas_raw", "pedal_gas", "accel_ms2"]
                   + imu_cols + list(extra_map)
                   + ["poll_hz", "score_raw", "score_smooth", "style", "status", "label"])
        writer = None
        if not args.no_log:
            os.makedirs(LOG_DIR, exist_ok=True)
            log_path = os.path.join(LOG_DIR, f"obd_drive_{datetime.now():%Y%m%d_%H%M%S}.csv")
            log_file = open(log_path, "w", newline="", encoding="utf-8")
            writer = csv.writer(log_file)
            writer.writerow(columns)
            print(f"[i] Rekaman CSV: {log_path}")

        poller = OBDPoller(session, pid_map, extra_map, fast, spec)
        poller.start()
        model_needs_imu = bool(clf) and any(f in IMU_FEATURES for f in clf.features)
        if imu:
            def obd_says_accelerating() -> bool:
                snap = poller.snapshot()
                a = snap.get("accel_ms2")
                v = snap.get("speed_kmh")
                fresh = a and v and time.perf_counter() - a[1] < args.stale
                return bool(fresh) and a[0] > 0.5 and v[0] > 3
            if args.imu_maju == "gerak":
                imu.maju_gate = obd_says_accelerating

        print(f"\nScan berjalan @ {args.rate:.1f} Hz. Tekan Ctrl+C untuk berhenti.")
        if imu:
            print("\nBuka alamat ini di Chrome HP, lalu tekan Mulai:")
            for u in imu_urls:
                print(f"   {u}")
        print()
        imu_msg = None
        interval = 1.0 / args.rate
        t0 = time.perf_counter()
        next_tick = t0 + interval
        tick = 0
        raw = smoothed = None
        style = ""
        n_rows = 0
        was_stale = False

        while True:
            now = time.perf_counter()
            if now < next_tick:
                time.sleep(min(0.005, next_tick - now))
                continue
            # Jika tertinggal jauh (mis. inferensi lambat), lompat ke depan, jangan menumpuk tick.
            next_tick = now + interval if now - next_tick > interval else next_tick + interval

            if args.duration and now - t0 >= args.duration:
                break

            snap = poller.snapshot()
            required = list(pid_map) + ["accel_ms2"]
            stale = [n for n in required if n not in snap or now - snap[n][1] > args.stale]
            imu_s = imu.snapshot() if imu else None
            if imu_s and imu_s["pesan"] != imu_msg:
                imu_msg = imu_s["pesan"]
                print(f"\n[IMU] {imu_msg}")
            if model_needs_imu and imu_s["status"] != "ok":
                stale.append(f"IMU ({imu_s['status']})")
            if stale:
                was_stale = True
                print(f"\r[{poller.status}] Menunggu data segar: {', '.join(stale)} "
                      f"(poll {poller.cycle_hz:4.1f} Hz)          ", end="", flush=True)
                continue
            if was_stale and clf:
                clf.buffer.clear()   # aliran putus = segmen baru, jangan sambung jendela lama
            was_stale = False

            row = {n: snap[n][0] for n in required}
            row["pedal_gas"] = correct_pedal(row["pedal_gas_raw"], pmin, pmax) if pmax is not None else None
            extras = {n: snap[n][0] for n in extra_map if n in snap}
            imu_ok = bool(imu_s) and imu_s["status"] == "ok"
            if imu_ok:
                row["accel_lat"], row["yaw_rate"] = imu_s["lat"], imu_s["yaw"]
            tick += 1
            # status: prediksi | isi_window | lambat (< min_speed) | tunggu_accel | log
            if not clf:
                status = "log"
            elif not poller.accel_ready:
                status = "tunggu_accel"
            elif row["speed_kmh"] < min_speed:
                # Baris ini dibuang saat training -> jangan diprediksi. Label terakhir
                # ditahan; jendela dimulai lagi (Dataset: baris dibuang = segmen baru).
                clf.buffer.clear()
                status = "lambat"
            else:
                clf.push(row)
                status = "isi_window"
                if clf.ready:
                    status = "prediksi"
                    if tick % args.predict_every == 0:
                        raw, smoothed, style = clf.predict()

            if writer:
                writer.writerow([f"{time.time():.3f}", f"{now - t0:.3f}",
                                 row["speed_kmh"], row["rpm"], row["pedal_gas_raw"],
                                 "" if row["pedal_gas"] is None else f"{row['pedal_gas']:.2f}",
                                 f"{row['accel_ms2']:.4f}"]
                                + ([f"{imu_s['lat']:.4f}", f"{imu_s['yaw']:.5f}", f"{imu_s['lon']:.4f}", imu_s["status"]]
                                   if imu_ok else (["", "", "", imu_s["status"]] if imu else []))
                                + [extras.get(n, "") for n in extra_map]
                                + [f"{poller.cycle_hz:.2f}",
                                   "" if raw is None else f"{raw:.4f}",
                                   "" if smoothed is None else f"{smoothed:.4f}",
                                   style, status, args.label])
                n_rows += 1
                if n_rows % 50 == 0:
                    log_file.flush()

            if clf and status == "lambat":
                held = f"tahan {style}" if style else "belum ada label"
                head = f"[< {min_speed:g} km/jam, {held}] | "
            elif clf and status == "prediksi" and smoothed is not None:
                filled = int(max(0.0, min(1.0, smoothed)) * 20)
                color = "\033[91m" if style == "RACING" else "\033[92m"
                head = f"[{'#' * filled}{'-' * (20 - filled)}] {color}{style:<7}\033[0m {smoothed:.3f} | "
            elif clf:
                held = f", tahan {style}" if style else ""
                head = f"[mengisi window {len(clf.buffer):>2}/{clf.window}{held}] | "
            else:
                head = "[LOG] "
            pedal_txt = f"{row['pedal_gas']:5.1f}%" if row["pedal_gas"] is not None else f"raw {row['pedal_gas_raw']:5.1f}%"
            if imu_ok:
                imu_txt = f"Lat {imu_s['lat']:+5.2f} | Yaw {imu_s['yaw']:+6.3f} | "
            elif imu:
                imu_txt = f"IMU {imu_s['status']} | "
            else:
                imu_txt = ""
            print(f"\r{head}Spd {row['speed_kmh']:4.0f} km/h | RPM {row['rpm']:5.0f} | "
                  f"Pedal {pedal_txt} | Acc {row['accel_ms2']:+5.2f} | {imu_txt}"
                  f"poll {poller.cycle_hz:4.1f} Hz   ", end="", flush=True)

    except KeyboardInterrupt:
        pass
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        if poller:
            poller.stop_event.set()
            poller.join(timeout=3.0)
        if log_file:
            log_file.close()
        if imu_httpd:
            imu_httpd.shutdown()
        session.close()
        print("\n\nScan dihentikan.")


if __name__ == "__main__":
    main()
