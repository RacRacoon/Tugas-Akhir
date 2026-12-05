"""
telemetry.py (v3)
Klasifikasi gaya berkendara BeamNG.drive secara real-time, memakai HANYA
besaran yang juga tersedia di OBD-II mobil uji:

  speed_kmh  OutGauge speed, dibulatkan ke 1 km/jam (= resolusi PID 0D)
  rpm        OutGauge rpm                              (PID 0C)
  pedal_gas  OutGauge throttle (input pedal 0..100 %)  (PID 49)
  accel_ms2  selisih speed_kmh bulat, moving average m=3, clip +-15
             (telext_v3.AccelEstimator, aturan sama dengan Dataset.py & OBDPoller)

Beda dari v2: MotionSim, laju yaw, akselerasi lateral, dan estimasi kemudi
dihapus karena tidak ada padanannya di OBD-II.

Fitur, urutan, batas clip, m akselerasi, resolusi kecepatan, jeda segmen,
dan kecepatan minimum dibaca dari Models/features.json (ditulis training.py),
jadi tidak bisa diam-diam tidak sinkron dengan model. Di bawah min_speed_kmh
(8 km/jam) tidak ada prediksi: data itu dibuang saat training, jadi label
terakhir ditahan dan jendela diisi ulang setelah mobil jalan lagi.
Parsing paket di-import dari Telemetry_Extract/telext_v3.py (satu sumber
kebenaran dengan skrip perekam).
"""

import json
import os
import select
import sys
import time
import warnings
from collections import deque

import numpy as np
import joblib
import tensorflow as tf

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore', category=UserWarning)

_BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_BASE, '..', 'Telemetry_Extract'))
import telext_v3 as rec  # noqa: E402  (sumber tunggal parsing OutGauge & hitung akselerasi)

MODEL_PATH    = os.path.join(_BASE, '..', 'Models', 'driver_style_model.h5')
SCALER_PATH   = os.path.join(_BASE, '..', 'Models', 'scaler.bin')
FEATURES_PATH = os.path.join(_BASE, '..', 'Models', 'features.json')

STALE_S          = 0.5
PREDICT_EVERY_N  = 3       # prediksi tiap 3 tick (~0.3 s pada 10 Hz)
SMOOTHING_LEN    = 15
THRESHOLD_RACING = 0.85
THRESHOLD_NORMAL = 0.50

# ============================================================
# LOAD MODEL, SCALER & DAFTAR FITUR
# ============================================================
print('Memuat model AI...')
model  = tf.keras.models.load_model(MODEL_PATH, compile=False)
scaler = joblib.load(SCALER_PATH)

with open(FEATURES_PATH) as f:
    _cfg = json.load(f)
FEATURES   = _cfg['features']
CLIP_SPECS = _cfg.get('clip_specs', {})
RATE_HZ    = float(_cfg.get('rate_hz', rec.RATE_HZ))
ACCEL_MA   = int(_cfg.get('accel_ma_len', rec.ACCEL_MA_LEN))
ACCEL_CLIP = float(CLIP_SPECS.get('accel_ms2', rec.ACCEL_CLIP))
SPEED_RES  = float(_cfg.get('speed_res_kmh', rec.SPEED_RES_KMH))
GAP_S      = float(_cfg.get('gap_s', rec.GAP_S))
MIN_SPEED  = float(_cfg.get('min_speed_kmh', rec.MIN_SPEED_KMH))
CLIP_IDX   = {FEATURES.index(col): limit for col, limit in CLIP_SPECS.items() if col in FEATURES}

WINDOW_SIZE = model.input_shape[1]
N_FEATURES  = model.input_shape[2]
if N_FEATURES != len(FEATURES):
    sys.exit(
        f"Model butuh {N_FEATURES} fitur tapi features.json berisi {len(FEATURES)} "
        f"({FEATURES}). Model dan features.json tidak sinkron — retrain atau cek path."
    )
print(f'Model loaded | window={WINDOW_SIZE} | fitur={FEATURES} | {RATE_HZ:.0f} Hz')
print(f'Aturan fitur: resolusi {SPEED_RES:g} km/jam | akselerasi MA m={ACCEL_MA} clip +-{ACCEL_CLIP:g} '
      f'| jeda segmen {GAP_S:g} s | prediksi hanya >= {MIN_SPEED:g} km/jam')


@tf.function(
    input_signature=[tf.TensorSpec(shape=(1, None, None), dtype=tf.float32)],
    reduce_retracing=True
)
def _predict(x):
    return model(x, training=False)


# ============================================================
# MAIN LOOP
# ============================================================
def main():
    data_buffer        = deque(maxlen=WINDOW_SIZE)
    prediction_history = deque(maxlen=SMOOTHING_LEN)
    accel_est          = rec.AccelEstimator(ma_len=ACCEL_MA, clip=ACCEL_CLIP, gap_s=GAP_S)
    current_style      = 'NORMAL'
    tick_counter       = 0

    g_sock = rec.make_socket(rec.OUTGAUGE_ADDR)

    interval  = 1.0 / RATE_HZ
    next_tick = time.perf_counter() + interval
    latest_g  = None
    t_g       = 0.0

    print(f'Siap! Monitoring BeamNG — OutGauge:{rec.OUTGAUGE_ADDR[1]} @ {RATE_HZ:.0f} Hz')
    print('Tekan Ctrl+C untuk berhenti.\n')

    try:
        while True:
            timeout = max(0.0, next_tick - time.perf_counter())
            ready, _, _ = select.select([g_sock], [], [], timeout)
            if ready:
                raw, _addr = g_sock.recvfrom(1024)
                if len(raw) >= rec.OUTGAUGE_MIN_LEN:
                    latest_g, t_g = rec.parse_outgauge(raw), time.perf_counter()

            now = time.perf_counter()
            if now < next_tick:
                continue
            next_tick = now + interval if now - next_tick > interval else next_tick + interval

            if latest_g is None or now - t_g > STALE_S:
                # Aliran putus: mulai ulang hitungan akselerasi & jendela,
                # sama seperti segmen baru di Dataset.py.
                accel_est.reset()
                data_buffer.clear()
                print('\rMenunggu OutGauge... (aktifkan di Options > Other)', end='', flush=True)
                continue

            row = dict(latest_g)
            row['speed_kmh'] = float(round(row['speed_kmh'] / SPEED_RES) * SPEED_RES)
            # Akselerasi tetap dihitung di bawah MIN_SPEED (di Dataset.py dihitung
            # sebelum filter kecepatan), baru kemudian barisnya dilewati.
            row['accel_ms2'] = accel_est.update(row['speed_kmh'], now)
            if not accel_est.ready:
                continue   # di training, baris awal segmen tanpa m selisih juga dibuang

            if row['speed_kmh'] < MIN_SPEED:
                # Baris ini dibuang saat training -> tidak diprediksi. Label terakhir
                # ditahan; jendela mulai lagi (Dataset: baris dibuang = segmen baru).
                data_buffer.clear()
                print(f'\r[< {MIN_SPEED:g} km/jam, tahan {current_style}]'
                      f' | Spd: {row["speed_kmh"]:>4.0f} km/h | RPM: {row["rpm"]:>5.0f}'
                      f' | Pedal: {row["pedal_gas"]:>5.1f}%          ', end='', flush=True)
                continue

            try:
                features = [row[name] for name in FEATURES]
            except KeyError as e:
                sys.exit(f"Fitur {e} dari features.json tidak dihasilkan telext_v3. "
                         "Model dilatih dengan fitur yang tidak tersedia di OBD-II.")

            for idx, limit in CLIP_IDX.items():
                features[idx] = float(np.clip(features[idx], -limit, limit))

            data_buffer.append(features)
            tick_counter += 1

            if len(data_buffer) < WINDOW_SIZE:
                print(f'\r[mengisi window {len(data_buffer):>2}/{WINDOW_SIZE}, tahan {current_style}]'
                      f' | Spd: {row["speed_kmh"]:>4.0f} km/h          ', end='', flush=True)
                continue
            if tick_counter % PREDICT_EVERY_N != 0:
                continue

            arr    = np.array(data_buffer, dtype=np.float32)
            scaled = scaler.transform(arr)
            tensor = tf.constant(scaled.reshape(1, WINDOW_SIZE, N_FEATURES))

            raw_score = float(_predict(tensor).numpy()[0][0])
            prediction_history.append(raw_score)
            smoothed  = float(np.mean(prediction_history))

            if current_style == 'NORMAL'  and smoothed > THRESHOLD_RACING:
                current_style = 'RACING'
            elif current_style == 'RACING' and smoothed < THRESHOLD_NORMAL:
                current_style = 'NORMAL'

            filled = int(np.clip(smoothed, 0.0, 1.0) * 20)
            bar    = '#' * filled + '-' * (20 - filled)
            color  = '\033[91m' if current_style == 'RACING' else '\033[92m'
            print(
                f'\r[{bar}] {color}{current_style:<7}\033[0m'
                f' | Score: {smoothed:.3f}'
                f' | Spd: {row["speed_kmh"]:>4.0f} km/h'
                f' | RPM: {row["rpm"]:>5.0f}'
                f' | Pedal: {row["pedal_gas"]:>5.1f}%'
                f' | Acc: {row["accel_ms2"]:+5.2f}',
                end='', flush=True
            )

    except KeyboardInterrupt:
        print('\n\nMonitoring dihentikan.')
    finally:
        g_sock.close()


if __name__ == '__main__':
    main()
