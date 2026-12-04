import os

import numpy as np
import pandas as pd

# ============================================================
# KONFIGURASI
# ============================================================
# Fitur model DIBATASI pada besaran yang benar-benar terbaca dari OBD-II mobil
# uji (pemindaian ELM327, 2 Des 2026) dan juga ada di BeamNG (OutGauge):
#   speed_kmh  <- PID 0D  (km/jam bulat)
#   rpm        <- PID 0C
#   pedal_gas  <- PID 49  (posisi pedal akselerator D, dikoreksi ke 0..100 %)
#   accel_ms2  <- selisih speed_kmh (OBD-II tidak punya PID akselerasi)
# Posisi gigi (PID A4), pedal rem, akselerasi lateral, laju yaw, dan sudut
# kemudi TIDAK tersedia di mobil uji, jadi tidak dipakai.
RECORDED_FEATURES = ['speed_kmh', 'rpm', 'pedal_gas']
DERIVED_FEATURES  = ['accel_ms2']
FEATURES = RECORDED_FEATURES + DERIVED_FEATURES

# Nama kolom lama -> baru. Rekaman v1/v2 (telext_advanced/telext_v2) masih
# menamai pedal gas 'throttle' (nilainya sama: input pedal 0..100 %).
COLUMN_ALIASES = {'throttle': 'pedal_gas'}

SPEED_RES_KMH = 1.0    # resolusi PID 0D; kecepatan simulator dibulatkan ke sini
ACCEL_MA_LEN  = 3      # m pada moving average akselerasi (Tabel hyperparameter)
ACCEL_CLIP    = 15.0   # m/s^2, sama dengan CLIP_SPECS training & OBDPoller

# Selisih timestamp antar baris (detik) yang dianggap sebagai putusnya rekaman.
# Perekaman 10 Hz -> jarak normal ~0.1 s. Lebih dari ini = sesi baru / ada bagian hilang.
GAP_S = 1.0

# Filter untuk membuang data ambigu. HANYA filter fisik netral (berlaku sama
# untuk kedua kelas) yang boleh ada di sini — bukan ambang rpm/pedal/speed
# per kelas. Label "normal" vs "racing" berasal dari SESI rekaman (niat
# pengemudi saat itu), bukan dari nilai fitur.
MIN_SPEED_KMH = 15     # buang baris mobil diam; identik di kedua kelas


# ============================================================
# LOAD & SEGMENTASI
# ============================================================
def load_recording(path: str) -> tuple:
    """
    Membaca satu CSV rekaman (v1, v2, v3, atau log OBD-II), mengambil kolom
    yang dibutuhkan saja, dan membuang baris rusak (NaN/inf).
    Kolom accel_ms2 bawaan rekaman lama (MotionSim / turunan kecepatan mentah)
    SENGAJA diabaikan: akselerasi selalu dihitung ulang dari kecepatan bulat
    di add_accel_from_speed(), sama seperti di mobil.
    Kolom `_row` menyimpan posisi baris asli agar celah akibat filter bisa dikenali.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    df = df.rename(columns={old: new for old, new in COLUMN_ALIASES.items()
                            if old in df.columns and new not in df.columns})

    required = ['timestamp'] + RECORDED_FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"{os.path.basename(path)}: kolom {missing} tidak ada. "
            "Rekam memakai Telemetry_Extract/telext_v3.py."
        )

    df = df[required].apply(pd.to_numeric, errors='coerce')
    df = df.replace([np.inf, -np.inf], np.nan)
    df['_row'] = np.arange(len(df))

    n_before = len(df)
    df = df.dropna(subset=required)
    return df, n_before - len(df)


def assign_segments(df: pd.DataFrame) -> pd.Series:
    """
    Segmen = potongan baris yang benar-benar berurutan di waktu.
    Segmen baru dimulai jika:
      - ada baris di antaranya yang dibuang (filter / NaN),
      - timestamp mundur atau melompat lebih dari GAP_S (sesi rekaman berbeda).
    Sliding window di training.py hanya boleh berada di dalam satu segmen,
    sehingga tidak ada window yang menyambung dua kejadian yang tidak berhubungan.
    """
    dt = df['timestamp'].diff()
    boundary = (df['_row'].diff() != 1) | (dt <= 0) | (dt > GAP_S)
    boundary.iloc[0] = True
    return boundary.cumsum() - 1


def add_accel_from_speed(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menyamakan kecepatan dengan PID 0D lalu menghitung akselerasi longitudinal
    dari selisihnya — aturan yang SAMA dengan OBDPoller._update_accel() di
    mobil dan telext_v3.AccelEstimator di BeamNG real-time:
        speed_kmh = round(speed_kmh)                      (resolusi 1 km/jam)
        a_i       = (v_i - v_{i-1}) / (t_i - t_{i-1})     (v dalam m/s)
        accel_ms2 = rata-rata ACCEL_MA_LEN nilai a terakhir, clip +-ACCEL_CLIP
    Dihitung per segmen waktu MENTAH (sebelum filter kecepatan) supaya sama
    dengan aliran data live yang terus berjalan. Baris awal tiap segmen yang
    belum punya ACCEL_MA_LEN selisih bernilai NaN dan dibuang pemanggil.
    """
    df = df.copy()
    df['speed_kmh'] = (df['speed_kmh'] / SPEED_RES_KMH).round() * SPEED_RES_KMH
    seg = assign_segments(df)
    v  = df['speed_kmh'] / 3.6
    a  = v.groupby(seg).diff() / df['timestamp'].groupby(seg).diff()
    ma = a.groupby(seg).transform(lambda s: s.rolling(ACCEL_MA_LEN, min_periods=ACCEL_MA_LEN).mean())
    df['accel_ms2'] = ma.clip(-ACCEL_CLIP, ACCEL_CLIP)
    return df


def prepare_class(path: str, label: str, keep_fn, seg_offset: int) -> tuple:
    df, n_invalid = load_recording(path)
    n_loaded = len(df) + n_invalid

    df = add_accel_from_speed(df)
    n_accel_nan = int(df['accel_ms2'].isna().sum())

    keep = keep_fn(df) & df['accel_ms2'].notna()
    n_filtered = int((~keep).sum()) - n_accel_nan
    df = df[keep].copy()
    if df.empty:
        raise ValueError(f"{os.path.basename(path)}: semua baris terbuang oleh filter.")

    df['segment'] = assign_segments(df) + seg_offset
    df['label'] = label

    seg_len = df.groupby('segment').size()
    stats = {
        'label': label, 'loaded': n_loaded, 'invalid': n_invalid,
        'filtered': n_filtered, 'accel_nan': n_accel_nan, 'kept': len(df),
        'segments': len(seg_len),
        'seg_min': int(seg_len.min()), 'seg_med': int(seg_len.median()),
        'seg_max': int(seg_len.max()),
        'dt_med': float(df.groupby('segment')['timestamp'].diff().median()),
    }
    return df, stats


def keep_idle_removed(df: pd.DataFrame) -> pd.Series:
    """Filter netral: buang baris mobil diam. Sama untuk kedua kelas, jadi
    tidak mendefinisikan 'normal'/'racing' lewat nilai fitur."""
    return df['speed_kmh'] >= MIN_SPEED_KMH


keep_normal = keep_idle_removed
keep_racing = keep_idle_removed


# ============================================================
# MERGE
# ============================================================
def merge_beamng_data(normal_path: str, racing_path: str, output_name: str = 'dataset_labeled.csv'):
    """
    Menggabungkan data Normal dan Racing, menyamakan fiturnya dengan OBD-II,
    memberi id `segment`, lalu menyimpan sebagai CSV siap training.

    PENTING:
      - Baris TIDAK di-shuffle dan TIDAK disambung lintas segmen.
      - Kolom `segment` dipakai training.py untuk membuat window dan membagi
        train/val/test tanpa kebocoran (window overlap antar split).
      - Label "normal"/"racing" murni dari sesi rekaman (nama file).
    """
    for p in (normal_path, racing_path):
        if not os.path.exists(p):
            print(f"File {p} tidak ditemukan!")
            return None

    df_normal, st_n = prepare_class(normal_path, 'normal', keep_normal, seg_offset=0)
    df_racing, st_r = prepare_class(racing_path, 'racing', keep_racing,
                                    seg_offset=int(df_normal['segment'].max()) + 1)

    cols = ['timestamp', 'label', 'segment'] + FEATURES
    df_combined = pd.concat([df_normal[cols], df_racing[cols]], axis=0, ignore_index=True)

    print("-" * 60)
    print(f"FITUR (setara OBD-II): {FEATURES}")
    print("STATS PEMBERSIHAN DATA:")
    for st in (st_n, st_r):
        print(f"  {st['label']:<7}: dimuat {st['loaded']:>6} | rusak {st['invalid']:>4} "
              f"| awal-segmen(akselerasi) {st['accel_nan']:>3} | terfilter {st['filtered']:>5} "
              f"| dipakai {st['kept']:>6}")
        print(f"           segmen {st['segments']:>3} "
              f"(panjang min/median/maks = {st['seg_min']}/{st['seg_med']}/{st['seg_max']} baris) "
              f"| dt median {st['dt_med']:.3f} s (~{1 / st['dt_med']:.1f} Hz)")
    print(f"  Total  : {len(df_combined):>6} baris")
    print("-" * 60)
    print("Ringkasan fitur per kelas (min / median / maks):")
    for col in FEATURES:
        parts = []
        for lbl, g in df_combined.groupby('label'):
            parts.append(f"{lbl} {g[col].min():.2f}/{g[col].median():.2f}/{g[col].max():.2f}")
        print(f"  {col:<10}: " + " | ".join(parts))
    print("-" * 60)
    print("Distribusi label akhir:")
    print(df_combined['label'].value_counts().to_string())
    print("-" * 60)
    print("NOTE: Tidak di-shuffle. Window & split dilakukan per segmen di training.py.")

    df_combined.to_csv(output_name, index=False)
    print(f"Dataset tersimpan di: {output_name}")
    print(f"Kolom: {df_combined.columns.tolist()}")
    return df_combined


if __name__ == '__main__':
    base_dir    = os.path.dirname(os.path.abspath(__file__))
    normal_path = os.path.join(base_dir, 'Normal.csv')
    racing_path = os.path.join(base_dir, 'Racing.csv')
    output_path = os.path.join(base_dir, 'dataset_labeled.csv')

    merge_beamng_data(normal_path, racing_path, output_name=output_path)
