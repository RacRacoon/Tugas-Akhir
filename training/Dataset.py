import argparse
import glob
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

# Kelas = nama subfolder di folder rekaman: rekaman/normal/*.csv, rekaman/racing/*.csv
CLASSES = ['normal', 'racing']

# Nama kolom lama -> baru. Rekaman v1/v2 (telext_advanced/telext_v2) masih
# menamai pedal gas 'throttle' (nilainya sama: input pedal 0..100 %).
COLUMN_ALIASES = {'throttle': 'pedal_gas'}

SPEED_RES_KMH = 1.0    # resolusi PID 0D; kecepatan simulator dibulatkan ke sini
ACCEL_MA_LEN  = 3      # m pada moving average akselerasi (Tabel hyperparameter)
ACCEL_CLIP    = 15.0   # m/s^2, sama dengan CLIP_SPECS training & OBDPoller

# Selisih timestamp antar baris (detik) yang dianggap sebagai putusnya rekaman.
# Perekaman 10 Hz -> jarak normal ~0.1 s. Lebih dari ini = ada bagian hilang.
GAP_S = 1.0

# Filter untuk membuang data ambigu. HANYA filter fisik netral (berlaku sama
# untuk kedua kelas) yang boleh ada di sini — bukan ambang rpm/pedal/speed
# per kelas. Label "normal" vs "racing" berasal dari SESI rekaman (niat
# pengemudi saat itu), bukan dari nilai fitur.
MIN_SPEED_KMH = 8      # buang baris mobil diam/merayap; identik di kedua kelas.
                       # Ditulis ke features.json -> program live (BeamNG & OBD)
                       # juga tidak memprediksi di bawah kecepatan ini.

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
REKAMAN_DIR  = os.path.join(BASE_DIR, 'rekaman')
OUTPUT_PATH  = os.path.join(BASE_DIR, 'dataset_labeled.csv')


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
      - timestamp mundur atau melompat lebih dari GAP_S.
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


def keep_idle_removed(df: pd.DataFrame) -> pd.Series:
    """Filter netral: buang baris mobil diam. Sama untuk kedua kelas, jadi
    tidak mendefinisikan 'normal'/'racing' lewat nilai fitur."""
    return df['speed_kmh'] >= MIN_SPEED_KMH


# ============================================================
# SESI
# ============================================================
def driver_from_filename(path: str, label: str) -> str:
    """
    Nama file dari telext_v3.py: <label>_<pengemudi>_<YYYYmmdd>_<HHMMSS>.csv.
    File dengan nama lain (mis. rekaman lama Normal.csv) -> 'tidak-diketahui'.
    """
    parts = os.path.splitext(os.path.basename(path))[0].split('_')
    if len(parts) >= 4 and parts[0] == label and parts[-2].isdigit() and parts[-1].isdigit():
        return '_'.join(parts[1:-2])
    return 'tidak-diketahui'


def session_sort_key(name: str) -> tuple:
    """Urut sesi menurut waktu rekam (<YYYYmmdd>_<HHMMSS> di akhir nama), bukan abjad
    (nama pengemudi ada sebelum tanggal). Nama tanpa waktu ditaruh paling awal."""
    parts = os.path.splitext(os.path.basename(name))[0].split('_')
    if len(parts) >= 2 and parts[-2].isdigit() and parts[-1].isdigit():
        return (1, parts[-2] + parts[-1], name)
    return (0, '', name)


def find_sessions(rekaman_dir: str) -> list:
    """Semua file sesi: rekaman/<kelas>/*.csv, urut waktu rekam."""
    sessions = []
    for label in CLASSES:
        for path in sorted(glob.glob(os.path.join(rekaman_dir, label, '*.csv')), key=session_sort_key):
            sessions.append((label, path))
    return sessions


def prepare_session(path: str, label: str, seg_offset: int) -> tuple:
    df, n_invalid = load_recording(path)
    n_loaded = len(df) + n_invalid
    duration_min = (df['timestamp'].max() - df['timestamp'].min()) / 60 if len(df) else 0.0

    df = add_accel_from_speed(df)
    keep = keep_idle_removed(df) & df['accel_ms2'].notna()
    df = df[keep].copy()

    session = os.path.splitext(os.path.basename(path))[0]
    stats = {'session': session, 'label': label, 'driver': driver_from_filename(path, label),
             'loaded': n_loaded, 'kept': len(df), 'minutes': duration_min,
             'hz': np.nan, 'segments': 0}
    if df.empty:
        return df, stats

    df['segment'] = assign_segments(df) + seg_offset
    df['label'] = label
    df['session'] = session
    df['driver'] = stats['driver']
    stats['segments'] = int(df['segment'].nunique())
    dt_med = float(df.groupby('segment')['timestamp'].diff().median())
    stats['hz'] = 1.0 / dt_med if dt_med > 0 else np.nan
    return df, stats


# ============================================================
# GABUNG SEMUA SESI
# ============================================================
def build_dataset(rekaman_dir: str = REKAMAN_DIR, output_path: str = OUTPUT_PATH):
    """
    Menggabungkan SEMUA file sesi di rekaman/normal/ dan rekaman/racing/,
    menyamakan fiturnya dengan OBD-II, memberi id `segment` dan `session`,
    lalu menulis ulang dataset_labeled.csv.

    File rekaman TIDAK diubah atau dihapus. Untuk membuang satu sesi,
    pindahkan filenya ke rekaman/_buang/ lalu jalankan ulang skrip ini.

    PENTING:
      - Baris TIDAK di-shuffle dan TIDAK disambung lintas segmen/sesi.
      - Kolom `segment` dipakai training.py untuk membuat window tanpa
        kebocoran; kolom `session` dipakai untuk menyisihkan sesi uji.
      - Label "normal"/"racing" murni dari folder sesi, bukan dari ambang fitur.
    """
    sessions = find_sessions(rekaman_dir)
    counts = {c: sum(1 for lbl, _ in sessions if lbl == c) for c in CLASSES}
    empty = [c for c in CLASSES if counts[c] == 0]
    if empty:
        print(f"Tidak ada file sesi untuk kelas {empty} di {rekaman_dir}.")
        print("Rekam dulu, contoh: python Telemetry_Extract/telext_v3.py normal --driver rakan")
        print(f"{os.path.basename(output_path)} TIDAK diubah.")
        return None

    frames, all_stats = [], []
    seg_offset = 0
    for label, path in sessions:
        df, st = prepare_session(path, label, seg_offset)
        all_stats.append(st)
        if not df.empty:
            frames.append(df)
            seg_offset = int(df['segment'].max()) + 1

    cols = ['timestamp', 'label', 'session', 'driver', 'segment'] + FEATURES
    df_combined = pd.concat([f[cols] for f in frames], axis=0, ignore_index=True)

    print("-" * 92)
    print(f"Folder rekaman : {rekaman_dir}")
    print(f"Fitur (OBD-II) : {FEATURES}")
    print("-" * 92)
    print(f"{'kelas':<7} {'sesi':<36} {'pengemudi':<14} {'menit':>6} {'Hz':>5} {'dimuat':>7} {'dipakai':>8} {'seg':>4}")
    for st in all_stats:
        hz = f"{st['hz']:.1f}" if st['hz'] == st['hz'] else '-'
        flag = '  <- kosong setelah filter' if st['kept'] == 0 else ''
        print(f"{st['label']:<7} {st['session'][:36]:<36} {st['driver'][:14]:<14} {st['minutes']:>6.1f} "
              f"{hz:>5} {st['loaded']:>7} {st['kept']:>8} {st['segments']:>4}{flag}")
    print("-" * 92)
    for label in CLASSES:
        sub = df_combined[df_combined['label'] == label]
        print(f"  {label:<7}: {sub['session'].nunique()} sesi, {sub['driver'].nunique()} pengemudi, "
              f"{len(sub)} baris (~{len(sub) / 600:.1f} menit dipakai)")
    print("-" * 92)
    print("Ringkasan fitur per kelas (min / median / maks):")
    for col in FEATURES:
        parts = []
        for lbl, g in df_combined.groupby('label'):
            parts.append(f"{lbl} {g[col].min():.2f}/{g[col].median():.2f}/{g[col].max():.2f}")
        print(f"  {col:<10}: " + " | ".join(parts))
    n_clip = int((df_combined['accel_ms2'].abs() >= ACCEL_CLIP).sum())
    if n_clip:
        print(f"  Info: {n_clip} baris akselerasi menempel di batas +-{ACCEL_CLIP:g} m/s^2 "
              f"(wajar untuk rem darurat; tabrakan dicek oleh telext_v3.py saat merekam)")
    print("-" * 92)

    df_combined.to_csv(output_path, index=False)
    print(f"Dataset tersimpan di: {output_path}")
    print(f"Kolom: {df_combined.columns.tolist()}")
    return df_combined


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Gabungkan semua sesi rekaman menjadi dataset_labeled.csv.')
    ap.add_argument('--dir', default=REKAMAN_DIR,
                    help='folder rekaman berisi subfolder normal/ dan racing/ (default training/rekaman)')
    ap.add_argument('--out', default=OUTPUT_PATH, help='file keluaran (default training/dataset_labeled.csv)')
    args = ap.parse_args()
    build_dataset(args.dir, args.out)
