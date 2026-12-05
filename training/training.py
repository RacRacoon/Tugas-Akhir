import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# satu sumber kebenaran daftar fitur & aturan fitur dgn Dataset.py
from Dataset import (FEATURES, ACCEL_MA_LEN, ACCEL_CLIP, SPEED_RES_KMH, MIN_SPEED_KMH,
                     GAP_S, session_sort_key)

# ============================================================
# KONFIGURASI
# ============================================================
RATE_HZ     = 10.0  # laju data simulator & OBD-II (10,3 Hz terukur di mobil uji)
WINDOW_SIZE = 30    # Jumlah time-step per sampel (10 Hz -> 3 detik)
STEP_SIZE   = 5     # Step lebih kecil = lebih banyak sampel dari data yang sama
EPOCHS      = 100
BATCH_SIZE  = 32
RANDOM_SEED = 42

# Pembagian data:
#  - mode 'sesi' (default bila tiap kelas punya >= 2 sesi): satu sesi UTUH per
#    kelas jadi data uji (default: sesi terakhir = rekaman paling baru, atau
#    pilih sendiri lewat --test-session). Sesi lain dipotong per blok untuk
#    train/val. Ini menguji model pada sesi yang belum pernah dilihat.
#  - mode 'blok': semua sesi dipotong per BLOK baris berurutan lalu diacak ke
#    train/val/test (dipakai otomatis bila ada kelas yang baru punya 1 sesi).
# Window yang overlap tidak boleh terpisah antara train dan test (kebocoran data).
BLOCK_ROWS = 200    # ~20 detik pada 10 Hz
VAL_FRAC   = 0.15
TEST_FRAC  = 0.15   # hanya mode 'blok'; di mode 'sesi' porsi uji = isi sesi uji

# FEATURES diimpor dari Dataset.py (lihat import di atas). Urutan ini juga
# harus dipakai saat inferensi (telemetry.py membaca urutan ini dari
# features.json, bukan hardcode, jadi otomatis ikut kalau FEATURES berubah).

# Batas clipping outlier. Fitur lain (speed_kmh, rpm, pedal_gas) sudah
# terbatas secara fisik, jadi hanya akselerasi yang di-clip. Nilainya sama
# dengan ACCEL_CLIP di Dataset.py dan OBDPoller (obd2_live_classifier.py).
CLIP_SPECS = {
    'accel_ms2': ACCEL_CLIP,
}
CLIP_COLS = list(CLIP_SPECS.keys())

# Path output default
DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'Models')


# ============================================================
# 1. BLOK -> SPLIT -> WINDOW (tanpa kebocoran, tanpa lintas segmen)
# ============================================================
def make_blocks(df: pd.DataFrame, le: LabelEncoder) -> list:
    """
    Memotong tiap segmen (baris berurutan murni satu kelas, lihat Dataset.py)
    menjadi blok ~BLOCK_ROWS baris. Window nanti hanya dibuat DI DALAM satu blok,
    jadi tidak ada window yang menyambung dua segmen atau dua split.
    """
    missing = [c for c in FEATURES + ['label', 'segment'] if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom tidak ditemukan: {missing}. Jalankan ulang Dataset.py.")

    blocks = []
    for (label, _seg), grp in df.groupby(['label', 'segment'], sort=False):
        grp = grp.copy()
        for col, limit in CLIP_SPECS.items():
            grp[col] = grp[col].clip(-limit, limit)
        values = grp[FEATURES].values.astype(np.float32)
        if len(values) < WINDOW_SIZE:
            continue

        n_blocks = max(1, len(values) // BLOCK_ROWS)
        y = int(le.transform([label])[0])
        session = grp['session'].iloc[0] if 'session' in grp.columns else None
        for chunk in np.array_split(values, n_blocks):
            blocks.append({'y': y, 'values': chunk, 'session': session})
    return blocks


def split_blocks(blocks: list, rng: np.random.Generator,
                 val_frac: float = VAL_FRAC, test_frac: float = TEST_FRAC) -> dict:
    """Bagi blok ke train/val/test, terpisah per kelas agar rasio kelas terjaga."""
    split = {'train': [], 'val': [], 'test': []}
    need = 2 + (1 if test_frac > 0 else 0)
    for cls in sorted({b['y'] for b in blocks}):
        idx = rng.permutation([i for i, b in enumerate(blocks) if b['y'] == cls])
        n = len(idx)
        if n < need:
            raise ValueError(
                f"Kelas {cls} hanya punya {n} blok; butuh minimal {need} untuk dibagi. "
                "Rekam data lebih banyak."
            )
        n_test = max(1, round(n * test_frac)) if test_frac > 0 else 0
        n_val  = max(1, round(n * val_frac))
        split['test'] += [blocks[i] for i in idx[:n_test]]
        split['val']  += [blocks[i] for i in idx[n_test:n_test + n_val]]
        split['train'] += [blocks[i] for i in idx[n_test + n_val:]]
    return split


def choose_test_sessions(df: pd.DataFrame, mode: str, requested: str) -> list:
    """
    Tentukan sesi uji. Kembalikan [] untuk mode blok.
    - requested (dipisah koma): pakai sesi itu (nama file tanpa .csv).
    - mode 'auto'/'sesi' tanpa requested: sesi terakhir (urut waktu rekam)
      tiap kelas, asalkan tiap kelas punya >= 2 sesi.
    """
    if mode == 'blok':
        return []
    if 'session' not in df.columns:
        if mode == 'sesi' or requested:
            raise ValueError("Dataset belum punya kolom 'session'. Jalankan ulang Dataset.py.")
        return []

    per_class = {lbl: sorted(g['session'].unique(), key=session_sort_key) for lbl, g in df.groupby('label')}
    if requested:
        chosen = [x.strip() for x in requested.split(',') if x.strip()]
        known = {s_ for ss in per_class.values() for s_ in ss}
        unknown = [c for c in chosen if c not in known]
        if unknown:
            raise ValueError(f"Sesi {unknown} tidak ada di dataset. Pilihan: {sorted(known)}")
        for lbl, ss in per_class.items():
            n_test = sum(1 for x in ss if x in chosen)
            if n_test == 0 or n_test == len(ss):
                raise ValueError(f"Kelas '{lbl}' harus punya minimal 1 sesi uji DAN 1 sesi latih.")
        return chosen

    too_few = [lbl for lbl, ss in per_class.items() if len(ss) < 2]
    if too_few:
        msg = f"Kelas {too_few} baru punya 1 sesi"
        if mode == 'sesi':
            raise ValueError(msg + "; mode 'sesi' butuh minimal 2 sesi per kelas.")
        print(f"   CATATAN: {msg} -> pakai pembagian per blok (data uji dari sesi yang sama).")
        return []
    return [ss[-1] for ss in per_class.values()]


def window_blocks(blocks: list) -> tuple:
    X, y = [], []
    for b in blocks:
        v = b['values']
        for i in range(0, len(v) - WINDOW_SIZE + 1, STEP_SIZE):
            X.append(v[i:i + WINDOW_SIZE])
            y.append(b['y'])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def prepare_data(file_path: str, split_mode: str = 'auto', test_sessions: str = '') -> tuple:
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip().str.lower()

    le = LabelEncoder()
    le.fit(df['label'].unique())
    if len(le.classes_) != 2:
        raise ValueError(f"Butuh tepat 2 label, ditemukan: {list(le.classes_)}")
    print(f"   Label ditemukan: {list(le.classes_)}")

    blocks = make_blocks(df, le)
    rng    = np.random.default_rng(RANDOM_SEED)
    test_set = choose_test_sessions(df, split_mode, test_sessions)
    if test_set:
        rest  = [b for b in blocks if b['session'] not in test_set]
        split = split_blocks(rest, rng, val_frac=VAL_FRAC / (1 - TEST_FRAC), test_frac=0)
        split['test'] = [b for b in blocks if b['session'] in test_set]
        split_info = {'mode': 'sesi', 'test_sessions': list(test_set)}
        print(f"   Pembagian per SESI. Sesi uji: {test_set}")
    else:
        split = split_blocks(blocks, rng)
        split_info = {'mode': 'blok', 'test_sessions': []}
        print("   Pembagian per BLOK (train/val/test dari sesi yang sama).")

    data = {}
    for name in ('train', 'val', 'test'):
        X, y = window_blocks(split[name])
        if len(X) == 0 or len(np.unique(y)) < 2:
            raise ValueError(f"Split '{name}' kosong atau hanya satu kelas. Tambah data.")
        if not np.isfinite(X).all():
            raise ValueError(f"Split '{name}' berisi NaN/inf.")
        data[name] = (X, y)
        counts = {c: int((y == i).sum()) for i, c in enumerate(le.classes_)}
        print(f"   [{name:<5}] {len(split[name]):>3} blok -> {len(X):>5} window {counts}")
    return data, le, df, split_info


def single_feature_auc(df: pd.DataFrame, le: LabelEncoder) -> list:
    """
    Daya pisah tiap fitur sendirian (AUC, arah tidak dipedulikan: max(AUC, 1-AUC)).
    - 'nilai per cuplikan'        : nilai fitur di tiap baris.
    - 'simpangan baku per jendela': std fitur dalam jendela WINDOW_SIZE baris
      (langkah STEP_SIZE) di dalam satu segmen.
    Dihitung pada seluruh dataset, sama seperti Tabel AUC fitur tunggal percobaan 2.
    """
    y_row = le.transform(df['label'])
    rows = []

    def add(name, kind, y, score):
        auc = roc_auc_score(y, score)
        rows.append({'feature': name, 'kind': kind, 'auc': round(float(max(auc, 1 - auc)), 4),
                     'higher_in': le.classes_[1] if auc >= 0.5 else le.classes_[0]})

    for col in FEATURES:
        vals = df[col].abs() if col == 'accel_ms2' else df[col]
        add(col, 'nilai mutlak per cuplikan' if col == 'accel_ms2' else 'nilai per cuplikan', y_row, vals)

    for col in FEATURES:
        stds, ys = [], []
        for (label, _seg), grp in df.groupby(['label', 'segment'], sort=False):
            v = grp[col].values
            for i in range(0, len(v) - WINDOW_SIZE + 1, STEP_SIZE):
                stds.append(float(np.std(v[i:i + WINDOW_SIZE])))
                ys.append(int(le.transform([label])[0]))
        add(col, 'simpangan baku per jendela', ys, stds)

    rows.sort(key=lambda r: -r['auc'])
    return rows


# ============================================================
# 2. ARSITEKTUR MODEL — CNN + BiLSTM
#    Ukuran disesuaikan dengan ukuran dataset (~1000-2000 sampel)
# ============================================================
def build_model(win_len: int, feat_len: int) -> tf.keras.Model:
    """
    Arsitektur sederhana tapi efektif untuk dataset ~1000-2000 sampel:
      Conv1D  -> deteksi pola kontrol lokal
      BiLSTM  -> konteks temporal maju-mundur
      LSTM    -> representasi sekuensial final
      Dense   -> klasifikasi biner
    Ukuran layer sengaja dikecilkan untuk menghindari overfit pada dataset kecil.
    """
    inp = layers.Input(shape=(win_len, feat_len), name='input')

    # --- Blok CNN ---
    x = layers.Conv1D(
        filters=32, kernel_size=3, padding='causal',
        activation='linear', name='conv1'
    )(inp)
    x = layers.PReLU(shared_axes=[1], name='prelu_conv')(x)
    x = layers.BatchNormalization(name='bn_conv')(x)
    x = layers.MaxPooling1D(pool_size=2, name='pool')(x)
    x = layers.Dropout(0.3, name='drop_conv')(x)

    # --- Blok BiLSTM ---
    x = layers.Bidirectional(
        layers.LSTM(32, return_sequences=True, dropout=0.2, recurrent_dropout=0.1),
        name='bilstm'
    )(x)
    x = layers.LayerNormalization(name='ln_bilstm')(x)

    # --- Blok LSTM kedua ---
    x = layers.LSTM(16, return_sequences=False, dropout=0.2, name='lstm2')(x)
    x = layers.LayerNormalization(name='ln_lstm2')(x)

    # --- Blok Dense ---
    x = layers.Dense(16, activation='linear', name='dense1')(x)
    x = layers.PReLU(name='prelu_dense')(x)
    x = layers.Dropout(0.3, name='drop_dense')(x)

    out = layers.Dense(1, activation='sigmoid', name='output')(x)

    mdl = models.Model(inp, out, name='DrivingStyleClassifier')
    mdl.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
    )
    return mdl


# ============================================================
# 3. MAIN
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=os.path.join(os.path.dirname(__file__), 'dataset_labeled.csv'))
    ap.add_argument('--out-dir', default=DEFAULT_OUTPUT_DIR)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--no-show', action='store_true', help='simpan grafik tanpa membuka jendela plot')
    ap.add_argument('--split', choices=['auto', 'sesi', 'blok'], default='auto',
                    help="auto: per sesi bila tiap kelas punya >= 2 sesi, kalau tidak per blok")
    ap.add_argument('--test-session', default='',
                    help='sesi uji (nama file tanpa .csv, dipisah koma). Default: sesi terakhir tiap kelas')
    args = ap.parse_args()
    if args.no_show:
        matplotlib.use('Agg')

    out_dir      = args.out_dir
    model_path   = os.path.join(out_dir, 'driver_style_model.h5')
    scaler_path  = os.path.join(out_dir, 'scaler.bin')
    encoder_path = os.path.join(out_dir, 'label_encoder.bin')
    config_path  = os.path.join(out_dir, 'features.json')
    report_path  = os.path.join(out_dir, 'training_report.json')

    if not os.path.exists(args.dataset):
        print(f"Error: {args.dataset} tidak ditemukan!")
        return

    os.makedirs(out_dir, exist_ok=True)
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    # --- Load, blok, split, window ---
    print("Memuat data (blok -> split -> window, tanpa kebocoran)...")
    try:
        data, le, df_all, split_info = prepare_data(args.dataset, args.split, args.test_session)
    except ValueError as exc:
        print(f"\nError: {exc}")
        return
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = data['train'], data['val'], data['test']
    print(f"   Shape X train  : {X_train.shape}")

    if len(X_train) < 100:
        print("\nWARNING: Dataset terlalu kecil! Rekam lebih banyak data.")
        return

    # --- Scaling (fit hanya pada train) ---
    feat = X_train.shape[2]
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train.reshape(-1, feat)).reshape(X_train.shape)
    X_val_s   = scaler.transform(X_val.reshape(-1, feat)).reshape(X_val.shape)
    X_test_s  = scaler.transform(X_test.reshape(-1, feat)).reshape(X_test.shape)

    joblib.dump(scaler, scaler_path)
    joblib.dump(le,     encoder_path)
    with open(config_path, 'w') as f:
        json.dump({'features': FEATURES, 'window_size': WINDOW_SIZE,
                   'clip_specs': CLIP_SPECS, 'rate_hz': RATE_HZ,
                   'accel_ma_len': ACCEL_MA_LEN, 'speed_res_kmh': SPEED_RES_KMH,
                   'min_speed_kmh': MIN_SPEED_KMH, 'gap_s': GAP_S}, f, indent=2)
    print(f"\nScaler, encoder & features.json disimpan ke {out_dir}")

    # --- Bangun model ---
    model = build_model(WINDOW_SIZE, feat)
    model.summary()
    n_params = int(model.count_params())
    print(f"Jumlah parameter: {n_params:,}")

    # --- Class weights (dari train saja) ---
    n_cls = [int((y_train == i).sum()) for i in range(len(le.classes_))]
    total = sum(n_cls)
    class_weights = {i: total / (2.0 * n) for i, n in enumerate(n_cls)}
    print(f"\nClass weights: " + ", ".join(f"{c}={class_weights[i]:.3f}" for i, c in enumerate(le.classes_)))

    # --- Callbacks (seleksi model memakai VAL, bukan test) ---
    cb_early = callbacks.EarlyStopping(
        monitor='val_auc', patience=20,
        restore_best_weights=True, mode='max', verbose=1
    )
    cb_reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=8,
        min_lr=1e-6, verbose=1
    )
    cb_checkpoint = callbacks.ModelCheckpoint(
        filepath=model_path, monitor='val_auc',
        save_best_only=True, mode='max', verbose=1
    )

    # --- Training ---
    print("\nMemulai training...")
    history = model.fit(
        X_train_s, y_train,
        epochs=args.epochs,
        batch_size=BATCH_SIZE,
        validation_data=(X_val_s, y_val),
        class_weight=class_weights,
        callbacks=[cb_early, cb_reduce_lr, cb_checkpoint],
        verbose=1
    )

    # --- Evaluasi akhir pada TEST (tidak pernah dipakai untuk memilih model) ---
    print("\nEvaluasi pada data test (held-out)...")
    model = tf.keras.models.load_model(model_path)   # bobot terbaik (checkpoint val_auc)
    y_score = model.predict(X_test_s, verbose=0).flatten()
    y_pred = (y_score > 0.5).astype(int)
    cm = confusion_matrix(y_test.astype(int), y_pred)

    print("\nLaporan Klasifikasi (test):")
    print(classification_report(y_test.astype(int), y_pred, target_names=le.classes_, digits=4))
    test_auc = float(roc_auc_score(y_test.astype(int), y_score))
    print(f"AUC test: {test_auc:.4f}")

    # Latensi inferensi 1 jendela (kriteria <= 0,3 s), rata-rata 200 panggilan.
    # Dipanggil lewat tf.function seperti di program real-time; pemanggilan
    # eager biasa jauh lebih lambat (ratusan ms) karena overhead Python per langkah LSTM.
    one = tf.constant(X_test_s[:1])
    infer = tf.function(lambda x: model(x, training=False))
    for _ in range(10):
        infer(one)
    t0 = time.perf_counter()
    for _ in range(200):
        infer(one)
    latency_ms = (time.perf_counter() - t0) / 200 * 1000
    print(f"Latensi inferensi 1 jendela: {latency_ms:.2f} ms")

    feat_auc = single_feature_auc(df_all, le)
    print("\nAUC fitur tunggal (seluruh dataset):")
    for r in feat_auc:
        print(f"  {r['feature']:<10} {r['kind']:<28} {r['auc']:.3f} (lebih tinggi di {r['higher_in']})")

    val_auc = history.history['val_auc']
    report = {
        'features': FEATURES,
        'split': split_info,
        'sessions': ({lbl: sorted(g['session'].unique().tolist()) for lbl, g in df_all.groupby('label')}
                     if 'session' in df_all.columns else {}),
        'n_params': n_params,
        'classes': list(le.classes_),
        'windows': {k: {'total': int(len(data[k][1])),
                        **{c: int((data[k][1] == i).sum()) for i, c in enumerate(le.classes_)}}
                    for k in ('train', 'val', 'test')},
        'epochs_run': len(history.history['loss']),
        'best_epoch': int(np.argmax(val_auc)) + 1,
        'best_val_auc': float(np.max(val_auc)),
        'confusion_matrix': {'labels': list(le.classes_), 'rows_actual_cols_pred': cm.tolist()},
        'classification_report': classification_report(
            y_test.astype(int), y_pred, target_names=le.classes_, output_dict=True),
        'test_auc': test_auc,
        'latency_ms_per_window': round(latency_ms, 3),
        'single_feature_auc': feat_auc,
        'history': {k: [float(x) for x in v] for k, v in history.history.items()},
    }
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Laporan disimpan ke {report_path}")

    # --- Plot ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=le.classes_, yticklabels=le.classes_)
    axes[0].set_title('Confusion Matrix (test)')
    axes[0].set_xlabel('Prediksi')
    axes[0].set_ylabel('Aktual')

    ax2 = axes[1]
    ax2.plot(history.history['loss'],         label='Train Loss',   color='steelblue')
    ax2.plot(history.history['val_loss'],     label='Val Loss',     color='orange')
    ax2.set_ylabel('Loss', color='steelblue')
    ax2.set_xlabel('Epoch')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)

    ax3 = ax2.twinx()
    ax3.plot(history.history['accuracy'],     label='Train Acc',    color='green',      linestyle='--')
    ax3.plot(history.history['val_accuracy'], label='Val Acc',      color='red',        linestyle='--')
    ax3.plot(history.history['auc'],          label='Train AUC',    color='darkgreen',  linestyle=':')
    ax3.plot(history.history['val_auc'],      label='Val AUC',      color='darkred',    linestyle=':')
    ax3.set_ylabel('Accuracy / AUC')
    ax3.legend(loc='upper right')
    axes[1].set_title('Training History')

    plt.tight_layout()
    plot_path = os.path.join(out_dir, 'training_results.png')
    plt.savefig(plot_path, dpi=150)
    if not args.no_show:
        plt.show()
    print(f"Grafik disimpan ke {plot_path}")
    print(f"\nModel terbaik disimpan di: {model_path}")


if __name__ == '__main__':
    main()
