# Panduan Langkah Selanjutnya: Dataset Baru, Training, dan Uji di BeamNG

Kondisi per 5 Desember 2026 (commit `978feef`). Semua perintah dijalankan dari folder utama repo `Tugas-Akhir/` di PowerShell atau terminal VS Code.

---

## 1. Posisi sekarang

| Bagian | Status |
|---|---|
| Fitur model | 4 fitur yang ada di OBD-II: `speed_kmh`, `rpm`, `pedal_gas`, `accel_ms2` |
| Model di `Models/` | Sudah dilatih ulang (Percobaan 3): akurasi uji 98,4%, AUC 0,995, 22.865 parameter |
| Data yang dipakai | Rekaman lama (sekarang di `training/rekaman/arsip_v1/`), **1 sesi per kelas, 1 pengemudi, ~9 Hz** |
| Masalah utama | Overfitting: AUC validasi tertinggi di epoch 3 (0,93), lalu loss validasi naik terus. Data validasi & uji cuma 7 blok per split |
| Program mobil | Siap, tinggal kalibrasi pedal (`--calibrate-pedal`) |

**Kesimpulan:** angka 98,4% belum bisa dipegang. Langkah berikutnya yang paling penting adalah **rekam dataset baru** yang lebih banyak dan beragam, lalu latih ulang. Arsitekturnya tidak perlu diubah dulu.

> **Rencana setelah revisi proposal (17 Desember 2026):** sesuai masukan dosbing 2, rancangan akhir memakai **6 fitur**: 4 fitur OBD-II di atas ditambah **akselerasi lateral** dan **laju yaw**. Di BeamNG keduanya diambil dari MotionSim (port 4123), dan di Toyota Agya dari IMU ponsel Android yang dikirim lewat UDP. Perekam `telext_v3.py` sudah merekam `accel_lat` dan `yaw_rate` dari MotionSim, dan `obd2_live_classifier.py --imu` merekam keduanya dari HP. `Dataset.py` dan `training.py` masih 4 fitur (kolom IMU diabaikan), jadi langkah di panduan ini tetap berlaku sampai training diperbarui setelah proposal disetujui.

---

## 2. Parameter yang diambil sekarang

### 2.1 Yang direkam dari BeamNG (`Telemetry_Extract/telext_v3.py`)

| Kolom CSV | Sumber BeamNG (OutGauge) | Padanan di mobil (OBD-II) | Catatan |
|---|---|---|---|
| `timestamp` | jam laptop (detik) | sama | dipakai untuk hitung selang waktu |
| `car` | nama mobil (4 huruf) | – | hanya info, tidak dipakai model |
| `speed_kmh` | speed (m/s) × 3,6, **dibulatkan ke 1 km/jam** | PID 0D | resolusi disamakan dengan OBD |
| `rpm` | rpm | PID 0C | |
| `pedal_gas` | throttle (input pedal gas 0–1) × 100 | PID 49 (posisi pedal akselerator D), dikoreksi ke 0–100% | bukan katup throttle (PID 11) |

### 2.2 Yang dihitung (`training/Dataset.py`)

| Fitur | Cara hitung |
|---|---|
| `accel_ms2` | selisih kecepatan bulat ÷ selisih waktu, lalu rata-rata 3 cuplikan terakhir, lalu dipotong ±15 m/s² |

### 2.3 Yang sengaja TIDAK dipakai

Gigi (PID A4 tidak didukung mobil uji), pedal rem, sudut kemudi. Akselerasi lateral dan laju yaw direkam lagi dari MotionSim (port 4123) untuk rencana model 6 fitur, tetapi belum dipakai training. Beban mesin (PID 04) ada di mobil tapi tidak ada di BeamNG, jadi hanya direkam waktu uji mobil.

---

## 3. Urutan run lengkap (dari buka BeamNG sampai uji model)

```
[1] Setting BeamNG (sekali saja)
[2] Folder rekaman (sudah disiapkan)
[3] Rekam sesi NORMAL   ─┐  telext_v3.py normal --driver <nama>
[4] Rekam sesi UGAL     ─┤  telext_v3.py racing --driver <nama>
[5] Cek rekaman          ┘  ulangi: 20 pengemudi, min. 1 sesi per kelas per orang
[6] python training/Dataset.py      (gabung SEMUA sesi)
[7] python training/training.py --no-show
[8] Baca hasil di Models/
[9] Uji real-time di BeamNG: python Driving_Style_Classification/telemetry.py
```

### Langkah 1 — Setting BeamNG (sekali saja)

1. Buka BeamNG.drive (versi 0.39).
2. **Options → Other → Protocols**, aktifkan **OutGauge**.
3. IP `127.0.0.1`, port `4444`. Aktifkan juga **MotionSim** (IP `127.0.0.1`, port `4123`); tanpa MotionSim perekam menunggu terus. Sekali saja, cek tanda dengan `python Telemetry_Extract/telext_v3.py --probe`: belok kiri harus memberi LAT dan YAW positif.
4. Simpan.

Tes cepat: masuk ke map, jalankan `python Telemetry_Extract/telext_v3.py normal --driver tes --duration 20`, lalu injak gas. Kalau angka kecepatan, RPM, dan pedal berubah di terminal, berarti sudah tersambung. Hapus file `training/rekaman/normal/normal_tes_*.csv` sesudahnya.

### Langkah 2 — Folder rekaman (sudah disiapkan)

Setiap sesi disimpan sebagai **satu file baru**, jadi tidak ada lagi file yang perlu ditimpa manual:

```
training/rekaman/
├── normal/     normal_<pengemudi>_<YYYYmmdd_HHMMSS>.csv   (1 file = 1 sesi)
├── racing/     racing_<pengemudi>_<YYYYmmdd_HHMMSS>.csv
├── _buang/     sesi gagal dipindah ke sini, diabaikan Dataset.py
└── arsip_v1/   rekaman lama (Percobaan 3, 9 Hz), diabaikan
```

- Program **tidak pernah menimpa atau menghapus** rekaman (kecuali sesi yang kosong, 0 baris).
- **Buang sesi** (tabrakan, salah kelas, dll.): pindahkan filenya ke `_buang/`, lalu jalankan ulang `Dataset.py`.
- **Mulai dataset dari nol**: pindahkan isi `normal/` dan `racing/` ke folder arsip baru (mis. `arsip_v2/normal/`, `arsip_v2/racing/`).
- **Mengulang Percobaan 3** dengan data lama: `python training/Dataset.py --dir training/rekaman/arsip_v1`.

### Langkah 3 & 4 — Rekam sesi

Satu perintah = satu sesi = satu file baru. Nama pengemudi wajib diisi.

```powershell
# Sesi normal
python Telemetry_Extract/telext_v3.py normal --driver rakan

# Sesi ugal-ugalan
python Telemetry_Extract/telext_v3.py racing --driver rakan
```

Berhenti dengan **Ctrl+C**. Terminal akan menampilkan nama file, jumlah baris, dan durasi sesi. Opsi `--duration 900` menghentikan rekaman otomatis setelah 15 menit.

**Aturan rekam (sesuai Bab 3 proposal):**

| Aturan | Alasan |
|---|---|
| Mobil, mode transmisi, map, cuaca, dan jam **sama** untuk kedua kelas | Supaya model belajar gaya mengemudi, bukan perbedaan mobil atau gigi |
| Mode transmisi sebaiknya sama dengan mobil uji (otomatis/manual) | Pola RPM-kecepatan ikut gaya transmisi |
| **Rute boleh beda** antarsesi, tapi kedua kelas harus melewati jenis jalan yang mirip | Sekarang kecepatan normal maksimal 95 km/jam vs ugal 149 km/jam, jadi model bisa "curang" lewat kecepatan |
| Maksimal ~15 menit per sesi, minimal 1 sesi per kelas per pengemudi | Target sekitar 300 menit per kelas (20 sesi × 15 menit) |
| 20 pengemudi, termasuk penulis | Supaya tidak hafal gaya satu orang. Sesi 3 pengemudi disisihkan utuh sebagai uji "pengemudi baru" |
| Sesi normal: tetap ada belok, nanjak, berhenti di lampu, sesekali menyalip wajar | Kelas normal jangan cuma "jalan pelan konstan" |
| Sesi ugal: gas dalam, rem mendadak, zig-zag, menyalip agresif | Sesuai indikator ugal-ugalan di Bab 2 |
| **Kalau tabrakan: tekan Ctrl+C**, pindahkan file sesi itu ke `_buang/` (atau biarkan kalau tabrakannya di akhir dan potongan sebelumnya mau dipakai), reset mobil, lalu rekam sesi baru | Lonjakan akselerasi tabrakan merusak data (pernah muncul −18,9 m/s²) |
| Hentikan perekam sebelum pause atau masuk menu | Supaya tidak ada baris "diam" yang aneh |

Nama sesi, pengemudi, dan waktu sudah tercatat otomatis di nama file. **Tetap catat** rute dan kejadian aneh per sesi (buku atau spreadsheet), karena itu berguna untuk Bab 4.

### Langkah 5 — Cek rekaman

Cukup jalankan langkah 6. `Dataset.py` mencetak **tabel per sesi** (kelas, nama sesi, pengemudi, menit, Hz, baris dimuat/dipakai, jumlah segmen), lalu total per kelas dan rentang tiap fitur. Yang perlu dicek:

- Laju sekitar **10 Hz** (dt median ≈ 0,100 s). Rekaman lama hanya 9,1 Hz.
- Jumlah baris kedua kelas kurang lebih seimbang.
- Rentang kecepatan kedua kelas tidak beda jauh (lihat aturan rute di atas).
- `accel_ms2` ugal-ugalan **tidak banyak menempel di ±15**. Dataset.py menulis `PERIKSA: ... (tabrakan?)` kalau ada. Cari sesinya, lalu pindahkan ke `_buang/`.
- Sesi yang ditandai `<- kosong setelah filter` (hampir semua di bawah 8 km/jam) tidak ikut dipakai.

### Langkah 6 — Bangun dataset

```powershell
python training/Dataset.py
```

`Dataset.py` membaca **semua** file di `rekaman/normal/` dan `rekaman/racing/`, lalu menulis ulang `training/dataset_labeled.csv` dengan kolom `timestamp, label, session, driver, segment, speed_kmh, rpm, pedal_gas, accel_ms2`. File rekaman tidak disentuh. Kalau salah satu kelas belum punya sesi, dataset lama **tidak** ditimpa.

### Langkah 7 — Training

```powershell
python training/training.py --no-show
```

`--no-show` = grafik langsung disimpan tanpa membuka jendela. Di laptop, training memakan beberapa menit (CPU).

**Pembagian data uji** (dicetak di awal training):
- Tiap kelas punya **≥ 2 sesi**: sesi **terakhir direkam** tiap kelas disisihkan utuh sebagai data uji. Sesi lain dipotong per blok 20 s untuk latih/validasi. Ini ukuran yang jujur: model diuji pada sesi yang belum pernah dilihatnya.
- Ada kelas yang baru punya **1 sesi**: otomatis kembali ke pembagian per blok (data uji dari sesi yang sama), dengan `CATATAN` di layar.
- Pilih sesi uji sendiri (nama file tanpa `.csv`, minimal 1 per kelas). Contoh: sesi pengemudi yang tidak ikut dilatih, untuk uji "pengemudi baru":
  ```powershell
  python training/training.py --no-show --test-session normal_budi_20261210_140000,racing_budi_20261210_143000
  ```
- Paksa cara lama: `--split blok`.

Pilihan lain:

```powershell
python training/training.py --epochs 50 --out-dir Models_percobaan4   # simpan ke folder lain, Models/ tidak tertimpa
```

### Langkah 8 — Baca hasil

Semua ada di `Models/` (atau folder `--out-dir`):

| File | Isi |
|---|---|
| `driver_style_model.h5` | model terbaik (dipilih dari AUC validasi) |
| `scaler.bin` | parameter normalisasi Z-score (dari data latih) |
| `label_encoder.bin` | nama kelas (`normal`, `racing`) |
| `features.json` | daftar fitur, ukuran jendela, batas clip, laju, ukuran rata-rata akselerasi, resolusi kecepatan, jeda segmen, kecepatan minimum. **Semua program live membaca aturan dari sini** |
| `training_report.json` | confusion matrix, presisi/recall/F1, AUC uji, latensi, AUC fitur tunggal, riwayat tiap epoch |
| `training_results.png` | confusion matrix + kurva loss/akurasi/AUC (bisa langsung masuk Bab 4) |

Yang dibaca untuk Bab 4:
- `confusion_matrix`, `classification_report`, dan `test_auc` → tabel metrik.
- `best_epoch`, lalu bandingkan `val_loss` dengan `loss`. Kalau `val_loss` terus naik setelah best_epoch, berarti masih overfitting.
- `single_feature_auc` → tabel AUC fitur tunggal.
- `latency_ms_per_window` → kriteria ≤ 0,3 s.

Target dari Tabel kriteria proposal:

| Pengujian | Akurasi | F1 per kelas |
|---|---|---|
| Sesi uji simulator dan real-time BeamNG | ≥ 85% | ≥ 0,85 |
| Mobil (OBD-II) | ≥ 80% | ≥ 0,75 |

### Langkah 9 — Uji real-time di BeamNG

1. Buka BeamNG dan masuk ke map (OutGauge aktif).
2. Jalankan:
   ```powershell
   python Driving_Style_Classification/telemetry.py
   ```
3. Tunggu tulisan `Siap! Monitoring BeamNG`. Setelah mobil jalan sekitar 3 detik (jendela 30 cuplikan penuh), bar skor mulai muncul:
   ```
   [#############-------] RACING  | Score: 0.680 | Spd: 37 km/h | RPM: 2447 | Pedal: 6.7% | Acc: +1.96
   ```
4. Coba skenario bergantian: menyetir normal ±2 menit, lalu ugal-ugalan ±2 menit. Perhatikan berapa detik sampai label berubah.
5. Ctrl+C untuk berhenti.

> **Catatan:** `telemetry.py` sekarang hanya menampilkan di layar, belum menyimpan log. Untuk menghitung akurasi real-time dan waktu deteksi di Bab 4/5, perlu ditambah perekaman ke CSV (lihat Bagian 5.3).

---

## 4. Bagian yang bisa di-tweak

### 4.1 Perekaman (`Telemetry_Extract/telext_v3.py`)

| Konstanta | Nilai | Efek kalau diubah |
|---|---|---|
| `RATE_HZ` | 10.0 | **Jangan diubah**: harus sama dengan laju OBD (10,3 Hz) |
| `STALE_S` | 0.5 | Batas umur paket sebelum baris dilewati |
| `SPEED_RES_KMH` | 1.0 | **Jangan diubah**: resolusi PID 0D |

### 4.2 Dataset (`training/Dataset.py`)

| Konstanta | Nilai | Efek kalau diubah |
|---|---|---|
| `MIN_SPEED_KMH` | 8 | Baris di bawah ini dibuang (mobil diam/merayap). Di BeamNG dan mobil, di bawah kecepatan ini model **tidak memprediksi** dan label terakhir ditahan |
| `GAP_S` | 1.0 | Jeda lebih dari ini dianggap segmen baru |
| `ACCEL_MA_LEN` | 3 | Panjang rata-rata akselerasi. Coba {1, 3, 5} (Tabel hyperparameter). Makin besar makin halus, tapi makin telat |
| `ACCEL_CLIP` | 15.0 | Batas potong akselerasi |

> Keempat konstanta ini (plus `SPEED_RES_KMH`) ikut ditulis ke `features.json` saat training. `telemetry.py` dan `obd2_live_classifier.py` membacanya dari sana, jadi cukup ubah di `Dataset.py`, jalankan ulang Dataset dan training. Saat program live mulai, baris `Aturan fitur: ...` menampilkan nilai yang dipakai.

### 4.3 Training (`training/training.py`)

**Data & jendela**

| Konstanta | Nilai | Keterangan |
|---|---|---|
| `WINDOW_SIZE` | 30 | 3 detik pada 10 Hz. Bisa dicoba 20/40 (2/4 detik) |
| `STEP_SIZE` | 5 | Pergeseran 0,5 s. Lebih kecil = lebih banyak jendela, tapi makin mirip satu sama lain |
| `BLOCK_ROWS` | 200 | Blok 20 s untuk pembagian train/val/test. Lebih besar = kebocoran lebih kecil, tapi jumlah blok lebih sedikit |
| `VAL_FRAC`, `TEST_FRAC` | 0,15 / 0,15 | Porsi validasi & uji |
| `RANDOM_SEED` | 42 | Ganti (mis. 1, 7, 42, 123, 2026) untuk melihat seberapa stabil hasilnya |
| `--split` / `--test-session` | auto / sesi terakhir | Lihat Langkah 7. Di mode sesi, porsi validasi ≈ 15/85 dari sisa blok |

**Pelatihan**

| Parameter | Nilai | Keterangan |
|---|---|---|
| `EPOCHS` | 100 | Batas atas; biasanya berhenti lebih dulu oleh early stopping |
| `BATCH_SIZE` | 32 | Coba 16/64 |
| learning rate (Adam) | 1e-3 | Di `build_model()`. Turunkan ke 5e-4 atau 1e-4 kalau val_loss cepat naik |
| EarlyStopping | monitor `val_auc`, patience 20 | |
| ReduceLROnPlateau | `val_loss`, factor 0,5, patience 8, min 1e-6 | |
| class weight | otomatis dari jumlah data latih | |

**Arsitektur (`build_model()`)**: ubah hanya kalau data baru sudah ada dan masih overfitting.

| Lapisan | Nilai sekarang | Arah tweak saat overfitting |
|---|---|---|
| Conv1D | 32 filter, kernel 3, causal, PReLU | 16 filter |
| Dropout setelah conv | 0,3 | 0,4 |
| BiLSTM | 32 unit per arah, dropout 0,2, recurrent_dropout 0,1 | 16 unit |
| LSTM | 16 unit, dropout 0,2 | 8 unit |
| Dense | 16 neuron, PReLU, dropout 0,3 | 0,4–0,5 |

> Kalau arsitektur diubah, jumlah parameter berubah, sehingga Tabel arsitektur (22.865 parameter) di Bab 3 perlu diperbarui.

### 4.4 Real-time (`Driving_Style_Classification/telemetry.py`)

| Konstanta | Nilai | Efek |
|---|---|---|
| `PREDICT_EVERY_N` | 3 | Prediksi tiap 0,3 s |
| `SMOOTHING_LEN` | 15 | Rata-rata 15 prediksi (≈ 4,5 s). Lebih kecil = lebih cepat bereaksi, tapi lebih sering berubah-ubah |
| `THRESHOLD_RACING` | 0.85 | Skor rata-rata di atas ini → RACING |
| `THRESHOLD_NORMAL` | 0.50 | Skor rata-rata di bawah ini → kembali NORMAL (histeresis) |

Nilai yang sama juga ada di program mobil sebagai opsi: `--smoothing`, `--thr-racing`, `--thr-normal`, `--predict-every`.

### 4.5 Yang TIDAK boleh diubah sembarangan

- **Urutan dan nama fitur**: `features.json` ditulis oleh training. Program BeamNG dan OBD membacanya, jadi cukup latih ulang.
- **Pembulatan kecepatan, cara hitung akselerasi, jeda segmen, dan kecepatan minimum**: dibaca program live dari `features.json`, dan sudah dicek sama persis dengan Dataset (selisih akselerasi ~1e-15).
  - Akselerasi tetap dihitung saat mobil di bawah 8 km/jam (sama dengan Dataset, yang menghitungnya sebelum filter), tetapi baris itu tidak masuk jendela.
  - Begitu mobil kembali ≥ 8 km/jam, jendela diisi ulang dari nol (30 cuplikan = 3 detik) sebelum prediksi berikutnya, sama seperti segmen baru di Dataset.
- **Laju 10 Hz**: harus sama di perekam, telemetry, dan OBD (`--rate 10`).

---

## 5. Rekomendasi perbaikan (urut dari yang paling penting)

### 5.1 Uji per sesi dan per pengemudi (sudah dibuat)

Pembagian per sesi sudah otomatis (Langkah 7). Setelah ada beberapa pengemudi, coba juga uji **pengemudi baru**: jadikan semua sesi satu pengemudi sebagai `--test-session`, supaya terlihat apakah model hafal gaya penulis saja.

### 5.2 Latih dengan beberapa seed

Jalankan training 3–5 kali dengan `RANDOM_SEED` berbeda, lalu laporkan **rata-rata ± simpangan baku** akurasi dan F1. Ini lebih jujur daripada satu angka.

### 5.3 Simpan log saat uji real-time BeamNG

Tambahkan perekaman CSV di `telemetry.py`: waktu, fitur, skor, label prediksi, dan label sebenarnya (diisi lewat argumen `--label normal/racing` seperti di program OBD). Dari log ini bisa dihitung:
- akurasi real-time per detak,
- **waktu deteksi** (berapa detik dari mulai ugal-ugalan sampai label berubah menjadi RACING),
- latensi rata-rata.

### 5.4 Ablasi fitur (Bab 3)

Latih ulang tanpa satu fitur (misalnya tanpa `accel_ms2`, tanpa `pedal_gas`) untuk mengukur sumbangan tiap fitur. Caranya: ubah `RECORDED_FEATURES` / `DERIVED_FEATURES` di `Dataset.py`, lalu jalankan Dataset → training dengan `--out-dir Models_tanpa_X`.

### 5.5 Rekam data mobil asli

Di mobil, jalankan (setelah kalibrasi pedal):
```powershell
python OBD2_ELM327/obd2_live_classifier.py --bt-mac 00:1D:A5:0B:24:E2 --label normal
```
File `OBD2_ELM327/drive_logs/obd_drive_*.csv` bisa dibaca langsung oleh `Dataset.py` (kolomnya cocok), jadi distribusi data mobil bisa dibandingkan dengan simulator.

---

## 6. Ringkasan perintah

```powershell
# 0. (sekali) pasang library
pip install -r requirements.txt

# 1. rekam (BeamNG terbuka, OutGauge aktif, port 4444)
python Telemetry_Extract/telext_v3.py normal --driver rakan
python Telemetry_Extract/telext_v3.py racing --driver rakan

# 2. dataset (gabung semua sesi di training/rekaman/normal & racing)
python training/Dataset.py

# 3. training
python training/training.py --no-show

# 4. uji real-time di BeamNG
python Driving_Style_Classification/telemetry.py

# 5. (di mobil) kalibrasi pedal sekali, lalu klasifikasi
python OBD2_ELM327/obd2_live_classifier.py --bt-mac 00:1D:A5:0B:24:E2 --calibrate-pedal
python OBD2_ELM327/obd2_live_classifier.py --bt-mac 00:1D:A5:0B:24:E2 --label normal
```

---

## 7. Masalah yang mungkin muncul

| Gejala | Penyebab & solusi |
|---|---|
| `Menunggu OutGauge...` terus | OutGauge belum aktif, port bukan 4444, atau mobil belum dimuat. Cek Options → Other |
| `Tidak ada file sesi untuk kelas [...]` | Folder `rekaman/normal/` atau `rekaman/racing/` masih kosong. Rekam minimal 1 sesi per kelas |
| `Sesi [...] tidak ada di dataset` / `harus punya minimal 1 sesi uji DAN 1 sesi latih` | Nama di `--test-session` salah (pakai nama file tanpa `.csv`), atau semua sesi satu kelas dijadikan uji |
| `the following arguments are required: --driver` | Perekam butuh nama pengemudi: `telext_v3.py normal --driver rakan` |
| `OSError: address already in use` | Program lain (telemetry.py atau perekam lain) masih memakai port 4444. Tutup dulu, karena hanya satu program yang bisa mendengar port itu |
| `Kelas X hanya punya N blok; butuh minimal 3` | Data terlalu sedikit. Rekam lebih lama (minimal ±10 menit per kelas) |
| `Model butuh N fitur tapi features.json berisi M` | Model dan features.json tidak sepasang. Latih ulang, atau salin keduanya dari folder yang sama |
| Skor real-time selalu RACING atau selalu NORMAL | Coba ubah `THRESHOLD_RACING`/`SMOOTHING_LEN`. Kalau tetap, model belum bisa digeneralisasi, jadi tambah data (Bagian 5) |
