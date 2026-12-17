# Modul OBD-II (ELM327 Bluetooth) — Pengujian Model pada Mobil Nyata

Folder ini dibuat khusus untuk menjembatani **model hibrida CNN-BiLSTM + PReLU** yang dilatih menggunakan data simulator **BeamNG.drive** agar dapat diuji secara *real-time* pada **mobil nyata** melalui port **OBD-II** menggunakan adaptor **ELM327 Bluetooth**, sesuai rancangan pada [Proposal Tugas Akhir](../Proposal_TA_Rakan/Proposal_TA_Rakan.pdf) ([Bab 2](../Proposal_TA_Rakan/konten/2-tinjauan-pustaka.tex) & [Bab 3](../Proposal_TA_Rakan/konten/3-metodologi.tex)).

---

## 1. Hubungan Data Simulator (BeamNG.drive) vs Mobil Asli (OBD-II)

Pemindaian mobil uji (2 Des 2026, `scan_results/obd2_scan_20261202_115424.json`) menemukan 30 PID. Dari semuanya, hanya tiga besaran yang **juga** ada di BeamNG OutGauge, ditambah akselerasi yang dihitung dari selisih kecepatan. Model sekarang dilatih **hanya** dengan 4 fitur ini (`Models/features.json`):

| No | Fitur model | Sumber simulator (BeamNG, `telext_v3.py`) | Sumber mobil (OBD-II mode `01`) | Satuan |
|:--:|---|---|---|:-:|
| 1 | `speed_kmh` | OutGauge `speed` x 3,6, **dibulatkan** ke 1 km/jam | **PID `0D`** Kecepatan Kendaraan | km/jam (bulat) |
| 2 | `rpm` | OutGauge `rpm` | **PID `0C`** Putaran Mesin | rpm |
| 3 | `pedal_gas` | OutGauge `throttle` (input pedal gas 0..1) x 100 | **PID `49`** Posisi Pedal Akselerator D (cadangan `4A`, `5A`), dikoreksi $\theta = \frac{P-P_{min}}{P_{max}-P_{min}} \times 100\%$ | % |
| 4 | `accel_ms2` | selisih `speed_kmh` bulat / dt, MA m=3, clip ±15 | selisih **PID `0D`** / dt, MA m=3, clip ±15 | m/s² |

Yang **tidak** dipakai karena tidak ada di mobil uji: posisi gigi (PID `A4` tidak didukung), pedal rem, sudut kemudi. Akselerasi lateral dan laju yaw kini direkam dari MotionSim (`telext_v3.py`) dan IMU ponsel (`--imu`), tetapi belum masuk model 4 fitur.

> **Pedal gas vs katup throttle:** PID `11` (Posisi Katup Throttle) adalah bukaan katup yang diatur ECU, bukan injakan kaki. Yang setara dengan `throttle` OutGauge adalah **PID `49`** (Posisi Pedal Akselerator D). Karena itu kolomnya dinamai `pedal_gas`, dan PID `11` tidak dipilih otomatis.

> **Beban mesin (`engine_load`, PID `04`):** tersedia di mobil, tetapi tidak ada di OutGauge, jadi **bukan masukan model**. `obd2_live_classifier.py` tetap merekamnya (tiap 5 siklus, ~2 Hz) ke CSV untuk dianalisis nanti. Matikan dengan `--no-engine-load`.

### Kalibrasi pedal (wajib sebelum klasifikasi di mobil)
Saat pedal dilepas, PID 49 mobil uji = 15,69 %, bukan 0 %. Ukur $P_{max}$ dengan kunci kontak **ON, mesin mati**:

```powershell
python OBD2_ELM327/obd2_live_classifier.py --bt-mac 00:1D:A5:0B:24:E2 --calibrate-pedal
```
Lepas pedal, injak penuh sampai mentok ~2 detik, lalu lepas. Hasilnya tersimpan di `OBD2_ELM327/pedal_calibration.json`. Tanpa kalibrasi, program berjalan dalam **mode log saja** (kolom `pedal_gas_raw` tetap direkam).

### Rekam / klasifikasi real-time di mobil
```powershell
python OBD2_ELM327/obd2_live_classifier.py --bt-mac 00:1D:A5:0B:24:E2 --label normal
```
Aturan fitur (resolusi kecepatan, m dan clip akselerasi, jeda segmen, kecepatan minimum) dibaca dari `Models/features.json`, jadi selalu sama dengan data latih. Di bawah `min_speed_kmh` (8 km/jam untuk model yang dilatih ulang) model tidak memprediksi dan label terakhir ditahan.

### OBD-II + IMU ponsel (`--imu`)
```powershell
python OBD2_ELM327/obd2_live_classifier.py --bt-mac 00:1D:A5:0B:24:E2 --imu --label normal
```
1. Pasang HP tetap di dudukan, sambungkan HP dan laptop ke jaringan yang sama (hotspot HP atau hotspot laptop).
2. Jalankan perintah di atas **saat mobil masih diam**. Program langsung mencetak alamat seperti `https://10.186.3.218:8443`; buka di Chrome HP, lewati peringatan sertifikat (Lanjutan → Lanjutkan), tekan **Mulai**.
3. Kalibrasi diam (~3 s) berjalan selagi OBD tersambung. Setelah itu muncul `[IMU] Sekarang akselerasi LURUS ke depan`: jalankan mobil lurus. Arah maju hanya diambil ketika OBD juga menunjukkan akselerasi > 0,5 m/s², jadi mengerem tidak mengacaukannya.
4. Setelah `[IMU] ... Siap.`, baris status menampilkan `Lat` (m/s², + saat belok kiri) dan `Yaw` (rad/s, + saat belok kiri). Kalau saat belok kiri `Yaw` negatif, ulangi dengan `--balik-yaw`.

Kolom tambahan di CSV: `accel_lat, yaw_rate, accel_long_imu, imu_status`. Model saat ini (4 fitur) tidak memakainya, jadi klasifikasi tetap jalan walau IMU `basi`. Kalau model dilatih ulang dengan `accel_lat` dan `yaw_rate` di `features.json`, program otomatis memasukkannya ke model dan menunggu IMU `ok` sebelum memprediksi. Opsi lain: `--imu-maju -z` (sumbu tetap, tanpa kalibrasi gerak), `--imu-port`, `--imu-fc`, `--imu-diam`.

Kolom CSV (`drive_logs/obd_drive_*.csv`): `timestamp, t_rel, speed_kmh, rpm, pedal_gas_raw, pedal_gas, accel_ms2, engine_load, poll_hz, score_raw, score_smooth, style, status, label`. Isi `status`: `prediksi`, `isi_window`, `lambat` (di bawah kecepatan minimum), `tunggu_accel`, atau `log`. File ini bisa langsung dibaca `training/Dataset.py` (kolom yang dipakai sama): taruh di folder berisi subfolder `normal/` dan `racing/`, lalu `python training/Dataset.py --dir <folder> --out <file>.csv`.

---

## 2. Catatan Teknis ELM327 Bluetooth vs Naskah Proposal

Di draf [3-metodologi.tex](../Proposal_TA_Rakan/konten/3-metodologi.tex) tertulis penggunaan ELM327 WiFi (TCP), sedangkan implementasi aktual menggunakan **ELM327 Bluetooth**. Secara protokol perintah (`AT` command & `Mode 01 PID`), **keduanya 100% identik** karena di dalamnya sama-sama memakai antarmuka serial ELM327. Perbedaannya hanya pada lapisan koneksi di laptop Windows:

1. **ELM327 Bluetooth Classic (v1.5 / v2.1 — Paling Umum, nama `OBDII` / `V-LINK`):**
   - Menggunakan profil **SPP (*Serial Port Profile* / RFCOMM)**.
   - Setelah di-*Pair* di **Windows Settings → Bluetooth & devices** (PIN umumnya `1234` atau `0000`), Windows membuat **Virtual COM Port** (mis. `COM4` *Outgoing*).
   - Program di folder ini juga mendukung **Direct Bluetooth RFCOMM Socket (`--bt-mac`)** bawaan Python 3.11+, sehingga bisa langsung terhubung ke alamat MAC Bluetooth ELM327 bahkan tanpa mencari nomor COM port.
2. **ELM327 Bluetooth Low Energy / BLE 4.0+ (mis. Vgate iCar Pro BLE / Viecar):**
   - Tidak memakai COM Port klasik, melainkan karakteristik GATT UART. Didukung dengan flag `--ble` (memerlukan `pip install bleak`).
3. **Pengaruh terhadap Laju Cuplik ($f_s$):**
   - Setiap pembacaan 1 PID lewat Bluetooth membutuhkan waktu *round-trip* sekitar `30–60 ms`.
   - Untuk membaca **3 PID berurutan** (`010D`, `010C`, `0149`/`0111`), satu siklus cuplikan umumnya memakan waktu `100–200 ms`, menghasilkan laju cuplik sekitar **$f_s \approx 5\text{–}10\text{ Hz}$**.
   - Program `obd2_pid_scanner.py` sudah menyertakan optimisasi resmi *single-frame response count* (`010D1`, `010C1`, `01111`) serta `ATS0` (tanpa spasi) dan `ATE0` (tanpa echo) agar laju cuplik Bluetooth maksimal, lalu otomatis menghitung nilai **$f_s$**, ukuran jendela **$W = \text{round}(3 f_s)$**, dan pergeseran **$S = \text{round}(0{,}5 f_s)$** untuk *resampling* data simulator!

---

## 3. Struktur File di Folder Ini

- [obd2_pid_scanner.py](file:///c:/Users/User/Desktop/TA_Rakan/OBD2_ELM327/obd2_pid_scanner.py) — **Program utama** pencari seluruh parameter OBD-II yang didukung mobil uji, validasi nilai *live*, analisis kecocokan fitur TA, *benchmark* laju cuplik $f_s$, ekspor laporan `.json`/`.csv`, serta *live monitor*.
- [elm327_bluetooth.py](file:///c:/Users/User/Desktop/TA_Rakan/OBD2_ELM327/elm327_bluetooth.py) — Modul transpor komunikasi ELM327 (Bluetooth Serial COM Win32/`pyserial`, Direct Bluetooth RFCOMM Socket, BLE `bleak`, TCP WiFi, serta simulator ECU `MockELM327Transport`). Tidak memerlukan instalasi *library* tambahan di luar `venv_ai` untuk Bluetooth Classic!
- [pid_catalog.py](file:///c:/Users/User/Desktop/TA_Rakan/OBD2_ELM327/pid_catalog.py) — Katalog rumus dekode standar SAE J1979 Mode 01 (`0x00`–`0xC0`) & parser frame hex multi-ECU (`7E8` Engine ECU, `7E9` Transmission ECU, dll.).
- `scan_results/` — Folder tempat hasil pemindaian mobil (`obd2_scan_<timestamp>.json` dan `.csv`) disimpan otomatis untuk bahan penulisan Bab 4 Tugas Akhir.

---

## 4. Cara Menjalankan Program

Aktifkan *virtual environment* proyek terlebih dahulu dari folder utama `TA_Rakan`:

```powershell
.\venv_ai\Scripts\activate
```

### A. Uji Coba Simulasi di Laptop (Tanpa Colok ke Mobil)
Untuk melihat contoh alur kerja pemindaian parameter, laporan kecocokan fitur model TA, dan perhitungan $f_s$ secara *offline*:

```powershell
python OBD2_ELM327/obd2_pid_scanner.py --mock
```

### B. Pemindaian pada Mobil Asli via ELM327 Bluetooth
1. Colokkan adaptor **ELM327 Bluetooth** ke soket OBD-II mobil (biasanya di bawah dasbor sisi kemudi).
2. Putar kunci kontak mobil ke posisi **ON / Mesin Menyala** *(penting: ELM327 mendapat listrik dari aki walaupun kontak OFF, tetapi ECU mobil hanya menjawab permintaan PID saat kontak ON!)*.
3. *Pair* Bluetooth ELM327 di pengaturan Bluetooth laptop Windows (PIN standar: `1234` atau `0000`).
4. Cek perangkat Bluetooth & COM port yang terdeteksi:
   ```powershell
   python OBD2_ELM327/obd2_pid_scanner.py --list
   ```
5. Jalankan pemindai (bisa mode interaktif atau langsung menunjuk port/MAC):
   ```powershell
   # Mode interaktif (tinggal pilih nomor dari daftar yang muncul):
   python OBD2_ELM327/obd2_pid_scanner.py

   # Atau langsung via Virtual COM Port Bluetooth:
   python OBD2_ELM327/obd2_pid_scanner.py --port COM4

   # Atau langsung via alamat MAC Bluetooth (tanpa perlu setting COM port):
   python OBD2_ELM327/obd2_pid_scanner.py --bt-mac 00:1D:A5:68:98:8B
   ```

### C. Pengukuran Laju Cuplik ($f_s$) Lebih Lama & Live Monitor
Sesuai Subbab 3.3.8 Proposal TA, Anda dapat mengatur durasi *benchmark* (misal 30 detik) sekaligus memantau 4 fitur inti secara *live* saat pedal gas diinjak:

```powershell
python OBD2_ELM327/obd2_pid_scanner.py --port COM4 --benchmark-sec 30 --monitor
```
