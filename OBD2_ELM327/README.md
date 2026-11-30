# Modul OBD-II (ELM327 Bluetooth) — Pengujian Model pada Mobil Nyata

Folder ini dibuat khusus untuk menjembatani **model hibrida CNN-BiLSTM + PReLU** yang dilatih menggunakan data simulator **BeamNG.drive** agar dapat diuji secara *real-time* pada **mobil nyata** melalui port **OBD-II** menggunakan adaptor **ELM327 Bluetooth**, sesuai rancangan pada [Proposal Tugas Akhir](../Proposal_TA_Rakan/Proposal_TA_Rakan.pdf) ([Bab 2](../Proposal_TA_Rakan/konten/2-tinjauan-pustaka.tex) & [Bab 3](../Proposal_TA_Rakan/konten/3-metodologi.tex)).

---

## 1. Hubungan Data Simulator (BeamNG.drive) vs Mobil Asli (OBD-II)

Berdasarkan evaluasi kode dan dokumen Proposal TA:
1. **Kondisi Model Saat Ini (`Models/features.json` — Percobaan 2 Simulator):**
   Model awal di repositori dilatih pada frekuensi `10 Hz` (`window_size = 30`) menggunakan **11 fitur** gabungan dari protokol UDP *OutGauge* dan *MotionSim*:
   `speed_kmh`, `rpm`, `gear`, `throttle`, `brake`, `accel_ms2`, `accel_lat`, `yaw_rate`, `steering`, `steering_speed`, `steering_accel`.
2. **Keterbatasan Port OBD-II Standar (Tanpa Sensor IMU Tambahan):**
   Port OBD-II standar (**SAE J1979 Mode 01**) terhubung ke ECU mesin/transmisi dan **tidak menyediakan besaran gerak lateral** (`accel_lat`, `yaw_rate`) maupun sudut kemudi (`steering`) secara standar lintas merek mobil.
3. **Solusi pada Proposal TA (Tabel 2.1 & Tabel 3.1 — 4 Fitur Inti):**
   Agar model yang dilatih di simulator dapat langsung dipakai di mobil asli tanpa perubahan arsitektur saat inferensi, masukan model disamakan menjadi **4 Fitur Inti** (+ fitur opsional bila terbukti didukung oleh ECU mobil uji):

| No | Fitur Model | Sumber Simulator (BeamNG) | Sumber Mobil (OBD-II Mode `01`) | Rumus Konversi SAE J1979 | Satuan |
|:--:|---|---|---|---|:-:|
| 1 | `speed_kmh` | OutGauge (`speed`, dibulatkan) | **PID `0D`** (*Vehicle Speed*) | $A$ | km/jam (bulat) |
| 2 | `rpm` | OutGauge (`rpm`) | **PID `0C`** (*Engine RPM*) | $\frac{256A + B}{4}$ | rpm |
| 3 | `throttle` | OutGauge (`throttle`) | **PID `49`** / **`5A`** *(prioritas)* atau **PID `11`** | $\frac{100}{255}A$ | % |
| 4 | `accel_ms2` | Selisih `speed_kmh` + MA($m$) | Selisih **PID `0D`** + MA($m$) | $\bar{a}_k = \frac{1}{m}\sum \frac{\Delta v}{\Delta t}$ | m/s² |

> **Catatan Penting Posisi Throttle vs Pedal Gas (Subbab 3.3.2 Proposal TA):**
> - **PID `11`** (*Throttle Position*) membaca bukaan katup kupu-kupu *throttle* di mesin (pada saat *idle*, nilainya sering tidak `0%`, melainkan `11%–16%`).
> - **PID `49`** (*Accelerator Pedal Position D*) atau **PID `5A`** (*Relative Accelerator Pedal Position*) membaca langsung **seberapa dalam kaki pengemudi menginjak pedal gas**. Jika pemindaian `obd2_pid_scanner.py` menemukan bahwa mobil uji mendukung `0x49` atau `0x5A`, gunakan PID tersebut menggantikan `0x11` karena jauh lebih setara dengan `throttle` di simulator BeamNG.drive.

> **Kandidat Fitur Tambahan (Bila Didukung Mobil Uji):**
> - **Posisi Gigi (`gear` — PID `A4`):** Pada hasil pendahuluan Bab 4 (Tabel 4.6), posisi gigi memiliki daya pisah tertinggi kedua (**AUC = 0,80**) setelah RPM (**AUC = 0,93**). Program ini otomatis memindai hingga blok `01A0` untuk mengecek apakah ECU transmisi (`7E9`) mobil uji menyediakan **PID `A4`**.
> - **Beban Mesin (`engine_load` — PID `04`):** Hampir selalu tersedia di semua mobil bensin/diesel dan dipakai pada penelitian terdahulu (Muhamad Fadzil dkk., Rahayu).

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
