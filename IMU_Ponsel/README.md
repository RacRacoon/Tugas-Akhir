# IMU Ponsel: akselerasi lateral dan laju yaw

`imu_ponsel.py` menerima data akselerometer dan giroskop dari HP, lalu menghitung akselerasi lateral (m/s²) dan laju yaw (rad/s) kendaraan pada 10 Hz. HP tidak perlu memasang aplikasi, karena data dikirim lewat Chrome.

## Uji cepat di meja

1. Sambungkan HP dan laptop ke jaringan yang sama. Di mobil, nyalakan *Mobile hotspot* Windows dan sambungkan HP ke hotspot itu.
2. Di laptop, jalankan:
   ```powershell
   python IMU_Ponsel/imu_ponsel.py
   ```
   Kalau Windows Firewall bertanya, izinkan Python di jaringan *private* dan *public*. Hotspot kadang terbaca sebagai jaringan *public*.
3. Program mencetak alamat seperti `https://192.168.137.1:8443`. Buka alamat itu di Chrome HP. Chrome akan menampilkan peringatan "Koneksi tidak pribadi" karena sertifikatnya dibuat sendiri. Pilih **Lanjutan**, lalu **Lanjutkan ke ...**.
4. Rebahkan HP di meja dengan layar menghadap ke atas, lalu tekan **Mulai**. Biarkan HP diam sekitar 3 detik sampai kalibrasi selesai.
5. Uji tanda. Dengan setelan default `--maju y`, bagian atas HP dianggap arah maju.
   - Putar HP di meja ke kiri (berlawanan jarum jam): `yaw` harus **positif**.
   - Geser HP cepat ke kiri: `a_lat` sempat **positif**.
   - Dorong HP cepat ke depan (ke arah bagian atasnya): `a_long` sempat **positif**.

   Kalau tanda yaw terbalik, jalankan ulang dengan `--balik-yaw`.

## Di mobil

Pasang HP **tetap** pada dudukan. Pilih salah satu cara menentukan arah maju:

- `--maju -z`: HP tegak di dudukan dasbor dengan layar menghadap pengemudi.
- `--maju gerak`: setelah kalibrasi diam, mobil berakselerasi lurus ke depan sekitar 1–2 detik tanpa mengerem. Program lalu mencari arah maju sendiri. Cara ini tidak bergantung pada posisi HP.

```powershell
python IMU_Ponsel/imu_ponsel.py --maju gerak --label normal
```

Hasil tersimpan di `IMU_Ponsel/logs/imu_*.csv` dengan kolom `timestamp, t_rel, accel_lat_ms2, yaw_rate_rads, accel_long_imu_ms2, sampel_per_tick, status, label`. Kolom `accel_long_imu_ms2` bisa dibandingkan dengan akselerasi dari PID 0D untuk mengecek arah sumbu.

Arti `status`:
- `ok`: nilai dapat dipakai.
- `diam`: kalibrasi diam sedang berjalan.
- `tunggu_maju`: program menunggu akselerasi lurus.
- `basi`: tidak ada data lebih dari 0,6 s.
- `belum_ada_data`: HP belum mengirim apa pun.

## Opsi lain

| Opsi | Guna |
|---|---|
| `--fc 2` | Frekuensi potong filter lolos-rendah (Hz). |
| `--diam 3` | Lama kalibrasi diam (detik). |
| `--udp-port 5555` | Port untuk aplikasi Android pengirim UDP (mis. HyperIMU). Tiap baris berisi angka dipisah koma; enam angka terakhir dibaca sebagai ax, ay, az (m/s², termasuk gravitasi) dan gx, gy, gz (rad/s). Pakai `--debug-udp` untuk melihat baris mentahnya. |
| `--http --port 8080` | Tanpa HTTPS. Chrome hanya memberi akses sensor ke halaman aman, jadi di HP buka `chrome://flags/#unsafely-treat-insecure-origin-as-secure`, isi `http://<IP-laptop>:8080`, lalu *Relaunch*. |

## Catatan

- Halaman harus tetap terbuka dan layar menyala. Halaman meminta *wake lock*, tetapi sebaiknya matikan juga layar otomatis di HP.
- Kalau di halaman tertulis "giroskop tidak terbaca", HP tersebut tidak punya giroskop dan laju yaw tidak bisa diukur.
- `cert/` berisi sertifikat dan kunci buatan otomatis. Folder ini tidak ikut di-commit.
