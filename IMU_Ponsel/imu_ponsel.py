"""
imu_ponsel.py
Penerima IMU ponsel (akselerometer + giroskop) untuk menghitung akselerasi
lateral dan laju yaw kendaraan secara real-time di laptop.

Dua cara ponsel mengirim data (boleh dipakai salah satu):
  1. Browser (default, tanpa instal aplikasi). Laptop menyajikan halaman HTTPS.
     Buka https://<IP-laptop>:8443 di Chrome HP, tekan "Mulai". Halaman membaca
     DeviceMotion (akselerometer termasuk gravitasi + giroskop) dan mengirimnya
     ke laptop tiap 100 ms.
  2. UDP (port 5555) dari aplikasi Android pengirim sensor, misalnya HyperIMU.
     Tiap baris berisi angka dipisah koma; enam angka TERAKHIR dibaca sebagai
     ax, ay, az (m/s^2, termasuk gravitasi), gx, gy, gz (rad/s).

Pengolahan di laptop (sesuai Bab 3 proposal):
  a. Kalibrasi diam (default 3 s): rata-rata akselerometer = arah atas (gravitasi),
     rata-rata giroskop = bias. Ponsel harus diam; kalau bergoyang, diulang.
  b. Arah maju: dari sumbu ponsel yang dipilih (--maju y/-y/x/-x/z/-z) atau,
     di mobil, dari percepatan saat mobil berakselerasi lurus (--maju gerak).
  c. Sumbu kendaraan (ISO 8855): x maju, y kiri, z atas.
       a_lat = f . y      (positif saat belok kiri)
       yaw   = (w - bias) . z   (positif saat berputar ke kiri / berlawanan jarum jam)
       a_long = f . x     (cek silang dengan akselerasi dari PID 0D)
  d. Filter lolos-rendah orde 1 (default fc = 2 Hz) pada tiap sampel.
  e. Dicuplik 10 Hz, ditampilkan, dan disimpan ke CSV di IMU_Ponsel/logs/.
     Kalau data terakhir lebih tua dari 0,6 s, status = basi.

Contoh:
  python IMU_Ponsel/imu_ponsel.py                      # uji di meja, HP rebah, bagian atas HP = "maju"
  python IMU_Ponsel/imu_ponsel.py --maju -z            # HP tegak di dudukan dasbor, layar menghadap pengemudi
  python IMU_Ponsel/imu_ponsel.py --maju gerak         # di mobil: arah maju dari akselerasi lurus
  python IMU_Ponsel/imu_ponsel.py --http --port 8080   # tanpa HTTPS (perlu flag Chrome, lihat README)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import ipaddress
import json
import math
import os
import re
import socket
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STALE_S = 0.6

AXES = {
    "x": (1.0, 0.0, 0.0), "-x": (-1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0), "-y": (0.0, -1.0, 0.0),
    "z": (0.0, 0.0, 1.0), "-z": (0.0, 0.0, -1.0),
}


# ---------------------------------------------------------------------------
# Pengolahan IMU
# ---------------------------------------------------------------------------
class ImuProcessor:
    def __init__(self, maju: str, fc_hz: float, lama_diam: float, balik_yaw: bool):
        self.maju = maju
        self.fc = fc_hz
        self.lama_diam = lama_diam
        self.yaw_sign = -1.0 if balik_yaw else 1.0
        # Opsional: fungsi tanpa argumen yang True bila sumber lain (mis. OBD-II)
        # memastikan kendaraan sedang berakselerasi maju. Dipakai saat --maju gerak.
        self.maju_gate = None
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        self.state = "diam"           # diam -> (tunggu_maju) -> ok
        self.buf_t: List[float] = []
        self.buf_a: List[np.ndarray] = []
        self.buf_g: List[np.ndarray] = []
        self.g0 = None                # vektor akselerometer saat diam (arah atas)
        self.bias = np.zeros(3)
        self.ex = self.ey = self.ez = None
        self.maju_h: List[np.ndarray] = []
        self.maju_dt = 0.0
        self.prev_t: Optional[float] = None
        self.f_lat = self.f_yaw = self.f_long = 0.0
        self.last_recv = 0.0
        self.n_total = 0
        self.n_since_tick = 0
        self.pesan = "Kalibrasi diam: letakkan ponsel diam..."

    # -- kalibrasi ---------------------------------------------------------
    def _selesai_diam(self) -> None:
        A = np.array(self.buf_a)
        G = np.array(self.buf_g)
        # Getaran mesin saat idle dihaluskan dulu (rata-rata 10 sampel) sebelum
        # memeriksa apakah ponsel benar-benar diam.
        k = min(10, len(A))
        A_halus = np.array([np.convolve(A[:, i], np.ones(k) / k, mode="valid") for i in range(3)]).T
        if A_halus.std(axis=0).max() > 0.2:
            self.pesan = "Ponsel bergerak saat kalibrasi diam, diulang..."
            self.buf_t, self.buf_a, self.buf_g = [], [], []
            return
        self.g0 = A.mean(axis=0)
        self.bias = G.mean(axis=0)
        self.ez = self.g0 / np.linalg.norm(self.g0)
        if self.maju == "gerak":
            self.state = "tunggu_maju"
            self.pesan = (f"|g| = {np.linalg.norm(self.g0):.2f} m/s2. "
                          "Sekarang akselerasi LURUS ke depan (jangan mengerem)...")
        else:
            self._set_maju(np.array(AXES[self.maju]))
            self.pesan = (f"Kalibrasi selesai: |g| = {np.linalg.norm(self.g0):.2f} m/s2, "
                          f"bias giro = {np.round(self.bias, 4).tolist()} rad/s")

    def _set_maju(self, h: np.ndarray) -> bool:
        hx = h - (h @ self.ez) * self.ez
        n = np.linalg.norm(hx)
        if n < 0.3:
            self.pesan = (f"Sumbu maju '{self.maju}' hampir searah gravitasi. "
                          "Pilih sumbu lain dengan --maju.")
            self.state = "gagal"
            return False
        self.ex = hx / n
        self.ey = np.cross(self.ez, self.ex)
        self.state = "ok"
        return True

    def _proses_maju(self, a: np.ndarray, dt_s: float) -> None:
        if self.maju_gate is not None and not self.maju_gate():
            return
        lin = a - self.g0
        h = lin - (lin @ self.ez) * self.ez
        # Dengan konfirmasi OBD ambangnya boleh lebih rendah (akselerasi mobil biasa).
        if np.linalg.norm(h) > (0.6 if self.maju_gate is not None else 1.0):
            self.maju_h.append(h)
            self.maju_dt += dt_s
        if self.maju_dt >= 1.0:
            H = np.array(self.maju_h)
            u = H / np.linalg.norm(H, axis=1, keepdims=True)
            konsisten = np.linalg.norm(u.mean(axis=0))
            if konsisten < 0.8:
                self.pesan = "Arah akselerasi tidak konsisten (belok?), ulangi akselerasi lurus..."
                self.maju_h, self.maju_dt = [], 0.0
                return
            if self._set_maju(H.mean(axis=0)):
                self.pesan = f"Arah maju didapat (konsistensi {konsisten:.2f}). Siap."

    # -- sampel ------------------------------------------------------------
    def add(self, t: float, a: Tuple[float, float, float], g: Tuple[float, float, float]) -> None:
        a = np.asarray(a, dtype=float)
        g = np.asarray(g, dtype=float)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(g))):
            return
        with self.lock:
            now = time.monotonic()
            self.last_recv = now
            self.n_total += 1
            self.n_since_tick += 1
            dt_s = 0.02 if self.prev_t is None else t - self.prev_t
            if not (0.0 < dt_s < 0.5):
                dt_s = 0.02
            self.prev_t = t

            if self.state == "diam":
                self.buf_t.append(t)
                self.buf_a.append(a)
                self.buf_g.append(g)
                if self.buf_t[-1] - self.buf_t[0] >= self.lama_diam and len(self.buf_t) >= 20:
                    self._selesai_diam()
                return
            if self.state == "tunggu_maju":
                self._proses_maju(a, dt_s)
                return
            if self.state != "ok":
                return

            lat = float(a @ self.ey)
            lon = float(a @ self.ex)
            yaw = self.yaw_sign * float((g - self.bias) @ self.ez)
            k = 1.0 - math.exp(-2.0 * math.pi * self.fc * dt_s)
            self.f_lat += k * (lat - self.f_lat)
            self.f_long += k * (lon - self.f_long)
            self.f_yaw += k * (yaw - self.f_yaw)

    def snapshot(self) -> dict:
        with self.lock:
            now = time.monotonic()
            umur = now - self.last_recv if self.last_recv else float("inf")
            n = self.n_since_tick
            self.n_since_tick = 0
            if self.last_recv == 0:
                status = "belum_ada_data"
            elif umur > STALE_S:
                status = "basi"
            else:
                status = self.state
            return dict(status=status, lat=self.f_lat, yaw=self.f_yaw, lon=self.f_long,
                        n=n, umur=umur, pesan=self.pesan)


# ---------------------------------------------------------------------------
# Halaman pengirim (browser ponsel)
# ---------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>IMU Ponsel</title>
<style>
 body{font-family:system-ui,sans-serif;margin:16px;background:#111;color:#eee}
 button{font-size:20px;padding:14px 28px;border-radius:8px;border:0;background:#2b7;color:#fff}
 button.stop{background:#c44}
 table{border-collapse:collapse;margin-top:14px;font-variant-numeric:tabular-nums}
 td{padding:4px 10px;border-bottom:1px solid #333} td:first-child{color:#999}
 #st{margin-top:12px;color:#fc6}
</style></head><body>
<h2>IMU Ponsel &rarr; Laptop</h2>
<p>Tekan Mulai, lalu biarkan halaman ini tetap terbuka dan layar menyala.</p>
<button id="b">Mulai</button>
<div id="st">Belum mulai</div>
<table>
<tr><td>Akselerometer x, y, z (m/s&sup2;)</td><td id="a">-</td></tr>
<tr><td>Giroskop x, y, z (rad/s)</td><td id="g">-</td></tr>
<tr><td>Laju sampel</td><td id="hz">-</td></tr>
<tr><td>Paket terkirim / gagal</td><td id="pk">0 / 0</td></tr>
</table>
<script>
const D = Math.PI/180;
let on=false, buf=[], n=0, ok=0, bad=0, lock=null, last=performance.now(), hasGyro=false;
const $=id=>document.getElementById(id);
function onMotion(e){
  const a=e.accelerationIncludingGravity, r=e.rotationRate;
  if(!a || a.x===null) return;
  if(r && r.alpha!==null) hasGyro=true;
  // rotationRate dalam deg/s: beta = sumbu x, gamma = sumbu y, alpha = sumbu z
  const gx=r?(r.beta||0)*D:0, gy=r?(r.gamma||0)*D:0, gz=r?(r.alpha||0)*D:0;
  buf.push([e.timeStamp/1000, a.x, a.y, a.z, gx, gy, gz]); n++;
  if(n%10===0){
    $('a').textContent=[a.x,a.y,a.z].map(v=>v.toFixed(2)).join(', ');
    $('g').textContent=[gx,gy,gz].map(v=>v.toFixed(3)).join(', ');
  }
}
async function kirim(){
  if(!on || !buf.length) return;
  const b=buf; buf=[];
  try{
    const r=await fetch('/data',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({s:b})});
    if(r.ok) ok++; else bad++;
  }catch(err){ bad++; $('st').textContent='Gagal kirim: '+err; }
  $('pk').textContent=ok+' / '+bad;
}
setInterval(kirim,100);
setInterval(()=>{const t=performance.now(); $('hz').textContent=(n*1000/(t-last)).toFixed(0)+' Hz'+(on&&!hasGyro?' (giroskop tidak terbaca!)':''); n=0; last=t;},1000);
async function mulai(){
  if(typeof DeviceMotionEvent!=='undefined' && typeof DeviceMotionEvent.requestPermission==='function'){
    const p=await DeviceMotionEvent.requestPermission(); if(p!=='granted'){ $('st').textContent='Izin sensor ditolak'; return; }
  }
  if(!window.isSecureContext){ $('st').textContent='Halaman bukan secure context: sensor tidak akan terbaca (lihat README).'; }
  window.addEventListener('devicemotion',onMotion);
  try{ lock=await navigator.wakeLock.request('screen'); }catch(e){}
  on=true; $('b').textContent='Berhenti'; $('b').className='stop';
  $('st').textContent='Mengirim... letakkan ponsel diam 3 detik untuk kalibrasi';
}
function berhenti(){
  window.removeEventListener('devicemotion',onMotion); on=false;
  if(lock){lock.release(); lock=null;}
  $('b').textContent='Mulai'; $('b').className=''; $('st').textContent='Berhenti';
}
$('b').onclick=()=>on?berhenti():mulai();
document.addEventListener('visibilitychange',async()=>{ if(on && document.visibilityState==='visible'){ try{lock=await navigator.wakeLock.request('screen');}catch(e){} }});
</script></body></html>
"""


def make_handler(proc: ImuProcessor):
    seen = set()

    def info(kind: str, ip: str, text: str) -> None:
        if (kind, ip) not in seen:
            seen.add((kind, ip))
            print(f"\n[HP {ip}] {text}")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # diam
            pass

        def do_GET(self):
            if self.path not in ("/", "/index.html"):
                self.send_error(404)
                return
            info("get", self.client_address[0], "membuka halaman. Tekan Mulai di HP.")
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            if self.path != "/data":
                self.send_error(404)
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(min(n, 1_000_000)))
                info("post", self.client_address[0], "data sensor mulai masuk.")
                for s in data.get("s", []):
                    if len(s) == 7:
                        proc.add(float(s[0]), s[1:4], s[4:7])
            except (ValueError, TypeError):
                self.send_error(400)
                return
            self.send_response(204)
            self.end_headers()

    return Handler


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # di Windows, True membuat dua program bisa berebut port yang sama
    request_queue_size = 64
    ssl_ctx: Optional[ssl.SSLContext] = None

    def get_request(self):
        # Handshake TLS dikerjakan di thread tiap koneksi, bukan di thread accept,
        # supaya koneksi cadangan Chrome yang diam tidak membuat server macet.
        sock, addr = self.socket.accept()
        sock.settimeout(10)
        if self.ssl_ctx is not None:
            sock = self.ssl_ctx.wrap_socket(sock, server_side=True, do_handshake_on_connect=False)
        return sock, addr

    def handle_error(self, request, client_address):
        pass  # mis. browser menolak sertifikat self-signed pada percobaan pertama


# ---------------------------------------------------------------------------
# UDP (aplikasi Android pengirim sensor)
# ---------------------------------------------------------------------------
NUM = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def udp_loop(proc: ImuProcessor, port: int, debug: bool) -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("0.0.0.0", port))
    except OSError:
        print(f"\nPort UDP {port} sedang dipakai program lain; penerima UDP dimatikan.")
        return
    shown = 0
    while True:
        data, _ = sock.recvfrom(65535)
        t = time.monotonic()
        for line in data.decode("utf-8", "replace").splitlines():
            if debug and shown < 5:
                print(f"\n[UDP mentah] {line!r}")
                shown += 1
            nums = [float(x) for x in NUM.findall(line)]
            if len(nums) >= 6:
                v = nums[-6:]
                proc.add(t, v[0:3], v[3:6])


# ---------------------------------------------------------------------------
# Utilitas jaringan dan sertifikat
# ---------------------------------------------------------------------------
def local_ips() -> List[str]:
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:  # tidak mengirim paket; hanya memilih antarmuka default
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    ips.discard("127.0.0.1")
    return sorted(i for i in ips if not i.startswith("169.254."))


def ensure_cert(folder: str, ips: List[str]) -> Tuple[str, str]:
    cert_p = os.path.join(folder, "cert.pem")
    key_p = os.path.join(folder, "key.pem")
    if os.path.exists(cert_p) and os.path.exists(key_p):
        return cert_p, key_p
    try:
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.x509.oid import NameOID
    except ImportError:
        sys.exit("Paket 'cryptography' tidak ada. Pasang: pip install cryptography, "
                 "atau jalankan dengan --http (lihat README).")
    os.makedirs(folder, exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "imu-ponsel-lokal")])
    san = [x509.DNSName("localhost")] + [x509.IPAddress(ipaddress.ip_address(i)) for i in ips]
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(days=1))
            .not_valid_after(now + dt.timedelta(days=825))
            .add_extension(x509.SubjectAlternativeName(san), critical=False)
            .sign(key, hashes.SHA256()))
    with open(key_p, "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM,
                                  serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption()))
    with open(cert_p, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))
    return cert_p, key_p


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Penerima IMU ponsel: akselerasi lateral dan laju yaw.")
    ap.add_argument("--port", type=int, default=8443, help="port halaman web (default 8443)")
    ap.add_argument("--http", action="store_true", help="sajikan HTTP biasa, bukan HTTPS")
    ap.add_argument("--udp-port", type=int, default=5555, help="port UDP untuk aplikasi; 0 = mati")
    ap.add_argument("--maju", default="y", choices=list(AXES) + ["gerak"],
                    help="sumbu ponsel yang menghadap ke depan kendaraan, atau 'gerak' (default y)")
    ap.add_argument("--fc", type=float, default=2.0, help="frekuensi potong filter lolos-rendah, Hz")
    ap.add_argument("--diam", type=float, default=3.0, help="lama kalibrasi diam, detik")
    ap.add_argument("--rate", type=float, default=10.0, help="laju cuplik keluaran, Hz")
    ap.add_argument("--balik-yaw", action="store_true", help="balik tanda laju yaw jika uji tanda gagal")
    ap.add_argument("--label", default="", help="label sesi yang ditulis ke CSV (mis. normal)")
    ap.add_argument("--no-log", action="store_true", help="jangan simpan CSV")
    ap.add_argument("--debug-udp", action="store_true", help="tampilkan 5 baris UDP mentah pertama")
    args = ap.parse_args()

    proc = ImuProcessor(args.maju, args.fc, args.diam, args.balik_yaw)
    ips = local_ips()

    try:
        httpd = QuietServer(("0.0.0.0", args.port), make_handler(proc))
    except OSError:
        sys.exit(f"Port {args.port} sedang dipakai. Tutup program imu_ponsel.py lain dulu, "
                 "atau pakai --port lain.")
    scheme = "http"
    if not args.http:
        cert_p, key_p = ensure_cert(os.path.join(HERE, "cert"), ips)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(cert_p, key_p)
        httpd.ssl_ctx = ctx
        scheme = "https"
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    if args.udp_port:
        threading.Thread(target=udp_loop, args=(proc, args.udp_port, args.debug_udp), daemon=True).start()

    if args.udp_port:
        print(f"UDP didengar di port {args.udp_port} (ax,ay,az,gx,gy,gz per baris).")
    print(f"Sumbu maju: {args.maju}. Filter fc = {args.fc} Hz. Ctrl+C untuk berhenti.")

    writer = None
    f = None
    if not args.no_log:
        os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
        path = os.path.join(HERE, "logs", f"imu_{dt.datetime.now():%Y%m%d_%H%M%S}.csv")
        f = open(path, "w", newline="", encoding="utf-8")
        writer = csv.writer(f)
        writer.writerow(["timestamp", "t_rel", "accel_lat_ms2", "yaw_rate_rads",
                         "accel_long_imu_ms2", "sampel_per_tick", "status", "label"])
        print(f"Log: {path}")

    print("\nBuka alamat ini di Chrome HP (HP harus satu jaringan dengan laptop):")
    for ip in ips or ["<IP-laptop>"]:
        print(f"   {scheme}://{ip}:{args.port}")

    period = 1.0 / args.rate
    t0 = time.monotonic()
    nxt = t0
    pesan_lama = None
    try:
        while True:
            nxt += period
            time.sleep(max(0.0, nxt - time.monotonic()))
            s = proc.snapshot()
            if s["pesan"] != pesan_lama:
                print(("" if pesan_lama is None else "\n") + s["pesan"])
                pesan_lama = s["pesan"]
            t_rel = time.monotonic() - t0
            if s["status"] == "ok":
                line = (f"a_lat {s['lat']:+6.2f} m/s2 | yaw {s['yaw']:+6.3f} rad/s "
                        f"({math.degrees(s['yaw']):+6.1f} deg/s) | a_long {s['lon']:+6.2f} m/s2 "
                        f"| {s['n']:2d} sampel")
            else:
                line = f"status: {s['status']:<15} | {s['n']:2d} sampel"
            sys.stdout.write("\r" + line.ljust(95))
            sys.stdout.flush()
            if writer:
                ok = s["status"] == "ok"
                writer.writerow([dt.datetime.now().isoformat(timespec="milliseconds"), f"{t_rel:.2f}",
                                 f"{s['lat']:.4f}" if ok else "", f"{s['yaw']:.5f}" if ok else "",
                                 f"{s['lon']:.4f}" if ok else "", s["n"], s["status"], args.label])
    except KeyboardInterrupt:
        print("\nSelesai.")
    finally:
        if f:
            f.close()
        httpd.shutdown()


if __name__ == "__main__":
    main()
