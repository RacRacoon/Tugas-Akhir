"""
obd2_pid_scanner.py
Program Pencari Parameter OBD-II (ELM327 Bluetooth) & Pengukur Laju Cuplik (fs)
untuk Pengujian Model Klasifikasi Gaya Berkendara pada Mobil Nyata.

Mengimplementasikan tahapan pada Proposal Tugas Akhir (Subbab 3.3.2 & 3.3.8):
  1. Terhubung ke adaptor ELM327 melalui Bluetooth (Virtual COM Port / RFCOMM MAC / BLE).
  2. Meminta bitmap dukungan PID Mode 01 (00, 20, 40, 60, 80, A0, C0) dari seluruh ECU.
  3. Membaca nilai aktual (live snapshot) setiap PID yang didukung untuk memvalidasi
     bahwa ECU benar-benar mengembalikan data (bukan sekadar bit aktif / NO DATA).
  4. Mencocokkan parameter mobil uji dengan:
       - 4 Fitur Inti Proposal TA (Kecepatan PID 0D, RPM PID 0C, Throttle PID 11/49,
         serta Akselerasi Longitudinal dari selisih kecepatan).
       - Daftar fitur pada `Models/features.json` hasil pelatihan simulator saat ini.
  5. Mengukur laju cuplik aktual `fs` (Hz) pembacaan berurutan PID inti untuk menentukan
     frekuensi resampling data simulator BeamNG.drive dan ukuran sliding window `W`.
  6. Menyimpan laporan lengkap ke berkas JSON & CSV di folder `scan_results/`.

Contoh pemakaian:
  # 1. Lihat daftar COM Port Bluetooth & perangkat Bluetooth yang ter-pair di Windows:
  python OBD2_ELM327/obd2_pid_scanner.py --list

  # 2. Jalankan interaktif (pilih dari perangkat Bluetooth yang terdeteksi):
  python OBD2_ELM327/obd2_pid_scanner.py

  # 3. Langsung lewat Virtual COM Port Bluetooth atau MAC Address Bluetooth:
  python OBD2_ELM327/obd2_pid_scanner.py --port COM4
  python OBD2_ELM327/obd2_pid_scanner.py --bt-mac 00:1D:A5:68:98:8B

  # 4. Uji coba simulasi di laptop tanpa colok ke mobil dulu:
  python OBD2_ELM327/obd2_pid_scanner.py --mock
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from datetime import datetime
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from elm327_bluetooth import (  # noqa: E402
    AdapterMetadata,
    BLEELM327Transport,
    BaseELMTransport,
    BluetoothRFCOMMTransport,
    DiscoveredEndpoint,
    ELM327Session,
    MockELM327Transport,
    SerialBluetoothTransport,
    TCPWiFiTransport,
    discover_windows_endpoints,
)
from pid_catalog import (  # noqa: E402
    decode_pid_value,
    decode_supported_bitmap,
    get_pid_spec,
    parse_mode01_frames,
)


BITMAP_PIDS = (0x00, 0x20, 0x40, 0x60, 0x80, 0xA0, 0xC0)
PRIORITY_TA_PIDS = (0x0D, 0x0C, 0x11, 0x49, 0x4A, 0x5A, 0x45, 0xA4, 0x04, 0x43, 0x10, 0x61, 0x62)
FEATURES_JSON_PATH = os.path.normpath(os.path.join(_HERE, "..", "Models", "features.json"))
RESULTS_DIR = os.path.join(_HERE, "scan_results")


# ==============================================================================
# PEMILIHAN KONEKSI BLUETOOTH ELM327
# ==============================================================================
def print_discovered_endpoints(endpoints: List[DiscoveredEndpoint]) -> None:
    if not endpoints:
        print("  (Tidak ada COM port aktif atau perangkat Bluetooth ter-pair yang terdeteksi)")
        return
    print(f"  {'No':<4} {'Tipe':<12} {'Alamat':<20} {'Keterangan'}")
    print("  " + "-" * 72)
    for i, ep in enumerate(endpoints, start=1):
        badge = " [KANDIDAT OBD]" if ep.is_likely_obd else ""
        kind_label = "COM Serial" if ep.kind == "serial" else "BT RFCOMM"
        print(f"  {i:<4} {kind_label:<12} {ep.address:<20} {ep.description}{badge}")


def build_transport_from_args(args: argparse.Namespace) -> BaseELMTransport:
    if args.mock:
        return MockELM327Transport()

    if args.port:
        return SerialBluetoothTransport(port=args.port, baudrate=args.baud)

    if args.bt_mac:
        return BluetoothRFCOMMTransport(mac_address=args.bt_mac, channel=args.bt_channel)

    if args.ble is not None:
        target = None if args.ble == "AUTO" else args.ble
        return BLEELM327Transport(address_or_name=target)

    if args.tcp:
        host_port = args.tcp.strip()
        if ":" in host_port:
            host, port_s = host_port.rsplit(":", 1)
            return TCPWiFiTransport(host=host, port=int(port_s))
        return TCPWiFiTransport(host=host_port)

    # Mode interaktif: tampilkan daftar perangkat Bluetooth & COM port yang terdeteksi di Windows
    endpoints = discover_windows_endpoints()
    print("\n======================================================================")
    print(" DETEKSI PERANGKAT BLUETOOTH & PORT SERIAL WINDOWS")
    print("======================================================================")
    print_discovered_endpoints(endpoints)
    print("\nPilihan tambahan:")
    print("  M    Jalankan Mode Simulasi ECU (Mock ELM327 Bluetooth) tanpa mobil")
    print("  B    Scan Bluetooth Low Energy (BLE 4.0+, butuh pustaka `bleak`)")
    print("  Q    Keluar")

    choice = input("\nPilih nomor perangkat (atau ketik COMx / MAC / M / Q): ").strip()
    if not choice or choice.upper() == "Q":
        sys.exit(0)
    if choice.upper() == "M":
        return MockELM327Transport()
    if choice.upper() == "B":
        return BLEELM327Transport(address_or_name=None)
    if choice.isdigit():
        idx = int(choice) - 1
        if 0 <= idx < len(endpoints):
            ep = endpoints[idx]
            if ep.kind == "serial":
                return SerialBluetoothTransport(port=ep.address, baudrate=args.baud)
            return BluetoothRFCOMMTransport(mac_address=ep.address, channel=args.bt_channel)
        sys.exit(f"Nomor pilihan {choice} tidak valid.")
    if choice.upper().startswith("COM"):
        return SerialBluetoothTransport(port=choice.upper(), baudrate=args.baud)
    if ":" in choice or "-" in choice:
        return BluetoothRFCOMMTransport(mac_address=choice, channel=args.bt_channel)

    sys.exit(f"Masukan '{choice}' tidak dikenali.")


# ==============================================================================
# TAHAP 1: PEMINDAIAN BITMAP PID MODE 01 (00, 20, 40, 60, 80, A0, C0)
# ==============================================================================
def scan_supported_pids(session: ELM327Session) -> Tuple[Set[int], Dict[int, List[str]], List[Dict[str, Any]]]:
    """
    Minta PID 00, 20, 40, ... secara berantai untuk membaca seluruh PID Mode 01
    yang diklaim didukung oleh ECU mesin maupun transmisi.
    """
    supported_pids: Set[int] = set()
    pid_ecus: Dict[int, List[str]] = {}
    bitmap_logs: List[Dict[str, Any]] = []

    to_query = [0x00, 0x20, 0x40]  # Minimal 00, 20, 40 sesuai Proposal Subbab 3.3.2
    queried: Set[int] = set()

    while to_query:
        base_pid = to_query.pop(0)
        if base_pid in queried or base_pid > 0xC0:
            continue
        queried.add(base_pid)

        cmd = f"01{base_pid:02X}"
        raw, dt_ms = session.query_raw(cmd, timeout_s=3.0)
        frames = parse_mode01_frames(raw, expected_pid=base_pid)

        decoded_from_base: Set[int] = set()
        ecu_masks: Dict[str, str] = {}
        for ecu_id, data_bytes in frames:
            if len(data_bytes) >= 4:
                ecu_masks[ecu_id] = "0x" + "".join(f"{b:02X}" for b in data_bytes[:4])
                pids = decode_supported_bitmap(base_pid, data_bytes[:4])
                decoded_from_base.update(pids)
                for p in pids:
                    pid_ecus.setdefault(p, [])
                    if ecu_id not in pid_ecus[p]:
                        pid_ecus[p].append(ecu_id)

        supported_pids.update(decoded_from_base)
        bitmap_logs.append({
            "command": cmd,
            "range": f"0x{base_pid + 1:02X} - 0x{base_pid + 0x20:02X}",
            "ecu_masks": ecu_masks,
            "count_found": len([p for p in decoded_from_base if p not in BITMAP_PIDS]),
            "latency_ms": round(dt_ms, 2),
        })

        # Jika bit ke-32 (base_pid + 0x20) menyala, lanjutkan ke blok berikutnya (60, 80, A0, C0)
        next_base = base_pid + 0x20
        if next_base in decoded_from_base and next_base not in queried and next_base in BITMAP_PIDS:
            to_query.append(next_base)

    return supported_pids, pid_ecus, bitmap_logs


# ==============================================================================
# TAHAP 2: PEMBACAAN NILAI AKTUAL (LIVE SNAPSHOT) SETIAP PID
# ==============================================================================
def read_all_supported_parameters(
    session: ELM327Session,
    supported_pids: Set[int],
    pid_ecus: Dict[int, List[str]],
    probe_priority: bool = True,
) -> List[Dict[str, Any]]:
    """
    Baca nilai aktual dari setiap PID non-bitmap yang terdeteksi didukung.
    Jika `probe_priority=True`, juga menguji PID prioritas TA seandainya ada ECU
    yang mendukung tetapi tidak mencantumkannya di bitmap lanjutan.
    """
    candidates = set(p for p in supported_pids if p not in BITMAP_PIDS)
    if probe_priority:
        candidates.update(PRIORITY_TA_PIDS)

    results: List[Dict[str, Any]] = []
    sorted_pids = sorted(candidates)

    for pid in sorted_pids:
        spec = get_pid_spec(pid)
        in_bitmap = pid in supported_pids
        raw, dt_ms = session.query_raw(spec.command, timeout_s=2.0)
        frames = parse_mode01_frames(raw, expected_pid=pid)

        if not frames:
            # Hanya simpan di tabel jika memang diklaim ada di bitmap namun gagal dibaca
            if in_bitmap:
                results.append({
                    "pid_hex": f"0x{spec.pid_hex}",
                    "command": spec.command,
                    "name_id": spec.name_id,
                    "name_en": spec.name_en,
                    "category": spec.category,
                    "sim_feature": spec.sim_feature,
                    "status": "NO_DATA",
                    "value": None,
                    "unit": spec.unit,
                    "raw_bytes_hex": "",
                    "ecus": ",".join(pid_ecus.get(pid, [])),
                    "latency_ms": round(dt_ms, 2),
                    "notes": spec.notes,
                })
            continue

        # Utamakan Engine ECU (7E8) bila ada beberapa ECU yang membalas PID yang sama,
        # kecuali untuk PID transmisi (0xA4) yang umumnya berasal dari TCM (7E9).
        chosen_ecu, chosen_bytes = frames[0]
        for ecu_id, b_list in frames:
            if pid == 0xA4 and ecu_id == "7E9":
                chosen_ecu, chosen_bytes = ecu_id, b_list
                break
            if pid != 0xA4 and ecu_id == "7E8":
                chosen_ecu, chosen_bytes = ecu_id, b_list
                break

        val, unit = decode_pid_value(pid, chosen_bytes)
        all_ecus = []
        for ecu_id, _ in frames:
            if ecu_id not in all_ecus:
                all_ecus.append(ecu_id)

        results.append({
            "pid_hex": f"0x{spec.pid_hex}",
            "command": spec.command,
            "name_id": spec.name_id,
            "name_en": spec.name_en,
            "category": spec.category,
            "sim_feature": spec.sim_feature,
            "status": "OK",
            "value": val,
            "unit": unit,
            "raw_bytes_hex": " ".join(f"{b:02X}" for b in chosen_bytes),
            "ecus": ",".join(all_ecus),
            "latency_ms": round(dt_ms, 2),
            "notes": spec.notes,
        })

    return results


# ==============================================================================
# TAHAP 3: EVALUASI KESESUAIAN DENGAN PROPOSAL TA & MODELS/FEATURES.JSON
# ==============================================================================
def analyze_ta_compatibility(param_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok_by_pid: Dict[int, Dict[str, Any]] = {
        int(r["pid_hex"], 16): r for r in param_rows if r["status"] == "OK"
    }

    has_speed = 0x0D in ok_by_pid
    has_rpm = 0x0C in ok_by_pid
    has_thr_11 = 0x11 in ok_by_pid
    pedal_pids = [p for p in (0x49, 0x5A, 0x4A, 0x4B) if p in ok_by_pid]
    alt_thr_pids = [p for p in (0x45, 0x47, 0x4C) if p in ok_by_pid]

    # Pemilihan PID throttle terbaik sesuai Subbab 3.3.2 Proposal TA:
    # Utamakan PID 49 (Pedal Akselerator D) atau 5A (Pedal Akselerator Relatif) dibanding PID 11.
    if 0x49 in ok_by_pid:
        recommended_throttle_pid = "0149"
        throttle_reason = (
            "PID 0x49 (Posisi Pedal Akselerator D) didukung mobil uji -> gunakan menggantikan PID 0x11 "
            "sesuai Subbab 3.3.2 Proposal TA karena mengukur injakan pedal pengemudi secara langsung."
        )
    elif 0x5A in ok_by_pid:
        recommended_throttle_pid = "015A"
        throttle_reason = (
            "PID 0x5A (Posisi Pedal Akselerator Relatif 0-100%) didukung mobil uji -> sangat setara "
            "dengan kedalaman pedal gas (throttle) OutGauge BeamNG.drive."
        )
    elif has_thr_11:
        recommended_throttle_pid = "0111"
        throttle_reason = (
            "Gunakan PID 0x11 (Throttle Position) sesuai Tabel 3.1 Proposal TA "
            "(PID pedal akselerator 0x49 tidak tersedia pada mobil ini)."
        )
    elif alt_thr_pids:
        best_alt = alt_thr_pids[0]
        recommended_throttle_pid = f"01{best_alt:02X}"
        throttle_reason = f"Gunakan PID alternatif throttle 0x{best_alt:02X}."
    else:
        recommended_throttle_pid = None
        throttle_reason = "PERINGATAN: Tidak ditemukan PID throttle maupun pedal akselerator!"

    core_ready = bool(has_speed and has_rpm and recommended_throttle_pid)

    # Cek kandidat fitur ekstra
    optional_found: List[Dict[str, str]] = []
    if 0xA4 in ok_by_pid:
        optional_found.append({
            "feature": "gear",
            "pid": "0xA4",
            "detail": "Posisi gigi aktual tersedia! Di Percobaan 2 Proposal TA, fitur `gear` punya AUC=0,80.",
        })
    if 0x04 in ok_by_pid:
        optional_found.append({
            "feature": "engine_load",
            "pid": "0x04",
            "detail": "Calculated Engine Load tersedia (dipakai pada riset Muhamad Fadzil dkk. & Rahayu).",
        })
    if 0x61 in ok_by_pid or 0x62 in ok_by_pid:
        optional_found.append({
            "feature": "engine_torque_pct",
            "pid": "0x61/0x62",
            "detail": "Persentase torsi permintaan pengemudi / torsi aktual tersedia.",
        })

    # Bandingkan dengan Models/features.json yang ada di repositori saat ini
    current_model_features: List[str] = []
    if os.path.exists(FEATURES_JSON_PATH):
        try:
            with open(FEATURES_JSON_PATH, "r", encoding="utf-8") as f:
                current_model_features = json.load(f).get("features", [])
        except Exception:
            current_model_features = []

    obd_mappable = set()
    if has_speed:
        obd_mappable.add("speed_kmh")
        obd_mappable.add("accel_ms2")  # dihitung dari selisih kecepatan PID 0D
    if has_rpm:
        obd_mappable.add("rpm")
    if recommended_throttle_pid:
        obd_mappable.add("throttle")
        obd_mappable.add("pedal_gas")   # nama fitur model 4 fitur (PID 49 terkoreksi)
    if 0xA4 in ok_by_pid:
        obd_mappable.add("gear")

    missing_from_current_model = [f for f in current_model_features if f not in obd_mappable]

    return {
        "core_4_features_ready": core_ready,
        "core_status": {
            "speed_kmh": "TERSEDIA (PID 0x0D)" if has_speed else "TIDAK TERSEDIA",
            "rpm": "TERSEDIA (PID 0x0C)" if has_rpm else "TIDAK TERSEDIA",
            "throttle": (
                f"TERSEDIA (Rekomendasi: {recommended_throttle_pid})"
                if recommended_throttle_pid else "TIDAK TERSEDIA"
            ),
            "accel_ms2": (
                "TERSEDIA (Dihitung dari selisih kecepatan PID 0x0D + moving average)"
                if has_speed else "TIDAK TERSEDIA (butuh PID 0x0D)"
            ),
        },
        "recommended_polling_commands": [
            cmd for cmd in ("010D", "010C", recommended_throttle_pid) if cmd
        ],
        "throttle_recommendation": throttle_reason,
        "pedal_pids_supported": [f"0x{p:02X}" for p in pedal_pids],
        "optional_candidates_found": optional_found,
        "current_trained_model_features": current_model_features,
        "available_in_car_for_current_model": [f for f in current_model_features if f in obd_mappable],
        "missing_in_car_for_current_model": missing_from_current_model,
    }


# ==============================================================================
# TAHAP 4: PENGUKURAN LAJU CUPLIK (fs) UNTUK RESAMPLING SIMULATOR
# ==============================================================================
def benchmark_sampling_rate(
    session: ELM327Session,
    polling_cmds: List[str],
    duration_sec: float = 8.0,
) -> Dict[str, Any]:
    """
    Ukur laju cuplik `fs` (Hz) pembacaan berurutan ketiga PID inti (Subbab 3.3.8 Proposal TA).
    Otomatis menguji apakah adaptor ELM327 mendukung akhiran jumlah respons `1`
    (mis. `010D1`) yang menghemat waktu tunggu timeout CAN pada ELM327.
    """
    if not polling_cmds or duration_sec <= 0:
        return {}

    # Matikan header saat benchmark/polling real-time agar paket Bluetooth seringkas mungkin
    session.set_headers(False)

    # Cek apakah akhiran '1' (single-frame fast return sesuai datasheet ELM327) didukung adaptor
    test_cmd = polling_cmds[0] + "1"
    test_raw, _ = session.query_raw(test_cmd, timeout_s=1.5)
    test_pid = int(polling_cmds[0][2:4], 16)
    fast_suffix_supported = len(parse_mode01_frames(test_raw, test_pid)) > 0

    active_cmds = [c + "1" if fast_suffix_supported else c for c in polling_cmds]

    cycle_durations_ms: List[float] = []
    valid_cycles = 0
    total_cycles = 0

    t_start = time.perf_counter()
    while (time.perf_counter() - t_start) < duration_sec:
        c0 = time.perf_counter()
        ok_all = True
        for orig_cmd, send_cmd in zip(polling_cmds, active_cmds):
            pid = int(orig_cmd[2:4], 16)
            raw, _ = session.query_raw(send_cmd, timeout_s=1.5)
            if not parse_mode01_frames(raw, pid):
                ok_all = False
        cycle_ms = (time.perf_counter() - c0) * 1000.0
        total_cycles += 1
        if ok_all:
            valid_cycles += 1
            cycle_durations_ms.append(cycle_ms)

    elapsed_total = time.perf_counter() - t_start
    session.set_headers(True)

    if not cycle_durations_ms:
        return {
            "commands_tested": active_cmds,
            "fast_single_response_suffix": fast_suffix_supported,
            "valid_cycles": 0,
            "achieved_fs_hz": 0.0,
        }

    avg_cycle_ms = sum(cycle_durations_ms) / len(cycle_durations_ms)
    min_cycle_ms = min(cycle_durations_ms)
    max_cycle_ms = max(cycle_durations_ms)
    fs_hz = valid_cycles / elapsed_total

    # Sesuai Subbab 3.3.4 Proposal TA: jendela 3,0 detik (W = 3 * fs) dan geser 0,5 detik (S = 0,5 * fs)
    recommended_fs_round = round(fs_hz, 1)
    recommended_w = max(4, int(round(3.0 * fs_hz)))
    recommended_s = max(1, int(round(0.5 * fs_hz)))

    return {
        "commands_tested": active_cmds,
        "fast_single_response_suffix": fast_suffix_supported,
        "duration_sec": round(elapsed_total, 2),
        "total_cycles": total_cycles,
        "valid_cycles": valid_cycles,
        "avg_cycle_ms": round(avg_cycle_ms, 2),
        "min_cycle_ms": round(min_cycle_ms, 2),
        "max_cycle_ms": round(max_cycle_ms, 2),
        "achieved_fs_hz": round(fs_hz, 2),
        "recommended_resample_hz": recommended_fs_round,
        "recommended_window_W_3s": recommended_w,
        "recommended_stride_S_0_5s": recommended_s,
    }


# ==============================================================================
# MODE LIVE MONITOR (OPSIONAL `--monitor`)
# ==============================================================================
def run_live_monitor(session: ELM327Session, polling_cmds: List[str], fast_suffix: bool) -> None:
    """
    Tampilkan pembacaan langsung 4 Fitur Inti Proposal TA di layar terminal:
    kecepatan (km/h bulat), RPM, posisi throttle/pedal (%), dan akselerasi longitudinal
    hasil selisih kecepatan dengan rata-rata bergerak m=3 (Persamaan 2.3 Proposal TA).
    """
    if len(polling_cmds) < 3:
        print("\n[!] Live monitor membutuhkan minimal ketiga PID inti (Kecepatan, RPM, Throttle).")
        return

    print("\n======================================================================")
    print(" LIVE MONITOR 4 FITUR INTI OBD-II (Tekan Ctrl+C untuk berhenti)")
    print("======================================================================")
    session.set_headers(False)

    send_cmds = [c + "1" if fast_suffix else c for c in polling_cmds[:3]]
    pids = [int(c[2:4], 16) for c in polling_cmds[:3]]

    prev_speed_ms: Optional[float] = None
    prev_t: Optional[float] = None
    accel_ma = deque(maxlen=3)  # m = 3 cuplikan sesuai Tabel 3.3 Proposal TA

    try:
        while True:
            t_cycle = time.perf_counter()
            values: Dict[int, float] = {}
            for pid, scmd in zip(pids, send_cmds):
                raw, _ = session.query_raw(scmd, timeout_s=1.2)
                frames = parse_mode01_frames(raw, pid)
                if frames:
                    val, _ = decode_pid_value(pid, frames[0][1])
                    if isinstance(val, (int, float)):
                        values[pid] = float(val)

            now = time.perf_counter()
            if len(values) < 3:
                print("\rMenunggu respons lengkap ketiga PID...", end="", flush=True)
                continue

            spd_kmh = values[pids[0]]
            rpm = values[pids[1]]
            thr = values[pids[2]]

            spd_ms = spd_kmh / 3.6
            if prev_speed_ms is not None and prev_t is not None and (now - prev_t) > 1e-3:
                raw_a = (spd_ms - prev_speed_ms) / (now - prev_t)
            else:
                raw_a = 0.0
            prev_speed_ms, prev_t = spd_ms, now

            accel_ma.append(raw_a)
            smooth_a = max(-15.0, min(15.0, sum(accel_ma) / len(accel_ma)))
            loop_hz = 1.0 / max(1e-3, time.perf_counter() - t_cycle)

            print(
                f"\rSpd: {spd_kmh:5.0f} km/h | RPM: {rpm:6.1f} | "
                f"Thr({polling_cmds[2]}): {thr:5.1f}% | Accel(MA3): {smooth_a:+6.2f} m/s^2 | "
                f"Rate: {loop_hz:4.1f} Hz   ",
                end="",
                flush=True,
            )
    except KeyboardInterrupt:
        print("\nLive monitor dihentikan.")


# ==============================================================================
# FORMAT CETAK TERMINAL & SIMPAN LAPORAN JSON/CSV
# ==============================================================================
def print_report(
    meta: AdapterMetadata,
    bitmap_logs: List[Dict[str, Any]],
    param_rows: List[Dict[str, Any]],
    compat: Dict[str, Any],
    bench: Dict[str, Any],
) -> None:
    print("\n======================================================================")
    print(" 1. INFORMASI KONEKSI ELM327 & PROTOKOL MOBIL")
    print("======================================================================")
    print(f"  Koneksi         : {meta.endpoint_description}")
    print(f"  Versi Adaptor   : {meta.elm_version}")
    print(f"  Tegangan Aki    : {meta.battery_voltage}")
    print(f"  Protokol OBD-II : {meta.obd_protocol}")

    print("\n======================================================================")
    print(" 2. PEMINDAIAN BITMAP DUKUNGAN PID (MODE 01)")
    print("======================================================================")
    for b in bitmap_logs:
        masks_str = ", ".join(f"{k}={v}" for k, v in b["ecu_masks"].items()) or "Tidak ada respons"
        print(
            f"  {b['command']} ({b['range']}) -> {b['count_found']:>2} PID didukung "
            f"| {masks_str} ({b['latency_ms']:.0f} ms)"
        )

    ok_rows = [r for r in param_rows if r["status"] == "OK"]
    nodata_rows = [r for r in param_rows if r["status"] != "OK"]

    print("\n======================================================================")
    print(f" 3. DAFTAR PARAMETER OBD-II YANG TERSEDIA ({len(ok_rows)} PARAMETER AKTIF)")
    print("======================================================================")
    cat_order = {"CORE": 0, "CORE_ALT": 1, "CANDIDATE": 2, "DIAGNOSTIC": 3}
    sorted_ok = sorted(ok_rows, key=lambda r: (cat_order.get(r["category"], 9), int(r["pid_hex"], 16)))

    print(f"  {'PID':<6} {'Kategori':<11} {'Nama Parameter':<34} {'Nilai Saat Ini':<22} {'ECU':<8} {'Latensi'}")
    print("  " + "-" * 94)
    for r in sorted_ok:
        val_str = f"{r['value']} {r['unit']}".strip()
        if len(val_str) > 21:
            val_str = val_str[:18] + "..."
        name_short = r["name_id"][:33]
        print(
            f"  {r['pid_hex']:<6} {r['category']:<11} {name_short:<34} "
            f"{val_str:<22} {r['ecus']:<8} {r['latency_ms']:>5.0f} ms"
        )

    if nodata_rows:
        nd_list = ", ".join(r["pid_hex"] for r in nodata_rows)
        print(f"\n  [Catatan] Terdaftar di bitmap tetapi mengembalikan NO DATA: {nd_list}")

    print("\n======================================================================")
    print(" 4. ANALISIS KESESUAIAN FITUR UNTUK MODEL TUGAS AKHIR")
    print("======================================================================")
    status_icon = "SIAP DIGUNAKAN" if compat["core_4_features_ready"] else "BELUM LENGKAP"
    print(f"  Status 4 Fitur Inti Proposal TA (Tabel 3.1) : {status_icon}")
    for feat, st in compat["core_status"].items():
        print(f"    - {feat:<12} : {st}")
    print(f"\n  Rekomendasi PID Pedal/Throttle:")
    print(f"    -> {compat['throttle_recommendation']}")

    if compat["optional_candidates_found"]:
        print("\n  Fitur Kandidat Tambahan yang Ditemukan pada Mobil Ini:")
        for opt in compat["optional_candidates_found"]:
            print(f"    + {opt['feature']} ({opt['pid']}): {opt['detail']}")

    if compat["current_trained_model_features"]:
        n_total = len(compat["current_trained_model_features"])
        avail = compat["available_in_car_for_current_model"]
        miss = compat["missing_in_car_for_current_model"]
        print(f"\n  Perbandingan terhadap `Models/features.json` saat ini ({n_total} fitur simulator):")
        print(f"    - Tersedia di mobil ({len(avail)}/{n_total}) : {', '.join(avail) or '-'}")
        if miss:
            print(f"    - Tidak ada di OBD-II ({len(miss)}/{n_total}): {', '.join(miss)}")
            print("      (Sesuai Bab 3 Proposal TA: latih ulang model final memakai fitur yang tersedia")
            print("       di kedua lingkungan, yaitu 4 fitur inti [+ `gear` jika PID 0xA4 didukung]).")

    if bench and bench.get("valid_cycles", 0) > 0:
        print("\n======================================================================")
        print(" 5. HASIL BENCHMARK LAJU CUPLIK (fs) BLUETOOTH ELM327")
        print("======================================================================")
        print(f"  Perintah Polling Siklus     : {', '.join(bench['commands_tested'])}")
        print(f"  Optimisasi Single-Frame '1' : {'Aktif' if bench['fast_single_response_suffix'] else 'Tidak didukung adaptor'}")
        print(f"  Siklus Berhasil             : {bench['valid_cycles']} siklus dalam {bench['duration_sec']} detik")
        print(
            f"  Waktu 1 Putaran (3 PID)     : rata-rata {bench['avg_cycle_ms']:.1f} ms "
            f"(min {bench['min_cycle_ms']:.1f} ms, maks {bench['max_cycle_ms']:.1f} ms)"
        )
        print(f"  Laju Cuplik Tercapai (fs)   : {bench['achieved_fs_hz']:.2f} Hz")
        print(
            f"  Rekomendasi Parameter TA    : Resample simulator ke fs = {bench['recommended_resample_hz']} Hz "
            f"| Window 3s (W) = {bench['recommended_window_W_3s']} cuplikan "
            f"| Stride 0,5s (S) = {bench['recommended_stride_S_0_5s']} cuplikan"
        )


def save_reports(
    meta: AdapterMetadata,
    bitmap_logs: List[Dict[str, Any]],
    param_rows: List[Dict[str, Any]],
    compat: Dict[str, Any],
    bench: Dict[str, Any],
) -> Tuple[str, str]:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(RESULTS_DIR, f"obd2_scan_{stamp}.json")
    csv_path = os.path.join(RESULTS_DIR, f"obd2_scan_{stamp}.csv")

    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "adapter": {
            "endpoint": meta.endpoint_description,
            "elm_version": meta.elm_version,
            "battery_voltage": meta.battery_voltage,
            "obd_protocol": meta.obd_protocol,
        },
        "bitmap_scan": bitmap_logs,
        "ta_compatibility": compat,
        "sampling_rate_benchmark": bench,
        "parameters": param_rows,
    }
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(payload, jf, indent=2, ensure_ascii=False)

    fieldnames = [
        "pid_hex", "command", "category", "sim_feature", "name_id", "name_en",
        "status", "value", "unit", "raw_bytes_hex", "ecus", "latency_ms", "notes",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(param_rows)

    return json_path, csv_path


# ==============================================================================
# CLI ENTRYPOINT
# ==============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pemindai Parameter OBD-II ELM327 Bluetooth & Pengukur Laju Cuplik (fs) untuk TA."
    )
    p.add_argument("--list", action="store_true", help="Tampilkan daftar COM port & perangkat Bluetooth ter-pair lalu keluar.")
    p.add_argument("--port", type=str, help="Nama Virtual COM Port Bluetooth ELM327 (contoh: COM4).")
    p.add_argument("--baud", type=int, default=None, help="Baudrate serial opsional (default: auto-detect 38400/115200/9600/57600).")
    p.add_argument("--bt-mac", type=str, help="Alamat MAC Bluetooth ELM327 untuk koneksi RFCOMM langsung (contoh: 00:1D:A5:68:98:8B).")
    p.add_argument("--bt-channel", type=int, default=None, help="Channel RFCOMM Bluetooth opsional (default: auto 1..5).")
    p.add_argument("--ble", nargs="?", const="AUTO", default=None, help="Gunakan Bluetooth Low Energy (BLE 4.0+), opsional nama/MAC.")
    p.add_argument("--tcp", type=str, default=None, help="Gunakan ELM327 WiFi TCP (contoh: 192.168.0.10:35000).")
    p.add_argument("--mock", action="store_true", help="Jalankan dengan simulator ECU ELM327 Bluetooth (tanpa mobil).")
    p.add_argument(
        "--benchmark-sec",
        type=float,
        default=6.0,
        help="Durasi pengukuran laju cuplik `fs` untuk 3 PID inti dalam detik (0 untuk melewati, default: 6.0).",
    )
    p.add_argument("--monitor", action="store_true", help="Lanjutkan ke tampilan live monitor 4 fitur inti setelah pemindaian selesai.")
    p.add_argument("--no-save", action="store_true", help="Jangan simpan berkas laporan JSON/CSV ke scan_results/.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.list:
        print("Daftar COM Port & Perangkat Bluetooth Ter-pair di Windows:")
        print_discovered_endpoints(discover_windows_endpoints())
        return

    transport = build_transport_from_args(args)
    session = ELM327Session(transport=transport, enable_headers=True)

    try:
        print(f"\n[*] Menghubungkan & menginisialisasi adaptor: {transport.description} ...")
        meta = session.initialize()
        print(f"[+] Terhubung! Adaptor: {meta.elm_version} | Protokol: {meta.obd_protocol} | Aki: {meta.battery_voltage}")

        print("[*] Memindai bitmap dukungan PID Mode 01 (00, 20, 40, ...) ...")
        supported_pids, pid_ecus, bitmap_logs = scan_supported_pids(session)

        print(f"[*] Membaca nilai aktual dari {len(supported_pids - set(BITMAP_PIDS))} PID terdeteksi (+ uji PID prioritas TA) ...")
        param_rows = read_all_supported_parameters(session, supported_pids, pid_ecus, probe_priority=True)

        compat = analyze_ta_compatibility(param_rows)

        bench: Dict[str, Any] = {}
        if args.benchmark_sec > 0 and compat["core_4_features_ready"]:
            cmds = compat["recommended_polling_commands"]
            print(f"[*] Mengukur laju cuplik aktual (fs) untuk {', '.join(cmds)} selama {args.benchmark_sec:.1f} detik ...")
            bench = benchmark_sampling_rate(session, cmds, duration_sec=args.benchmark_sec)

        print_report(meta, bitmap_logs, param_rows, compat, bench)

        if not args.no_save:
            json_path, csv_path = save_reports(meta, bitmap_logs, param_rows, compat, bench)
            print("\n======================================================================")
            print(" 6. BERKAS LAPORAN TERSIMPAN")
            print("======================================================================")
            print(f"  JSON Lengkap : {json_path}")
            print(f"  Tabel CSV    : {csv_path}")

        if args.monitor and compat["core_4_features_ready"]:
            fast_ok = bool(bench.get("fast_single_response_suffix", False))
            run_live_monitor(session, compat["recommended_polling_commands"], fast_suffix=fast_ok)

    except KeyboardInterrupt:
        print("\n\n[!] Proses dihentikan pengguna.")
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        session.close()


if __name__ == "__main__":
    main()
