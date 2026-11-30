"""
pid_catalog.py
Katalog Parameter OBD-II (SAE J1979 Mode 01) & Dekoder Respons ELM327.

Disusun khusus untuk kebutuhan Tugas Akhir klasifikasi gaya berkendara:
  - Memetakan PID standar Mode 01 (0x00 s/d 0xC0) beserta rumus dekode, satuan,
    dan jumlah byte data sesuai standar SAE J1979.
  - Mengelompokkan setiap PID berdasarkan relevansinya terhadap model
    CNN-BiLSTM + PReLU pada Proposal TA:
      * CORE       : Fitur inti wajib pada Tabel 3.1 Proposal TA
                     (0D Kecepatan, 0C RPM, 11 Posisi Throttle).
      * CORE_ALT   : Pengganti/alternatif yang lebih akurat sesuai Subbab 3.3.2
                     Proposal TA (49/4A/4B/5A Posisi Pedal Akselerator, dll.).
      * CANDIDATE  : Fitur kandidat tambahan jika didukung ECU mobil uji
                     (A4 Posisi Gigi Aktual, 04 Beban Mesin, 43 Beban Absolut,
                     61/62 Torsi Mesin, 10 MAF, dll.).
      * DIAGNOSTIC : Parameter telemetri/diagnostik mesin lainnya yang tetap
                     dipindai untuk dokumentasi kapabilitas ECU mobil uji.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class PIDSpec:
    pid: int
    name_id: str
    name_en: str
    unit: str
    data_bytes: int
    category: str          # 'BITMAP' | 'CORE' | 'CORE_ALT' | 'CANDIDATE' | 'DIAGNOSTIC'
    sim_feature: str       # Nama fitur padanan di simulator BeamNG ('' jika tidak ada)
    decoder: Callable[[List[int]], float | str]
    notes: str = ""

    @property
    def pid_hex(self) -> str:
        return f"{self.pid:02X}"

    @property
    def command(self) -> str:
        return f"01{self.pid:02X}"


def _u16(a: int, b: int) -> int:
    return (a << 8) | b


def _s16(a: int, b: int) -> int:
    val = (a << 8) | b
    return val - 0x10000 if val & 0x8000 else val


def _decode_fuel_sys(b: List[int]) -> str:
    codes = {
        0: "Off",
        1: "Open loop (suhu belum tercapai)",
        2: "Closed loop (sensor O2)",
        4: "Open loop (beban/deselerasi)",
        8: "Open loop (kegagalan sistem)",
        16: "Closed loop (fault sensor O2)",
    }
    return codes.get(b[0], f"Kode {b[0]}")


def _decode_obd_standard(b: List[int]) -> str:
    standards = {
        1: "OBD-II CARB",
        2: "OBD EPA",
        3: "OBD & OBD-II",
        4: "OBD-I",
        5: "Non-OBD",
        6: "EOBD (Eropa)",
        7: "EOBD & OBD-II",
        9: "EOBD, OBD & OBD-II",
        10: "JOBD (Jepang)",
        11: "JOBD & OBD-II",
        12: "JOBD & EOBD",
        13: "JOBD, EOBD & OBD-II",
    }
    return standards.get(b[0], f"Kode standar #{b[0]}")


def _decode_actual_gear(b: List[int]) -> float | str:
    """
    SAE J1979 PID 0xA4 — Transmission Actual Gear (4 byte: A, B, C, D).
    Byte A bit 0: dukungan status gigi aktual; bit 1: dukungan rasio gigi.
    Upper nibble dari byte B (B >> 4) menyimpan gigi aktual (0 = netral/parkir, 1..15 = gigi),
    dan (C*256 + D)/1000 menyimpan rasio gigi aktual.
    """
    if len(b) < 4:
        return round(b[0], 2)
    gear_num = (b[1] >> 4) & 0x0F
    ratio = _u16(b[2], b[3]) / 1000.0
    if gear_num > 0:
        return int(gear_num)
    if ratio > 0:
        return f"0 (rasio {ratio:.3f})"
    return 0


# ==============================================================================
# KATALOG PID MODE 01 (SAE J1979)
# ==============================================================================
MODE01_PIDS: Dict[int, PIDSpec] = {
    # --- Bitmap Dukungan PID ---
    0x00: PIDSpec(
        0x00, "Bitmap Dukungan PID [01-20]", "PIDs Supported [01-20]",
        "bitmask", 4, "BITMAP", "",
        lambda b: f"0x{b[0]:02X}{b[1]:02X}{b[2]:02X}{b[3]:02X}",
        "Wajib didukung semua kendaraan OBD-II"
    ),
    0x20: PIDSpec(
        0x20, "Bitmap Dukungan PID [21-40]", "PIDs Supported [21-40]",
        "bitmask", 4, "BITMAP", "",
        lambda b: f"0x{b[0]:02X}{b[1]:02X}{b[2]:02X}{b[3]:02X}",
    ),
    0x40: PIDSpec(
        0x40, "Bitmap Dukungan PID [41-60]", "PIDs Supported [41-60]",
        "bitmask", 4, "BITMAP", "",
        lambda b: f"0x{b[0]:02X}{b[1]:02X}{b[2]:02X}{b[3]:02X}",
    ),
    0x60: PIDSpec(
        0x60, "Bitmap Dukungan PID [61-80]", "PIDs Supported [61-80]",
        "bitmask", 4, "BITMAP", "",
        lambda b: f"0x{b[0]:02X}{b[1]:02X}{b[2]:02X}{b[3]:02X}",
    ),
    0x80: PIDSpec(
        0x80, "Bitmap Dukungan PID [81-A0]", "PIDs Supported [81-A0]",
        "bitmask", 4, "BITMAP", "",
        lambda b: f"0x{b[0]:02X}{b[1]:02X}{b[2]:02X}{b[3]:02X}",
    ),
    0xA0: PIDSpec(
        0xA0, "Bitmap Dukungan PID [A1-C0]", "PIDs Supported [A1-C0]",
        "bitmask", 4, "BITMAP", "",
        lambda b: f"0x{b[0]:02X}{b[1]:02X}{b[2]:02X}{b[3]:02X}",
    ),
    0xC0: PIDSpec(
        0xC0, "Bitmap Dukungan PID [C1-E0]", "PIDs Supported [C1-E0]",
        "bitmask", 4, "BITMAP", "",
        lambda b: f"0x{b[0]:02X}{b[1]:02X}{b[2]:02X}{b[3]:02X}",
    ),

    # --- FITUR INTI PROPOSAL TA (Tabel 3.1) ---
    0x0D: PIDSpec(
        0x0D, "Kecepatan Kendaraan", "Vehicle Speed",
        "km/h", 1, "CORE", "speed_kmh",
        lambda b: int(b[0]),
        "Fitur Inti #1 Proposal TA (resolusi 1 km/jam bulat; dipakai juga menghitung accel_ms2)"
    ),
    0x0C: PIDSpec(
        0x0C, "Putaran Mesin (RPM)", "Engine Speed (RPM)",
        "rpm", 2, "CORE", "rpm",
        lambda b: round(_u16(b[0], b[1]) / 4.0, 2),
        "Fitur Inti #2 Proposal TA (resolusi 0,25 RPM; pembeda terkuat di Percobaan 2 AUC=0,93)"
    ),
    0x11: PIDSpec(
        0x11, "Posisi Katup Throttle", "Throttle Position",
        "%", 1, "CORE", "throttle",
        lambda b: round(b[0] * 100.0 / 255.0, 2),
        "Fitur Inti #3 Proposal TA (bukaan katup throttle; diganti PID 49 bila mobil mendukung)"
    ),

    # --- ALTERNATIF PEDAL GAS / THROTTLE (Subbab 3.3.2 Proposal TA) ---
    0x49: PIDSpec(
        0x49, "Posisi Pedal Akselerator D", "Accelerator Pedal Position D",
        "%", 1, "CORE_ALT", "throttle",
        lambda b: round(b[0] * 100.0 / 255.0, 2),
        "Prioritas utama pengganti PID 11 sesuai Proposal Subbab 3.3.2 (kedalaman injakan pedal gas)"
    ),
    0x4A: PIDSpec(
        0x4A, "Posisi Pedal Akselerator E", "Accelerator Pedal Position E",
        "%", 1, "CORE_ALT", "throttle",
        lambda b: round(b[0] * 100.0 / 255.0, 2),
        "Sensor kedua posisi pedal akselerator (umum pada sistem drive-by-wire)"
    ),
    0x4B: PIDSpec(
        0x4B, "Posisi Pedal Akselerator F", "Accelerator Pedal Position F",
        "%", 1, "CORE_ALT", "throttle",
        lambda b: round(b[0] * 100.0 / 255.0, 2),
        "Sensor ketiga posisi pedal akselerator"
    ),
    0x5A: PIDSpec(
        0x5A, "Posisi Pedal Akselerator Relatif", "Relative Accelerator Pedal Position",
        "%", 1, "CORE_ALT", "throttle",
        lambda b: round(b[0] * 100.0 / 255.0, 2),
        "Kedalaman pedal gas terkalibrasi 0-100% (sangat setara dengan throttle OutGauge BeamNG!)"
    ),
    0x45: PIDSpec(
        0x45, "Posisi Throttle Relatif", "Relative Throttle Position",
        "%", 1, "CORE_ALT", "throttle",
        lambda b: round(b[0] * 100.0 / 255.0, 2),
        "Posisi katup throttle relatif terhadap titik idle"
    ),
    0x47: PIDSpec(
        0x47, "Posisi Throttle Absolut B", "Absolute Throttle Position B",
        "%", 1, "CORE_ALT", "throttle",
        lambda b: round(b[0] * 100.0 / 255.0, 2),
        "Sensor kedua katup throttle"
    ),
    0x4C: PIDSpec(
        0x4C, "Aktuator Throttle Terperintah", "Commanded Throttle Actuator",
        "%", 1, "CORE_ALT", "throttle",
        lambda b: round(b[0] * 100.0 / 255.0, 2),
        "Perintah bukaan throttle dari ECU"
    ),

    # --- KANDIDAT FITUR TAMBAHAN UNTUK KLASIFIKASI GAYA MENGEMUDI ---
    0xA4: PIDSpec(
        0xA4, "Posisi Gigi Transmisi Aktual", "Transmission Actual Gear",
        "gear", 4, "CANDIDATE", "gear",
        _decode_actual_gear,
        "Kandidat kuat fitur tambahan! Di Percobaan 2 Proposal TA, posisi gigi memiliki AUC=0,80"
    ),
    0x04: PIDSpec(
        0x04, "Beban Mesin Terhitung", "Calculated Engine Load",
        "%", 1, "CANDIDATE", "",
        lambda b: round(b[0] * 100.0 / 255.0, 2),
        "Dipakai pada riset Muhamad Fadzil dkk. & Rahayu (Tinjauan Pustaka Bab 2)"
    ),
    0x43: PIDSpec(
        0x43, "Beban Mesin Absolut", "Absolute Load Value",
        "%", 2, "CANDIDATE", "",
        lambda b: round(_u16(b[0], b[1]) * 100.0 / 255.0, 2),
        "Beban massa udara absolut mesin (bisa >100% pada mesin turbo)"
    ),
    0x10: PIDSpec(
        0x10, "Laju Aliran Udara (MAF)", "Mass Air Flow Rate",
        "g/s", 2, "CANDIDATE", "",
        lambda b: round(_u16(b[0], b[1]) / 100.0, 2),
        "Merespons cepat terhadap injakan gas mendadak"
    ),
    0x0B: PIDSpec(
        0x0B, "Tekanan Manifold Masuk (MAP)", "Intake Manifold Absolute Pressure",
        "kPa", 1, "CANDIDATE", "",
        lambda b: int(b[0]),
        "Naik tajam saat pedal gas diinjak penuh (WOT) dan turun saat engine braking"
    ),
    0x61: PIDSpec(
        0x61, "Permintaan Torsi Pengemudi", "Driver's Demand Engine - Percent Torque",
        "%", 1, "CANDIDATE", "",
        lambda b: int(b[0]) - 125,
        "Torsi mesin yang diminta pengemudi (-125% s/d +125%)"
    ),
    0x62: PIDSpec(
        0x62, "Torsi Mesin Aktual", "Actual Engine - Percent Torque",
        "%", 1, "CANDIDATE", "",
        lambda b: int(b[0]) - 125,
        "Torsi aktual yang dikeluarkan mesin (-125% s/d +125%)"
    ),
    0x63: PIDSpec(
        0x63, "Torsi Referensi Mesin", "Engine Reference Torque",
        "Nm", 2, "CANDIDATE", "",
        lambda b: int(_u16(b[0], b[1])),
        "Torsi referensi 100% dalam satuan Nm"
    ),
    0x5E: PIDSpec(
        0x5E, "Laju Konsumsi Bahan Bakar", "Engine Fuel Rate",
        "L/h", 2, "CANDIDATE", "",
        lambda b: round(_u16(b[0], b[1]) / 20.0, 2),
        "Konsumsi BBM sesaat"
    ),

    # --- PARAMETER DIAGNOSTIK STANDAR LAINNYA ---
    0x01: PIDSpec(
        0x01, "Status Monitor & Jumlah DTC", "Monitor Status Since DTCs Cleared",
        "status", 4, "DIAGNOSTIC", "",
        lambda b: f"MIL={'ON' if (b[0] & 0x80) else 'OFF'}, DTC={b[0] & 0x7F}",
    ),
    0x03: PIDSpec(
        0x03, "Status Sistem Bahan Bakar", "Fuel System Status",
        "status", 2, "DIAGNOSTIC", "",
        _decode_fuel_sys,
    ),
    0x05: PIDSpec(
        0x05, "Suhu Cairan Pendingin Mesin", "Engine Coolant Temperature",
        "°C", 1, "DIAGNOSTIC", "",
        lambda b: int(b[0]) - 40,
        "Dipakai pada riset Rahayu (2021) untuk pemantauan kondisi mesin"
    ),
    0x06: PIDSpec(
        0x06, "Short Term Fuel Trim — Bank 1", "Short Term Fuel Trim (Bank 1)",
        "%", 1, "DIAGNOSTIC", "",
        lambda b: round((b[0] - 128) * 100.0 / 128.0, 2),
    ),
    0x07: PIDSpec(
        0x07, "Long Term Fuel Trim — Bank 1", "Long Term Fuel Trim (Bank 1)",
        "%", 1, "DIAGNOSTIC", "",
        lambda b: round((b[0] - 128) * 100.0 / 128.0, 2),
    ),
    0x0A: PIDSpec(
        0x0A, "Tekanan Bahan Bakar", "Fuel Pressure",
        "kPa", 1, "DIAGNOSTIC", "",
        lambda b: int(b[0]) * 3,
    ),
    0x0E: PIDSpec(
        0x0E, "Sudut Pengapian (Timing Advance)", "Timing Advance",
        "° BTDC", 1, "DIAGNOSTIC", "",
        lambda b: round(b[0] / 2.0 - 64.0, 2),
    ),
    0x0F: PIDSpec(
        0x0F, "Suhu Udara Masuk (IAT)", "Intake Air Temperature",
        "°C", 1, "DIAGNOSTIC", "",
        lambda b: int(b[0]) - 40,
    ),
    0x1C: PIDSpec(
        0x1C, "Standar OBD Kendaraan", "OBD Standards This Vehicle Conforms To",
        "standar", 1, "DIAGNOSTIC", "",
        _decode_obd_standard,
    ),
    0x1F: PIDSpec(
        0x1F, "Waktu Sejak Mesin Menyala", "Run Time Since Engine Start",
        "s", 2, "DIAGNOSTIC", "",
        lambda b: int(_u16(b[0], b[1])),
    ),
    0x21: PIDSpec(
        0x21, "Jarak Tempuh dengan MIL Menyala", "Distance Traveled with MIL On",
        "km", 2, "DIAGNOSTIC", "",
        lambda b: int(_u16(b[0], b[1])),
    ),
    0x2F: PIDSpec(
        0x2F, "Level Tangki Bahan Bakar", "Fuel Tank Level Input",
        "%", 1, "DIAGNOSTIC", "",
        lambda b: round(b[0] * 100.0 / 255.0, 2),
    ),
    0x31: PIDSpec(
        0x31, "Jarak Sejak DTC Dihapus", "Distance Traveled Since Codes Cleared",
        "km", 2, "DIAGNOSTIC", "",
        lambda b: int(_u16(b[0], b[1])),
    ),
    0x33: PIDSpec(
        0x33, "Tekanan Barometrik Absolut", "Absolute Barometric Pressure",
        "kPa", 1, "DIAGNOSTIC", "",
        lambda b: int(b[0]),
    ),
    0x3C: PIDSpec(
        0x3C, "Suhu Katalis B1S1", "Catalyst Temperature: Bank 1, Sensor 1",
        "°C", 2, "DIAGNOSTIC", "",
        lambda b: round(_u16(b[0], b[1]) / 10.0 - 40.0, 1),
    ),
    0x42: PIDSpec(
        0x42, "Tegangan Modul Kontrol (ECU)", "Control Module Voltage",
        "V", 2, "DIAGNOSTIC", "",
        lambda b: round(_u16(b[0], b[1]) / 1000.0, 3),
    ),
    0x44: PIDSpec(
        0x44, "Rasio Ekuivalensi Bahan Bakar-Udara", "Commanded Air-Fuel Equivalence Ratio",
        "lambda", 2, "DIAGNOSTIC", "",
        lambda b: round(_u16(b[0], b[1]) * 2.0 / 65536.0, 4),
    ),
    0x46: PIDSpec(
        0x46, "Suhu Udara Luar (Ambient)", "Ambient Air Temperature",
        "°C", 1, "DIAGNOSTIC", "",
        lambda b: int(b[0]) - 40,
    ),
    0x51: PIDSpec(
        0x51, "Jenis Bahan Bakar", "Fuel Type",
        "tipe", 1, "DIAGNOSTIC", "",
        lambda b: {1: "Bensin (Gasoline)", 4: "Diesel", 8: "Listrik", 17: "Hybrid Bensin"}.get(
            b[0], f"Kode #{b[0]}"
        ),
    ),
    0x5C: PIDSpec(
        0x5C, "Suhu Oli Mesin", "Engine Oil Temperature",
        "°C", 1, "DIAGNOSTIC", "",
        lambda b: int(b[0]) - 40,
    ),
    0x67: PIDSpec(
        0x67, "Sensor Suhu Pendingin Mesin (2 Sensor)", "Engine Coolant Temperature Sensor",
        "°C", 3, "DIAGNOSTIC", "",
        lambda b: int(b[1]) - 40 if len(b) >= 2 else int(b[0]) - 40,
    ),
    0xA6: PIDSpec(
        0xA6, "Odometer", "Odometer",
        "km", 4, "DIAGNOSTIC", "",
        lambda b: round(((b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3]) / 10.0, 1),
    ),
}


def get_pid_spec(pid: int) -> PIDSpec:
    """Ambil spesifikasi PID dari katalog, atau buat entri generik jika belum terdaftar."""
    if pid in MODE01_PIDS:
        return MODE01_PIDS[pid]
    return PIDSpec(
        pid=pid,
        name_id=f"PID Standar/Vendor 0x{pid:02X}",
        name_en=f"Standard/OEM PID 0x{pid:02X}",
        unit="raw_hex",
        data_bytes=0,
        category="DIAGNOSTIC",
        sim_feature="",
        decoder=lambda b: " ".join(f"{x:02X}" for x in b),
        notes="Terdeteksi pada ECU; lihat SAE J1979 untuk formula spesifik",
    )


# ==============================================================================
# PARSER RESPONS HEX ELM327 & BITMAP DUKUNGAN PID
# ==============================================================================
_ERROR_TOKENS = (
    "NO DATA",
    "UNABLE TO CONNECT",
    "CAN ERROR",
    "BUS INIT: ...ERROR",
    "BUS ERROR",
    "FB ERROR",
    "DATA ERROR",
    "BUFFER FULL",
    "ACT ALERT",
    "LV RESET",
    "STOPPED",
    "?",
)


def is_error_response(raw: str) -> bool:
    up = raw.upper().strip()
    if not up:
        return True
    return any(tok in up for tok in _ERROR_TOKENS)


def parse_mode01_frames(raw_response: str, expected_pid: int) -> List[Tuple[str, List[int]]]:
    """
    Ekstrak payload data byte dari balasan Mode 01 ELM327.

    Mendukung:
      - Balasan tanpa header & tanpa spasi (`410C1A90`)
      - Balasan dengan spasi (`41 0C 1A 90`)
      - Balasan dengan header CAN 11-bit (`7E8 04 41 0C 1A 90`) atau 29-bit
      - Balasan multi-ECU (mis. `7E8` Engine ECU dan `7E9` Transmission ECU)
      - Abaikan baris status seperti `SEARCHING...` atau echo `010C`

    Return:
      List[(ecu_id, [byte_A, byte_B, ...])]
    """
    frames: List[Tuple[str, List[int]]] = []
    if not raw_response:
        return frames

    target_marker = f"41{expected_pid:02X}"
    lines = [ln.strip() for ln in raw_response.replace("\r", "\n").split("\n") if ln.strip()]

    for idx, line in enumerate(lines):
        up = line.upper().replace(">", "").strip()
        if not up or "SEARCHING" in up or "BUS INIT" in up:
            continue
        if any(err in up for err in _ERROR_TOKENS):
            continue
        # Abaikan baris nomor frame ISO-TP lanjutan jika ada `0:` / `1:`
        if len(up) >= 2 and up[1] == ":" and up[0].isdigit():
            up = up[2:].strip()

        compact = "".join(ch for ch in up if not ch.isspace())
        if not compact or any(ch not in "0123456789ABCDEF" for ch in compact):
            continue

        # Deteksi posisi "41XX" pada deretan hex
        # - Tanpa header: langsung diawali "41XX..."
        # - Header CAN 11-bit (mis. 7E8 04 41 0C ... -> 3 hex char ECU + 2 hex char PCI = index 5)
        # - Header CAN 29-bit (mis. 18DAF110 04 41 0C ... -> 8 hex char ECU + 2 hex char PCI = index 10)
        ecu_id = f"ECU_{idx + 1}"
        payload_hex: Optional[str] = None

        if compact.startswith(target_marker):
            payload_hex = compact[4:]
        elif len(compact) >= 9 and compact[5:9] == target_marker:
            ecu_id = compact[:3]
            pci_len = int(compact[3:5], 16)
            # pci_len mencakup byte mode (0x41) + PID (1 byte) + data bytes
            data_hex_len = max(0, (pci_len - 2) * 2)
            payload_hex = compact[9:9 + data_hex_len] if data_hex_len else compact[9:]
        elif len(compact) >= 14 and compact[10:14] == target_marker:
            ecu_id = compact[:8]
            pci_len = int(compact[8:10], 16)
            data_hex_len = max(0, (pci_len - 2) * 2)
            payload_hex = compact[14:14 + data_hex_len] if data_hex_len else compact[14:]
        else:
            # Fallback pencarian posisi genap jika header non-CAN (ISO 9141 / KWP2000: 3 byte header = 6 hex)
            if len(compact) >= 10 and compact[6:10] == target_marker:
                ecu_id = compact[:6]
                payload_hex = compact[10:]

        if payload_hex is None or len(payload_hex) < 2:
            continue

        # Pastikan genap
        if len(payload_hex) % 2 == 1:
            payload_hex = payload_hex[:-1]

        data_bytes = [int(payload_hex[i:i + 2], 16) for i in range(0, len(payload_hex), 2)]
        spec = MODE01_PIDS.get(expected_pid)
        if spec and spec.data_bytes > 0 and len(data_bytes) >= spec.data_bytes:
            data_bytes = data_bytes[:spec.data_bytes]

        frames.append((ecu_id, data_bytes))

    return frames


def decode_supported_bitmap(base_pid: int, four_bytes: List[int]) -> List[int]:
    """
    Dekode 4 byte (32 bit) respons PID 00/20/40/60/80/A0/C0 menjadi daftar nomor PID.
    Bit paling kiri (MSB byte A) = base_pid + 1, bit paling kanan (LSB byte D) = base_pid + 32.
    """
    if len(four_bytes) < 4:
        return []
    mask = (four_bytes[0] << 24) | (four_bytes[1] << 16) | (four_bytes[2] << 8) | four_bytes[3]
    supported: List[int] = []
    for bit_pos in range(32):
        if mask & (1 << (31 - bit_pos)):
            supported.append(base_pid + bit_pos + 1)
    return supported


def decode_pid_value(pid: int, data_bytes: List[int]) -> Tuple[float | str, str]:
    """
    Kembalikan `(nilai_terdekode, satuan)` untuk nomor PID dan byte data yang diberikan.
    """
    spec = get_pid_spec(pid)
    if spec.data_bytes > 0 and len(data_bytes) < spec.data_bytes:
        raw_str = " ".join(f"{x:02X}" for x in data_bytes)
        return f"DATA KURANG ({raw_str})", spec.unit
    try:
        val = spec.decoder(data_bytes)
    except Exception as exc:  # pragma: no cover
        raw_str = " ".join(f"{x:02X}" for x in data_bytes)
        return f"GAGAL DEKODE ({raw_str}: {exc})", spec.unit
    return val, spec.unit
