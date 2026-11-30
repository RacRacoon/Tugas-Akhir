"""
elm327_bluetooth.py
Modul Koneksi & Komunikasi Adaptor OBD-II ELM327 melalui Bluetooth (Windows/Linux).

Mendukung 4 metode koneksi tanpa wajib menginstal pustaka tambahan di luar venv_ai:
  1. Bluetooth Virtual COM Port (`COM3`, `COM4`, dst.)
     -> Otomatis memakai `pyserial` bila terpasang, atau fallback langsung ke
        Win32 Serial API (`ctypes` kernel32) bawaan Windows.
  2. Direct Bluetooth Classic RFCOMM Socket (`AA:BB:CC:DD:EE:FF`)
     -> Memakai `socket.AF_BLUETOOTH` (`BTPROTO_RFCOMM`) bawaan Python 3.11+
        sehingga dapat terhubung langsung ke MAC Address ELM327 yang sudah
        di-pair di Windows tanpa harus mencari nomor Outgoing COM Port.
  3. Bluetooth Low Energy / BLE 4.0+ (`--ble`)
     -> Opsional untuk adaptor ELM327 BLE modern (Vgate iCar Pro BLE, Viecar, dll.)
        apabila paket `bleak` dipasang.
  4. WiFi TCP (`192.168.0.10:35000`) & Mode Simulasi ECU (`--mock`)
     -> Cadangan untuk ELM327 WiFi sesuai naskah awal Proposal TA serta simulasi
        pengujian kode secara offline sebelum dicolok ke mobil asli.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import math
import os
import random
import re
import socket
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


COMMON_BAUDRATES = (38400, 115200, 9600, 57600)
OBD_BT_KEYWORDS = (
    "OBD", "ELM", "V-LINK", "VLINK", "VGATE", "ICAR",
    "KONNWEI", "VIECAR", "CARISTA", "BAFX", "CHX", "CBT",
)


@dataclass
class DiscoveredEndpoint:
    kind: str          # 'serial' | 'bt_rfcomm'
    address: str       # 'COM4' atau 'AA:BB:CC:DD:EE:FF'
    description: str
    is_likely_obd: bool = False


# ==============================================================================
# AUTO-DISCOVERY PORT SERIAL BLUETOOTH & PERANGKAT BLUETOOTH DI WINDOWS
# ==============================================================================
def discover_windows_endpoints() -> List[DiscoveredEndpoint]:
    """
    Cari seluruh COM port aktif dan perangkat Bluetooth yang sudah di-pair di Windows
    menggunakan Windows Registry (instan, tanpa dependensi eksternal).
    """
    endpoints: List[DiscoveredEndpoint] = []
    if os.name != "nt":
        return endpoints

    import winreg

    # 1. Baca semua COM port aktif dari HARDWARE\DEVICEMAP\SERIALCOMM
    com_map: Dict[str, str] = {}
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
            idx = 0
            while True:
                try:
                    dev_name, com_port, _ = winreg.EnumValue(key, idx)
                    com_map[str(com_port)] = str(dev_name)
                    idx += 1
                except OSError:
                    break
    except OSError:
        pass

    for com_port in sorted(com_map.keys(), key=lambda p: int(re.sub(r"\D", "", p) or "999")):
        raw_dev = com_map[com_port]
        is_bt = ("BthModem" in raw_dev) or ("BTHENUM" in raw_dev.upper())
        desc = "Bluetooth SPP Virtual COM Port" if is_bt else f"Serial Port ({raw_dev})"
        endpoints.append(
            DiscoveredEndpoint(
                kind="serial",
                address=com_port,
                description=desc,
                is_likely_obd=is_bt,
            )
        )

    # 2. Baca perangkat Bluetooth yang pernah di-pair dari Registry BTHPORT
    try:
        bt_root = r"SYSTEM\CurrentControlSet\Services\BTHPORT\Parameters\Devices"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, bt_root) as root_key:
            idx = 0
            while True:
                try:
                    sub_name = winreg.EnumKey(root_key, idx)
                    idx += 1
                except OSError:
                    break

                if len(sub_name) != 12 or any(c not in "0123456789abcdefABCDEF" for c in sub_name):
                    continue

                mac = ":".join(sub_name[i:i + 2].upper() for i in range(0, 12, 2))
                friendly = "Perangkat Bluetooth"
                try:
                    with winreg.OpenKey(root_key, sub_name) as dev_key:
                        raw_name, _ = winreg.QueryValueEx(dev_key, "Name")
                        if isinstance(raw_name, (bytes, bytearray)):
                            decoded = raw_name.rstrip(b"\x00").decode("utf-8", errors="ignore").strip()
                            if decoded:
                                friendly = decoded
                        elif isinstance(raw_name, str) and raw_name.strip():
                            friendly = raw_name.strip()
                except OSError:
                    pass

                up_name = friendly.upper()
                likely = any(kw in up_name for kw in OBD_BT_KEYWORDS)
                endpoints.append(
                    DiscoveredEndpoint(
                        kind="bt_rfcomm",
                        address=mac,
                        description=f"Bluetooth Paired: {friendly}",
                        is_likely_obd=likely,
                    )
                )
    except OSError:
        pass

    return endpoints


# ==============================================================================
# ANTARMUKA TRANSPOR DASAR
# ==============================================================================
class BaseELMTransport:
    description: str = "BaseTransport"

    def connect(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def write_and_read_until_prompt(self, command: str, timeout_s: float = 2.5) -> str:
        raise NotImplementedError


# ==============================================================================
# 1A. TRANSPOR SERIAL PORT (PYSERIAL ATAU FALLBACK WIN32 API BAWAAN WINDOWS)
# ==============================================================================
class _Win32RawSerial:
    """Wrapper minimal Win32 Serial (`kernel32.dll`) agar tidak wajib `pip install pyserial`."""

    GENERIC_READ = 0x80000000
    GENERIC_WRITE = 0x40000000
    OPEN_EXISTING = 3
    INVALID_HANDLE_VALUE = wintypes.HANDLE(-1).value
    PURGE_RXCLEAR = 0x0008
    PURGE_TXCLEAR = 0x0004

    class DCB(ctypes.Structure):
        _fields_ = [
            ("DCBlength", wintypes.DWORD),
            ("BaudRate", wintypes.DWORD),
            ("fFlags", wintypes.DWORD),
            ("wReserved", wintypes.WORD),
            ("XonLim", wintypes.WORD),
            ("XoffLim", wintypes.WORD),
            ("ByteSize", ctypes.c_ubyte),
            ("Parity", ctypes.c_ubyte),
            ("StopBits", ctypes.c_ubyte),
            ("XonChar", ctypes.c_char),
            ("XoffChar", ctypes.c_char),
            ("ErrorChar", ctypes.c_char),
            ("EofChar", ctypes.c_char),
            ("EvtChar", ctypes.c_char),
            ("wReserved1", wintypes.WORD),
        ]

    class COMMTIMEOUTS(ctypes.Structure):
        _fields_ = [
            ("ReadIntervalTimeout", wintypes.DWORD),
            ("ReadTotalTimeoutMultiplier", wintypes.DWORD),
            ("ReadTotalTimeoutConstant", wintypes.DWORD),
            ("WriteTotalTimeoutMultiplier", wintypes.DWORD),
            ("WriteTotalTimeoutConstant", wintypes.DWORD),
        ]

    def __init__(self, port: str, baudrate: int) -> None:
        self.port = port
        self.baudrate = baudrate
        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._handle = None
        self._open()

    def _open(self) -> None:
        device_path = rf"\\.\{self.port}"
        CreateFileW = self._k32.CreateFileW
        CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
            wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        CreateFileW.restype = wintypes.HANDLE

        h = CreateFileW(
            device_path,
            self.GENERIC_READ | self.GENERIC_WRITE,
            0, None, self.OPEN_EXISTING, 0, None,
        )
        if h == self.INVALID_HANDLE_VALUE or h is None:
            err = ctypes.get_last_error()
            raise OSError(f"Gagal membuka port {self.port} (WinError {err}). Pastikan ELM327 menyala & tidak dipakai aplikasi lain.")

        self._handle = h
        dcb = self.DCB()
        dcb.DCBlength = ctypes.sizeof(self.DCB)
        if not self._k32.GetCommState(self._handle, ctypes.byref(dcb)):
            self.close()
            raise OSError(f"GetCommState gagal pada {self.port}")

        dcb.BaudRate = self.baudrate
        dcb.ByteSize = 8
        dcb.Parity = 0     # NOPARITY
        dcb.StopBits = 0   # ONESTOPBIT
        dcb.fFlags = 0x0001  # fBinary = True
        if not self._k32.SetCommState(self._handle, ctypes.byref(dcb)):
            self.close()
            raise OSError(f"SetCommState({self.baudrate}) gagal pada {self.port}")

        timeouts = self.COMMTIMEOUTS(
            ReadIntervalTimeout=20,
            ReadTotalTimeoutMultiplier=0,
            ReadTotalTimeoutConstant=30,
            WriteTotalTimeoutMultiplier=10,
            WriteTotalTimeoutConstant=500,
        )
        self._k32.SetCommTimeouts(self._handle, ctypes.byref(timeouts))
        self.reset_buffers()

    def reset_buffers(self) -> None:
        if self._handle is not None:
            self._k32.PurgeComm(self._handle, self.PURGE_RXCLEAR | self.PURGE_TXCLEAR)

    def write(self, data: bytes) -> None:
        written = wintypes.DWORD(0)
        ok = self._k32.WriteFile(self._handle, data, len(data), ctypes.byref(written), None)
        if not ok:
            err = ctypes.get_last_error()
            raise OSError(f"Gagal menulis ke {self.port} (WinError {err})")

    def read_chunk(self, max_bytes: int = 256) -> bytes:
        buf = ctypes.create_string_buffer(max_bytes)
        read_n = wintypes.DWORD(0)
        ok = self._k32.ReadFile(self._handle, buf, max_bytes, ctypes.byref(read_n), None)
        if not ok:
            return b""
        return buf.raw[:read_n.value]

    def close(self) -> None:
        if self._handle is not None:
            self._k32.CloseHandle(self._handle)
            self._handle = None


class SerialBluetoothTransport(BaseELMTransport):
    """Koneksi ELM327 Bluetooth Classic via Virtual Serial COM Port (mis. COM4)."""

    def __init__(self, port: str, baudrate: Optional[int] = None) -> None:
        self.port = port.strip()
        self.requested_baudrate = baudrate
        self.active_baudrate: Optional[int] = None
        self._pyserial_obj = None
        self._win32_obj: Optional[_Win32RawSerial] = None
        self.description = f"Bluetooth Serial ({self.port})"

    def _open_single_baud(self, baud: int) -> None:
        self.close()
        try:
            import serial  # type: ignore
            self._pyserial_obj = serial.Serial(
                port=self.port,
                baudrate=baud,
                timeout=0.05,
                write_timeout=1.0,
            )
        except ImportError:
            if os.name != "nt":
                raise RuntimeError("Paket `pyserial` diperlukan di Linux/macOS (`pip install pyserial`).")
            self._win32_obj = _Win32RawSerial(self.port, baud)
        self.active_baudrate = baud
        self.description = f"Bluetooth Serial ({self.port} @ {baud} bps)"

    def connect(self) -> None:
        candidates = [self.requested_baudrate] if self.requested_baudrate else list(COMMON_BAUDRATES)
        last_err: Optional[Exception] = None

        for baud in candidates:
            try:
                self._open_single_baud(baud)
                # Kirim perintah ringan untuk memastikan baudrate cocok dengan chip ELM327
                resp = self.write_and_read_until_prompt("ATI", timeout_s=1.8)
                if ">" in resp or "ELM" in resp.upper() or "OBD" in resp.upper() or "OK" in resp.upper():
                    return
                # Coba ATZ jika adaptor baru bangun tidur
                resp_z = self.write_and_read_until_prompt("ATZ", timeout_s=2.2)
                if "ELM" in resp_z.upper() or "OBD" in resp_z.upper() or len(resp_z.strip()) > 0:
                    return
            except Exception as exc:
                last_err = exc
                self.close()

        if last_err:
            raise ConnectionError(f"Tidak dapat terhubung ke {self.port}: {last_err}") from last_err
        raise ConnectionError(
            f"Port {self.port} terbuka tetapi adaptor ELM327 tidak merespons pada baudrate {candidates}. "
            "Pastikan Anda memilih COM port 'Outgoing' (bukan 'Incoming') di pengaturan Bluetooth Windows."
        )

    def write_and_read_until_prompt(self, command: str, timeout_s: float = 2.5) -> str:
        payload = (command.strip() + "\r").encode("ascii", errors="ignore")
        buf = bytearray()

        if self._pyserial_obj is not None:
            self._pyserial_obj.reset_input_buffer()
            self._pyserial_obj.write(payload)
            self._pyserial_obj.flush()
            deadline = time.perf_counter() + timeout_s
            while time.perf_counter() < deadline:
                waiting = self._pyserial_obj.in_waiting
                chunk = self._pyserial_obj.read(waiting if waiting > 0 else 64)
                if chunk:
                    buf.extend(chunk)
                    if b">" in buf:
                        break
        elif self._win32_obj is not None:
            self._win32_obj.reset_buffers()
            self._win32_obj.write(payload)
            deadline = time.perf_counter() + timeout_s
            while time.perf_counter() < deadline:
                chunk = self._win32_obj.read_chunk(128)
                if chunk:
                    buf.extend(chunk)
                    if b">" in buf:
                        break
        else:
            raise RuntimeError("Port serial belum dibuka.")

        return buf.decode("ascii", errors="ignore")

    def close(self) -> None:
        if self._pyserial_obj is not None:
            try:
                self._pyserial_obj.close()
            except Exception:
                pass
            self._pyserial_obj = None
        if self._win32_obj is not None:
            try:
                self._win32_obj.close()
            except Exception:
                pass
            self._win32_obj = None


# ==============================================================================
# 2. TRANSPOR BLUETOOTH CLASSIC RFCOMM LANGSUNG VIA MAC ADDRESS
# ==============================================================================
class BluetoothRFCOMMTransport(BaseELMTransport):
    """
    Koneksi langsung ke MAC Address ELM327 Bluetooth Classic menggunakan
    `socket.AF_BLUETOOTH` (`BTPROTO_RFCOMM`) bawaan Python 3.11+.
    """

    def __init__(self, mac_address: str, channel: Optional[int] = None) -> None:
        self.mac_address = mac_address.strip().upper().replace("-", ":")
        self.requested_channel = channel
        self.active_channel: Optional[int] = None
        self._sock: Optional[socket.socket] = None
        self.description = f"Bluetooth RFCOMM ({self.mac_address})"

    def connect(self) -> None:
        if not hasattr(socket, "AF_BLUETOOTH") or not hasattr(socket, "BTPROTO_RFCOMM"):
            raise RuntimeError("Python di sistem ini tidak mendukung socket AF_BLUETOOTH RFCOMM.")

        channels = [self.requested_channel] if self.requested_channel else [1, 2, 3, 4, 5]
        last_err: Optional[Exception] = None

        for ch in channels:
            sock = socket.socket(socket.AF_BLUETOOTH, socket.SOCK_STREAM, socket.BTPROTO_RFCOMM)
            sock.settimeout(4.0)
            try:
                sock.connect((self.mac_address, ch))
                self._sock = sock
                self.active_channel = ch
                self.description = f"Bluetooth RFCOMM ({self.mac_address}, ch={ch})"
                return
            except OSError as exc:
                last_err = exc
                try:
                    sock.close()
                except OSError:
                    pass

        raise ConnectionError(
            f"Gagal membuka koneksi Bluetooth RFCOMM ke {self.mac_address} (channel {channels}): {last_err}. "
            "Pastikan ELM327 dicolok ke port OBD-II mobil, kontak mobil posisi ON, dan sudah di-Pair di Windows."
        )

    def _drain_pending(self) -> None:
        if self._sock is None:
            return
        self._sock.setblocking(False)
        try:
            while True:
                data = self._sock.recv(256)
                if not data:
                    break
        except (BlockingIOError, OSError):
            pass
        finally:
            self._sock.setblocking(True)

    def write_and_read_until_prompt(self, command: str, timeout_s: float = 2.5) -> str:
        if self._sock is None:
            raise RuntimeError("Socket Bluetooth RFCOMM belum terhubung.")
        self._drain_pending()

        payload = (command.strip() + "\r").encode("ascii", errors="ignore")
        self._sock.settimeout(timeout_s)
        self._sock.sendall(payload)

        buf = bytearray()
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            rem = max(0.05, deadline - time.perf_counter())
            self._sock.settimeout(rem)
            try:
                chunk = self._sock.recv(256)
                if not chunk:
                    break
                buf.extend(chunk)
                if b">" in buf:
                    break
            except socket.timeout:
                break

        return buf.decode("ascii", errors="ignore")

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


# ==============================================================================
# 3. TRANSPOR BLUETOOTH LOW ENERGY (BLE 4.0+) OPSIONAL VIA BLEAK
# ==============================================================================
class BLEELM327Transport(BaseELMTransport):
    """
    Transpor untuk adaptor ELM327 Bluetooth Low Energy (BLE 4.0/5.0) seperti
    Vgate iCar Pro BLE, OBDCheck BLE, Viecar BLE. Membutuhkan paket `bleak`.
    """

    # Pasangan UUID umum pada adaptor ELM327 BLE (Notify UUID, Write UUID)
    KNOWN_BLE_CHARS = (
        ("0000fff1-0000-1000-8000-00805f9b34fb", "0000fff2-0000-1000-8000-00805f9b34fb"),
        ("0000ffe1-0000-1000-8000-00805f9b34fb", "0000ffe1-0000-1000-8000-00805f9b34fb"),
        ("bef8d6c9-9c21-4c9e-b632-bd58c1009f9f", "bef8d6c9-9c21-4c9e-b632-bd58c1009f9f"),
        ("6e400003-b5a3-f393-e0a9-e50e24dcca9e", "6e400002-b5a3-f393-e0a9-e50e24dcca9e"),
    )

    def __init__(self, address_or_name: Optional[str] = None) -> None:
        self.target = address_or_name
        self._loop = None
        self._client = None
        self._rx_buf = bytearray()
        self._write_uuid: Optional[str] = None
        self._notify_uuid: Optional[str] = None
        self.description = f"Bluetooth BLE ({address_or_name or 'Auto-Scan'})"

    def connect(self) -> None:
        import asyncio
        try:
            from bleak import BleakClient, BleakScanner  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Adaptor BLE membutuhkan pustaka `bleak`. Pasang dengan:\n"
                "  venv_ai\\Scripts\\pip install bleak"
            ) from exc

        self._loop = asyncio.new_event_loop()

        async def _connect_async():
            device = None
            devices = await BleakScanner.discover(timeout=5.0)
            for d in devices:
                name = (d.name or "").upper()
                if self.target:
                    if d.address.upper() == self.target.upper() or self.target.upper() in name:
                        device = d
                        break
                elif any(kw in name for kw in OBD_BT_KEYWORDS):
                    device = d
                    break

            if device is None:
                found_names = [f"{d.name or 'Unknown'} ({d.address})" for d in devices if d.name]
                raise ConnectionError(
                    f"Tidak menemukan adaptor ELM327 BLE di sekitar. Perangkat BLE terdeteksi: {found_names}"
                )

            client = BleakClient(device)
            await client.connect()
            self._client = client
            self.description = f"Bluetooth BLE ({device.name} / {device.address})"

            # Cari karakteristik Notify & Write
            all_chars = {c.uuid.lower(): c for s in client.services for c in s.characteristics}
            for n_uuid, w_uuid in self.KNOWN_BLE_CHARS:
                if n_uuid in all_chars and w_uuid in all_chars:
                    self._notify_uuid = n_uuid
                    self._write_uuid = w_uuid
                    break

            if not self._notify_uuid or not self._write_uuid:
                for uuid_str, ch in all_chars.items():
                    if "notify" in ch.properties and not self._notify_uuid:
                        self._notify_uuid = uuid_str
                    if ("write" in ch.properties or "write-without-response" in ch.properties) and not self._write_uuid:
                        self._write_uuid = uuid_str

            if not self._notify_uuid or not self._write_uuid:
                raise ConnectionError("Karakteristik GATT UART tidak ditemukan pada perangkat BLE ini.")

            def _on_notify(_sender, data: bytearray):
                self._rx_buf.extend(data)

            await client.start_notify(self._notify_uuid, _on_notify)

        self._loop.run_until_complete(_connect_async())

    def write_and_read_until_prompt(self, command: str, timeout_s: float = 2.5) -> str:
        import asyncio

        if self._loop is None or self._client is None or self._write_uuid is None:
            raise RuntimeError("Koneksi BLE belum terbuka.")

        async def _exchange():
            self._rx_buf.clear()
            payload = (command.strip() + "\r").encode("ascii", errors="ignore")
            await self._client.write_gatt_char(self._write_uuid, payload, response=False)
            deadline = time.perf_counter() + timeout_s
            while time.perf_counter() < deadline:
                if b">" in self._rx_buf:
                    break
                await asyncio.sleep(0.01)
            return bytes(self._rx_buf).decode("ascii", errors="ignore")

        return self._loop.run_until_complete(_exchange())

    def close(self) -> None:
        if self._loop is not None and self._client is not None:
            try:
                self._loop.run_until_complete(self._client.disconnect())
            except Exception:
                pass
            try:
                self._loop.close()
            except Exception:
                pass
        self._client = None
        self._loop = None


# ==============================================================================
# 4. TRANSPOR WIFI TCP & SIMULATOR ECU (MOCK)
# ==============================================================================
class TCPWiFiTransport(BaseELMTransport):
    """Koneksi ELM327 WiFi melalui TCP (default 192.168.0.10:35000 sesuai Proposal TA)."""

    def __init__(self, host: str = "192.168.0.10", port: int = 35000) -> None:
        self.host = host
        self.port = port
        self._sock: Optional[socket.socket] = None
        self.description = f"ELM327 WiFi TCP ({host}:{port})"

    def connect(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(3.5)
        sock.connect((self.host, self.port))
        self._sock = sock

    def write_and_read_until_prompt(self, command: str, timeout_s: float = 2.5) -> str:
        if self._sock is None:
            raise RuntimeError("Socket TCP belum terhubung.")
        self._sock.setblocking(False)
        try:
            while self._sock.recv(256):
                pass
        except (BlockingIOError, OSError):
            pass
        finally:
            self._sock.setblocking(True)

        self._sock.settimeout(timeout_s)
        self._sock.sendall((command.strip() + "\r").encode("ascii"))
        buf = bytearray()
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            self._sock.settimeout(max(0.05, deadline - time.perf_counter()))
            try:
                chunk = self._sock.recv(256)
                if not chunk:
                    break
                buf.extend(chunk)
                if b">" in buf:
                    break
            except socket.timeout:
                break
        return buf.decode("ascii", errors="ignore")

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None


class MockELM327Transport(BaseELMTransport):
    """
    Simulator ECU mobil penumpang (CAN 11-bit 500 kbps: 7E8 Engine ECU + 7E9 TCM)
    dengan latensi Bluetooth realistis (~38-52 ms per permintaan PID) untuk menguji
    seluruh alur pemindaian PID & benchmark laju cuplik secara offline.
    """

    def __init__(self) -> None:
        self.headers_on = False
        self.spaces_on = True
        self._t0 = time.perf_counter()
        self.description = "Simulasi ELM327 Bluetooth v1.5 (Virtual Mobil Penumpang CAN 11/500)"

        # Daftar PID yang didukung mobil virtual ini (mencakup fitur inti, PID 49 pedal gas, PID A4 gigi, dll.)
        self._supported_engine = {
            0x01, 0x03, 0x04, 0x05, 0x06, 0x07, 0x0B, 0x0C, 0x0D, 0x0E, 0x0F,
            0x10, 0x11, 0x1C, 0x1F, 0x20,
            0x21, 0x2F, 0x31, 0x33, 0x3C, 0x40,
            0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x49, 0x4A, 0x4C, 0x51, 0x5A, 0x60,
            0x61, 0x62, 0x80, 0xA0,
        }
        self._supported_tcm = {0x0D, 0x20, 0x40, 0x60, 0x80, 0xA0, 0xA4}

    def connect(self) -> None:
        self._t0 = time.perf_counter()

    def close(self) -> None:
        pass

    def _encode_bitmap(self, base: int, pid_set: set) -> List[int]:
        mask = 0
        for bit in range(32):
            pid_num = base + bit + 1
            if pid_num in pid_set:
                mask |= (1 << (31 - bit))
        return [(mask >> 24) & 0xFF, (mask >> 16) & 0xFF, (mask >> 8) & 0xFF, mask & 0xFF]

    def _format_can_frame(self, ecu: str, mode_resp: int, pid: int, data: List[int]) -> str:
        body = [mode_resp, pid] + data
        if self.headers_on:
            pci = len(body)
            tokens = [ecu, f"{pci:02X}"] + [f"{b:02X}" for b in body]
        else:
            tokens = [f"{b:02X}" for b in body]
        sep = " " if self.spaces_on else ""
        return sep.join(tokens)

    def write_and_read_until_prompt(self, command: str, timeout_s: float = 2.5) -> str:
        cmd = command.strip().upper().replace(" ", "")
        is_single_frame_opt = len(cmd) == 5 and cmd.startswith("01") and cmd[4].isdigit()
        # Simulasi jeda round-trip Bluetooth SPP + CAN ECU (lebih cepat bila pakai akhiran '1')
        if is_single_frame_opt:
            time.sleep(random.uniform(0.028, 0.038))
        elif cmd.startswith("01"):
            time.sleep(random.uniform(0.042, 0.058))
        else:
            time.sleep(0.015)

        if cmd == "ATZ":
            self.headers_on = False
            self.spaces_on = True
            return "ELM327 v1.5\r\r>"
        if cmd == "ATI":
            return "ELM327 v1.5\r>"
        if cmd in ("ATE0", "ATL0", "ATSP0", "ATAT1"):
            return "OK\r>"
        if cmd == "ATS0":
            self.spaces_on = False
            return "OK\r>"
        if cmd == "ATS1":
            self.spaces_on = True
            return "OK\r>"
        if cmd == "ATH1":
            self.headers_on = True
            return "OK\r>"
        if cmd == "ATH0":
            self.headers_on = False
            return "OK\r>"
        if cmd == "ATRV":
            return "13.8V\r>"
        if cmd == "ATDP":
            return "AUTO, ISO 15765-4 (CAN 11/500)\r>"
        if cmd == "ATDPN":
            return "A6\r>"

        if len(cmd) in (4, 5) and cmd.startswith("01"):
            try:
                pid = int(cmd[2:4], 16)
            except ValueError:
                return "?\r>"
            t = time.perf_counter() - self._t0

            # Dinamika berkendara simulasi halus
            pedal_pct = max(0.0, min(100.0, 28.0 + 22.0 * math.sin(t * 0.9)))
            speed_kmh = int(round(max(0.0, 48.0 + 18.0 * math.sin(t * 0.45))))
            gear = max(1, min(6, 1 + speed_kmh // 14))
            rpm = int(round(900.0 + speed_kmh * (52.0 - gear * 4.5) + pedal_pct * 18.0))

            if pid in (0x00, 0x20, 0x40, 0x60, 0x80, 0xA0):
                lines = []
                if pid == 0x00 or pid in self._supported_engine:
                    lines.append(self._format_can_frame("7E8", 0x41, pid, self._encode_bitmap(pid, self._supported_engine)))
                if pid == 0x00 or pid in self._supported_tcm:
                    lines.append(self._format_can_frame("7E9", 0x41, pid, self._encode_bitmap(pid, self._supported_tcm)))
                return "\r".join(lines) + "\r>"

            if pid not in self._supported_engine and pid not in self._supported_tcm:
                return "NO DATA\r>"

            if pid == 0x0D:
                return self._format_can_frame("7E8", 0x41, pid, [speed_kmh]) + "\r>"
            if pid == 0x0C:
                val = rpm * 4
                return self._format_can_frame("7E8", 0x41, pid, [(val >> 8) & 0xFF, val & 0xFF]) + "\r>"
            if pid == 0x11:
                thr = int(round(min(100.0, 14.0 + pedal_pct * 0.78) * 255.0 / 100.0))
                return self._format_can_frame("7E8", 0x41, pid, [thr]) + "\r>"
            if pid in (0x49, 0x5A):
                raw_p = int(round(pedal_pct * 255.0 / 100.0))
                return self._format_can_frame("7E8", 0x41, pid, [raw_p]) + "\r>"
            if pid == 0x4A:
                raw_p = int(round((pedal_pct * 0.5) * 255.0 / 100.0))
                return self._format_can_frame("7E8", 0x41, pid, [raw_p]) + "\r>"
            if pid in (0x45, 0x47, 0x4C):
                raw_p = int(round((pedal_pct * 0.72) * 255.0 / 100.0))
                return self._format_can_frame("7E8", 0x41, pid, [raw_p]) + "\r>"
            if pid == 0xA4:
                ratios = {1: 3600, 2: 2100, 3: 1450, 4: 1050, 5: 820, 6: 670}
                r = ratios.get(gear, 1000)
                return self._format_can_frame("7E9", 0x41, pid, [0x03, (gear << 4), (r >> 8) & 0xFF, r & 0xFF]) + "\r>"
            if pid == 0x04:
                load = int(round(min(100.0, 20.0 + pedal_pct * 0.7) * 255.0 / 100.0))
                return self._format_can_frame("7E8", 0x41, pid, [load]) + "\r>"
            if pid == 0x05:
                return self._format_can_frame("7E8", 0x41, pid, [88 + 40]) + "\r>"
            if pid == 0x0B:
                return self._format_can_frame("7E8", 0x41, pid, [int(35 + pedal_pct * 0.62)]) + "\r>"
            if pid == 0x0E:
                return self._format_can_frame("7E8", 0x41, pid, [int((18.5 + 64.0) * 2)]) + "\r>"
            if pid == 0x0F:
                return self._format_can_frame("7E8", 0x41, pid, [34 + 40]) + "\r>"
            if pid == 0x10:
                maf = int(round((4.2 + rpm * 0.008) * 100))
                return self._format_can_frame("7E8", 0x41, pid, [(maf >> 8) & 0xFF, maf & 0xFF]) + "\r>"
            if pid == 0x1C:
                return self._format_can_frame("7E8", 0x41, pid, [6]) + "\r>"
            if pid == 0x1F:
                sec = int(120 + t)
                return self._format_can_frame("7E8", 0x41, pid, [(sec >> 8) & 0xFF, sec & 0xFF]) + "\r>"
            if pid == 0x2F:
                return self._format_can_frame("7E8", 0x41, pid, [int(68 * 255 / 100)]) + "\r>"
            if pid == 0x33:
                return self._format_can_frame("7E8", 0x41, pid, [101]) + "\r>"
            if pid == 0x42:
                mv = 13840
                return self._format_can_frame("7E8", 0x41, pid, [(mv >> 8) & 0xFF, mv & 0xFF]) + "\r>"
            if pid == 0x43:
                aload = int(round((22.0 + pedal_pct * 0.65) * 255.0 / 100.0))
                return self._format_can_frame("7E8", 0x41, pid, [(aload >> 8) & 0xFF, aload & 0xFF]) + "\r>"
            if pid == 0x46:
                return self._format_can_frame("7E8", 0x41, pid, [30 + 40]) + "\r>"
            if pid == 0x51:
                return self._format_can_frame("7E8", 0x41, pid, [1]) + "\r>"
            if pid == 0x61:
                return self._format_can_frame("7E8", 0x41, pid, [125 + int(pedal_pct * 0.65)]) + "\r>"
            if pid == 0x62:
                return self._format_can_frame("7E8", 0x41, pid, [125 + int(pedal_pct * 0.60)]) + "\r>"
            if pid == 0x01:
                return self._format_can_frame("7E8", 0x41, pid, [0x00, 0x07, 0xE5, 0x00]) + "\r>"
            if pid == 0x03:
                return self._format_can_frame("7E8", 0x41, pid, [0x02, 0x00]) + "\r>"
            if pid in (0x06, 0x07):
                return self._format_can_frame("7E8", 0x41, pid, [128]) + "\r>"
            if pid in (0x21, 0x31):
                km = 0 if pid == 0x21 else 4520
                return self._format_can_frame("7E8", 0x41, pid, [(km >> 8) & 0xFF, km & 0xFF]) + "\r>"
            if pid == 0x3C:
                cat = int((420 + 40) * 10)
                return self._format_can_frame("7E8", 0x41, pid, [(cat >> 8) & 0xFF, cat & 0xFF]) + "\r>"
            if pid == 0x44:
                eq = 32768
                return self._format_can_frame("7E8", 0x41, pid, [(eq >> 8) & 0xFF, eq & 0xFF]) + "\r>"

        return "NO DATA\r>"


# ==============================================================================
# SESI PROTOKOL ELM327
# ==============================================================================
@dataclass
class AdapterMetadata:
    endpoint_description: str
    elm_version: str
    battery_voltage: str
    obd_protocol: str


class ELM327Session:
    """Mengelola inisialisasi AT command dan pertukaran pesan OBD-II."""

    def __init__(self, transport: BaseELMTransport, enable_headers: bool = True) -> None:
        self.transport = transport
        self.enable_headers = enable_headers
        self.metadata: Optional[AdapterMetadata] = None

    def initialize(self) -> AdapterMetadata:
        self.transport.connect()

        # Reset adaptor ELM327 & matikan karakter tambahan untuk mempercepat transmisi Bluetooth
        raw_atz = self.transport.write_and_read_until_prompt("ATZ", timeout_s=3.0)
        time.sleep(0.25)
        self.transport.write_and_read_until_prompt("ATE0", timeout_s=1.5)   # Echo OFF
        self.transport.write_and_read_until_prompt("ATL0", timeout_s=1.5)   # Linefeeds OFF
        self.transport.write_and_read_until_prompt("ATS0", timeout_s=1.5)   # Spaces OFF (hemat byte udara!)
        self.transport.write_and_read_until_prompt("ATAT1", timeout_s=1.5)  # Adaptive Timing Auto1
        self.transport.write_and_read_until_prompt(
            "ATH1" if self.enable_headers else "ATH0", timeout_s=1.5
        )
        self.transport.write_and_read_until_prompt("ATSP0", timeout_s=1.5)  # Auto Protocol Detection

        elm_ver = self._clean_text(self.transport.write_and_read_until_prompt("ATI", timeout_s=1.5))
        if not elm_ver:
            elm_ver = self._clean_text(raw_atz) or "ELM327 Compatible"

        voltage = self._clean_text(self.transport.write_and_read_until_prompt("ATRV", timeout_s=1.5))

        # Kirim `0100` pertama untuk memicu pencarian protokol otomatis (`SEARCHING...`) ke ECU mobil
        init_0100 = self.transport.write_and_read_until_prompt("0100", timeout_s=6.0)
        if "UNABLE TO CONNECT" in init_0100.upper():
            raise ConnectionError(
                "Laptop berhasil terhubung ke Bluetooth ELM327, tetapi ELM327 GAGAL terhubung ke ECU mobil "
                "('UNABLE TO CONNECT'). Pastikan kunci kontak mobil pada posisi ON (mesin menyala / IG-ON)."
            )

        proto = self._clean_text(self.transport.write_and_read_until_prompt("ATDP", timeout_s=1.5))
        self.metadata = AdapterMetadata(
            endpoint_description=self.transport.description,
            elm_version=elm_ver,
            battery_voltage=voltage or "N/A",
            obd_protocol=proto or "Auto",
        )
        return self.metadata

    def set_headers(self, enabled: bool) -> None:
        self.enable_headers = enabled
        self.transport.write_and_read_until_prompt("ATH1" if enabled else "ATH0", timeout_s=1.2)

    def query_raw(self, cmd: str, timeout_s: float = 2.5) -> Tuple[str, float]:
        """Kirim perintah OBD/AT dan kembalikan `(raw_string, elapsed_ms)`."""
        t0 = time.perf_counter()
        raw = self.transport.write_and_read_until_prompt(cmd, timeout_s=timeout_s)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return raw, dt_ms

    def close(self) -> None:
        self.transport.close()

    @staticmethod
    def _clean_text(raw: str) -> str:
        cleaned = raw.replace(">", "").replace("\r", "\n")
        lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
        return " | ".join(lines)
