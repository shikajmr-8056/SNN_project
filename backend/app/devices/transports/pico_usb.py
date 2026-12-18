"""Pico 2 W USB CDC 4-channel binary serial transport, port enumeration, and diagnostics."""

from dataclasses import asdict, dataclass
import sys
import threading
import time

from backend.app.devices.protocols.usb_audio import UsbAudioStreamDecoder
from backend.app.devices.transports.base import AudioTransport


PICO_STATUS_TEXT = "Firmware ready (snn_pico_i2s.uf2) & USB decoder active; connect flashed Pico 2 W"


@dataclass
class SerialPortInfo:
    port: str
    description: str = ""
    hwid: str = ""


def list_serial_ports() -> list[SerialPortInfo]:
    """
    Enumerate available host serial ports using pyserial if installed, with a native
    Windows Registry (HARDWARE\\DEVICEMAP\\SERIALCOMM) fallback.
    """
    ports_by_name: dict[str, SerialPortInfo] = {}

    try:
        import serial.tools.list_ports  # type: ignore

        for p in serial.tools.list_ports.comports():
            ports_by_name[p.device] = SerialPortInfo(
                port=str(p.device),
                description=str(p.description or p.device),
                hwid=str(p.hwid or ""),
            )
    except Exception:
        pass

    if sys.platform.startswith("win"):
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DEVICEMAP\SERIALCOMM") as key:
                idx = 0
                while True:
                    try:
                        dev_path, com_name, _ = winreg.EnumValue(key, idx)
                        idx += 1
                        com_str = str(com_name).strip()
                        if com_str and com_str not in ports_by_name:
                            ports_by_name[com_str] = SerialPortInfo(
                                port=com_str,
                                description=f"{com_str} ({dev_path})",
                            )
                    except OSError:
                        break
        except OSError:
            pass

    return [ports_by_name[k] for k in sorted(ports_by_name)]


class PicoSerialError(RuntimeError):
    """Typed serial/transport error mapped to HTTP status codes and honest UI messages."""

    def __init__(self, message: str, status_code: int = 500, code: str = "CONNECTION_FAILED"):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class PicoUsbCdcTransport(AudioTransport):
    """
    Real 4-channel USB CDC serial audio transport for Raspberry Pi Pico 2 W (`snn_pico_i2s.uf2`).

    Reads framed `SNNA` v1 binary packets (4 ch @ 16 kHz, 16-bit LE PCM, CRC-16/CCITT),
    delivers `(frames, 4)` float32 chunks preserving inter-microphone timing for GCC-PHAT
    localization, and exposes packet-loss / CRC diagnostics.
    """

    source_kind = "pico_usb_cdc"
    channels = 4
    sample_rate = 16000
    supports_direction = True

    def __init__(
        self,
        port: str = "",
        baudrate: int = 115200,
        *,
        serial_factory=None,
        no_data_timeout_sec: float = 4.0,
    ):
        self.port = port.strip()
        self.baudrate = int(baudrate)
        self._serial_factory = serial_factory
        self._no_data_timeout_sec = float(no_data_timeout_sec)

        self.decoder = UsbAudioStreamDecoder()
        self._ser = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._on_audio = None
        self._on_error = None
        self._connected_at: float = 0.0
        self._warned_no_stream = False

    def _open_serial(self):
        if self._serial_factory is not None:
            return self._serial_factory(self.port, self.baudrate, timeout=0.05)
        try:
            import serial  # type: ignore
        except ImportError as exc:
            raise PicoSerialError(
                "PYSERIAL NOT INSTALLED IN BACKEND VENV",
                status_code=500,
                code="PYSERIAL_MISSING",
            ) from exc
        return serial.Serial(self.port, self.baudrate, timeout=0.05)

    def start(self, on_audio, on_error) -> None:
        if not self.port:
            raise PicoSerialError("NO SERIAL PORT SELECTED", status_code=400, code="NO_PORT")

        available = {p.port for p in list_serial_ports()}
        if self.port not in available:
            raise PicoSerialError(
                f"SERIAL PORT DISCONNECTED OR NOT FOUND ({self.port})",
                status_code=404,
                code="PORT_NOT_FOUND",
            )

        try:
            ser = self._open_serial()
        except PicoSerialError:
            raise
        except Exception as exc:
            msg = str(exc)
            low = msg.lower()
            if "permission" in low or "access" in low or "busy" in low or "in use" in low:
                raise PicoSerialError(
                    f"SERIAL PORT IN USE OR ACCESS DENIED ({self.port})",
                    status_code=409,
                    code="PORT_IN_USE",
                ) from exc
            raise PicoSerialError(
                f"SERIAL CONNECTION FAILED ({self.port} @ {self.baudrate}): {msg}",
                status_code=502,
                code="CONNECTION_FAILED",
            ) from exc

        try:
            if hasattr(ser, "dtr"):
                ser.dtr = True
            if hasattr(ser, "reset_input_buffer"):
                ser.reset_input_buffer()
        except Exception:
            pass

        self.decoder.reset()
        self._ser = ser
        self._on_audio = on_audio
        self._on_error = on_error
        self._connected_at = time.monotonic()
        self._warned_no_stream = False
        self._stop_event.clear()

        self._thread = threading.Thread(target=self._read_loop, name=f"pico-usb-{self.port}", daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        ser = self._ser
        while not self._stop_event.is_set() and ser is not None:
            try:
                waiting = getattr(ser, "in_waiting", 0)
                to_read = max(2068, int(waiting)) if waiting else 2068
                chunk = ser.read(to_read)
            except Exception as exc:
                if not self._stop_event.is_set() and self._on_error is not None:
                    self._on_error(f"PICO USB SERIAL DISCONNECTED ({self.port}): {exc}")
                break

            if chunk:
                packets = self.decoder.feed(chunk)
                for pkt in packets:
                    self.sample_rate = pkt.sample_rate
                    self.channels = pkt.channels
                    if self._on_audio is not None:
                        self._on_audio(pkt.audio)
            else:
                if (
                    not self._warned_no_stream
                    and self.decoder.packets_ok == 0
                    and (time.monotonic() - self._connected_at) > self._no_data_timeout_sec
                ):
                    self._warned_no_stream = True
                    if self._on_error is not None:
                        self._on_error(
                            f"NO SNNA AUDIO PACKETS ON {self.port} — VERIFY PICO FIRMWARE & USB CONNECTION"
                        )
                    break
                time.sleep(0.005)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None

    def diagnostics(self) -> dict:
        return {
            "port": self.port,
            "baudrate": self.baudrate,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "packets_ok": self.decoder.packets_ok,
            "bytes_ok": self.decoder.bytes_ok,
            "crc_errors": self.decoder.crc_errors,
            "sync_losses": self.decoder.sync_losses,
            "dropped_packets": self.decoder.dropped_packets,
            "last_flags": self.decoder.last_flags,
        }

    def status_payload(self) -> dict:
        port_label = self.port or "UNSELECTED"
        return {
            "device": f"Pico 2 W USB Array ({port_label} @ {self.baudrate})",
            "channels": self.channels,
            "sample_rate": self.sample_rate,
            "firmware": "snn_pico_i2s (SNNA v1)" if self.decoder.packets_ok > 0 else "snn_pico_i2s (awaiting stream)",
            "pico_status": PICO_STATUS_TEXT,
            "diagnostics": self.diagnostics(),
        }


def serial_ports_payload() -> list[dict]:
    return [asdict(p) for p in list_serial_ports()]
