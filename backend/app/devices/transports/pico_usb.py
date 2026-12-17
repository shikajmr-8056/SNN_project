"""Pico 2 W USB CDC 4-channel interface, serial port enumeration, and status reporting."""

from dataclasses import asdict, dataclass
import sys

from backend.app.devices.transports.base import AudioTransport


PICO_STATUS_TEXT = "Hardware assembled; Pico integration/testing pending"


@dataclass
class SerialPortInfo:
    port: str
    description: str = ""
    hwid: str = ""


def list_serial_ports() -> list[SerialPortInfo]:
    """
    Enumerate available host serial ports using pyserial if installed, with a native
    Windows Registry (HARDWARE\\DEVICEMAP\\SERIALCOMM) fallback when pyserial is absent.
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
    Transport interface for Raspberry Pi Pico 2 W + 4 x INMP441 microphones over USB CDC serial.

    Inspection status:
      - Hardware is physically assembled per user report.
      - Firmware under hardware/firmware/ currently only contains 0-byte pico_blink.
      - Binary USB CDC packet decoder is not yet implemented.
    """

    source_kind = "pico_usb_cdc"
    channels = 4
    sample_rate = 16000
    supports_direction = True

    def __init__(self, port: str = "", baudrate: int = 115200):
        self.port = port.strip()
        self.baudrate = int(baudrate)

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

        # Verify OS serial port availability when pyserial is installed so port-in-use
        # and access errors are reported accurately before decoder handoff.
        try:
            import serial  # type: ignore

            try:
                ser = serial.Serial(self.port, self.baudrate, timeout=0.2)
                ser.close()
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
        except ImportError:
            pass

        raise PicoSerialError(
            f"{PICO_STATUS_TEXT} — Pico USB CDC firmware and binary audio decoder are not yet implemented "
            f"(selected {self.port} @ {self.baudrate} baud).",
            status_code=501,
            code="DECODER_NOT_IMPLEMENTED",
        )

    def stop(self) -> None:
        return None

    def status_payload(self) -> dict:
        port_label = self.port or "UNSELECTED"
        return {
            "device": f"Pico 2 W USB Array ({port_label} @ {self.baudrate})",
            "channels": 4,
            "sample_rate": self.sample_rate,
            "firmware": None,
            "pico_status": PICO_STATUS_TEXT,
        }


def serial_ports_payload() -> list[dict]:
    return [asdict(p) for p in list_serial_ports()]
