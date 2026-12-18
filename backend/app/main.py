"""Starlette ASGI backend server for live laptop mic monitoring, SNN inference, and SONAR WebSocket."""

from contextlib import asynccontextmanager
from dataclasses import asdict
import asyncio
import torch
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket
import uvicorn

from backend.app.config import BackendConfig
from backend.app.devices.transports.laptop_mic import LaptopMicTransport, list_input_devices
from backend.app.devices.transports.pico_usb import (
    PICO_STATUS_TEXT,
    PicoSerialError,
    PicoUsbCdcTransport,
    serial_ports_payload,
)
from backend.app.services.monitor import AcousticMonitorService


def create_app(service: AcousticMonitorService | None = None) -> Starlette:
    svc = service or AcousticMonitorService(BackendConfig())

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        await svc.start()
        try:
            yield
        finally:
            await svc.stop()

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({
            "status": "ok",
            "hardware_connected": svc._connected,
            "model_ready": svc.predictor.is_ready,
            "monitoring_mode": svc.config.monitoring_mode,
            "supported_machine_types": svc.predictor.supported_machine_types,
            "machine_profiles": svc.predictor.machinery_statuses,
            "machine_type": svc.config.machine_type,
            "error": svc._last_error,
        })

    async def get_devices(_request: Request) -> JSONResponse:
        try:
            devices = [asdict(d) for d in list_input_devices()]
        except Exception as exc:
            return JSONResponse({"devices": [], "error": str(exc)}, status_code=200)
        return JSONResponse({"devices": devices})

    async def get_serial_ports(_request: Request) -> JSONResponse:
        try:
            ports = serial_ports_payload()
        except Exception as exc:
            return JSONResponse(
                {
                    "ports": [],
                    "pico_implemented": False,
                    "status_text": PICO_STATUS_TEXT,
                    "error": str(exc),
                },
                status_code=200,
            )
        return JSONResponse({
            "ports": ports,
            "pico_implemented": True,
            "status_text": PICO_STATUS_TEXT,
        })

    async def connect_serial(request: Request) -> JSONResponse:
        body = await request.json()
        port = str(body.get("port") or "").strip()
        baudrate = int(body.get("baudrate") or 115200)
        transport = PicoUsbCdcTransport(port=port, baudrate=baudrate)
        try:
            ok, msg = svc.switch_transport(transport)
        except PicoSerialError as exc:
            return JSONResponse(
                {
                    "connected": False,
                    "available": True,
                    "code": exc.code,
                    "status_text": PICO_STATUS_TEXT,
                    "error": str(exc),
                },
                status_code=exc.status_code,
            )
        if not ok:
            return JSONResponse(
                {
                    "connected": False,
                    "available": True,
                    "code": "CONNECTION_FAILED",
                    "status_text": PICO_STATUS_TEXT,
                    "error": msg,
                },
                status_code=502,
            )
        return JSONResponse(
            {
                "connected": True,
                "available": True,
                "port": port,
                "baudrate": baudrate,
                "status_text": f"Connected to Pico 2 W USB Array ({port} @ {baudrate} baud)",
            },
            status_code=200,
        )

    async def disconnect_serial(_request: Request) -> JSONResponse:
        svc.stop_capture()
        svc._last_error = PICO_STATUS_TEXT
        svc._schedule_broadcast(svc.build_status_message())
        svc._schedule_broadcast(svc.lifecycle.disconnect_output(PICO_STATUS_TEXT).to_detection_message())
        return JSONResponse({"disconnected": True, "status_text": PICO_STATUS_TEXT})

    async def get_config(_request: Request) -> JSONResponse:
        return JSONResponse({
            "audio_source": getattr(svc._transport, "source_kind", "unknown"),
            "mic_device_id": svc.config.mic_device_id,
            "monitoring_mode": svc.config.monitoring_mode,
            "machine_type": svc.config.machine_type,
            "supported_machine_types": svc.predictor.supported_machine_types,
            "machine_profiles": svc.predictor.machinery_statuses,
            "supported_audio_sources": {
                "browser_mic": {"available": True, "label": "Laptop / USB Mic (Browser -> Backend SNN)"},
                "laptop_mic": {"available": True, "label": "Backend Host Mic (Python SoundDevice -> Backend SNN)"},
                "pico_usb_cdc": {"available": True, "label": f"Pico 2 W USB Array ({PICO_STATUS_TEXT})"},
            },
            "hop_sec": svc.config.hop_sec,
            "silence_db_threshold": svc.config.silence_db_threshold,
            "unknown_confidence_threshold": svc.config.unknown_confidence_threshold,
            "unknown_margin_threshold": svc.config.unknown_margin_threshold,
            "confirm_windows": svc.config.confirm_windows,
            "clear_windows": svc.config.clear_windows,
            "model_ready": svc.predictor.is_ready,
        })

    async def update_config(request: Request) -> JSONResponse:
        body = await request.json()
        if "audio_source" in body:
            src = str(body["audio_source"])
            if src == "pico_usb_cdc":
                port = str(body.get("port") or "").strip()
                baudrate = int(body.get("baudrate") or 115200)
                return await connect_serial(request)
            if src in ("backend_mic", "laptop_mic"):
                raw_id = body.get("mic_device_id", svc.config.mic_device_id)
                dev_id = None if raw_id in ("", None) else int(raw_id)
                svc.activate_backend_mic(dev_id)
        if "monitoring_mode" in body:
            svc.set_monitoring_mode(str(body["monitoring_mode"]), body.get("machine_type"))
        elif "machine_type" in body:
            svc.set_machine_type(str(body["machine_type"]))
            svc._schedule_broadcast(svc.build_status_message())
        if "mic_device_id" in body and "audio_source" not in body:
            raw_id = body["mic_device_id"]
            dev_id = None if raw_id in ("", None) else int(raw_id)
            svc.config.mic_device_id = dev_id
            svc.switch_transport(LaptopMicTransport(device_id=dev_id, sample_rate=svc.config.sample_rate))
        if "silence_db_threshold" in body:
            val = float(body["silence_db_threshold"])
            svc.config.silence_db_threshold = val
            svc.predictor.silence_db_threshold = val
        if "unknown_confidence_threshold" in body:
            val = float(body["unknown_confidence_threshold"])
            svc.config.unknown_confidence_threshold = val
            svc.predictor.unknown_confidence_threshold = val
        if "unknown_margin_threshold" in body:
            val = float(body["unknown_margin_threshold"])
            svc.config.unknown_margin_threshold = val
            svc.predictor.unknown_margin_threshold = val
        if "hop_sec" in body:
            svc.config.hop_sec = max(0.1, float(body["hop_sec"]))
        if "confirm_windows" in body:
            val = max(1, int(body["confirm_windows"]))
            svc.config.confirm_windows = val
            svc.lifecycle.confirm_windows = val
        if "clear_windows" in body:
            val = max(1, int(body["clear_windows"]))
            svc.config.clear_windows = val
            svc.lifecycle.clear_windows = val
        return JSONResponse(svc.build_status_message())

    async def calibrate_machinery(request: Request) -> JSONResponse:
        body = await request.json()
        machine_type = str(body.get("machine_type") or svc.config.machine_type or "fan").strip()
        seconds = float(body.get("seconds") or 8.0)
        label = str(body.get("label") or "").strip()
        try:
            res = await asyncio.to_thread(svc.calibrate_machinery_baseline, machine_type, seconds, label)
        except ValueError as exc:
            return JSONResponse({"calibrated": False, "error": str(exc)}, status_code=400)
        except RuntimeError as exc:
            return JSONResponse({"calibrated": False, "error": str(exc)}, status_code=409)
        return JSONResponse({"calibrated": True, **res})

    async def ws_endpoint(websocket: WebSocket) -> None:
        await svc.register_ws(websocket)

    if torch.get_num_threads() > 1:
        try:
            torch.set_num_threads(1)
        except RuntimeError:
            pass
    app = Starlette(
        lifespan=lifespan,
        routes=[
            Route("/api/health", health, methods=["GET"]),
            Route("/api/devices", get_devices, methods=["GET"]),
            Route("/api/serial/ports", get_serial_ports, methods=["GET"]),
            Route("/api/serial/connect", connect_serial, methods=["POST"]),
            Route("/api/serial/disconnect", disconnect_serial, methods=["POST"]),
            Route("/api/machinery/calibrate", calibrate_machinery, methods=["POST"]),
            Route("/api/config", get_config, methods=["GET"]),
            Route("/api/config", update_config, methods=["POST"]),
            WebSocketRoute("/", ws_endpoint),
            WebSocketRoute("/ws", ws_endpoint),
        ],
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return app


app = create_app()


if __name__ == "__main__":
    cfg = BackendConfig()
    uvicorn.run(app, host=cfg.host, port=cfg.port)
