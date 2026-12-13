"""Minimal bridge: pushes your pipeline's results to SONAR over WebSocket.

    pip install websockets
    python sonar_bridge_example.py

Replace the three `your_*` calls with the real outputs of the audio pipeline. Send only
fields you actually compute; SONAR shows nothing it is not given. See telemetry-protocol.md.
"""
import asyncio
import json

import websockets

clients = set()


async def handler(ws):
    clients.add(ws)
    await ws.send(json.dumps({"type": "status", "device": "Pico 2 W + 4x INMP441",
                              "channels": 4, "sample_rate": 16000}))
    try:
        await ws.wait_closed()
    finally:
        clients.discard(ws)


def publish(message: dict):
    websockets.broadcast(clients, json.dumps(message))


async def pipeline_loop():
    while True:
        # frame = your_capture()                      # synchronized 4-channel block
        # publish({"type": "telemetry", "db": ..., "spectrum": [...], "mics": [...]})
        # label, conf = your_snn_classifier(frame)
        # azimuth, spread = your_localizer(frame)     # None when no estimate
        # publish({"type": "detection", "category": label, "confidence": conf,
        #          "azimuth": azimuth, "uncertainty": spread})
        await asyncio.sleep(0.03)


async def main():
    async with websockets.serve(handler, "localhost", 8765):
        await pipeline_loop()


asyncio.run(main())
