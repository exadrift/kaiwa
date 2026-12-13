"""Manual smoke test for the backend WebRTC signaling server.

Starts nothing itself — expects `uv run backend` (or `.venv/bin/python -m backend`)
to be listening already. Connects an aiortc client with a silent audio track,
exchanges SDP via POST /offer, and verifies:

1. The server answers with a valid SDP answer.
2. The WebRTC connection reaches the "connected" state.
3. /healthz reports the active session while connected.
4. The session is torn down (removed from /healthz) after the client disconnects.

Usage:
    .venv/bin/python -m backend &          # in one shell
    .venv/bin/python scripts/smoke_test.py # in another (or via the run_all script)
"""

import asyncio
import sys
from fractions import Fraction

import aiohttp
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import AudioStreamTrack
from av import AudioFrame

SERVER = "http://127.0.0.1:7860"


class SilenceTrack(AudioStreamTrack):
    """An audio track that emits 20ms frames of silence at 48 kHz."""

    kind = "audio"

    def __init__(self) -> None:
        super().__init__()
        self._pts = 0
        self._sample_rate = 48000

    async def recv(self):
        await asyncio.sleep(0.02)
        frame = AudioFrame(format="s16", layout="mono", width=960)
        frame.pts = self._pts
        frame.time_base = Fraction(1, self._sample_rate)
        frame.sample_rate = self._sample_rate
        self._pts += 960
        return frame


async def main() -> int:
    pc = RTCPeerConnection()
    pc.addTrack(SilenceTrack())

    timeout = aiohttp.ClientTimeout(total=30)
    async with aiohttp.ClientSession(timeout=timeout) as client:
        async with client.get(f"{SERVER}/healthz") as resp:
            health = await resp.json()
        print(f"1. healthz before connect: {health}")

        offer = await pc.createOffer()
        await pc.setLocalDescription(offer)
        # Wait for ICE gathering so we can send the whole offer in one request.
        while pc.iceGatheringState != "complete":
            await asyncio.sleep(0.05)

        async with client.post(
            f"{SERVER}/offer",
            json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type},
        ) as resp:
            answer = await resp.json()
        print(f"2. received answer for pc_id={answer.get('pc_id')}")
        await pc.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))

        for _ in range(100):
            if pc.connectionState in ("connected", "failed", "closed"):
                break
            await asyncio.sleep(0.1)
        print(f"3. connectionState: {pc.connectionState}")
        if pc.connectionState != "connected":
            return 1

        async with client.get(f"{SERVER}/healthz") as resp:
            health = await resp.json()
        active = health.get("active_sessions", [])
        print(f"4. healthz while connected: active_sessions={active}")
        if not active:
            return 1

        # Let audio flow for a couple of seconds, then disconnect.
        await asyncio.sleep(2)
        await pc.close()
        await asyncio.sleep(1.5)

        async with client.get(f"{SERVER}/healthz") as resp:
            health = await resp.json()
        active_after = health.get("active_sessions", [])
        print(f"5. healthz after disconnect: active_sessions={active_after}")
        if active_after:
            return 1

    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
