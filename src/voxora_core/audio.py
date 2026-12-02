"""Bounded decoding of the first audio track, in presentation time."""

from collections.abc import Iterator
from itertools import chain
from pathlib import Path

RATE = 16000
BYTES_PER_MS = 32
WINDOW_MS = 24000


def _cut(pcm: bytearray) -> int:
    """Look for a soft boundary in the last four seconds, keeping sample alignment."""
    import numpy as np

    step = 100
    tail = np.frombuffer(
        pcm, dtype="<i2", count=4 * RATE, offset=(WINDOW_MS - 4000) * BYTES_PER_MS
    )
    blocks = tail.astype(np.float32).reshape(-1, step * 16)
    power = (blocks * blocks).mean(axis=1)
    # Prefer later pauses on ties to avoid short, silent windows.
    best = len(power) - 1 - int(power[::-1].argmin())
    return WINDOW_MS - 4000 + step * best + step // 2


def chunks(path: Path) -> Iterator[tuple[int, bytes]]:
    """Return (ms, 16 kHz mono s16le) without decoding a whole movie into memory."""
    import av

    if not path.is_file():
        raise FileNotFoundError(path)
    with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
        if not container.streams.audio:
            raise ValueError("no audio track")
        base_ms = round((container.start_time or 0) / 1000)
        converter = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        data = bytearray()
        start = 0
        for frame in chain(container.decode(audio=0), [None]):
            for mono in converter.resample(frame):
                raw = mono.to_ndarray().astype("<i2", copy=False).tobytes()
                if mono.pts is not None:
                    pts = round(mono.pts * mono.time_base * 1000) - base_ms
                    if pts < 0:
                        raw = raw[-pts * BYTES_PER_MS :]
                        pts = 0
                    if abs(pts - (start + len(data) // BYTES_PER_MS)) > 50:
                        if data:
                            yield start, bytes(data)
                            data.clear()
                        start = pts
                data.extend(raw)
                while len(data) >= WINDOW_MS * BYTES_PER_MS:
                    span = _cut(data)
                    yield start, bytes(data[: span * BYTES_PER_MS])
                    del data[: span * BYTES_PER_MS]
                    start += span
        if data:
            yield start, bytes(data)
