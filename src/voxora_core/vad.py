"""Stateful speech probabilities from faster-whisper's bundled Silero VAD."""


class SileroVAD:
    """One detector per 16 kHz mono s16le stream. Each call advances 32 ms."""

    def __init__(self):
        try:
            import numpy as np
            import onnxruntime
            from faster_whisper.vad import get_vad_model
        except ImportError as exc:
            raise RuntimeError(f"install voxora-core[inference]: {exc}") from exc

        onnxruntime.disable_telemetry_events()
        # Share the single-threaded CPU session, never the per-stream LSTM state.
        self._session = get_vad_model().session
        if [i.name for i in self._session.get_inputs()] != ["input", "h", "c"]:
            raise RuntimeError("Expected faster-whisper's Silero V6 ONNX model")

        self._input = np.zeros((1, 64 + 512), dtype=np.float32)
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros_like(self._h)

    def reset(self) -> None:
        """Discard speech history before reusing this detector on a new stream."""
        self._input.fill(0)
        self._h.fill(0)
        self._c.fill(0)

    def __call__(self, frame: bytes) -> float:
        """Consume exactly 512 samples and return their speech probability."""
        if len(frame) != 1024:
            raise ValueError("expected 512 mono s16le samples (1024 bytes)")
        import numpy as np

        self._input[0, 64:] = np.frombuffer(frame, dtype="<i2")
        self._input[0, 64:] *= 1 / 32768
        probability, self._h, self._c = self._session.run(
            None, {"input": self._input, "h": self._h, "c": self._c}
        )
        self._input[0, :64] = self._input[0, -64:]
        return float(probability[0])
