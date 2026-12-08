import importlib.util
from unittest import TestCase, skipUnless

from voxora_core.vad import SileroVAD


@skipUnless(
    all(
        importlib.util.find_spec(name)
        for name in ("numpy", "faster_whisper", "onnxruntime")
    ),
    "install [inference] to exercise the bundled Silero model",
)
class StreamingVAD(TestCase):
    def test_malformed_frame(self):
        detector = SileroVAD()
        for size in (0, 1023, 1025, 2048):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "512"):
                detector(bytes(size))

    def test_interleaved_streams_and_reset_match_batch_probabilities(self):
        import numpy as np
        from faster_whisper.vad import get_vad_model

        def batch(samples):
            # The batch helper clears the last context in-place. Give it a
            # spare frame so all samples under comparison remain intact.
            padded = np.pad(samples.astype(np.float32) / 32768, (0, 512))
            return get_vad_model()(padded)[:-1]

        rng = np.random.default_rng(5)
        pcm = rng.integers(-8000, 8000, size=512 * 16, dtype="<i2")
        quiet = np.zeros_like(pcm)
        a, b = SileroVAD(), SileroVAD()
        frames = [frame.tobytes() for frame in pcm.reshape(-1, 512)]
        first, second = [], []
        for frame in frames:
            first.append(a(frame))
            second.append(b(bytes(1024)))

        expected = batch(pcm)
        np.testing.assert_allclose(first, expected, atol=1e-5)
        np.testing.assert_allclose(second, batch(quiet), atol=1e-5)
        a.reset()
        np.testing.assert_allclose([a(f) for f in frames], expected, atol=1e-5)
