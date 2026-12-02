import importlib.util
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock

from voxora_core import Cue, Pipeline
from voxora_core.audio import chunks


@skipUnless(
    importlib.util.find_spec("av") and importlib.util.find_spec("numpy"),
    "install [inference] to exercise media decoding",
)
class Audio(TestCase):
    def test_bounded_chunks_preserve_every_sample_and_offset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            pcm = (b"\x00\x01" * 16000) * 21 + (b"\x00\x00" * 16000) * 37
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(pcm)
            blocks = list(chunks(path))
            self.assertGreater(len(blocks), 2)
            self.assertEqual(b"".join(data for _, data in blocks), pcm)
            offset = 0
            for ms, data in blocks:
                self.assertEqual(ms, offset)
                self.assertLessEqual(len(data), 24000 * 32)
                offset += len(data) // 32

    def test_segment_time_and_translation(self):
        session = Pipeline.__new__(Pipeline)
        session.source, session.target = "en", "zh"
        session.asr = Mock()
        session.asr.transcribe.return_value = (
            [SimpleNamespace(start=0.1, end=1.2, text=" Good morning.")],
            SimpleNamespace(language="en"),
        )
        session.mt = Mock()
        session.mt.create_chat_completion.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": "早上好。"}}]
        }
        self.assertEqual(
            list(session.transcribe_pcm(bytes(32000), 26000)),
            [Cue(26100, 27000, "Good morning.", "早上好。")],
        )

    def test_partial_sample_rejected(self):
        session = Pipeline.__new__(Pipeline)
        with self.assertRaises(ValueError):
            list(session.transcribe_pcm(b"x"))
