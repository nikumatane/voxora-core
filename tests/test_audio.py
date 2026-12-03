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
        session.context = False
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

    def test_context_is_one_original_line_within_same_language_and_interval(self):
        session = Pipeline.__new__(Pipeline)
        session.context = True
        session._previous = None
        session.source, session.target = None, "zh"
        session.asr = Mock()
        session.translate_text = Mock(return_value="译文")
        for offset, lang, text, prev in [
            (0, "en", "train", ""),
            (1000, "en", "ticket", "train"),
            (2050, "en", "station", "ticket"),
            (3100, "ja", "切符", ""),
            (6700, "ja", "次", ""),
            (0, "ja", "別の動画", ""),
        ]:
            session.asr.transcribe.return_value = (
                [SimpleNamespace(start=0, end=1, text=text)],
                SimpleNamespace(language=lang),
            )
            list(session.transcribe_pcm(bytes(32000), offset))
            session.translate_text.assert_called_with(text, prev)

    def test_no_context_across_files(self):
        from unittest.mock import patch

        session = Pipeline.__new__(Pipeline)
        session.context = True
        session._previous = (1, "en", "old")
        session.source, session.target = None, "zh"
        session.asr = Mock()
        session.asr.transcribe.return_value = (
            [SimpleNamespace(start=0.1, end=1, text="current")],
            SimpleNamespace(language="en"),
        )
        session.translate_text = Mock(return_value="译文")
        with patch("voxora_core.audio.chunks", return_value=[(0, bytes(32000))]):
            list(session.transcribe("a.mkv"))
        session.translate_text.assert_called_once_with("current", "")
        self.assertIsNone(session._previous)
