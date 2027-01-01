"""Exercise the lazy faster-whisper call sequence without downloading weights."""

from importlib.util import find_spec
from unittest import TestCase, skipUnless
from unittest.mock import patch


@skipUnless(find_spec("faster_whisper"), "requires [inference]")
class LiveEncoderTests(TestCase):
    def setUp(self):
        import numpy as np
        from faster_whisper import WhisperModel

        from voxora_core.whisper import LiveWhisper

        self.asr = LiveWhisper.__new__(LiveWhisper)
        self.mel = np.arange(12, dtype=np.float32).reshape(2, 6)
        self.encodes = []
        self.probability = 0.98
        self.shift = 0

        def encode(model, features):
            self.encodes.append(features)
            return object()

        def detect(model, *, features):
            model.encode(features)
            if features.shape == self.mel.shape:
                return ("ja", 0.87, [])
            return ("en", self.probability, [])

        def transcribe(model, features, language=None, **kwargs):
            lang = language or model.detect_language(features=features)[0]

            def decode():
                yield model.encode(features[:, :-1] + self.shift)
                yield model.encode(features[:, 1:])

            return decode(), lang

        for name, method in [
            ("encode", encode),
            ("detect_language", detect),
            ("transcribe", transcribe),
        ]:
            self.enterContext(patch.object(WhisperModel, name, method))

    def test_interleaved_lazy_decodes_share_only_their_own_first_pass(self):
        a, lang = self.asr.transcribe(self.mel, vad_filter=False)
        b, _ = self.asr.transcribe(self.mel + 10, vad_filter=False)
        self.assertEqual(lang, "en")
        self.assertEqual(len(self.encodes), 2)
        x, y = next(b), next(a)
        self.assertIsNot(x, y)
        self.assertEqual(len(self.encodes), 2)
        self.assertIsNot(next(a), y)
        self.assertEqual(len(self.encodes), 3)
        self.assertIsNone(self.asr._saved)

    def test_ambiguous_detection_uses_original_language_and_reuses_decode(self):
        self.probability = 0.62
        segments, language = self.asr.transcribe(self.mel, vad_filter=False)
        self.assertEqual(language, "ja")
        next(segments)
        self.assertEqual([x.shape[-1] for x in self.encodes], [5, 6])

    def test_mismatch_never_reuses_and_explicit_language_or_file_bypasses(self):
        segments, _ = self.asr.transcribe(self.mel, vad_filter=False)
        self.shift = 1
        next(segments)
        self.assertEqual(len(self.encodes), 2)
        self.encodes.clear()
        segments, language = self.asr.transcribe(self.mel, vad_filter=True)
        self.assertEqual(language, "ja")
        next(segments)
        self.assertEqual(len(self.encodes), 2)
        segments, language = self.asr.transcribe(
            self.mel, vad_filter=False, language="ko"
        )
        self.assertEqual(language, "ko")
        next(segments)
        self.assertEqual(len(self.encodes), 3)
