import importlib.util
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from voxora_core import Cue, InferenceTiming, Pipeline


@skipUnless(importlib.util.find_spec("numpy"), "install [inference] for PCM input")
class TimingTests(TestCase):
    def setUp(self):
        import numpy as np

        self.ns = 0
        self.clock = self.enterContext(
            patch("voxora_core.pipeline.monotonic_ns", side_effect=lambda: self.ns)
        )
        original = np.frombuffer

        def prepare(*args, **kwargs):
            self.ns += 250_000
            return original(*args, **kwargs)

        self.enterContext(patch.object(np, "frombuffer", prepare))
        self.session = Pipeline.__new__(Pipeline)
        self.session.source, self.session.target = "en", "zh"
        self.session.context = False
        self.session.asr = Mock()
        self.session.asr.transcribe.side_effect = self.recognize
        self.session.translate_text = Mock(side_effect=self.translate)
        self.timing = InferenceTiming()
        self.pcm = bytes(32000)

    def recognize(self, *args, **kwargs):
        self.ns += 1_500_000
        return self.segments(), SimpleNamespace(language="en")

    def segments(self):
        self.ns += 3_000_000
        yield SimpleNamespace(start=0, end=0.4, text="First")
        self.ns += 5_000_000
        yield SimpleNamespace(start=0.4, end=1, text="Second")
        self.ns += 2_000_000  # Work done when the iterator is exhausted.

    def translate(self, text, previous):
        self.ns += 7_000_000
        return "译文"

    def test_lazy_multi_cue_timing_excludes_consumer_waits(self):
        cues = self.session.transcribe_pcm(self.pcm, live=True, timing=self.timing)
        self.session.asr.transcribe.assert_not_called()
        self.clock.assert_not_called()
        self.ns += 1_000_000_000
        self.assertEqual(next(cues), Cue(0, 400, "First", "译文"))
        self.assertEqual(self.timing, InferenceTiming(0.25, 1.5, 3.0, 7.0, 1))
        self.ns += 2_000_000_000
        self.assertEqual(next(cues), Cue(400, 1000, "Second", "译文"))
        self.assertEqual(self.timing, InferenceTiming(0.25, 1.5, 8.0, 14.0, 2))
        self.ns += 3_000_000_000
        with self.assertRaises(StopIteration):
            next(cues)
        self.assertEqual(self.timing, InferenceTiming(0.25, 1.5, 10.0, 14.0, 2))
        self.session.asr.transcribe.assert_called_once()

    def test_staged_timing_never_counts_time_waiting_for_confirmation(self):
        candidate = self.session.recognize_live(self.pcm, timing=self.timing)
        self.assertEqual(self.timing, InferenceTiming(0.25, 1.5, 10.0))
        self.ns += 2_000_000_000
        cues = self.session.commit_live(candidate, timing=self.timing)
        self.session.translate_text.assert_not_called()
        self.assertEqual(next(cues), Cue(0, 400, "First", "译文"))
        self.assertEqual(self.timing, InferenceTiming(0.25, 1.5, 10.0, 7.0, 1))
        self.assertEqual(list(cues), [Cue(400, 1000, "Second", "译文")])
        self.assertEqual(self.timing, InferenceTiming(0.25, 1.5, 10.0, 14.0, 2))
        self.session.asr.transcribe.assert_called_once()

    def test_same_language_does_not_count_a_translation(self):
        self.session.target = "en"
        cues = list(
            self.session.transcribe_pcm(self.pcm, live=True, timing=self.timing)
        )
        self.assertEqual([cue.target_text for cue in cues], ["First", "Second"])
        self.assertEqual(self.timing, InferenceTiming(0.25, 1.5, 10.0))
        self.session.translate_text.assert_not_called()

    def test_no_cue_still_counts_decode_work(self):
        def silent():
            self.ns += 6_000_000

        self.session.asr.transcribe.side_effect = None
        self.session.asr.transcribe.return_value = (
            iter(silent, None),
            SimpleNamespace(language="en"),
        )
        self.assertEqual(
            list(self.session.transcribe_pcm(self.pcm, timing=self.timing)), []
        )
        self.assertEqual(self.timing, InferenceTiming(0.25, 0.0, 6.0))

    def test_early_close_does_not_decode_the_rest_of_the_window(self):
        cues = self.session.transcribe_pcm(self.pcm, timing=self.timing)
        next(cues)
        self.ns += 3_000_000_000
        cues.close()
        self.assertEqual(self.timing, InferenceTiming(0.25, 1.5, 3.0, 7.0, 1))

    def test_disabled_timing_avoids_clock_and_extra_inference(self):
        self.assertEqual(len(list(self.session.transcribe_pcm(self.pcm))), 2)
        self.clock.assert_not_called()
        self.session.asr.transcribe.assert_called_once()
        self.assertEqual(self.session.translate_text.call_count, 2)

    def test_failed_translation_records_attempt_and_propagates(self):
        def failed(*args):
            self.ns += 8_000_000
            raise RuntimeError("failed")

        self.session.translate_text.side_effect = failed
        with self.assertRaisesRegex(RuntimeError, "failed"):
            list(self.session.transcribe_pcm(self.pcm, timing=self.timing))
        self.assertEqual(self.timing, InferenceTiming(0.25, 1.5, 3.0, 8.0, 1))
