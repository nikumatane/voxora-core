"""Exercise the live two-stage path with local engine doubles only."""

import importlib.util
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, call

from voxora_core import Cue, LiveRecognition, Pipeline


def segment(text, start=0, end=1):
    word = SimpleNamespace(word=text, start=start, end=end)
    return SimpleNamespace(text=text, start=start, end=end, words=[word])


@skipUnless(importlib.util.find_spec("numpy"), "install [inference] for PCM input")
class LiveRecognitionTests(TestCase):
    def setUp(self):
        self.pcm = bytes(32000)
        self.asr = Mock()
        self.pipe = Pipeline.from_engines(self.asr, Mock(), context=True)
        self.pipe.translate_text = Mock(return_value="译文")

    def window(self, *segments, language="ja"):
        self.asr.transcribe.return_value = (
            segments,
            SimpleNamespace(language=language),
        )

    def seed(self):
        self.window(segment("明日"))
        return list(self.pipe.transcribe_pcm(self.pcm, live=True))

    def test_multiple_discarded_candidates_preserve_overlap_and_context(self):
        initial = self.seed()
        self.assertIsNone(self.asr.transcribe.call_args.kwargs["language"])
        for text in ("候选一", "候选二"):
            self.window(segment(text), language="en")
            self.pipe.recognize_live(self.pcm, 600, overlap_ms=400)
            self.assertEqual(self.pipe._previous, (1000, "ja", "明日"))
            self.assertEqual(self.pipe._last_window, initial)
        self.window(segment("明日", 0, 0.4), segment("です", 0.5, 0.9))
        result = self.pipe.recognize_live(self.pcm, 600, overlap_ms=400)
        self.assertEqual(result, LiveRecognition("ja", ((1100, 1500, "です"),)))
        pending = self.pipe.commit_live(result)
        self.assertEqual(self.pipe._last_window, initial)
        self.pipe.translate_text.assert_called_once_with("明日", "")
        self.assertEqual(list(pending), [Cue(1100, 1500, "です", "译文")])
        self.pipe.translate_text.assert_called_with("です", "明日")
        self.assertEqual(self.asr.transcribe.call_count, 4)

    def test_staged_and_streaming_outputs_match_across_language_switch(self):
        direct = Pipeline.from_engines(self.asr, Mock(), context=True)
        direct.translate_text = Mock(return_value="译文")
        for offset, language in [(0, "en"), (1000, "zh"), (2000, "ja")]:
            self.window(segment("A", 0, 0.5), segment("B", 0.5), language=language)
            expected = list(direct.transcribe_pcm(self.pcm, offset, live=True))
            candidate = self.pipe.recognize_live(self.pcm, offset)
            self.assertEqual(list(self.pipe.commit_live(candidate)), expected)
            self.assertEqual(self.pipe._last_window, direct._last_window)
            self.assertEqual(self.pipe._previous, direct._previous)
        self.assertEqual(
            self.pipe.translate_text.call_args_list, [call("A", ""), call("B", "A")] * 2
        )

    def test_only_disposable_drafts_limit_decode_work(self):
        self.window(segment("The first half"), language="en")
        self.pipe.recognize_live(self.pcm, draft=True)
        args = self.asr.transcribe.call_args.kwargs
        self.assertEqual(args["beam_size"], 1)
        self.assertEqual(args["temperature"], 0.0)
        self.assertEqual(args["max_new_tokens"], 48)
        self.assertIsNone(self.pipe._previous)
        self.pipe.recognize_live(self.pcm)
        args = self.asr.transcribe.call_args.kwargs
        self.assertEqual(args["beam_size"], 3)
        self.assertNotIn("max_new_tokens", args)
        self.assertNotIn("temperature", args)

    def test_parallel_english_openings_do_not_copy_the_previous_ending(self):
        first = "Well, we could choose a train."
        second = "We could choose a boat."
        follow = "It seats four."
        for i, text in enumerate((first, second, follow)):
            candidate = LiveRecognition("en", ((i * 1000, (i + 1) * 1000, text),))
            list(self.pipe.commit_live(candidate))
        self.assertEqual(
            self.pipe.translate_text.call_args_list,
            [call(first, ""), call(second, ""), call(follow, second)],
        )
        self.assertEqual(self.pipe._last_window[0].source_text, follow)

    def test_two_shared_words_or_partial_word_do_not_block_context(self):
        prior = "A new computer."
        text = "A new commute."
        for i, line in enumerate((prior, text)):
            list(
                self.pipe.commit_live(
                    LiveRecognition("en", ((i * 1000, (i + 1) * 1000, line),))
                )
            )
        self.pipe.translate_text.assert_called_with(text, prior)

    def test_decode_failure_does_not_replace_last_confirmed_window(self):
        initial = self.seed()

        def failed():
            yield segment("未完成")
            raise RuntimeError("decoder stopped")

        self.asr.transcribe.return_value = failed(), SimpleNamespace(language="ja")
        with self.assertRaisesRegex(RuntimeError, "decoder stopped"):
            self.pipe.recognize_live(self.pcm, 1000)
        self.assertEqual(self.pipe._last_window, initial)
        self.assertEqual(self.pipe._previous, (1000, "ja", "明日"))
        self.pipe.translate_text.assert_called_once()

    def test_empty_input_is_noop_and_silence_only_clears_overlap_on_commit(self):
        initial = self.seed()
        self.assertEqual(list(self.pipe.commit_live(self.pipe.recognize_live(b""))), [])
        self.assertEqual(self.pipe._last_window, initial)
        self.asr.transcribe.assert_called_once()
        self.window()
        silence = self.pipe.recognize_live(self.pcm, 1000)
        self.assertEqual(self.pipe._last_window, initial)
        self.assertEqual(list(self.pipe.commit_live(silence)), [])
        self.assertEqual(self.pipe._last_window, [])
        self.assertEqual(self.pipe._previous, (1000, "ja", "明日"))

    def test_engine_sessions_have_independent_history_and_validate_target(self):
        self.seed()
        other = Pipeline.from_engines(self.asr, self.pipe.mt, source="en", target="en")
        self.assertIsNone(other._previous)
        self.assertEqual(other._last_window, [])
        self.assertIs(other.mt, self.pipe.mt)
        self.assertIs(other.asr, self.asr)
        self.assertEqual(other.source, "en")
        with self.assertRaisesRegex(ValueError, "unsupported translation target"):
            Pipeline.from_engines(self.asr, self.pipe.mt, target="auto")
