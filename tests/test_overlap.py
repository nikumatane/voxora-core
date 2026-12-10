import importlib.util
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, call

from voxora_core import Cue, Pipeline


def segment(*timed_words):
    words = [
        SimpleNamespace(start=start / 1000, end=end / 1000, word=word)
        for start, end, word in timed_words
    ]
    return SimpleNamespace(
        start=words[0].start,
        end=words[-1].end,
        text="".join(w.word for w in words),
        words=words,
    )


@skipUnless(importlib.util.find_spec("numpy"), "install [inference] for PCM input")
class LiveOverlap(TestCase):
    def setUp(self):
        self.pipe = Pipeline.__new__(Pipeline)
        self.pipe.source, self.pipe.target = None, "zh"
        self.pipe.context = False
        self.pipe._previous = None
        self.pipe.asr = Mock()
        self.pipe.translate_text = Mock(return_value="译文")

    def decode(self, offset, *segments, language="ja", **options):
        self.pipe.asr.transcribe.return_value = (
            segments,
            SimpleNamespace(language=language),
        )
        return list(self.pipe.transcribe_pcm(bytes(32000), offset, **options))

    def test_default_preserves_file_vad_and_live_skips_second_pass(self):
        line = segment((0, 1000, "はい。"))
        self.assertEqual(self.decode(0, line), [Cue(0, 1000, "はい。", "译文")])
        kwargs = self.pipe.asr.transcribe.call_args.kwargs
        self.assertTrue(kwargs["vad_filter"])
        self.assertNotIn("temperature", kwargs)
        self.assertFalse(kwargs.get("word_timestamps", False))
        self.decode(0, line, live=True)
        kwargs = self.pipe.asr.transcribe.call_args.kwargs
        self.assertFalse(kwargs["vad_filter"])
        self.assertNotIn("temperature", kwargs)
        self.assertFalse(kwargs.get("word_timestamps", False))
        self.assertEqual(
            self.decode(1000, line, live=True), [Cue(1000, 2000, "はい。", "译文")]
        )

    def test_auto_detection_skips_same_language_and_resets_context_on_switch(self):
        self.pipe.context = True
        self.pipe.target = "en"
        first = self.decode(0, segment((0, 1000, "Yes")), language="en")
        self.assertEqual(first, [Cue(0, 1000, "Yes", "Yes")])
        self.pipe.translate_text.assert_not_called()
        self.decode(1000, segment((0, 1000, "本当？")), language="ja")
        self.decode(2000, segment((0, 1000, "はい。")), language="ja")
        self.decode(3000, segment((0, 1000, "确定吗？")), language="zh")
        self.assertEqual(
            self.pipe.translate_text.call_args_list,
            [call("本当？", ""), call("はい。", "本当？"), call("确定吗？", "")],
        )

    def test_trimmed_mixed_script_prefix_is_not_translated_twice_without_context(self):
        self.decode(0, segment((0, 1000, "駅はTokyo、東口。")), live=True)
        new = segment((0, 180, " TOKYO"), (180, 400, "東口！"), (440, 850, "です。"))
        cues = self.decode(600, new, live=True, overlap_ms=400)
        self.assertEqual(cues, [Cue(1040, 1450, "です。", "译文")])
        self.assertTrue(self.pipe.asr.transcribe.call_args.kwargs["word_timestamps"])
        self.assertEqual(self.pipe.asr.transcribe.call_args.kwargs["temperature"], 0.0)
        self.assertEqual(
            self.pipe.translate_text.call_args_list,
            [call("駅はTokyo、東口。", ""), call("です。", "")],
        )

    def test_whole_duplicate_dropped_but_later_repetition_keeps_context(self):
        self.pipe.context = True
        self.decode(0, segment((600, 1000, "そうです")), live=True)
        repeated = segment((0, 400, "そうです。"))
        fresh = segment((410, 850, "そうです。"))
        cues = self.decode(600, repeated, fresh, live=True, overlap_ms=400)
        self.assertEqual(cues, [Cue(1010, 1450, "そうです。", "译文")])
        self.assertEqual(
            self.pipe.translate_text.call_args_list,
            [call("そうです", ""), call("そうです。", "そうです")],
        )

    def test_word_straddling_overlap_or_changing_language_is_not_trimmed(self):
        for language, end in [("ja", 420), ("en", 250)]:
            with self.subTest(language=language):
                self.decode(0, segment((0, 1000, "OK")), live=True)
                line = segment((0, end, "OK"), (450, 900, " now"))
                cues = self.decode(
                    600, line, language=language, live=True, overlap_ms=400
                )
                self.assertEqual([cue.source_text for cue in cues], ["OK now"])

    def test_repeated_word_in_previously_untranscribed_audio_is_kept(self):
        # The previous window ended at 1000 ms but its last cue ended at 750.
        self.decode(0, segment((0, 750, "はい")), live=True)
        fresh = segment((200, 300, "はい"), (410, 900, "、どうぞ"))
        cues = self.decode(600, fresh, live=True, overlap_ms=400)
        self.assertEqual(cues, [Cue(800, 1500, "はい、どうぞ", "译文")])

    def test_previously_missing_reply_inside_overlap_survives(self):
        self.decode(0, segment((0, 1000, "いつ？")), live=True)
        reply = segment((80, 350, "明日"))
        cues = self.decode(600, reply, live=True, overlap_ms=400)
        self.assertEqual(cues, [Cue(680, 950, "明日", "译文")])

    def test_match_only_the_cue_at_the_same_time(self):
        self.decode(0, segment((800, 1000, "はい")), live=True)
        earlier = segment((0, 150, "はい"))
        repeated = segment((200, 400, "はい"))
        cues = self.decode(600, earlier, repeated, live=True, overlap_ms=400)
        self.assertEqual(cues, [Cue(600, 750, "はい", "译文")])

    def test_two_prior_cues_can_be_repeated_in_a_single_segment(self):
        self.decode(
            0, segment((0, 800, "駅です")), segment((800, 1000, "では")), live=True
        )
        repeated = segment((0, 200, "駅です"), (200, 400, "では"), (400, 900, "また"))
        cues = self.decode(600, repeated, live=True, overlap_ms=400)
        self.assertEqual(cues, [Cue(1000, 1500, "また", "译文")])

    def test_partial_word_or_number_suffix_is_not_a_match(self):
        for previous, fresh in [("weekend", "end"), ("13", "3")]:
            with self.subTest(previous=previous):
                self.decode(0, segment((0, 1000, previous)), live=True)
                cues = self.decode(
                    600, segment((0, 400, fresh)), live=True, overlap_ms=400
                )
                self.assertEqual(cues[0].source_text, fresh)

    def test_invalid_overlap_is_rejected_before_inference(self):
        for live, duration in [(False, 1), (True, -1), (True, 1001)]:
            with self.subTest(live=live, ms=duration), self.assertRaises(ValueError):
                self.decode(0, live=live, overlap_ms=duration)
        self.pipe.asr.transcribe.assert_not_called()
