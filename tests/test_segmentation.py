import importlib.util
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, call, patch

from voxora_core import Cue, Pipeline
from voxora_core.segmentation import merge_fragments


class Merging(TestCase):
    def test_english_joins_across_a_preposition_or_split_name_only(self):
        parts = [
            (10, 710, "Hello."),
            (710, 1900, "We went to"),
            (2150, 3600, "Boston."),
            (3600, 5300, "We saw the Golden"),
            (5300, 6200, "Gate Bridge."),
            (6200, 6400, "Yes"),
            (6400, 6800, "thanks"),
        ]
        merged = list(merge_fragments(parts, "en"))
        self.assertEqual(
            merged,
            [
                parts[0],
                (710, 3600, "We went to Boston."),
                (3600, 6200, "We saw the Golden Gate Bridge."),
                *parts[-2:],
            ],
        )

    def test_boundaries_limit_the_whole_group(self):
        first = (100, 2000, "Wait for")
        for start, end in ((1999, 3000), (2251, 3000), (2000, 9101)):
            with self.subTest(start=start, end=end):
                parts = [first, (start, end, "me.")]
                self.assertEqual(list(merge_fragments(parts, "en")), parts)
        parts = [first, (2250, 9100, "me at"), (9100, 9990, "home.")]
        self.assertEqual(
            list(merge_fragments(parts, "en")),
            [(100, 9100, "Wait for me at"), parts[2]],
        )

    def test_chinese_units_predicates_and_time_phrases_keep_all_characters(self):
        for left, right in (
            ("已经过去了十六", "年。"),
            ("有500", "万元的预算。"),
            ("报名人数", "已经达到六百。"),
            ("比如", "五十人通常分成两组。"),
            ("每次有五十人", "通常分成两组。"),
            ("這在十年以前", "還辦不到。"),
        ):
            with self.subTest(left=left):
                parts = [(100, 800, left), (800, 1800, right)]
                self.assertEqual(
                    list(merge_fragments(parts, "zh")), [(100, 1800, left + right)]
                )

    def test_only_join_clear_japanese_continuations(self):
        parts = [(0, 1000, "本を"), (1000, 1550, "読みます。")]
        self.assertEqual(
            list(merge_fragments(parts, "ja")), [(0, 1550, "本を読みます。")]
        )
        for language, left, right in (
            ("ja", "何を？", "はい。"),
            ("ja", "何の", "あ、違います。"),
            ("ja", "先生に", "はい、そうです。"),
            ("ja", "二年生", "三年生です。"),
            ("zh", "昨天回家了", "今天上班"),
            ("en", "Really?”", "of course"),
            ("ko", "한", "문장"),
        ):
            with self.subTest(left=left):
                parts = [(100, 800, left), (800, 1800, right)]
                self.assertEqual(list(merge_fragments(parts, language)), parts)

    def test_merge_reads_one_fragment_ahead(self):
        fragments = iter([(0, 20, "One."), (20, 80, "Two."), (80, 100, "Three.")])
        self.assertEqual(next(merge_fragments(fragments, "en")), (0, 20, "One."))
        self.assertEqual(next(fragments), (80, 100, "Three."))


def recognition(language, *texts):
    return (
        [
            SimpleNamespace(start=i, end=i + 1, text=text)
            for i, text in enumerate(texts)
        ],
        SimpleNamespace(language=language),
    )


@skipUnless(importlib.util.find_spec("numpy"), "install [inference] for PCM input")
class Offline(TestCase):
    def setUp(self):
        self.pipe = Pipeline.__new__(Pipeline)
        self.pipe.source, self.pipe.target = None, "zh"
        self.pipe.context = False
        self.pipe.asr = Mock()
        self.pipe.translate_text = Mock(return_value="译文")
        self.chunks = self.enterContext(patch("voxora_core.audio.chunks"))
        self.chunks.return_value = [(900, bytes(3 * 32000))]
        self.pipe.asr.transcribe.return_value = recognition(
            "en", "Come to", "Paris.", "See you."
        )

    def test_opt_in_before_translation_context_independent_and_auto_detected(self):
        self.assertEqual(len(list(self.pipe.transcribe("file"))), 3)
        for context in (False, True):
            self.pipe.context = context
            self.pipe.translate_text.reset_mock()
            cues = list(self.pipe.transcribe("file", smart=True))
            self.assertEqual(cues[0], Cue(900, 2900, "Come to Paris.", "译文"))
            self.assertEqual(
                self.pipe.translate_text.call_args_list,
                [
                    call("Come to Paris.", ""),
                    call("See you.", "Come to Paris." if context else ""),
                ],
            )
        self.assertEqual(
            len(list(self.pipe.transcribe_pcm(bytes(96000), live=True))), 3
        )

    def test_live_window_can_join_without_touching_questions_or_the_next_turn(self):
        self.pipe.asr.transcribe.return_value = recognition(
            "en", "I thought we could", "meet after work.", "Did you?", "Yes."
        )
        cues = list(
            self.pipe.transcribe_pcm(bytes(4 * 32000), 100, live=True, smart=True)
        )
        self.assertEqual(
            cues[0], Cue(100, 2100, "I thought we could meet after work.", "译文")
        )
        self.assertEqual([c.source_text for c in cues[1:]], ["Did you?", "Yes."])
        self.assertEqual(self.pipe._last_window, cues)

    def test_auto_detected_same_language_keeps_source_segments(self):
        self.pipe.target = "en"
        cues = list(self.pipe.transcribe("file", smart=True))
        self.assertEqual(
            [cue.target_text for cue in cues], ["Come to", "Paris.", "See you."]
        )
        self.pipe.translate_text.assert_not_called()

    def test_window_progress_including_silence_and_no_cross_window_joins(self):
        self.chunks.return_value = [
            (0, bytes(32000)),
            (1000, bytes(32000)),
            (2500, bytes(16000)),
        ]
        self.pipe.asr.transcribe.side_effect = [
            recognition("en", "Come to"),
            recognition("en", "Paris."),
            recognition("en"),
        ]
        events = []
        for cue in self.pipe.transcribe("file", smart=True, progress=events.append):
            events.append(cue.source_text)
        self.assertEqual(events, ["Come to", 1000, "Paris.", 2000, 3000])

    def test_callback_cancellation_clears_history(self):
        self.pipe.context = True
        with self.assertRaises(InterruptedError):
            list(
                self.pipe.transcribe(
                    "file", progress=Mock(side_effect=InterruptedError)
                )
            )
        self.assertIsNone(self.pipe._previous)
