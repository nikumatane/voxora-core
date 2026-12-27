from unittest import TestCase
from unittest.mock import Mock

from voxora_core import LiveRecognition, Pipeline


class SplitMonths(TestCase):
    def test_rejoin_for_translation_only_in_recent_context(self):
        for language, first, second, gap, expected in [
            ("ja", "去年の十", "一月から", 288, "十一月から"),
            ("zh", "今年1", "2月开始", 32, "12月开始"),
            ("ja", "昨年の１", "１月", 0, "１１月"),
            ("ja", "去年の十", "一月から", 800, "一月から"),
            ("zh", "2021", "1月", 0, "1月"),
            ("ja", "去年の十。", "一月", 0, "一月"),
            ("ja", "去年の十", "三月から", 50, "三月から"),
        ]:
            with self.subTest(first=first, second=second, gap=gap):
                session = Pipeline.from_engines(
                    None, None, source=language, target="en", context=True
                )
                session.translate_text = Mock(return_value="translated")
                cue = LiveRecognition(language, ((0, 800, first),))
                list(session.commit_live(cue))
                cue = LiveRecognition(language, ((800 + gap, 2500, second),))
                for translate in (session.preview_live, session.commit_live):
                    (result,) = translate(cue)
                    self.assertEqual(result.source_text, second)
                    context = first[:-1] if expected != second else first
                    session.translate_text.assert_called_with(expected, context)
