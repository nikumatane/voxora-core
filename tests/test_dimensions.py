from unittest import TestCase
from unittest.mock import Mock

from voxora_core import translate_text
from voxora_core.dimensions import screen_dimensions


class DimensionsTests(TestCase):
    def test_grouped_and_explicit_scales(self):
        for text, pair in [
            (
                "It measures two thousand forty-eight by fifteen thirty-six.",
                "2048 × 1536",
            ),
            (
                "pixels wide by high, twenty forty eight by fifteen thirty six, by four bytes",
                "2048 × 1536",
            ),
            ("Display nineteen twenty by ten eighty", "1920 × 1080"),
            ("resolution twelve eighty by seven hundred twenty", "1280 × 720"),
            ("thirty-eight forty by twenty-one sixty pixels", "3840 × 2160"),
        ]:
            with self.subTest(text=text):
                self.assertIn(pair, screen_dimensions(text))

    def test_skip_ambiguous_and_incomplete_numbers(self):
        for text in (
            "We grew in twenty twenty by twenty percent.",
            "Measure the screen one by one.",
            "pixels twenty forty-eight by fifteen",
            "resolution twenty by thirty pixels",
            "resolution 1920 by 1080",
            "A display changed in twenty ten by twenty.",
        ):
            self.assertEqual(screen_dimensions(text), text)

    def test_only_normalize_translation_input(self):
        text = "Resolution nineteen twenty by ten eighty."
        self.assertEqual(translate_text(None, text, source="en", target="en"), text)
        mt = Mock()
        mt.create_chat_completion.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": "高清"}}]
        }
        translate_text(mt, text, source="en", target="zh")
        prompt = mt.create_chat_completion.call_args.kwargs["messages"][0]["content"]
        self.assertTrue(prompt.endswith("Resolution 1920 × 1080."))
