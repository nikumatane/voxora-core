from unittest import TestCase
from unittest.mock import Mock

from voxora_core import LiveRecognition, Pipeline, translate_text


def stream(*pieces, finish="stop"):
    parts = [({}, None), *(({"content": p}, None) for p in pieces)]
    if finish:
        parts.append(({}, finish))
    return iter(
        {"choices": [{"delta": delta, "finish_reason": reason}]}
        for delta, reason in parts
    )


class StreamTranslation(TestCase):
    def test_cumulative_unicode_and_spaces(self):
        mt = Mock()
        mt.create_chat_completion.return_value = stream(" 你", "好", " ", "world ", "")
        seen = []
        text = translate_text(mt, "x", on_update=seen.append)
        self.assertEqual(text, "你好 world")
        self.assertEqual(seen, ["你", "你好", text])
        self.assertTrue(mt.create_chat_completion.call_args.kwargs["stream"])

    def test_no_final_for_truncated_or_empty_stream(self):
        for chunks, error in [
            (stream("prefix", finish=None), "finish reason"),
            (stream("prefix", finish="length"), "token limit"),
            (stream(" "), "empty text"),
        ]:
            mt = Mock()
            mt.create_chat_completion.return_value = chunks
            with self.assertRaisesRegex(RuntimeError, error):
                translate_text(mt, "test", on_update=lambda _: None)

    def test_draft_context_stays_local(self):
        mt = Mock()
        mt.create_chat_completion.side_effect = [
            stream("原"),
            stream("草"),
            stream("稿"),
            stream("定稿"),
        ]
        p = Pipeline.from_engines(None, mt, source="ja", context=True)
        seen = []
        first = LiveRecognition("ja", ((0, 1000, "first"),))
        old = list(p.commit_live(first, on_update=seen.append))
        draft = LiveRecognition("ja", ((1000, 1200, "draft"), (1200, 1300, "tail")))
        list(p.preview_live(draft, on_update=seen.append))
        self.assertEqual(p._last_window, old)
        final = LiveRecognition("ja", ((1000, 1900, "final"),))
        list(p.commit_live(final, on_update=seen.append))
        prompts = [
            c.kwargs["messages"][0]["content"]
            for c in mt.create_chat_completion.call_args_list
        ]
        self.assertIn("draft", prompts[2])
        self.assertIn("first", prompts[3])
        self.assertNotIn("tail", prompts[3])
        self.assertEqual(seen, ["原", "草", "稿", "定稿"])

    def test_original_language_skips_model(self):
        seen = []
        self.assertEqual(
            translate_text(None, "x", source="zh", on_update=seen.append), "x"
        )
        self.assertEqual(seen, ["x"])
