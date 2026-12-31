from unittest import TestCase
from unittest.mock import Mock

from voxora_core import Glossary, LiveRecognition, Pipeline, translate_text


def stream(*pieces, finish="stop"):
    parts = [({}, None), *(({"content": p}, None) for p in pieces)]
    if finish:
        parts.append(({}, finish))
    return iter(
        {"choices": [{"delta": delta, "finish_reason": reason}]}
        for delta, reason in parts
    )


class StreamTranslation(TestCase):
    def check_echo(self, raw, expected, text="Hello", **options):
        mt = Mock()
        mt.create_chat_completion.return_value = {
            "choices": [{"message": {"content": raw}, "finish_reason": "stop"}]
        }
        self.assertEqual(translate_text(mt, text, **options), expected)
        mt.create_chat_completion.assert_called_once()
        # Include single-character chunks and chunks spanning marker boundaries.
        for size in (1, 4, len(raw)):
            with self.subTest(size=size):
                mt.reset_mock()
                mt.create_chat_completion.return_value = stream(
                    *(raw[i : i + size] for i in range(0, len(raw), size))
                )
                seen = []
                result = translate_text(mt, text, on_update=seen.append, **options)
                self.assertEqual(result, expected)
                mt.create_chat_completion.assert_called_once()
                self.assertEqual(seen[-1], expected)
                # Old words can appear before there is evidence of an echo.
                for partial in seen:
                    self.assertTrue(
                        expected.startswith(partial) or "上文。".startswith(partial),
                        partial,
                    )

    def test_inline_context_echo_uses_the_active_translation_direction(self):
        for marker in (
            "结合背景信息，将以下文本翻译为简体中文：",
            "请结合背景信息,将以下文本翻译为简体中文:",
            "结合背景信息将以下文本翻译为简体中文：",
            "〖待翻译文本〗",
        ):
            with self.subTest(marker=marker):
                self.check_echo(
                    "上文。" + marker + "你好！", "你好！", previous="Prior"
                )
        self.check_echo(
            "上文。结合背景信息，将以下英语文本翻译为日语：こんにちは",
            "こんにちは",
            previous="Prior",
            source="en",
            target="ja",
        )

    def test_glossary_echo_without_a_previous_cue(self):
        glossary = Glossary({"token": "词元", "model": "模型"})
        hints = "术语：model → 模型；token → 词元"
        for raw in [
            hints + "\n模型有词元。",
            "模型有词元。\n" + hints,
            hints.removeprefix("术语：") + "\n模型有词元。",
            "〖背景信息〗\n" + hints + "\n〖待翻译文本〗\n模型有词元。",
        ]:
            self.check_echo(
                raw, "模型有词元。", "The model has tokens.", glossary=glossary
            )

    def test_ordinary_speech_and_explicit_marker_quotes_survive(self):
        marker = "结合背景信息，将以下文本翻译为简体中文："
        for line in (
            "应结合背景信息来理解。",
            "结合背景信息，将以下文本翻译为英语：你好！",
            "术语：模型与词元",
        ):
            self.check_echo(line, line, previous="Prior")
        quote = marker + "你好！"
        self.check_echo(quote, quote, text="Read " + quote, previous="Prior")
        self.check_echo(quote, quote)
        self.check_echo(
            "术语：token → 词元",
            "术语：token → 词元",
            text="Read 术语：token → 词元",
            glossary=Glossary({"token": "词元"}),
        )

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

    def test_echoed_context_does_not_expose_instructions_in_incremental_or_final_text(
        self,
    ):
        mt = Mock()
        marker = "请结合背景信息将以下文本翻译为简体中文。\n〖待翻译文本〗"
        for echoed in ["〖背景信息〗\n今天", "好的。\n" + marker + "\n今天"]:
            seen = []
            mt.create_chat_completion.return_value = stream(*echoed)
            self.assertEqual(
                translate_text(mt, "today", previous="good", on_update=seen.append),
                "今天",
            )
            self.assertEqual(seen[-1], "今天")
            self.assertFalse(any("请结" in t or "〖" in t for t in seen))
            mt.create_chat_completion.return_value = {
                "choices": [{"message": {"content": echoed}, "finish_reason": "stop"}]
            }
            self.assertEqual(translate_text(mt, "today", previous="good"), "今天")
        mt.create_chat_completion.return_value = stream("〖背景信息〗")
        self.assertEqual(
            translate_text(
                mt, "read 〖背景信息〗", previous="good", on_update=lambda _: None
            ),
            "〖背景信息〗",
        )
