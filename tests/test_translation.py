import argparse
import json
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from voxora_core import LANGUAGES, Pipeline, translate_text
from voxora_core.cli import add_model_args, main


def chat(content=" translation ", finish="stop"):
    mt = Mock()
    mt.create_chat_completion.return_value = {
        "choices": [{"finish_reason": finish, "message": {"content": content}}]
    }
    return mt


def prompt(mt):
    mt.create_chat_completion.assert_called_once()
    return mt.create_chat_completion.call_args.kwargs["messages"][0]["content"]


class TextTranslation(TestCase):
    def test_every_direction_and_same_language_passthrough(self):
        for source, target in product(LANGUAGES, repeat=2):
            with self.subTest(source=source, target=target):
                mt = chat()
                output = translate_text(mt, "cue", source=source, target=target)
                if source == target:
                    self.assertEqual(output, "cue")
                    mt.create_chat_completion.assert_not_called()
                else:
                    self.assertEqual(output, "translation")
                    self.assertIn(f"翻译为{LANGUAGES[target]}", prompt(mt))
                    if target != "zh":
                        self.assertIn(LANGUAGES[source], prompt(mt))

    def test_context_and_translation_only_caller_keep_original_zh_prompt(self):
        session = SimpleNamespace(mt=chat(), target="zh")
        Pipeline.translate_text(session, "何を？", "はい。")
        self.assertEqual(
            prompt(session.mt),
            "〖背景信息〗\nはい。\n请结合背景信息将以下文本翻译为简体中文。\n〖待翻译文本〗\n何を？",
        )

    def test_explicit_source_used_by_pipeline_with_context(self):
        session = Pipeline.__new__(Pipeline)
        session.mt, session.source, session.target = chat(), "en", "ja"
        session.translate_text("Current", "Prior")
        self.assertIn(
            "Prior\n请结合背景信息将以下英语文本翻译为日语。", prompt(session.mt)
        )
        self.assertTrue(prompt(session.mt).endswith("〖待翻译文本〗\nCurrent"))

    def test_other_whisper_sources_and_auto_preserve_target(self):
        for source in ("auto", None, "fr"):
            with self.subTest(source=source):
                mt = chat()
                translate_text(mt, "Bonjour", source=source, target="en")
                self.assertIn("将以下文本翻译为英语", prompt(mt))

    def test_unsupported_target_rejected_even_if_source_matches(self):
        with self.assertRaisesRegex(ValueError, "unsupported translation target"):
            translate_text(None, "cue", source="auto", target="auto")

    def test_empty_and_truncated_results_are_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "empty text"):
            translate_text(chat("  "), "Hello")
        with self.assertRaisesRegex(RuntimeError, "token limit"):
            translate_text(chat("Partial", "length"), "Hello")


class LanguageCatalog(TestCase):
    def test_adding_one_entry_enables_both_directions_and_cli(self):
        with patch.dict(LANGUAGES, {"fr": "法语"}):
            parser = argparse.ArgumentParser()
            add_model_args(parser)
            args = parser.parse_args(["--source", "en", "--target", "fr"])
            mt = chat()
            translate_text(mt, "Hello", source=args.source, target=args.target)
            self.assertIn("将以下英语文本翻译为法语", prompt(mt))
            mt = chat()
            translate_text(mt, "Bonjour", source="fr", target="en")
            self.assertIn("将以下法语文本翻译为英语", prompt(mt))
            with redirect_stdout(StringIO()) as output:
                main(["languages", "--json"])
            self.assertIn({"code": "fr", "name": "法语"}, json.loads(output.getvalue()))

    def test_list_requires_no_models_and_matches_cli(self):
        with (
            patch("voxora_core.cli.build_pipeline") as build,
            redirect_stdout(StringIO()) as output,
        ):
            self.assertEqual(main(["languages", "--json"]), 0)
        build.assert_not_called()
        entries = json.loads(output.getvalue())
        self.assertEqual(
            entries, [{"code": c, "name": n} for c, n in LANGUAGES.items()]
        )
        self.assertTrue({"zh", "en", "ja", "ko"} <= LANGUAGES.keys())
        self.assertNotIn("auto", LANGUAGES)
        parser = argparse.ArgumentParser()
        add_model_args(parser)
        for entry in entries:
            args = parser.parse_args(["--source", "fr", "--target", entry["code"]])
            self.assertEqual((args.source, args.target), ("fr", entry["code"]))
