import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from voxora_core import Glossary, LiveRecognition, Pipeline, translate_text
from voxora_core.cli import add_model_args, build_pipeline


class GlossaryTests(TestCase):
    def test_local_glossary_reaches_pipeline_without_previous_caption(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        terms = root / "英译中 AI.json"
        terms.write_text(
            '{"token":"词元", "access token":"访问令牌"}', encoding="utf-8-sig"
        )
        parser = argparse.ArgumentParser()
        add_model_args(parser)
        args = parser.parse_args(
            ["--asr", "model", "--mt", "mt", "--glossary", str(terms)]
        )
        with patch("voxora_core.cli.Pipeline") as create:
            build_pipeline(args)
            self.assertFalse(create.call_args.kwargs["context"])
            glossary = create.call_args.kwargs["glossary"]
            self.assertEqual(
                glossary.hints("Access tokens and tokens"),
                "access token → 访问令牌；token → 词元",
            )
            terms.unlink()
            args.source = args.target
            build_pipeline(args)
            self.assertIsNone(create.call_args.kwargs["glossary"])

    def test_invalid_glossary_fails_before_model_init(self):
        path = Path(self.enterContext(TemporaryDirectory())) / "terms.json"
        parser = argparse.ArgumentParser()
        add_model_args(parser)
        args = parser.parse_args(
            ["--asr", "model", "--mt", "mt", "--glossary", str(path)]
        )
        with patch("voxora_core.cli.Pipeline") as create:
            for raw in (None, b"\xff", b"[", b'{"key":"x","key":"y"}', b'{"key":5}'):
                if raw is not None:
                    path.write_bytes(raw)
                with (
                    self.subTest(raw=raw),
                    self.assertRaisesRegex(ValueError, "术语表"),
                ):
                    build_pipeline(args)
            create.assert_not_called()

    def test_only_matching_terms_longest_first(self):
        g = Glossary({"memory": "内存", "memory footprint": "内存占用", "bit": "位"})
        self.assertEqual(
            g.hints("Memory footprint in bits or bits"),
            "memory footprint → 内存占用；bit → 位",
        )
        self.assertEqual(g.hints("rabbit bitwise"), "")
        self.assertEqual(Glossary({"ログ": "日志"}).hints("ログ情報"), "ログ → 日志")

    def test_file_and_prompt_size_limits(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "example.json"
            path.write_text('{"GPU":"图形处理器"}', encoding="utf-8")
            self.assertIn("图形处理器", Glossary.load(path).hints("GPU"))
        for obj in ([], {}, {"": "x"}, {"a": 0}, {"x": "x\ny"}, {"A": "a", "a": "b"}):
            with self.assertRaises(ValueError):
                Glossary(obj)
        g = Glossary({str(i): "词" for i in range(10)})
        self.assertEqual(g.hints("1 2 3 4 5 6 7 8").count("→"), 6)

    def test_context_and_cues_do_not_inherit_previous_hints(self):
        mt = Mock()
        mt.create_chat_completion.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": "译文"}}]
        }
        g = Glossary({"bytes": "字节", "pixel": "像素"})
        p = Pipeline.from_engines(None, mt, source="en", context=True, glossary=g)
        list(p.commit_live(LiveRecognition("en", ((0, 500, "bytes"),))))
        r = LiveRecognition("en", ((500, 800, "pixels"),))
        for method in (p.preview_live, p.commit_live):
            list(method(r))
            prompt = mt.create_chat_completion.call_args.kwargs["messages"][0][
                "content"
            ]
            self.assertIn("bytes\n术语：pixel → 像素", prompt)
            self.assertNotIn("字节", prompt)
        translate_text(mt, "unrelated", glossary=g)
        self.assertNotIn(
            "术语", mt.create_chat_completion.call_args.kwargs["messages"][0]["content"]
        )
