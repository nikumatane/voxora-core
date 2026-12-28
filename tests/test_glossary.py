from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from voxora_core import Glossary, LiveRecognition, Pipeline, translate_text


class GlossaryTests(TestCase):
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
