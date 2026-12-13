from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from voxora_core import Cue, Pipeline, write_srt
from voxora_core.cli import main


class Subtitles(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "sub.srt"
        self.cue = Cue(3599999, 3600001, "Hello", "你好")

    def test_srt_bilingual(self):
        self.assertEqual(write_srt([self.cue], self.out, True), 1)
        self.assertEqual(
            self.out.read_bytes().decode(),
            "1\n00:59:59,999 --> 01:00:00,001\nHello\n你好\n\n",
        )

    def test_same_language_bilingual_output_has_only_one_line(self):
        write_srt([Cue(0, 1000, "Hello", "Hello")], self.out, bilingual=True)
        self.assertEqual(self.out.read_text().count("Hello"), 1)

    def test_existing_file_is_preserved(self):
        self.out.write_bytes(b"mine")
        with self.assertRaises(FileExistsError):
            write_srt([], self.out)
        self.assertEqual(self.out.read_bytes(), b"mine")

    def test_failure_removes_partial_file(self):
        def interrupted():
            yield self.cue
            raise RuntimeError("interrupted")

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            write_srt(interrupted(), self.out)
        self.assertFalse(self.out.exists())

    def test_no_empty_lines_inside_cue(self):
        write_srt([Cue(0, 20, "", "one\n\ntwo")], self.out)
        self.assertTrue(self.out.read_text().endswith("one two\n\n"))

    def test_invalid_interval(self):
        with self.assertRaises(ValueError):
            Cue(42, 42, "", "test")

    def test_cli_default_path(self):
        media = self.out.with_suffix(".mp4")
        media.touch()
        with patch("voxora_core.cli.build_pipeline") as build:
            build.return_value.transcribe.return_value = [self.cue]
            self.assertEqual(main(["translate", str(media)]), 0)
        self.assertTrue(media.with_suffix(".zh.srt").read_text().endswith("你好\n\n"))

    def test_cli_smart_is_independent_of_context(self):
        media = self.out.with_suffix(".mp4")
        media.touch()
        with patch("voxora_core.cli.build_pipeline") as build:
            build.return_value.transcribe.return_value = [self.cue]
            self.assertEqual(main(["translate", str(media), "--smart"]), 0)
            build.return_value.transcribe.assert_called_once_with(media, smart=True)
            self.assertFalse(build.call_args.args[0].context)

    def test_no_implicit_download(self):
        with self.assertRaisesRegex(FileNotFoundError, "missing local ASR"):
            Pipeline(self.out.parent, self.out)
