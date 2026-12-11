import hashlib
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from voxora_core import models


def asset(name, data):
    return models.Asset(name, len(data), hashlib.sha256(data).hexdigest())


class CatalogTest(unittest.TestCase):
    def test_medium_uses_shared_translation_weights(self):
        with TemporaryDirectory() as tmp:
            catalog = models.status("live", Path(tmp))
        profiles = {p["id"]: p for p in catalog["profiles"]}
        self.assertEqual(tuple(profiles), models.PROFILES)
        self.assertEqual(catalog["selected"], "small")
        self.assertEqual(profiles["medium"]["bytes"], 2879003895)
        self.assertEqual(profiles["medium"]["name"], "Whisper Medium")


class FetchTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())) / "本地 models"
        self.enterContext(patch.dict(os.environ, VOXORA_MODELS=str(self.root)))
        self.urlopen = self.enterContext(patch.object(models, "urlopen"))
        self.enterContext(
            patch.multiple(
                models,
                _ASR={p: (asset("model.bin", p.encode()),) for p in models.PROFILES},
                _COMMON=(),
                _MT=asset("translate.gguf", b"mt"),
            )
        )

    def cli(self, *args):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(models.main(list(args)), 0)
        return [json.loads(line) for line in out.getvalue().splitlines()]

    def test_status_and_default_paths_do_not_create_files(self):
        (state,) = self.cli("list", "--client", "live")
        self.assertEqual(state["directory"], str(self.root))
        self.assertEqual(state["selected"], "small")
        self.assertEqual([p["missing_bytes"] for p in state["profiles"]], [6, 7, 8])
        self.assertEqual(
            models.selected_paths("pot"),
            (self.root / "whisper-small", self.root / "translate.gguf"),
        )
        self.assertFalse(self.root.exists())
        self.urlopen.assert_not_called()

    def test_download_progress_reuse_selection_and_client_isolation(self):
        self.urlopen.side_effect = [
            io.BytesIO(b"base"),
            io.BytesIO(b"mt"),
            io.BytesIO(b"small"),
        ]
        steps = self.cli("install", "--profile", "base", "--host", "modelscope")
        self.assertEqual(steps[0]["done"], 0)
        self.assertEqual(steps[-1], {"file": "translate.gguf", "done": 6, "total": 6})
        self.assertEqual(
            self.urlopen.call_args_list[0].args[0],
            "https://www.modelscope.cn/models/Systran/faster-whisper-base/resolve/master/model.bin",
        )
        self.assertIn(
            "/Tencent-Hunyuan/Hy-MT3-1.8B-GGUF/", self.urlopen.call_args.args[0]
        )
        state = models.status("live")
        self.assertEqual(state["selected"], "small")
        self.assertTrue(state["profiles"][0]["installed"])
        self.assertEqual(state["profiles"][1]["missing_bytes"], 5)
        (selected,) = self.cli("select", "--profile", "base", "--client", "live")
        self.assertEqual(selected["selected"], "base")
        models.install("base")
        models.install("small")
        self.assertEqual(self.urlopen.call_count, 3)
        self.assertIn(
            "huggingface.co/Systran/faster-whisper-small/",
            self.urlopen.call_args.args[0],
        )
        self.assertEqual(models.selected_paths("pot")[0].name, "whisper-small")
        self.assertEqual(models.selected_paths("live")[0].name, "whisper-base")

    def test_medium_reuses_translation_and_requires_explicit_selection(self):
        self.urlopen.side_effect = [
            io.BytesIO(b"small"),
            io.BytesIO(b"mt"),
            io.BytesIO(b"medium"),
        ]
        models.install("small")
        self.cli("install", "--profile", "medium", "--host", "modelscope")
        self.assertEqual(self.urlopen.call_count, 3)
        self.assertIn("/Systran/faster-whisper-medium/", self.urlopen.call_args.args[0])
        self.assertEqual(models.status("live")["selected"], "small")
        self.cli("select", "--profile", "medium", "--client", "live")
        self.assertEqual(models.selected_paths("live")[0].name, "whisper-medium")
        self.assertEqual(models.selected_paths("pot")[0].name, "whisper-small")

    def test_wrong_digest_leaves_no_weights(self):
        self.urlopen.return_value = io.BytesIO(b"oops")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            models.install("base")
        self.assertEqual(list((self.root / "whisper-base").iterdir()), [])

    def test_cancel_during_file_removes_temp_and_keeps_selection(self):
        self.urlopen.return_value = io.BytesIO(b"ba")

        def cancel(file, done, total):
            if done:
                raise InterruptedError

        with self.assertRaises(InterruptedError):
            models.install("base", progress=cancel)
        self.assertEqual(list((self.root / "whisper-base").iterdir()), [])
        self.assertEqual(models.status("live")["selected"], "small")

    def test_missing_or_damaged_file_cannot_replace_active_profile(self):
        self.urlopen.side_effect = [io.BytesIO(b"base"), io.BytesIO(b"mt")]
        models.install("base")
        models.select("pot", "base")
        with self.assertRaises(FileNotFoundError):
            models.select("pot", "small")
        bad = self.root / "whisper-small" / "model.bin"
        bad.parent.mkdir()
        bad.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            models.select("pot", "small")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            models.install("small")
        self.assertEqual(models.status("pot")["selected"], "base")
        self.assertEqual(bad.read_bytes(), b"wrong")
        self.assertEqual(self.urlopen.call_count, 2)
