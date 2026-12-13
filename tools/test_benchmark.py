"""Small, model-free integration tests for the file benchmark."""

import csv
import json
import os
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import benchmark

from voxora_core import Cue


class Stub:
    def __init__(self, *_args, context, **_kwargs):
        self.context = context

    def transcribe(self, path, *, smart):
        yield Cue(0, 500, "source only", f"{smart} {self.context}")
        yield Cue(700, 900, "test", "New\nYork")


def stub_worker(args, job):
    # Executed in a fresh Python interpreter, without any inference dependencies.
    with patch.object(benchmark, "Pipeline", Stub):
        return {**benchmark.measure(args, job), "pid": os.getpid()}


class Benchmark(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.args = Namespace(
            manifest=root / "cases.json",
            output=root / "new",
            asr=root,
            mt=root / "stub.gguf",
            asr_device="cpu",
            bilingual=True,
        )
        self.args.mt.touch()
        (root / "test.mp4").touch()
        self.case = {
            "id": "clip",
            "media": "test.mp4",
            "source": "ja",
            "targets": ["ja", "en"],
            "checks": {"en": [["New York", "nyc"], ["source only"], ["true"]]},
        }
        self.args.manifest.write_text(json.dumps([self.case]))

    def test_process_isolation_modes_scoring_and_non_overwrite(self):
        with patch.object(benchmark, "measure", stub_worker):
            benchmark.run(self.args)
        results = json.loads((self.args.output / "summary.json").read_text())
        self.assertEqual(len({r["pid"] for r in results}), 4)
        self.assertEqual(
            [r["mode"] for r in results], ["base", "base", "smart", "context"]
        )
        self.assertEqual([r["hits"] for r in results], [None, 1, 2, 2])
        self.assertEqual(results[2]["matched_cues"], [2, None, 1])
        with (self.args.output / "summary.csv").open(encoding="utf-8-sig") as csvfile:
            self.assertEqual(len(list(csv.DictReader(csvfile))), 4)
        for row, text in zip(
            results,
            ["False False", "False False", "True False", "True True"],
            strict=True,
        ):
            self.assertLessEqual(row["first_s"], row["process_s"])
            self.assertIn(
                "source only\n" + text, (self.args.output / row["srt"]).read_text()
            )
        with self.assertRaises(FileExistsError):
            benchmark.run(self.args)

    def test_invalid_cases_fail_before_output(self):
        for override in [
            {"id": "../escape"},
            {"id": "CLIP"},
            {"media": "missing.mp4"},
            {"targets": ["ja", "ja"]},
            {"targets": ["zz"]},
            {"checks": {"ja": ["wrong"]}},
            {"checks": {"zh": [["no"]]}},
        ]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.args.manifest.write_text(
                    json.dumps([self.case, {**self.case, "id": "next", **override}])
                )
                benchmark.run(self.args)
            self.assertFalse(self.args.output.exists())

    def test_silent_input_has_no_first_cue(self):
        self.args.output.mkdir()
        with patch.object(benchmark, "Pipeline") as factory:
            factory.return_value.transcribe.return_value = iter(())
            result = benchmark.measure(
                self.args, next(benchmark.jobs(self.args.manifest))
            )
        self.assertEqual(result["cues"], 0)
        self.assertIsNone(result["first_s"])


if __name__ == "__main__":
    unittest.main()
