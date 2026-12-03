import argparse
import unittest
from unittest.mock import patch

from voxora_core.cli import add_model_args, build_pipeline


class AppleSilicon(unittest.TestCase):
    def test_mps_is_opt_in(self):
        parser = argparse.ArgumentParser()
        add_model_args(parser)
        self.assertEqual(parser.parse_args([]).asr_device, "cpu")
        args = parser.parse_args(
            ["--asr", "weights", "--mt", "translate.gguf", "--asr-device", "mps"]
        )
        with patch("voxora_core.cli.Pipeline") as pipeline:
            build_pipeline(args)
        self.assertEqual(pipeline.call_args.kwargs["asr_device"], "mps")
