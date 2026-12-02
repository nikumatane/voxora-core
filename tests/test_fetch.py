import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "fetch_models", Path(__file__).parents[1] / "tools" / "fetch_models.py"
)
models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(models)


class FetchTest(unittest.TestCase):
    def test_wrong_digest_leaves_no_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "test.bin"
            with self.assertRaises(ValueError):
                models.fetch(Path(__file__).resolve().as_uri(), dest, "bad")
            self.assertEqual(list(dest.parent.iterdir()), [])

    def test_reuse_verified(self):
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder) / "test.bin"
            src = Path(__file__).resolve()
            sha = hashlib.sha256(src.read_bytes()).hexdigest()
            models.fetch(src.as_uri(), dest, sha)
            with patch.object(models, "urlopen") as request:
                models.fetch(src.as_uri(), dest, sha)
                request.assert_not_called()
