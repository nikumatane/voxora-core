"""Explicit setup step. Inference never calls this downloader."""

import argparse
import hashlib
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

WHISPER = {
    "config.json": "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828",
    "model.bin": "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",
    "tokenizer.json": "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
    "vocabulary.txt": "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
}
MT_FILE = "Hy-MT3-1.8B-Q4_K_M.gguf"
MT_HASH = "bae6e591103654ff43ef0de7d1492f6e6df1f955505f6bb2cc52e86fc399a942"


def verify(path, digest):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA256 mismatch for {path}")


def fetch(url, dest, digest):
    if dest.exists():
        verify(dest, digest)
    else:
        print("Downloading", url, flush=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=dest.parent, delete_on_close=False) as tmp:
            with urlopen(url, timeout=90) as source:
                copyfileobj(source, tmp, 1024 * 1024)
            tmp.close()
            path = Path(tmp.name)
            verify(path, digest)
            path.replace(dest)
    print("Verified", dest)


def main():
    parser = argparse.ArgumentParser(
        description="Download Whisper Small and Hy-MT3 1.8B Q4_K_M (~1.84 GB)."
    )
    parser.add_argument("--dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--host", choices=["huggingface", "modelscope"], default="huggingface"
    )
    args = parser.parse_args()
    if args.host == "modelscope":
        root, org, branch = (
            "https://www.modelscope.cn/models",
            "Tencent-Hunyuan",
            "master",
        )
    else:
        root, org, branch = "https://huggingface.co", "tencent", "main"
    for name, digest in WHISPER.items():
        fetch(
            f"{root}/Systran/faster-whisper-small/resolve/{branch}/{name}",
            args.dir / "whisper-small" / name,
            digest,
        )
    fetch(
        f"{root}/{org}/Hy-MT3-1.8B-GGUF/resolve/{branch}/{MT_FILE}",
        args.dir / MT_FILE,
        MT_HASH,
    )


if __name__ == "__main__":
    main()
