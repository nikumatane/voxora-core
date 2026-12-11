"""Shared, explicit model setup for Live and Pot. Only install() opens the network."""

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple
from urllib.request import urlopen

CLIENTS = ("live", "pot")
HOSTS = ("huggingface", "modelscope")
TRANSLATION = "Hy-MT3 1.8B Q4_K_M"
Progress = Callable[[str, int, int], None]


class Asset(NamedTuple):
    name: str
    size: int
    digest: str


# All mirrors must match these byte counts and SHA-256 digests.
_ASR = {
    "base": (
        Asset(
            "config.json",
            2309,
            "56a6d8110d311f19c8f0471e562832c7527f146b567275bfca59fcf7c184da9a",
        ),
        Asset(
            "model.bin",
            145217532,
            "d01c3014881c9c6f3133c182f3d2887eb6ca1c789a7538c5c007196857a0a6a9",
        ),
    ),
    "small": (
        Asset(
            "config.json",
            2370,
            "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828",
        ),
        Asset(
            "model.bin",
            483546902,
            "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",
        ),
    ),
    "medium": (
        Asset(
            "config.json",
            2257,
            "3622a2ddc41ec0e0fd4e68c13c6830f03b90c38d89aaad184de02c8c642cf807",
        ),
        Asset(
            "model.bin",
            1527906378,
            "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae",
        ),
    ),
}
PROFILES = tuple(_ASR)
_COMMON = (
    Asset(
        "tokenizer.json",
        2203239,
        "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
    ),
    Asset(
        "vocabulary.txt",
        459861,
        "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
    ),
)
_MT = Asset(
    "Hy-MT3-1.8B-Q4_K_M.gguf",
    1348432160,
    "bae6e591103654ff43ef0de7d1492f6e6df1f955505f6bb2cc52e86fc399a942",
)


def model_directory(directory: Path | None = None) -> Path:
    explicit = directory or os.getenv("VOXORA_MODELS")
    if explicit:
        return Path(explicit).expanduser().absolute()
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Voxora/models"
    if sys.platform == "win32":
        root = os.getenv("LOCALAPPDATA") or Path.home() / "AppData/Local"
        return Path(root) / "Voxora/models"
    root = os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share"
    return Path(root) / "voxora/models"


def _marker(root: Path, client: str) -> Path:
    if client not in CLIENTS:
        raise ValueError(f"Unknown client: {client}")
    return root / f".voxora-{client}-profile"


def _selected(root: Path, client: str) -> str:
    path = _marker(root, client)
    if not path.exists():
        return "small"
    profile = path.read_text(encoding="utf-8").strip()
    if profile not in _ASR:
        raise ValueError(f"Invalid model selection: {path}")
    return profile


def selected_paths(client: str, directory: Path | None = None) -> tuple[Path, Path]:
    """Resolve a user's selection without creating files or downloading weights."""
    root = model_directory(directory)
    return root / f"whisper-{_selected(root, client)}", root / _MT.name


def _assets(profile: str) -> list[Asset]:
    if profile not in _ASR:
        raise ValueError(f"Unknown model profile: {profile}")
    files = [
        Asset(f"whisper-{profile}/{a.name}", a.size, a.digest)
        for a in _ASR[profile] + _COMMON
    ]
    return [*files, _MT]


def status(client: str, directory: Path | None = None) -> dict:
    """A fast inventory. Full integrity checks run on install and select."""
    root = model_directory(directory)
    profiles = []
    for profile in _ASR:
        assets = _assets(profile)
        missing = 0
        for asset in assets:
            path = root / asset.name
            if not path.is_file() or path.stat().st_size != asset.size:
                missing += asset.size
        profiles.append(
            {
                "id": profile,
                "name": f"Whisper {profile.title()}",
                "installed": missing == 0,
                "bytes": sum(a.size for a in assets),
                "missing_bytes": missing,
            }
        )
    return {
        "selected": _selected(root, client),
        "profiles": profiles,
        "translation": TRANSLATION,
        "directory": str(root),
    }


def _url(host: str, profile: str, asset: Asset) -> str:
    if host == "modelscope":
        root, org, branch = (
            "https://www.modelscope.cn/models",
            "Tencent-Hunyuan",
            "master",
        )
    else:
        root, org, branch = "https://huggingface.co", "tencent", "main"
    repo = (
        f"{org}/Hy-MT3-1.8B-GGUF"
        if asset == _MT
        else f"Systran/faster-whisper-{profile}"
    )
    return f"{root}/{repo}/resolve/{branch}/{Path(asset.name).name}"


def _verify(path: Path, asset: Asset):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != asset.digest:
            raise ValueError(f"SHA256 mismatch: {asset.name}")


def install(
    profile: str,
    directory: Path | None = None,
    host: str = "huggingface",
    progress: Progress | None = None,
) -> None:
    """Download missing assets, preserving verified files and the current selections."""
    if host not in HOSTS:
        raise ValueError(f"Unknown download host: {host}")
    root = model_directory(directory)
    assets = _assets(profile)
    total = sum(a.size for a in assets)
    done = 0
    for asset in assets:
        path = root / asset.name
        if progress:
            progress(asset.name, done, total)
        if path.exists():
            _verify(path, asset)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
                with urlopen(_url(host, profile, asset), timeout=90) as stream:
                    while data := stream.read(4 * 1024 * 1024):
                        if tmp.tell() + len(data) > asset.size:
                            raise ValueError(f"Unexpected download size: {asset.name}")
                        tmp.write(data)
                        if progress and tmp.tell() < asset.size:
                            progress(asset.name, done + tmp.tell(), total)
                tmp.close()
                staged = Path(tmp.name)
                _verify(staged, asset)
                staged.replace(path)
        done += asset.size
        if progress:
            progress(asset.name, done, total)


def select(client: str, profile: str, directory: Path | None = None) -> dict:
    """Check every file before atomically replacing this client's preference."""
    root = model_directory(directory)
    marker = _marker(root, client)
    for asset in _assets(profile):
        _verify(root / asset.name, asset)
    with NamedTemporaryFile(dir=root, delete_on_close=False) as tmp:
        tmp.write(profile.encode())
        tmp.close()
        Path(tmp.name).replace(marker)
    return status(client, root)


def _report(file, done, total):
    print(json.dumps({"file": file, "done": done, "total": total}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Manage local Voxora models.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("list", "install", "select"):
        command = commands.add_parser(name)
        command.add_argument("--dir", type=Path)
        command.add_argument("--client", choices=CLIENTS, default="live")
        if name != "list":
            command.add_argument("--profile", choices=PROFILES, required=True)
        if name == "install":
            command.add_argument("--host", choices=HOSTS, default="huggingface")
    args = parser.parse_args(argv)
    try:
        if args.command == "install":
            install(args.profile, args.dir, args.host, _report)
        elif args.command == "select":
            print(json.dumps(select(args.client, args.profile, args.dir)))
        else:
            print(json.dumps(status(args.client, args.dir)))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"voxora-models: {exc}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
