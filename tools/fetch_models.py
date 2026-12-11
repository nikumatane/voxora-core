"""Download a profile into the original repository-local models directory."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voxora_core.models import HOSTS, PROFILES, install


def main():
    parser = argparse.ArgumentParser(description="Prepare local Voxora models.")
    parser.add_argument("--dir", type=Path, default=Path("models"))
    parser.add_argument("--host", choices=HOSTS, default="huggingface")
    parser.add_argument("--profile", choices=PROFILES, default="small")
    args = parser.parse_args()
    current = None

    def report(file, done, total):
        nonlocal current
        if current != file:
            print(f"[{done / total:.0%}] Preparing {file}", flush=True)
            current = file

    try:
        install(args.profile, args.dir, args.host, report)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"fetch_models: {exc}\n")
    print("Verified", args.dir)


if __name__ == "__main__":
    main()
