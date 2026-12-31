import argparse
import json
import os
import sys
from pathlib import Path
from time import perf_counter

from . import LANGUAGES, Glossary, Pipeline, write_srt


def add_model_args(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--asr",
        type=Path,
        default=os.getenv("VOXORA_ASR"),
        help="local faster-whisper directory (VOXORA_ASR)",
    )
    parser.add_argument(
        "--mt",
        type=Path,
        default=os.getenv("VOXORA_MT"),
        help="local Hy-MT3 GGUF file (VOXORA_MT)",
    )
    parser.add_argument(
        "--source", default="auto", help="Whisper language code or auto"
    )
    parser.add_argument("--target", default="zh", choices=LANGUAGES)
    parser.add_argument(
        "--glossary",
        type=Path,
        help="local UTF-8 JSON mapping source terms to preferred translations",
    )
    parser.add_argument(
        "--context",
        action="store_true",
        help="use the preceding source cue as translation context",
    )
    parser.add_argument(
        "--asr-device",
        default="cpu",
        choices=["cpu", "cuda", "mps"],
        help="Whisper backend (mps is experimental on Apple Silicon)",
    )
    parser.add_argument(
        "--mt-gpu-layers",
        type=int,
        default=-1,
        help="llama.cpp GPU layers (-1 all available, 0 CPU)",
    )


def load_glossary(args) -> Glossary | None:
    if args.source == args.target or not getattr(args, "glossary", None):
        return None
    try:
        return Glossary.load(args.glossary)
    except OSError as exc:
        raise ValueError(
            f"无法读取术语表，请检查文件及访问权限。{exc.strerror}"
        ) from exc
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("术语表需要有效的 UTF-8 JSON 文件。") from exc
    except ValueError as exc:
        raise ValueError(
            "术语表需要 1 至 64 对不重复的原词与译词，每项 1 至 48 个字符。"
        ) from exc


def build_pipeline(args) -> Pipeline:
    if not args.asr or not args.mt:
        raise ValueError("set --asr and --mt or VOXORA_ASR and VOXORA_MT")
    return Pipeline(
        args.asr,
        args.mt,
        source=args.source,
        target=args.target,
        asr_device=args.asr_device,
        mt_gpu_layers=args.mt_gpu_layers,
        context=args.context,
        glossary=load_glossary(args),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Translate speech into local subtitles."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    languages = commands.add_parser(
        "languages", help="list available subtitle languages"
    )
    languages.add_argument(
        "--json", action="store_true", help="print machine-readable JSON"
    )
    translate = commands.add_parser("translate", help="translate the first audio track")
    translate.add_argument("media", type=Path)
    translate.add_argument("-o", "--output", type=Path)
    translate.add_argument("--bilingual", action="store_true")
    translate.add_argument(
        "--smart",
        action="store_true",
        help="join short, unfinished English, Chinese or Japanese fragments before translation",
    )
    add_model_args(translate)
    args = parser.parse_args(argv)
    if args.command == "languages":
        if args.json:
            entries = [{"code": code, "name": name} for code, name in LANGUAGES.items()]
            print(json.dumps(entries))
        else:
            for code, name in LANGUAGES.items():
                print(f"{code}\t{name}")
        return 0

    suffix = ".bilingual" if args.bilingual else ""
    output = args.output or args.media.with_suffix(f".{args.target}{suffix}.srt")
    if not args.media.is_file():
        parser.error(f"missing input: {args.media}")
    if output.exists():
        parser.error(f"output exists: {output}")
    start = perf_counter()
    try:
        pipeline = build_pipeline(args)
        cues = pipeline.transcribe(args.media, smart=args.smart)
        count = write_srt(cues, output, args.bilingual)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"voxora-core: {exc}\n")
    print(f"{count} cues in {perf_counter() - start:.2f}s → {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
