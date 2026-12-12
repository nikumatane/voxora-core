"""Run local subtitle comparisons serially, with a fresh process per setting."""

import argparse
import csv
import json
import multiprocessing
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from voxora_core import LANGUAGES, Pipeline, write_srt

MODES = {"base": (False, False), "smart": (True, False), "context": (True, True)}
FIELDS = (
    "id",
    "source",
    "target",
    "mode",
    "load_s",
    "process_s",
    "first_s",
    "peak_rss_mib",
    "cues",
    "hits",
    "checks",
    "srt",
)


def jobs(manifest):
    cases = json.loads(manifest.read_text(encoding="utf-8"))
    if (
        not isinstance(cases, list)
        or not cases
        or not all(isinstance(c, dict) for c in cases)
    ):
        raise ValueError("expected a nonempty JSON array of objects")
    seen = set()
    for index, case in enumerate(cases, 1):
        name = case.get("id")
        if not isinstance(name, str) or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name
        ):
            raise ValueError(f"case {index}: invalid id")
        if name.casefold() in seen:
            raise ValueError(f"duplicate id: {name}")
        seen.add(name.casefold())
        media = case.get("media")
        if not isinstance(media, str) or not (manifest.parent / media).is_file():
            raise ValueError(f"{name}: missing media file {media}")
        source, targets = case.get("source"), case.get("targets")
        if source not in (*LANGUAGES, "auto"):
            raise ValueError(f"{name}: invalid source")
        if (
            not isinstance(targets, list)
            or not targets
            or any(not isinstance(t, str) or t not in LANGUAGES for t in targets)
            or len(set(targets)) != len(targets)
        ):
            raise ValueError(f"{name}: expected distinct target language codes")
        checks = case.get("checks", {})
        if not isinstance(checks, dict) or checks.keys() - set(targets):
            raise ValueError(f"{name}: check keys must match targets")
        for target in targets:
            groups = checks.get(target, [])
            if not isinstance(groups, list) or any(
                not isinstance(group, list)
                or not group
                or any(not isinstance(word, str) or not word.strip() for word in group)
                for group in groups
            ):
                raise ValueError(
                    f"{name}/{target}: expected arrays of keyword alternatives"
                )
            for mode in ("base",) if target == source else MODES:
                yield name, manifest.parent / media, source, target, groups, mode


def peak_mib():
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / (2**20 if sys.platform == "darwin" else 1024), 2)


def measure(args, job):
    name, media, source, target, groups, mode = job
    smart, context = MODES[mode]
    filename = f"{name}-{target}-{mode}.srt"
    hits = [None] * len(groups)
    first = None
    start = perf_counter()
    pipe = Pipeline(
        args.asr,
        args.mt,
        source=source,
        target=target,
        asr_device=args.asr_device,
        context=context,
    )
    ready = perf_counter()

    def observed():
        nonlocal first
        for i, cue in enumerate(pipe.transcribe(media, smart=smart), 1):
            if first is None:
                first = round(perf_counter() - ready, 4)
            text = " ".join(cue.target_text.split()).casefold()
            for j, group in enumerate(groups):
                if hits[j] is None and any(word.casefold() in text for word in group):
                    hits[j] = i
            yield cue

    count = write_srt(observed(), args.output / filename, args.bilingual)
    return {
        "id": name,
        "source": source,
        "target": target,
        "mode": mode,
        "load_s": round(ready - start, 4),
        "process_s": round(perf_counter() - ready, 4),
        "first_s": first,
        "peak_rss_mib": peak_mib(),
        "cues": count,
        "hits": sum(i is not None for i in hits) if groups else None,
        "checks": len(groups) or None,
        "srt": filename,
        "asr": args.asr.name,
        "mt": args.mt.name,
        "asr_device": args.asr_device,
        "bilingual": args.bilingual,
        "keywords": groups,
        "matched_cues": hits,
    }


def isolated(args, job):
    # Do not fork an initialized Metal runtime or reuse the preceding RSS maximum.
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return pool.submit(measure, args, job).result()


def run(args):
    plan = list(jobs(args.manifest))
    if not args.asr.is_dir() or not args.mt.is_file():
        raise ValueError("expected an existing Whisper directory and a local GGUF file")
    args.output.mkdir(parents=True)
    results = []
    with (args.output / "summary.csv").open(
        "x", encoding="utf-8-sig", newline=""
    ) as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        for n, job in enumerate(plan, 1):
            print(
                f"[{n}/{len(plan)}] {job[0]} {job[2]} -> {job[3]} {job[-1]}", flush=True
            )
            row = isolated(args, job)
            results.append(row)
            writer.writerow({k: row[k] for k in FIELDS})
            out.flush()
    with (args.output / "summary.json").open("x", encoding="utf-8") as out:
        json.dump(results, out, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--mt", type=Path, required=True)
    parser.add_argument("--asr-device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, required=True, help="new directory")
    parser.add_argument("--bilingual", action="store_true")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"benchmark: {exc}\n")


if __name__ == "__main__":
    main()
