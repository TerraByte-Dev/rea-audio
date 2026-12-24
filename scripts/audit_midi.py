"""Inspect local inputs without writing any music. Run as python -m scripts.audit_midi DIR."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from rea_audio import arrange


def inspect(path, low, high):
    row = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    for mode in ("strict", "top_line"):
        try:
            notes, clock, _ = arrange.midi_line(path, None, top=mode == "top_line")
            splits = [] if mode == "top_line" else None
            fitted, _ = arrange.fit(
                notes, low, high, boundaries=set(clock.boundaries), forced=splits
            )
            row[mode] = dict(
                **clock.diagnostics,
                notes=len(fitted),
                bars=len(clock.boundaries) - 1,
                meters=len(clock.meters),
                tempos=len(clock.tempos),
                range_breaks=splits or [],
            )
        except (ValueError, OSError) as error:
            row[mode] = {"error": str(error).replace(path.name, "<input>")}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--melody-range", type=int, nargs=2, default=(57, 96))
    args = parser.parse_args()
    paths = sorted(
        p
        for p in args.folder.rglob("*")
        if p.is_file() and p.suffix.lower() in {".mid", ".midi"}
    )
    if not paths:
        parser.error("No MIDI files found.")
    rows = [inspect(p, *args.melody_range) for p in paths]
    counts = Counter(r["sha256"] for r in rows)
    report = {
        "files": len(rows),
        "unique": len(counts),
        "melody_range": args.melody_range,
        "passed": {
            mode: sum("error" not in r[mode] for r in rows)
            for mode in ("strict", "top_line")
        },
        "inputs": rows,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
