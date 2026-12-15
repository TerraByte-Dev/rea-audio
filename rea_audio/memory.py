"""Your corrections, kept across runs (pattern from rea-video's memory.py).

    rea-audio correct OUT --chord 45.2=Bm --key "E minor" --section sec_03=chorus

Stored append-only in ~/.rea-audio/corrections.jsonl, keyed by the audio's sha256 (first 64 MB) and
time, so re-analysing the same file (any copy, any folder) re-applies them on top of tools and
agent review. A correction is the top reader: it is never overwritten. Corrections also export as
eval labels (eval/labels.yaml) so every fix makes the accuracy numbers more honest.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from . import config
from .util import read_json


def _path() -> Path:
    return config.HOME / "corrections.jsonl"


def load(sha: str) -> list[dict]:
    p = _path()
    if not p.exists():
        return []
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            c = json.loads(line)
        except json.JSONDecodeError:
            continue
        if c.get("sha256_head") == sha:
            out.append(c)
    return out


def add(out: Path, what: str, value: str, at: float | None = None, section: str | None = None, note: str = "") -> dict:
    track = read_json(out / "track.json")
    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "sha256_head": track["source"]["sha256_head"],
           "file": track["source"].get("filename"), "what": what, "value": value, "at": at, "section": section,
           "note": note}
    if what == "chord" and at is not None:
        c = next((c for c in track["harmony"]["chords"] if c["t0"] - 0.05 <= at < c["t1"]), None)
        rec["before"] = c["label"] if c else None
    config.HOME.mkdir(parents=True, exist_ok=True)
    with open(_path(), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def apply(track: dict, out: Path) -> None:
    from .review import _relabel, _resync_sections
    from . import theory
    cs = load(track["source"]["sha256_head"])
    if not cs:
        return
    used = 0
    for c in cs:
        if c["what"] == "chord" and c.get("at") is not None:
            ch = next((x for x in track["harmony"]["chords"] if x["t0"] - 0.05 <= c["at"] < x["t1"]), None)
            if ch:
                _relabel(ch, c["value"], track, "user")
                used += 1
        elif c["what"] == "key":
            tonic, _, mode = c["value"].partition(" ")
            k = track["harmony"]["key"]
            k.update({"tool_name": k.get("tool_name", k["name"]), "name": c["value"], "tonic": tonic,
                      "tonic_pc": theory.pc_of(tonic), "mode": mode or "major", "decided_by": "user", "confidence": 1.0})
            k["spell_as"] = theory.spelling_key(k["tonic_pc"], k["mode"])
            for ch in track["harmony"]["chords"]:
                ch["roman"] = theory.roman(ch["root_pc"], ch["quality"], k["tonic_pc"], k["mode"])
            used += 1
        elif c["what"] == "section" and c.get("section"):
            s = next((s for s in track["sections"] if s["id"] == c["section"]), None)
            if s:
                s.setdefault("tool_label", s.get("label"))
                s["label"], s["label_by"] = c["value"], "user"
                used += 1
    if used:
        track["readers"] = sorted(set(track.get("readers", [])) | {"human"})
        track["corrections"] = used
        _resync_sections(track)


def register(sub, name: str) -> None:
    p = sub.add_parser("correct", help="record your own correction (chord at a time, key, section label)")
    p.add_argument("dir")
    p.add_argument("--chord", action="append", default=[], help="TIME=LABEL, e.g. 45.2=Bm")
    p.add_argument("--key", help='e.g. "E minor"')
    p.add_argument("--section", action="append", default=[], help="sec_03=chorus")
    p.add_argument("--note", default="")
    p.set_defaults(fn=_cmd)


def _cmd(args) -> int:
    from . import pipeline
    from .cli import write_outputs
    out = Path(args.dir).absolute()
    recs = []
    for c in args.chord:
        t, _, lab = c.partition("=")
        recs.append(add(out, "chord", lab, at=float(t), note=args.note))
    if args.key:
        recs.append(add(out, "key", args.key, note=args.note))
    for s in args.section:
        sid, _, lab = s.partition("=")
        recs.append(add(out, "section", lab, section=sid, note=args.note))
    track = pipeline.finalize(out)
    write_outputs(out, track)
    print(json.dumps({"recorded": len(recs), "applied": track.get("corrections", 0)}, indent=1))
    return 0
