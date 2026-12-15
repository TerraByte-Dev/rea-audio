"""`rea-audio refine OUT`: one more pass that can only make the breakdown better.

Running the tools again with the same settings changes nothing (they are deterministic). A pass
adds exactly one of: an untried ladder rung, agent answers (review.py), user corrections
(memory.py). The ladder is finite and each rung is kept per unit only when it measurably helps, so
repeated refines converge and then report "dry".

Ladder (cheapest first):
  1. consensus  - the same music comes back (pattern letters). Where repeats of one bar disagree and
                  the readers of the odd one out also disagree, the majority label wins (>= 2/3 vote).
  2. bass-loose - re-transcribe the bass stem with looser Basic Pitch thresholds; per section, keep
                  whichever line sits on the chord roots more often (+0.02 or it is not kept).
  3. bass-4stem - separate again with 4-stem htdemucs (often a cleaner bass than the 6-stem model);
                  same per-section keep rule.

Keep criterion: reader agreement (bass-on-root rate, chord reader agreement). The resynthesis score
is NOT used to keep or reject until it is validated against ground truth (plan, phase-2 gate).
"""

from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from pathlib import Path

from . import config, notes
from .util import decode, log, r, read_json, run_model, write_json

EPS = 0.02
LADDER = ["consensus", "bass-loose", "bass-4stem"]


def _state(out: Path) -> dict:
    return read_json(out / "work" / "refine" / "state.json", {}) or {"pass": 0, "done": [], "consensus": {}, "bass": {}}


def _save(out: Path, st: dict) -> None:
    write_json(out / "work" / "refine" / "state.json", st)


# ---- apply (called from review.apply during finalize) ----
def apply(track: dict, out: Path) -> None:
    st = _state(out)
    chords = track["harmony"]["chords"]
    from .review import _relabel
    for i, lab in (st.get("consensus") or {}).items():
        i = int(i)
        if i < len(chords) and chords[i]["label"] != lab:
            _relabel(chords[i], lab, track, "consensus")
    if st.get("bass"):
        lines = {"6s": track["_notes"].get("bass", [])}
        for src in set(st["bass"].values()):
            if src != "6s":
                lines[src] = (read_json(out / "work" / "refine" / f"bass_{src}.json", {}) or {}).get("notes", [])
        merged = []
        for s in track["sections"]:
            src = st["bass"].get(s["id"], "6s")
            merged += [n for n in lines.get(src, lines["6s"]) if s["start"] <= n["start"] < s["end"]]
        track["_notes"]["bass"] = merged
        track["notes"]["bass"]["sources"] = Counter(st["bass"].get(s["id"], "6s") for s in track["sections"])
    if st.get("consensus") or st.get("bass"):
        track["readers"] = sorted(set(track.get("readers", [])) | {"consensus"} if st.get("consensus") else set(track.get("readers", [])))
        track["refine"] = {"passes": st.get("pass", 0), "done": st.get("done", []),
                           "consensus_relabels": len(st.get("consensus") or {}),
                           "bass_sections_swapped": sum(1 for v in st.get("bass", {}).values() if v != "6s")}


# ---- metrics ----
def bass_root_rate(line: list[dict], chords: list[dict], t0: float, t1: float) -> float | None:
    hit = tot = 0
    for n in line:
        if not (t0 <= n["start"] < t1):
            continue
        c = next((c for c in chords if c["t0"] - 0.05 <= n["start"] < c["t1"]), None)
        if c is None:
            continue
        tot += 1
        hit += n["pitch"] % 12 in (c["root_pc"], c["bass_pc"])
    return hit / tot if tot >= 4 else None


def metrics(track: dict) -> dict:
    ch = track["harmony"]["chords"]
    n = len(ch) or 1
    b = track["_notes"].get("bass", [])
    rate = bass_root_rate(b, ch, 0, 1e9)
    return {"chord_full": r(sum(c.get("agree") == "full" for c in ch) / n, 3),
            "chord_consensus": sum(1 for c in ch if c.get("by") == "consensus"),
            "bass_on_root": r(rate, 3) if rate is not None else None,
            "flags": len(track.get("flags", []))}


# ---- rungs ----
def rung_consensus(track: dict, st: dict) -> dict:
    from .review import _position
    chords = track["harmony"]["chords"]
    by_pos: dict[tuple, list[int]] = {}
    for i, c in enumerate(chords):
        pat, off = _position(track, c)
        if pat is None:
            continue
        # first chord that starts in that bar of the section = the bar's chord
        by_pos.setdefault((pat, off), []).append(i)
    changes = {}
    for (pat, off), idx in by_pos.items():
        firsts: dict[str, int] = {}
        for i in idx:
            sec = next(s["id"] for s in track["sections"] if s["start"] - 0.05 <= chords[i]["t0"] < s["end"])
            firsts.setdefault(sec, i)
        if len(firsts) < 3:
            continue
        votes = Counter(chords[i]["label"] for i in firsts.values())
        lab, cnt = votes.most_common(1)[0]
        if cnt / len(firsts) < 2 / 3:
            continue
        for i in firsts.values():
            if chords[i]["label"] != lab and chords[i].get("agree") != "full":
                changes[str(i)] = lab
    st["consensus"] = {**st.get("consensus", {}), **changes}
    return {"relabelled": len(changes)}


def _bass_alt(out: Path, src: str, stem_path: Path, track: dict, onset: float, frame: float) -> list[dict]:
    p = out / "work" / "refine" / f"bass_{src}.json"
    cached = read_json(p)
    if cached:
        return cached["notes"]
    y = decode(stem_path, 22050, mono=True)
    raw = notes.basic_pitch_notes(y, 22050, fmin=30.0, fmax=400.0, onset=onset, frame=frame, min_ms=60)
    line = notes.monophonic_low(raw)
    notes.octave_fix(line, track["harmony"]["chords"])
    write_json(p, {"notes": line, "src": src}, compact=True)
    return line


def _keep_better(track: dict, st: dict, src: str, line: list[dict]) -> dict:
    chords = track["harmony"]["chords"]
    cur_lines = track["_notes"].get("bass", [])
    picks = []
    for s in track["sections"]:
        a = bass_root_rate(cur_lines, chords, s["start"], s["end"])
        b = bass_root_rate(line, chords, s["start"], s["end"])
        if b is not None and (a is None or b >= a + EPS):
            picks.append(s)
    # a per-section win must not lose song-wide (a section's line can win on rate while adding many
    # off-root notes); the whole-song rate is the guard
    ids = {s["id"] for s in picks}
    cand = [n for n in cur_lines if not any(s["start"] <= n["start"] < s["end"] for s in picks)] + \
           [n for n in line if any(s["start"] <= n["start"] < s["end"] for s in picks)]
    before = bass_root_rate(cur_lines, chords, 0, 1e9) or 0.0
    after = bass_root_rate(cand, chords, 0, 1e9) or 0.0
    if picks and after < before:
        return {"sections_swapped": 0, "rejected": f"song-wide bass-on-root would fall {before:.3f} -> {after:.3f}"}
    for sid in ids:
        st["bass"][sid] = src
    return {"sections_swapped": len(picks)}


def rung_bass_loose(out: Path, track: dict, st: dict) -> dict:
    line = _bass_alt(out, "loose", out / "work" / "stems" / "bass.wav", track, onset=0.35, frame=0.22)
    return _keep_better(track, st, "loose", line)


def rung_bass_4stem(out: Path, track: dict, st: dict) -> dict:
    work = out / "work"
    stem = work / "refine" / "bass_htdemucs.wav"
    if not stem.exists():
        run_model(config.TORCH_PY, ["-m", "demucs", "-n", "htdemucs", "--two-stems", "bass", "--segment", "7",
                                    "-o", work / "refine" / "sep", "--filename", "{stem}.{ext}", work / "master.wav"],
                  work, "re-separating bass (htdemucs 4-stem)")
        shutil.move(str(work / "refine" / "sep" / "htdemucs" / "bass.wav"), str(stem))
        shutil.rmtree(work / "refine" / "sep", ignore_errors=True)
    line = _bass_alt(out, "4stem", stem, track, onset=0.45, frame=0.3)
    return _keep_better(track, st, "4stem", line)


def refine_once(out: Path) -> dict:
    from . import pipeline
    from .cli import write_outputs
    t0 = time.monotonic()
    st = _state(out)
    todo = [x for x in LADDER if x not in st["done"]]
    track = read_json(out / "track.json")
    before = metrics(track)
    if not todo:
        return {"dry": True, "pass": st["pass"], "metrics": before,
                "note": "every rung has run: further passes need agent review answers or your corrections"}
    rung = todo[0]
    log(f"-> refine pass {st['pass'] + 1}: {rung}")
    (out / "work" / "refine").mkdir(parents=True, exist_ok=True)
    if rung == "consensus":
        res = rung_consensus(track, st)
    elif rung == "bass-loose":
        res = rung_bass_loose(out, track, st)
    else:
        res = rung_bass_4stem(out, track, st)
    st["done"].append(rung)
    st["pass"] += 1
    _save(out, st)
    track = pipeline.finalize(out)
    write_outputs(out, track)
    after = metrics(track)
    rec = {"pass": st["pass"], "rung": rung, "result": res, "before": before, "after": after,
           "seconds": r(time.monotonic() - t0, 1), "remaining": [x for x in LADDER if x not in st["done"]]}
    with open(out / "work" / "refine" / "passes.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def register(sub, name: str) -> None:
    p = sub.add_parser("refine", help="run the next refinement rung (consensus, alternate bass); 'dry' when done")
    p.add_argument("dir")
    p.add_argument("--all", action="store_true", help="run every remaining rung")
    p.set_defaults(fn=_cmd)


def _cmd(args) -> int:
    out = Path(args.dir).absolute()
    while True:
        rec = refine_once(out)
        print(json.dumps(rec, indent=1))
        if rec.get("dry") or not args.all:
            return 0
