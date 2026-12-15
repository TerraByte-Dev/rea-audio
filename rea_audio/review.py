"""Agent review: the audio version of rea-video's "look at the uncertain shots".

A task is a text table of evidence the tools measured, plus a short list of
candidates the tools produced. The reviewer picks one candidate or "unsure", and says why. It can
never invent a label, and it is never asked about units the readers already agree on.

    rea-audio review OUT        -> OUT/review/tasks.json (+ answers.template.json to fill)
    rea-audio apply-review OUT  -> validates OUT/review/answers.json, re-finalizes, rewrites outputs

Fusion happens in apply() (called by pipeline.finalize), in this order, each layer on top of the
last and never erasing it: tools -> cross-repetition consensus (refine.py) -> agent answers ->
user corrections (memory.py). The tools' own values stay in each record as tool_* fields.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .util import r, read_json, write_json

MAX_TASKS = 25


def _bass_pcs(track: dict, t0: float, t1: float) -> dict:
    notes = [n for n in track.get("_notes", {}).get("bass", []) if t0 - 0.02 <= n["start"] < t1]
    c = Counter()
    for n in notes:
        c[n["pitch"] % 12] += max(0.05, n["end"] - n["start"])
    return dict(c)


def _melody_pcs(track: dict, t0: float, t1: float) -> dict:
    c = Counter()
    for n in track.get("_notes", {}).get("melody", []):
        if t0 - 0.02 <= n["start"] < t1:
            c[n["pitch"] % 12] += max(0.05, n["end"] - n["start"])
    return dict(c)


def _pc_names(d: dict, key: str) -> str:
    from . import theory
    tot = sum(d.values()) or 1
    return ", ".join(f"{theory.pc_name(pc, key)} {100 * w / tot:.0f}%" for pc, w in sorted(d.items(), key=lambda x: -x[1])[:5]) or "none"


def _position(track: dict, c: dict) -> tuple[str | None, int | None]:
    """(pattern letter, bar offset inside its section) for a chord: the same position in every
    repetition of the pattern is the same musical moment."""
    s = next((s for s in track["sections"] if s["start"] - 0.05 <= c["t0"] < s["end"]), None)
    if s is None or c.get("bar") is None:
        return None, None
    return s.get("pattern"), c["bar"] - s["bar0"]


def build_tasks(track: dict) -> list[dict]:
    tasks = []
    spell = track["harmony"]["key"].get("spell_as", "C")
    k = track["harmony"]["key"]
    if k["confidence"] < 0.8:
        cr = (k.get("chords_reader") or {}).get("name")
        cands = [k["name"]] + ([cr] if cr else []) + ([k["sheetsage2"]] if k.get("sheetsage2") else []) + \
                [h["name"] for h in k.get("histogram_top", [])]
        cands = list(dict.fromkeys(c for c in cands if c))[:5]
        tasks.append({"id": "key", "what": "key", "candidates": cands, "current": k["name"], "priority": 3.0,
                      "evidence": {"histogram (Krumhansl, Pearson)": k.get("histogram_top"),
                                   "sheetsage2": k.get("sheetsage2"), "relation": k.get("relation"),
                                   "chords reader (home chord + chord tones)": k.get("chords_reader"),
                                   "share of chord time inside the current key's scale": k.get("chords_in_key_share"),
                                   "first chord": track["harmony"]["chords"][0]["label"] if track["harmony"]["chords"] else None,
                                   "last chord": track["harmony"]["chords"][-1]["label"] if track["harmony"]["chords"] else None,
                                   "most common chords": Counter(c["label"] for c in track["harmony"]["chords"]).most_common(6)},
                      "ask": "Which key is the home of this song? Look at which chord the song starts and ends on and which "
                             "chords are most common; relative major/minor share all notes."})
    alt = track["rhythm"].get("alt_tempo")
    if alt and alt["relation"] in ("double", "half"):
        tasks.append({"id": "tempo", "what": "tempo", "candidates": [f"{track['rhythm']['bpm']:.1f}", f"{alt['bpm']:.1f}"],
                      "current": f"{track['rhythm']['bpm']:.1f}", "priority": 1.5,
                      "evidence": {"bars": len(track["bars"]), "feel": track["rhythm"].get("feel"),
                                   "drum voices": track["notes"].get("drums", {}).get("voices")},
                      "ask": "Same music, two counts. Pick the tempo a drummer would count in (snare on 2 and 4 is the usual tell)."})
    # chords where the readers disagree, one task per (pattern, bar offset): answering it fixes every repetition
    groups: dict[tuple, list[dict]] = {}
    for i, c in enumerate(track["harmony"]["chords"]):
        if c["agree"] in ("full", None):
            continue
        pat, off = _position(track, c)
        groups.setdefault((pat, off, c["label"]) if pat else ("seg", i, c["label"]), []).append({**c, "i": i})
    for (pat, off, label), cs in groups.items():
        c0 = cs[0]
        dur = sum(c["t1"] - c["t0"] for c in cs)
        cands = list(dict.fromkeys([c0["label"]] + [t["label"] for t in c0["template_top"]]))[:4]
        bass = _bass_pcs(track, c0["t0"], c0["t1"])
        mine = {c["i"] for c in cs}
        same_pos = [c for j, c in enumerate(track["harmony"]["chords"])
                    if pat and j not in mine and _position(track, c) == (pat, off)]
        tasks.append({
            "id": f"chord_{c0['i']:04d}", "what": "chord", "segments": [c["i"] for c in cs],
            "time": [c0["t0"], c0["t1"]], "bar": c0.get("bar"), "pattern": pat, "repeats": len(cs),
            "current": c0["label"], "candidates": cands, "priority": r(dur * (2.0 if c0["agree"] == "no" else 1.0), 2),
            "evidence": {
                "sheetsage2 says": c0["label"] if c0["by"] == "sheetsage2" else None,
                "chroma template top (cosine, not probability)": c0["template_top"],
                "readers agree on": "root only" if c0["agree"] == "root" else "nothing",
                "bass notes under it": _pc_names(bass, spell),
                "melody notes over it": _pc_names(_melody_pcs(track, c0["t0"], c0["t1"]), spell),
                f"same bar in other repeats of pattern {pat}": Counter(c["label"] for c in same_pos).most_common(4) or "none",
                "roman (current)": c0["roman"], "key": track["harmony"]["key"]["name"]},
            "ask": "Which chord is it? The lowest bass note usually names the root (or a slash bass); melody notes are "
                   "often passing tones. Pick 'unsure' if the evidence does not separate them."})
    # section labels that contradict the measured repetition (same pattern letter, different names)
    by_pat: dict[str, set] = {}
    for s in track["sections"]:
        by_pat.setdefault(s.get("pattern"), set()).add(s.get("label"))
    for s in track["sections"]:
        labs = by_pat.get(s.get("pattern"), set())
        if len(labs) > 1 and s.get("label"):
            st_ = s.get("stems") or {}
            loud_inst = s.get("energy", 0) >= 0.7 and st_.get("bass", {}).get("on") and not st_.get("vocals", {}).get("on")
            cands = sorted(l for l in labs if l) + (["drop"] if loud_inst and "drop" not in labs else [])
            tasks.append({"id": f"label_{s['id']}", "what": "section_label", "section": s["id"], "section_start": s["start"],
                          "current": s["label"], "candidates": cands, "priority": 1.0,
                          "evidence": {"pattern": s["pattern"], "pattern_sim": s.get("pattern_sim"),
                                       "energy (0-1)": s.get("energy"), "bars": [s["bar0"], s["bar1"]],
                                       "stems on": [k for k, v in s.get("stems", {}).items() if v.get("on")],
                                       "transition in": s.get("transition_in")},
                          "ask": "These sections are the same music but carry different names. Which name fits this one?"})
    tasks.sort(key=lambda t: -t["priority"])
    return tasks[:MAX_TASKS]


def write_tasks(out: Path) -> Path:
    track = read_json(out / "track.json")
    tasks = build_tasks(track)
    d = out / "review"
    write_json(d / "tasks.json", {"track": track["source"].get("title"), "n": len(tasks), "tasks": tasks,
                                  "rules": ["choice must be one of candidates, or 'unsure'",
                                            "give one line of evidence from the task's own evidence table",
                                            "never answer from memory of the song: answer from the evidence"]})
    tmpl = {t["id"]: {"choice": None, "evidence": ""} for t in tasks}
    write_json(d / "answers.template.json", tmpl)
    if not (d / "answers.json").exists():
        write_json(d / "answers.json", tmpl)
    return d / "tasks.json"


def validate(out: Path) -> tuple[dict, list[str]]:
    d = out / "review"
    tasks = {t["id"]: t for t in (read_json(d / "tasks.json", {}) or {}).get("tasks", [])}
    ans = read_json(d / "answers.json", {}) or {}
    ok, problems = {}, []
    for tid, a in ans.items():
        if not isinstance(a, dict) or a.get("choice") in (None, ""):
            continue
        t = tasks.get(tid)
        if t is None:
            problems.append(f"{tid}: no such task")
            continue
        if a["choice"] != "unsure" and a["choice"] not in t["candidates"]:
            problems.append(f"{tid}: '{a['choice']}' is not one of {t['candidates']} (or 'unsure')")
            continue
        ok[tid] = {"choice": a["choice"], "evidence": a.get("evidence", ""), "task": t}
    return ok, problems


def accept(out: Path) -> tuple[int, list[str]]:
    """Validate answers.json and fold the valid ones into review/accepted.json (history kept)."""
    ok, problems = validate(out)
    d = out / "review"
    acc = read_json(d / "accepted.json", {}) or {}
    for tid, a in ok.items():
        t = a["task"]
        acc[tid] = {"what": t["what"], "choice": a["choice"], "evidence": a["evidence"], "current_was": t["current"],
                    "segments": t.get("segments"), "section": t.get("section"), "time": t.get("time"),
                    "section_start": t.get("section_start")}
    write_json(d / "accepted.json", acc)
    return len(ok), problems


def apply(track: dict, out: Path) -> None:
    """Called by pipeline.finalize. Layers: consensus (refine) -> agent answers -> user corrections."""
    try:
        from . import refine
        refine.apply(track, out)
    except ImportError:
        pass
    acc = read_json(out / "review" / "accepted.json", {}) or {}
    from . import harmony, theory
    n_used = 0
    for tid, a in acc.items():
        if a["choice"] == "unsure":
            continue
        if a["what"] == "chord":
            for i in a.get("segments") or []:
                if i < len(track["harmony"]["chords"]):
                    c = track["harmony"]["chords"][i]
                    _relabel(c, a["choice"], track, "agent")
                    n_used += 1
        elif a["what"] == "key":
            tonic, _, mode = a["choice"].partition(" ")
            k = track["harmony"]["key"]
            k.update({"tool_name": k["name"], "name": a["choice"], "tonic": tonic, "tonic_pc": theory.pc_of(tonic),
                      "mode": mode, "decided_by": "agent", "confidence": max(k["confidence"], 0.75)})
            k["spell_as"] = theory.spelling_key(k["tonic_pc"], mode)
            for c in track["harmony"]["chords"]:
                c["roman"] = theory.roman(c["root_pc"], c["quality"], k["tonic_pc"], mode)
            n_used += 1
        elif a["what"] == "tempo":
            track["rhythm"]["feel_tempo"] = {"bpm": float(a["choice"]), "by": "agent",
                                             "note": "counting tempo picked by review; the grid itself is unchanged"}
            n_used += 1
        elif a["what"] == "section_label":
            # matched by start time: section ids shift when a later pass splits a section
            st = a.get("section_start")
            s = next((s for s in track["sections"] if st is not None and abs(s["start"] - st) < 0.15), None) \
                if st is not None else next((s for s in track["sections"] if s["id"] == a.get("section")), None)
            if s:
                s["tool_label"], s["label"], s["label_by"] = s.get("label"), a["choice"], "agent"
                n_used += 1
    track["review_unsure"] = sum(1 for a in acc.values() if a["choice"] == "unsure")
    if n_used:
        track["readers"] = sorted(set(track.get("readers", [])) | {"agent"})
        track["review"] = {"answers_used": n_used, "answers_total": len(acc)}
        _resync_sections(track)
    try:
        from . import memory
        memory.apply(track, out)
    except ImportError:
        pass


def _relabel(c: dict, label: str, track: dict, by: str) -> None:
    from . import harmony, theory
    p = _parse_symbol(label)
    if p is None:
        return
    c.setdefault("tool_label", c["label"])
    root, q, bass = p
    k = track["harmony"]["key"]
    label = harmony.symbol(root, q, bass, k.get("spell_as") or theory.spelling_key(k["tonic_pc"], k["mode"]))
    c.update({"label": label, "root_pc": root, "quality": q, "bass_pc": bass, "by": by,
              "roman": theory.roman(root, q, track["harmony"]["key"]["tonic_pc"], track["harmony"]["key"]["mode"])})


_SUF = sorted([("m7b5", "hdim7"), ("maj7", "maj7"), ("m(maj7)", "minmaj7"), ("dim7", "dim7"), ("maj9", "maj9"),
               ("sus4", "sus4"), ("sus2", "sus2"), ("aug", "aug"), ("dim", "dim"), ("m7", "min7"), ("m9", "min9"),
               ("m6", "min6"), ("m", "min"), ("7", "7"), ("9", "9"), ("6", "maj6"), ("", "maj")], key=lambda x: -len(x[0]))


def _parse_symbol(sym: str):
    """'F#m7/C#' -> (root_pc, quality, bass_pc). Symbols come from harmony.symbol()."""
    from . import theory
    main, _, bass = sym.partition("/")
    if not main or main[0] not in "ABCDEFG":
        return None
    n = 1 + (1 if len(main) > 1 and main[1] in "#b" else 0)
    root, suf = main[:n], main[n:]
    q = next((q for s, q in _SUF if suf == s), None)
    if q is None:
        return None
    rpc = theory.pc_of(root)
    return rpc, q, (theory.pc_of(bass) if bass else rpc)


def _resync_sections(track: dict) -> None:
    for s in track["sections"]:
        cs = [c for c in track["harmony"]["chords"] if s["start"] - 0.05 <= c["t0"] < s["end"]]
        s["chords"] = [c["label"] for c in cs]
        s["romans"] = [c["roman"] for c in cs]
    from . import form
    track["form"] = form.form_string(track["sections"])


# ---- CLI ----
def register(sub, name: str) -> None:
    if name == "review":
        p = sub.add_parser("review", help="write review tasks (text evidence + candidates) for an agent")
        p.add_argument("dir")
        p.set_defaults(fn=_cmd_review)
    elif name == "apply-review":
        p = sub.add_parser("apply-review", help="validate review/answers.json, fuse, rewrite outputs")
        p.add_argument("dir")
        p.set_defaults(fn=_cmd_apply)


def _cmd_review(args) -> int:
    out = Path(args.dir).absolute()
    p = write_tasks(out)
    t = read_json(p)
    print(json.dumps({"tasks": t["n"], "file": str(p), "answers": str(out / "review" / "answers.json"),
                      "by_kind": Counter(x["what"] for x in t["tasks"])}, indent=1))
    return 0


def _cmd_apply(args) -> int:
    from . import pipeline
    from .cli import write_outputs
    out = Path(args.dir).absolute()
    n, problems = accept(out)
    track = pipeline.finalize(out)
    produced = write_outputs(out, track)
    print(json.dumps({"accepted": n, "rejected": problems, "readers": track.get("readers"),
                      "review": track.get("review"), "check": produced.get("check")}, indent=1, ensure_ascii=False))
    return 1 if problems else 0
