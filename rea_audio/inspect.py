"""Bounded answers from stored evidence, with no imports of the heavy readers."""

from __future__ import annotations

import math
from pathlib import Path

from .util import read_json


def _db(values):
    return 10 * math.log10(sum(10 ** (x / 10) for x in values) / len(values) + 1e-12)


def _section(t, section, at):
    secs = t["sections"]
    if at is not None:
        chosen = next((s for s in secs if s["start"] <= at < s["end"]), None)
        if chosen is None:
            raise ValueError("That time is outside the analyzed sections. Use seconds from the start of the file.")
        return chosen
    if section:
        if section.isdigit() and 1 <= int(section) <= len(secs):
            return secs[int(section) - 1]
        exact = [s for s in secs if section.casefold() in (s["id"].casefold(), str(s.get("label")).casefold())]
        if exact:
            return exact[0]
        raise ValueError(
            "No such section. Available sections: "
            + ", ".join(f"{i} {s.get('label') or s['id']}" for i, s in enumerate(secs, 1))
        )
    return None


def _passage(t, s, at):
    start, stop = s["start"], s["end"]
    transition = s.get("transition_in") or {}
    row = {
        "section": s["id"],
        "label~": s.get("label"),
        "seconds": [start, stop],
        "transition~": transition.get("type"),
        "mix_jump_db": transition.get("jump_db"),
    }
    # Compare the last two bars before the section with up to two bars inside it.
    i, j = s["bar0"] - 1, s["bar1"]
    parts = {}
    for k, levels in t["stems"]["per_bar_db"].items():
        if not levels[i:j] or max(levels) <= -50 or max(levels) < max(t["mix_per_bar_db"]) - 35:
            continue
        a, b = levels[max(0, i - 2) : i], levels[i : min(j, i + 2)]
        if max(a + b) < max(t["mix_per_bar_db"]) - 35:
            continue
        parts[k] = {"level_dbfs": round(_db(b), 1), "change_db": round(_db(b) - _db(a), 1) if a else None}
    row["entry_parts"] = parts
    cs = [c for c in t["harmony"]["chords"] if c["t0"] < stop - 0.05 and c["t1"] > start + 0.05]
    if at is not None:
        row["at_seconds"] = at
        row["sounding_chord~"] = next((c["label"] for c in cs if c["t0"] <= at < c["t1"]), None)
    row["chords~"] = [[c["t0"], c["label"], c.get("agree")] for c in cs[:32]] or "unconfirmed"
    if len(cs) > 32:
        row["more_chords"] = len(cs) - 32
    row["evidence"] = f"audio/sections/{t['sections'].index(s) + 1:02d}.md"
    return row


def brief(out, section=None, at=None, kit=False):
    out = Path(out).absolute()
    t = read_json(out / "track.json")
    if not t:
        raise ValueError(f"Missing {out / 'track.json'}. Run the breakdown first.")
    result = {
        "folder": str(out),
        "kind": t["kind"],
        "duration_s": t["source"]["duration"],
        "open": [
            x
            for x in (
                "studio.html",
                "native/native.mmp",
                "native/native.mid",
                "native/try-presets.mmp",
                "native/presets",
                "native/mix.wav",
                "standalone/Presets.zip",
                "standalone/keyboard.mmp",
                "standalone/new-melody.mmp",
                "standalone/presets",
                "standalone/compare",
                "playable/playable.mmp",
                "playable/playable.mid",
                "playable/presets",
                "playable/mix.wav",
                "rebuild/mix.wav",
                "rebuild/studio.html",
                "rebuild/score/score.json",
                "rebuild/generated.mmp",
                "source-stems.html",
                "report.html",
                "AUDIO.md",
                f"{out.name}.mmp",
                "remake/kit",
                "remake/instruments/kit.sfz",
            )
            if (out / x).exists()
        ],
    }
    if t["kind"] != "song":
        if at is not None or section or kit:
            raise ValueError(
                "Musical sections and kit queries require a song. See the kind-specific layers in AUDIO.md."
            )
        return result
    quick = t["analysis"].get("quick")
    result.update(
        {
            "bpm~": t["rhythm"]["bpm"],
            "key~": t["harmony"]["key"]["name"],
            "analysis": "estimated overlapping parts, assumed steady 4/4" if quick else "full",
        }
    )
    s = _section(t, section, at)
    if s:
        result["passage"] = _passage(t, s, at)
        result["reading"] = (
            "Part changes compare mean power over up to two bars on each side. "
            "Chord rows give onset seconds, inferred chord and reader agreement. "
            "A blank vote means no corroboration. Labels are estimates."
        )
        result["same_label"] = [
            i for i, other in enumerate(t["sections"], 1) if other.get("label") == s.get("label")
        ][:24]
    elif not kit:
        result["sections~"] = [
            [i, s["start"], s.get("label"), s.get("boundary_by")] for i, s in enumerate(t["sections"][:60], 1)
        ]
    if kit:
        inv = read_json(out / "work/instruments.json") or {}
        d = out / "remake/kit/spectral-drums"
        if (d / "drums.sfz").is_file():
            result["open"].append("remake/kit/spectral-drums/drums.sfz")
        rows = []
        for item in inv.get("instruments", []):
            sample = Path(item["sample"]["sample"])
            paths = [
                sample,
                sample.with_name("patch.json"),
                sample.with_name("recreated.wav"),
                Path("remake/kit/spectral-drums") / (item["id"] + "-1.wav"),
            ]
            count = sum(s["start"] <= h["t"] < s["end"] for h in item.get("hit_list", [])) if s else item["hits"]
            if not count:
                continue
            rows.append(
                {
                    "id~": item["id"],
                    "part": item["stem"],
                    "hits~": count,
                    "files": [p.as_posix() for p in paths if (out / p).is_file()],
                }
            )
        result["sounds"] = rows[:20]
        result["more_sounds"] = max(0, len(rows) - 20)
    return result
