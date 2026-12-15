"""AUDIO.md: a song breakdown laid out for models. Read the card, then the map, then open only the file you need.

The audio twin of rea-video's VIDEO.md. The output directory is the package. Levels, each cheaper than the next:
  L0  AUDIO.md front matter   the card: what the audio is, key/tempo/form, how sure                  <=300 tokens
  L1  AUDIO.md body           verdict, overview, what is unconfirmed, and the map of every file          1-2k tokens
  L2  audio/form.md           the spine: one line per section; plus audio/<topic>.md (harmony, rhythm,
                              arrangement, sound-design, mix, remake)
  L3  audio/sections/05.md    everything about one section; audio/stems/<stem>.md one separated part
  L4  audio/*.lab|csv         sidecars for programs (chords, beats, tempo, sections); track.json, MIDI, stems
Every .md part opens with front matter saying what it is and how many tokens its body holds. Paths are relative
to the package root. A key ending in `~` is inferred (a model's or the tools' judgement); a bare key is measured.

A sound effect / foley clip (kind `sfx`) has no bars, key or sections: its spine is EVENTS. L2 is audio/events.md
(one line per event) + audio/families.md (one block per family of alike events) + mix.md + remake.md; L3 is
audio/events/<id>.md for each family's representative only. No form.md, sections or song sidecars.

A speech or broadcast (kind `speech`) has no bars and no event families: its spine is DELIVERY. L2 is
audio/delivery.md (a summary, then one line per phrase) + audio/layers.md (voice, music bed, crowd/room/noise, crowd
events, call and response) + audio/words.md (the transcript~) + mix.md + remake.md; remake/delivery.md is the script.

Every kind also has the MEDIUM layer: audio/medium.md (how it was recorded and carried: the reading~, every measured
descriptor, the rebuild chain in remake/chain.json) and the card field `medium~`.

A song in FREE time (card `tempo.pulse: free`: rubato, chant, a loose field recording) has no beat grid: `bars` is 0,
there is no BPM or meter, and sections, chords and notes are timed in seconds only.

`check(out)` validates a package (empty list = conforms). The format is specified in docs/audiomd.md.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import yaml

from .sound import hz_note, tail_vs_key
from .util import tokens, write_text

FORMAT = "audiomd"
VERSION = 1
ENTRY = "AUDIO.md"
DIR = "audio"
FORM_BLOCK = "audiomd-form"
MAP_BLOCK = "audiomd-map"
CARD_MAX_TOKENS = 300
# form-line keys, in line order; `~` = inferred
FORM_KEYS = ("bars", "pattern", "form~", "chords~", "energy", "stems", "transition", "flag")
SIDECAR_HEADERS = {
    "beats.csv": "time,bar,beat,downbeat",
    "tempo.csv": "bar,time,bpm",
    "sections.csv": "n,id,start,end,bar0,bar1,pattern,label,label_by,energy,energy_db,transition",
}
LAB = "chords.lab"  # MIREX lab: `start<TAB>end<TAB>label`, no header (mir_eval reads it as is)
CARD_REQUIRED = ("audiomd", "kind", "name", "description", "source", "sections", "lang", "confidence", "readers",
                 "open_questions", "tracks", "generator")
CARD_REQUIRED_SONG = ("bars", "tempo", "key~", "form~")
CARD_REQUIRED_SFX = ("events", "families")  # an sfx card has no sections, bars, tempo, key~ or form~
CARD_REQUIRED_SPEECH = ("phrases", "pauses", "crowd_events", "words")  # a speech card: no sections, bars, tempo or key~
DELIVERY_BLOCK = "audiomd-delivery"
# phrase-line keys, in line order; `~` = inferred
PHRASE_KEYS = ("syl", "rate", "f0", "contour~", "level", "pause", "crowd~", "words~")
EVENTS_BLOCK = "audiomd-events"
# event-line keys, in line order; `~` = inferred
EVENT_KEYS = ("length", "peak", "centre", "family", "character~", "match", "detail")
RECIPE_OK = 0.8  # recipe match under this = the recipe is a starting point only (same bar as pipeline's flag)
LABEL_WORDS = {"intro": "In", "verse": "V", "pre-chorus": "Pre", "chorus": "C", "bridge": "Br", "interlude": "Int",
               "outro": "Out", "inst": "Inst", "solo": "Solo"}
STEM_ORDER = ("vocals", "drums", "bass", "guitar", "piano", "other")
STEM_NOTES = {"bass": "bass", "drums": "drums", "vocals": "melody"}  # stem -> notes part transcribed from it

_RE_HEAD = re.compile(r"^#(\d+) (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)$")
_RE_LINE = re.compile(r"^#(\d+) (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)((?: \| [a-z][a-z0-9_-]*~? [^|]+?)*)$")
_RE_MAP = re.compile(r"^(\S+) \| (\d+|-) \| ([^|]+)$")
_RE_EVENT = re.compile(r"^([a-z]+_\d+) (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)((?: \| [a-z][a-z0-9_-]*~? [^|]+?)*)$")
_RE_PHRASE = re.compile(r"^(p\d+) (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)((?: \| [a-z][a-z0-9_-]*~? [^|]+?)*)$")
_RE_FAMILY_HEAD = re.compile(r"^## Family (\S+): (\d+) events?\b", re.M)
_RE_NAME = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


# ------------------------------------------------------------------ small helpers ---------------------------------

def _one_line(s, limit: int | None = None) -> str:
    s = re.sub(r"\s+", " ", str(s if s is not None else "")).replace(" | ", " / ").replace("|", "/").strip()
    return s[:limit - 3] + "..." if limit and len(s) > limit else s


def _front(meta: dict, body: str) -> str:
    fm = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False, width=1000).strip()
    return f"---\n{fm}\n---\n\n{body.strip()}\n"


def _sized(meta: dict, body: str) -> str:
    """Front matter + body, with the body's token count in the front matter (counted on the body as written)."""
    return _front({FORMAT: VERSION, **meta, "tokens": tokens(body.strip())}, body)


def _mmss(t: float) -> str:
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{t % 60:04.1f}"


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _db(x) -> str:
    return "?" if x is None else f"{x:+.1f} dB"


def slug(stem: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(stem).lower()).strip("-")[:64].strip("-")
    return s or "audio"


def _label(s: dict) -> str:
    return s.get("label") or "section"


def _name_src(s: dict, short: bool = False) -> str:
    """Where a section's name came from, when it is not SheetSage2's own: `rule: ...; model said chorus`.
    `short` keeps form lines compact (long rule texts become `rule`, `same music as sec_02` becomes `#02`)."""
    by = s.get("label_by")
    if not by or by == "sheetsage2" or not s.get("label"):
        return ""
    m = re.match(r"same music as sec_(\d+)", by)
    if short and m:
        txt = f"same music as #{int(m.group(1)):02d}"
    elif short and by.startswith("rule:") and len(by) > 24:
        txt = "rule"
    else:
        txt = by
    for key, who in (("model_label", "model"), ("tool_label", "tools")):
        if s.get(key) and s[key] != s["label"]:
            txt += f"; {who} said {s[key]}"
    return txt


def _agree(c: dict) -> str:
    """A chord's reader agreement; `-` when only one chord reader ran (agree is None)."""
    a = c.get("agree", "?")
    return "-" if a is None else str(a)


def _one_reader(track: dict) -> bool:
    """Only one chord reader ran: agreement scores are None."""
    ag = (track.get("harmony") or {}).get("agreement") or {}
    return bool(ag) and ag.get("root") is None and ag.get("full") is None


def _secs(track: dict) -> list[dict]:
    return track.get("sections") or []


def _chords(track: dict) -> list[dict]:
    return (track.get("harmony") or {}).get("chords") or []


def _key(track: dict) -> dict:
    return (track.get("harmony") or {}).get("key") or {}


def _stems(track: dict) -> list[str]:
    have = set(((track.get("stems") or {}).get("presence") or {}).keys())
    for s in _secs(track):
        have |= set((s.get("stems") or {}).keys())
    return [x for x in STEM_ORDER if x in have] + sorted(have - set(STEM_ORDER))


def _bpm(track: dict) -> float | None:
    return (track.get("rhythm") or {}).get("bpm")


def _tol_from_bpm(bpm) -> float:
    """Half a beat: how far two times may differ and still name the same moment."""
    return 30.0 / bpm if isinstance(bpm, (int, float)) and bpm > 0 else 0.25


def _segments(seq: list, max_period: int = 8, min_period: int = 1) -> list[tuple[int, int, int]]:
    """Greedy run-length over repeated units: [(start, period, times)]; times 1 = a single item."""
    out, i = [], 0
    while i < len(seq):
        best = (0, 0)
        for p in range(min_period, min(max_period, len(seq) - i) + 1):
            k = 1
            while seq[i + k * p:i + (k + 1) * p] == seq[i:i + p]:
                k += 1
            if k >= 2 and p * k > best[0] * best[1]:
                best = (p, k)
        p, k = best
        out.append((i, p, k) if p else (i, 1, 1))
        i += p * k if p else 1
    return out


def compress(seq: list[str], shown: list[str] | None = None) -> str:
    """`G C G/B Am7 G C G/B Am7 D` -> `(G C G/B Am7)x2 D`: repeated runs shown once with a count. With `shown`
    (e.g. the roman numerals of the same chords), the runs found in `seq` are written with `shown`'s items."""
    shown = seq if shown is None else shown
    out = []
    for i, p, k in _segments(seq):
        unit = " ".join(shown[i:i + p])
        out.append(unit if k == 1 else f"({unit})x{k}" if p > 1 else f"{unit} x{k}")
    return " ".join(out)


def _loops(seq: list[str]) -> list[tuple[tuple[str, ...], int]]:
    """Repeated runs of 2+ chords (unit, times), found the same way as compress()."""
    return [(tuple(seq[i:i + p]), k) for i, p, k in _segments(seq, min_period=2) if k >= 2]


def _own_chords(track: dict, s: dict) -> list[dict]:
    """Chords this section owns: each chord belongs to the one section it overlaps most (a chord that changes a
    moment before the downbeat still belongs to the section it is heard in)."""
    secs = _secs(track)
    out = []
    for c in _chords(track):
        best = max(secs, key=lambda x: min(c["t1"], x["end"]) - max(c["t0"], x["start"]), default=None)
        if best is s:
            out.append(c)
    return out


def _sec_chords_overlap(track: dict, s: dict) -> list[dict]:
    return [c for c in _chords(track) if min(c["t1"], s["end"]) - max(c["t0"], s["start"]) > 0.05]


def _diatonic(roman: str, mode: str) -> bool | None:
    """Is a roman numeral one of the key's own seven chords? None if it cannot be parsed."""
    m = re.match(r"^([b#]?)([ivIV]+)(°|ø)?", roman or "")
    if not m:
        return None
    if m.group(1):
        return False
    num, upper, dim = m.group(2).lower(), m.group(2).isupper(), bool(m.group(3))
    major = {("i", True, False), ("ii", False, False), ("iii", False, False), ("iv", True, False), ("v", True, False),
             ("vi", False, False), ("vii", False, True)}
    minor = {("i", False, False), ("ii", False, True), ("iii", True, False), ("iv", False, False), ("v", False, False),
             ("v", True, False), ("vi", True, False), ("vii", True, False)}
    return (num, upper, dim) in (minor if mode == "minor" else major)


def _confidence(track: dict) -> float:
    """Mean of three agreement scores between independent readers: key confidence, the share of chords whose root
    both chord readers agree on, and tempo agreement (1.0 same tempo, 0.5 double/half/other, 0.75 one reader)."""
    k = _key(track).get("confidence")
    ag = ((track.get("harmony") or {}).get("agreement") or {})
    alt = (track.get("rhythm") or {}).get("alt_tempo")
    parts = []
    if isinstance(k, (int, float)):
        parts.append(float(k))
    if ag.get("segments") and isinstance(ag.get("root"), (int, float)):  # None = one chord reader: nothing to agree
        parts.append(float(ag["root"]))
    if _bpm(track):
        parts.append(0.75 if not alt else 1.0 if alt.get("relation") == "same" else 0.5)
    return round(sum(parts) / len(parts), 2) if parts else 0.0


def _curve(vals: list[float], ref: float | None = None, span: float = 40.0) -> list[str]:
    """One digit per bar: 9 = the loudest bar (or `ref`), 0 = `span` dB below it or quieter. Lines of 32 bars,
    a space every 4 bars, each line prefixed with its first bar number."""
    if not vals:
        return []
    top = max(vals) if ref is None else ref
    digits = [str(max(0, min(9, int(round(9 * (1 + (v - top) / span)))))) for v in vals]
    lines = []
    for a in range(0, len(digits), 32):
        chunk = digits[a:a + 32]
        lines.append(f"{a + 1:>4} " + " ".join("".join(chunk[j:j + 4]) for j in range(0, len(chunk), 4)))
    return lines


def _title(track: dict, out: Path) -> str:
    src = track.get("source") or {}
    t = (src.get("title") or "").strip()
    stem = Path(str(src.get("filename") or "")).stem
    if t and t.lower() not in (stem.lower(), "source", "audio", "track"):
        return t
    return out.name.replace("-", " ").replace("_", " ").title()


def _title_short(track: dict, out: Path, limit: int = 64) -> str:
    """The title for the card's description: an upload's full title can cost a fifth of the card's 300 tokens."""
    return _one_line(_title(track, out), limit)


# ------------------------------------------------------------------ measured layers in plain words ------------------
# One place that turns the time/form, pitch, room and character blocks of track.json into sentences. AUDIO.md, the
# report and the prompt plan print these same words, so the three never disagree. Nothing here measures; a block that
# is missing (an older breakdown) gives no words, never a default.

def audible(track: dict) -> dict:
    return track.get("audible") if isinstance(track.get("audible"), dict) else {}


def length_s(track: dict) -> float:
    """How long the audio is once leading and trailing silence are left out (the file length when unmeasured)."""
    a = audible(track)
    return float(a.get("audible_s") or (track.get("source") or {}).get("duration") or 0)


def audible_end(track: dict) -> float | None:
    a = audible(track)
    return float(a["end"]) if isinstance(a.get("end"), (int, float)) else None


def silence_line(track: dict) -> str | None:
    """`audio 0:00-1:50, then 31 s of silence`: printed once, never as a section; None when nothing is trimmed."""
    a = audible(track)
    if (a.get("lead_silence_s") or 0) >= 1.0 or (a.get("tail_silence_s") or 0) >= 1.0:
        return a.get("line")
    return None


def electronic(track: dict) -> bool:
    """Dance-music words (drop, breakdown, sidechain, a kick tuned to the key) only on measured evidence of electronic
    production (rhythm.grid_tightness or a sidechain pump). A breakdown finalized before track["character"] existed
    falls back to the sound pass's own evidence: a measured pump, or a kick on 75%+ of the loud sections' beats."""
    ch = track.get("character")
    if isinstance(ch, dict) and "electronic~" in ch:
        return bool(ch["electronic~"])
    snd = track.get("sound") if isinstance(track.get("sound"), dict) else {}
    return bool((snd.get("sidechain") or {}).get("pumping")) or (snd.get("kick_on_beat_share_in_loud_sections") or 0) >= 0.75


def character_line(track: dict) -> str | None:
    ch = track.get("character") or {}
    if not ch:
        return None
    gt = ch.get("grid_tightness") or {}
    bits = [str(ch.get("words") or "")]
    if gt.get("mad_ms") is not None:
        bits.append(f"drum hits sit a median {gt['mad_ms']} ms off a 16th grid fitted to them (a quantised, programmed "
                    "part is under 2.8 ms)")
    return "; ".join(b for b in bits if b)


def tempo_phrase(track: dict) -> str | None:
    """`speeds up from ~114 to ~130 BPM over 1:48` when the tempo moves one way, else the stability word."""
    rh = track.get("rhythm") or {}
    tt = rh.get("tempo_trend") or {}
    return tt.get("words") if tt.get("trend") and tt.get("words") else rh.get("tempo_stability")


def tempo_lines(track: dict) -> list[str]:
    """How the tempo moves, from the tracked beats before any grid (rhythm.tempo_curve), the beats the
    follows-the-playing grid respaced (rhythm.beat_repairs) and the map's own check against the beats
    (rhythm.tempo_map_check)."""
    rh = track.get("rhythm") or {}
    tt = rh.get("tempo_trend") or {}
    reps = rh.get("beat_repairs") or []
    chk = rh.get("tempo_map_check") or {}
    L = []
    if rh.get("tempo_drift") is not None:
        L.append(f"Tempo {tempo_phrase(track)}: it moves {rh['tempo_drift'] * 100:.1f}% (10th-90th percentile of the local "
                 "tempo, measured from the tracked beats before any grid is fitted; under 1.5% = a click track or a very "
                 "steady player)")
    if tt.get("trend") and tt.get("start_bpm"):
        follows = str(rh.get("grid") or "").startswith("follows")
        L.append(f"It {tt['trend']}: about {tt['start_bpm']:.0f} BPM at the start, {tt['end_bpm']:.0f} at the end "
                 f"({tt.get('change_pct', 0):+.1f}%)"
                 + ("; the bar grid, the tempo map and the MIDI follow the playing" if follows and chk.get("ok", True) else ""))
    for e in tt.get("level_episodes") or []:
        rep = next((x for x in reps if x["start"] < e["end"] and x["end"] > e["start"]), None)
        if rep:
            continue   # said once, with the repair, below
        L.append(f"At {_mmss(e['start'])}-{_mmss(e['end'])} the beat tracker counted at {e['ratio']}x the main beat "
                 f"(~{e['bpm']:.0f}): another way of counting the same music, left out of the tempo, not a tempo change")
    for x in reps:
        span = max(float(x["end"]) - float(x["start"]), 1e-6)
        bpm = 60.0 * int(x["beats_after"]) / span
        L.append(f"At {_mmss(x['start'])}-{_mmss(x['end'])} the beat tracker miscounted ({x.get('why')}): "
                 f"{x['beats_before']} tracked beats became {x['beats_after']} (~{bpm:.0f} BPM across the stretch). Those bar "
                 "lines carry the neighbouring tempo over; they were not heard")
    if chk.get("bars_off"):
        L.append(f"Tempo map check: {len(chk['bars_off'])} bar(s) sit more than 10% off the tempo the beats themselves show ("
                 + ", ".join(f"bar {b['bar']} {b['bpm']:.0f} vs {b['curve_bpm']:.0f} BPM" for b in chk["bars_off"][:5])
                 + "): a ritardando, a fermata or the tracker; check those bars by ear")
    elif chk.get("max_dev_pct") is not None:
        L.append(f"Tempo map check: every bar sits within {chk['max_dev_pct']:.1f}% of the tempo the tracked beats show")
    if rh.get("grid") and rh["grid"] != "constant":
        L.append(f"Bar grid: {rh['grid']}")
    return L


def odd_bars_line(track: dict) -> str | None:
    rh = track.get("rhythm") or {}
    ob = rh.get("tracked_odd_bars") or {}
    reps = rh.get("beat_repairs") or []
    # an odd bar inside a stretch the beats were repaired in is the tracker losing the beat, said by tempo_lines
    bars = [x for x in (ob.get("bars") or []) if not any(r_["start"] - 0.05 <= x["t0"] <= r_["end"] + 0.05 for r_ in reps)]
    n = ob.get("n", 0) - (len(ob.get("bars") or []) - len(bars))
    if n <= 0 or not bars:
        return None
    where = ", ".join(f"{x['beats']} beats at {_mmss(x['t0'])}" for x in bars[:6])
    return (f"The beat tracker heard {n} bar(s) of another length before the grid was fitted ({where}). The bar grid "
            "keeps one meter, so the music may not be in the same meter there~: check those spots by ear")


FEEL_SWING = ("light swing", "long-short")


def swung(track: dict) -> bool:
    """True only when the measured feel is a swing (never from a missing measurement)."""
    f = ((track.get("rhythm") or {}).get("feel") or {}).get("feel") or ""
    return f.startswith(FEEL_SWING)


def feel_line(track: dict) -> str | None:
    fe = (track.get("rhythm") or {}).get("feel") or {}
    if fe.get("offbeat_position") is None or not fe.get("feel"):
        return None
    s = (f"{fe['feel']}: the off-beat (the 'and' between two beats) lands at {_pct(fe['offbeat_position'])} of the way to "
         "the next beat (50% = straight, 67% = a full long-short swing)")
    if fe.get("offbeat_share") is not None:
        s += f", measured on the {_pct(fe['offbeat_share'])} of beats that have an off-beat note"
    if fe.get("groove_ms") is not None:
        s += (f"; hits spread a median {fe['groove_ms']:.1f} ms around the beat (measured to {fe.get('resolution_ms')} ms"
              + (f", the beat tracker's own {fe['bias_ms']:.0f} ms lag removed" if fe.get("bias_ms") else "") + ")")
    return s


def _sec_names(track: dict) -> dict:
    return {s.get("id"): f"#{n:02d} {_label(s)} ({_mmss(s['start'])})" for n, s in enumerate(_secs(track), 1)}


def accent_lines(track: dict) -> list[str]:
    """rhythm.accents.words with section ids turned into `#10 chorus (2:11)`."""
    ac = (track.get("rhythm") or {}).get("accents") or {}
    names = _sec_names(track)
    out = []
    for w in ac.get("words") or []:
        m = re.match(r"^(sec_\d+): (.*)$", str(w))
        out.append(f"{names.get(m.group(1), m.group(1))}: {m.group(2)}" if m else str(w))
    return out


def strains_on(track: dict) -> dict | None:
    st = track.get("strains") or {}
    return st if st.get("applies") else None


TUNE_VOCAL_MAX = 0.2   # the strain reader's refusal is printed only when the vocal stem is on under this share of beats


def strain_lines(track: dict) -> list[str]:
    st = track.get("strains") or {}
    if not st.get("applies"):
        # a mostly instrumental tune in steady time the reader refused: say why no parts are lettered (strains.period).
        # Not on a song with a voice most of the way (a pop song, a blues): parts in rounds is not its frame
        words = (st.get("period") or {}).get("words")
        vs = st.get("vocal_share")
        if words and (track.get("rhythm") or {}).get("pulse") != "free" and isinstance(vs, (int, float)) and vs < TUNE_VOCAL_MAX:
            return [f"Tune form: the strain reader letters no parts~: {words}."]
        return []
    L = [f"Tune form (measured on the pitched parts, beat by beat): {st.get('words')}."]
    if st.get("order"):
        L.append(f"Order of the parts: {' '.join(st['order'])}. A tune like this is parts played in rounds, not intro / "
                 "verse / chorus" + ("; parts marked sung have a voice in them" if any((p or {}).get("sung") for p in (st.get("parts") or {}).values()) else "") + ".")
    if st.get("crooked~"):
        L.append(f"Crooked~ (an uneven number of beats from one time to the next): {', '.join(st['crooked~'])}.")
    return L


def audience_events(track: dict) -> list[dict]:
    return ((track.get("audience") or {}).get("events")) or []


def audience_lines(track: dict) -> list[str]:
    ev = audience_events(track)
    if not ev:
        return []
    lead = [e for e in ev if e.get("lead_in")]
    after = [e for e in ev if not e.get("lead_in")]
    L = []
    if lead:
        L.append(f"Before the tune starts: {len(lead)} stretch(es) of talk~ over a quiet tune-up: "
                 + "; ".join(f"{e['kind']} {_mmss(e['start'])}-{_mmss(e['end'])}" for e in lead[:8])
                 + ". A voice near the level of the whole mix that does not hold notes, over instruments well under their "
                 "playing level; it is the room, not a part of the piece.")
    if after:
        L.append(f"The room: {len(after)} stretch(es) where the music has stopped and an audience~ or talk~ sounds: "
                 + "; ".join(f"{e['kind']} {_mmss(e['start'])}-{_mmss(e['end'])}" for e in after[:8])
                 + ". Inferred from how noisy and how pitched it is; it is the room, not an instrument of the piece.")
    return L


def _in_audience(t: float, ev: list[dict]) -> bool:
    return any(e["start"] - 0.05 <= t <= e["end"] + 0.05 for e in ev)


def drone_line(track: dict) -> str | None:
    dr = (track.get("harmony") or {}).get("drone") or {}
    if not dr.get("is_drone"):
        return None
    secs = len(dr.get("sections") or [])
    return (f"{dr.get('text') or 'a drone~'}: the low register holds {dr.get('name')} {_pct(dr.get('share') or 0)} of its "
            f"voiced time ({_pct(dr.get('with_fifth') or 0)} with its fifth), in {secs} of {len(_secs(track))} sections. Music "
            "over a held note does not move between chords, so no chord chart, loop or roman numerals are given; the "
            "chord readers' output is kept as data only")


def _on(source: str) -> str:
    """`the vocals stem` for a stem name, else the reader's own words (`the whole recording above the drone ...`)."""
    return f"the {source} stem" if source in STEM_ORDER else source


def tuning_lines(track: dict) -> list[str]:
    """Reference pitch, the off-speed flag, sounding vs played key, the pitch set in cents, voice ranges, tuned drums."""
    tu = track.get("tuning") or {}
    L = []
    if tu.get("ref_hz"):
        L.append(f"Reference pitch: A = {tu['ref_hz']} Hz, {int(round(tu['cents'])):+d} cents from A440 (100 cents = one semitone; "
                 "measured from the spectral peaks)")
        sp = tu.get("speed_flag")
        if sp:
            ifs = [x for x in sp.get("if_played_in") or [] if isinstance(x.get("speed_pct~"), (int, float))]
            both = "" if "if they played in" in str(sp.get("text")) else ("; ".join(f"if they played in {x['key']}, this copy runs {abs(x['speed_pct~']):.1f}% "
                              f"{'fast' if x['speed_pct~'] > 0 else 'slow'}" for x in ifs) + ". ") if ifs else ""
            L.append(f"Speed~: {sp.get('text')}. {both}To hear it at A440: play it x{sp.get('rate_to_upper')} (up) or "
                     f"x{sp.get('rate_to_lower')} (down). {str(sp.get('why') or '')[:1].upper()}{str(sp.get('why') or '')[1:]}")
        if tu.get("sounding_key"):
            L.append(f"Sounding key~: {tu['sounding_key']} (what this copy sounds). The key a player fingers is "
                     + (f"{tu['played_key']}~" if tu.get("played_key") else "unconfirmed: a cross-tuned or low-tuned "
                        "instrument, or a copy off speed, sounds a different key from the one played"))
        ps = tu.get("pitch_set") or []
        if ps:
            centre = (tu.get("centre") or {}).get("name")
            L.append("Pitch set (the notes the melody uses, in cents above "
                     + (f"the centre {centre}" if centre else "its most-used note") + "; a piano's 12 steps are multiples "
                     "of 100" + (f"; measured on {_on(tu['source'])}" if tu.get("source") else "") + "): "
                     + ", ".join(f"{x['name']} {x['cents']:.0f}" + (" (the drone)" if x.get("drone") else
                                                                     " (inflected)" if x.get("inflected") else "")
                                 for x in ps if isinstance(x.get("cents"), (int, float))))
        th = tu.get("third") or {}
        if th.get("text"):
            L.append(f"Third~: {th['text']}" + (f", on {th['over']}" if th.get("over") else "")
                     + (f" ({_pct(th['share'])} of them)" if isinstance(th.get("share"), (int, float)) else ""))
        ss = tu.get("stem_set") or {}
        if ss.get("pitch_set"):
            L.append(f"The {ss.get('source') or '?'} stem alone holds: " + ", ".join(
                f"{x['name']} {x['cents']:.0f}" + (" (inflected)" if x.get("inflected") else "")
                for x in ss["pitch_set"] if isinstance(x.get("cents"), (int, float))) + " (one separated part, not the whole melody)")
        mc = tu.get("melody_check") or {}
        if mc.get("missing"):
            L.append(f"Missing from the pitch set but held by the melody reader ({mc.get('reader')}): "
                     + ", ".join(str(m.get("name") if isinstance(m, dict) else m) for m in mc["missing"]))
        infl = [d for d in tu.get("degrees") or [] if d.get("inflected")]
        if infl:
            L.append("Inflected notes (sung or played 15 cents or more off the piano note, on purpose or by style): "
                     + ", ".join(f"{d['name']}" + (f" ({d['degree']})" if d.get("degree") else "") + f" {d['cents']:+.0f} c"
                                 for d in infl))
        g = tu.get("grid") or {}
        if g.get("median_abs_cents") is not None:
            L.append(f"Each held note's centre sits on average {g['median_abs_cents']} cents from the 12-step grid (the "
                     "share-weighted mean of the per-note medians in the table below)"
                     + (" (they fit it)" if g.get("fits_12") else " (they do not fit 12 equal steps well)")
                     + (f"; around each note they spread a median {g['spread_cents']} cents (vibrato, scoops)"
                        if isinstance(g.get("spread_cents"), (int, float)) else "")
                     + f", measured on {_on(tu.get('source') or '?')}")
    for sid, v in (track.get("voice_ranges") or {}).items():
        L.append(f"Voice range ({v.get('stem') or sid} stem, {v.get('voiced_s')} s of held pitch): {v.get('text')}")
    td = track.get("tuned_drums") or {}
    if td.get("text"):
        L.append(f"Low drum: {td['text']} (a drum whose boom holds one note)")
    return L


def degree_table(track: dict) -> list[str]:
    tu = track.get("tuning") or {}
    degs = tu.get("degrees") or []
    if not degs:
        return []
    L = ["| note | degree | share of held notes | cents off the piano note (median) | spread (IQR) | inflected |",
         "|---|---|---|---|---|---|"]
    for d in sorted(degs, key=lambda d: -d.get("share", 0)):
        iqr = d.get("iqr") or [None, None]
        L.append(f"| {d.get('name')} | {d.get('degree') or '-'} | {_pct(d.get('share') or 0)} | {d.get('cents'):+.0f} | "
                 f"{iqr[0]} to {iqr[1]} | {'yes' if d.get('inflected') else 'no'} |")
    return L


def loop_line(track: dict) -> str | None:
    ls = (track.get("harmony") or {}).get("loop_share") or {}
    if not ls.get("share") or ls["share"] < 0.5:
        return None
    by = Counter(s.get("pattern_by") for s in _secs(track) if s.get("pattern_by"))
    return (f"{_pct(ls['share'])} of the chord time is one {len(ls.get('loop') or [])}-chord loop~ "
            f"({' '.join(ls.get('loop') or [])}), so the chords cannot tell sections apart: the pattern letters come from "
            + ", ".join(f"{w} ({n} sections)" for w, n in by.most_common()))


# ------------------------------------------------------------------ the spine: form.md ------------------------------

TRANSITION_MIN_DB = 3.0   # a level change under this at a section start is "continue", whatever its sign
ENERGY_TYPES = {"drop": 1, "lift": 1, "build": 1, "rise": 1, "breakdown": -1, "dip": -1, "fall": -1, "continue": 0}
TRANSITION_STEMS = ("drums", "bass")


def stem_present(track: dict, stem: str) -> bool:
    """The separated part is in the recording: its stem is under 40 dB below the mix (the same test as the
    Arrangement line's 'not in the recording')."""
    p = (((track.get("stems") or {}).get("presence") or {}).get(stem) or {})
    return bool(p) and (p.get("share_db") if p.get("share_db") is not None else -99) > -40


def transition(track: dict, n: int) -> dict:
    """How section n (1-based) starts, re-derived where it is printed from the numbers the page prints beside it:
    the kind from the sign and size of the level jump (under TRANSITION_MIN_DB = continue; a "fall" is never a
    level rise), and which parts come in or drop out from the per-section stem levels of arrangement.md (on in
    this section and off in the one before), for parts that are in the recording at all. A dance word (drop,
    breakdown) stays only on electronic music and only when its sign agrees.
    Returns {"type", "jump_db", "in": [...], "out": [...]}."""
    secs = _secs(track)
    s = secs[n - 1]
    tr = s.get("transition_in") or {}
    kind = tr.get("type")
    if n == 1 or kind in (None, "start"):
        return {"type": "start", "jump_db": None, "in": [], "out": []}
    prev = secs[n - 2]
    if is_room(s) and not is_room(prev):   # applause or talk after the tune: the music stops, no part "drops out"
        return {"type": "music stops", "jump_db": tr.get("jump_db"), "in": [], "out": []}
    on = lambda x, k: bool(((x.get("stems") or {}).get(k) or {}).get("on"))  # noqa: E731
    stems = [k for k in TRANSITION_STEMS if stem_present(track, k)]
    ins = [k for k in stems if on(s, k) and not on(prev, k)]
    outs = [k for k in stems if on(prev, k) and not on(s, k)]
    jump = tr.get("jump_db")
    if kind not in ENERGY_TYPES or not isinstance(jump, (int, float)):
        t = kind
    elif abs(jump) < TRANSITION_MIN_DB:
        t = "breakdown" if kind == "breakdown" and electronic(track) and "drums" in outs else "continue"
    elif electronic(track) and ENERGY_TYPES[kind] == (1 if jump > 0 else -1) and kind not in ("rise", "fall", "continue"):
        t = kind
    else:
        t = "rise" if jump > 0 else "fall"
    return {"type": t, "jump_db": jump, "in": ins, "out": outs}


def transition_words(t: dict) -> str:
    """`rise +2.7dB, bass comes in` from transition()."""
    if t.get("type") == "start":
        return "start"
    bits = [str(t.get("type") or "?") + (f" {t['jump_db']:+.1f}dB" if isinstance(t.get("jump_db"), (int, float)) else "")]
    plural = ("drums", "vocals")
    bits += [f"{k} {'come' if k in plural else 'comes'} in" for k in t.get("in") or []]
    bits += [f"{k} {'drop' if k in plural else 'drops'} out" for k in t.get("out") or []]
    return ", ".join(bits)


def big_change(t: dict) -> bool:
    return t.get("type") not in (None, "start", "continue") or bool(t.get("in") or t.get("out"))


ROOM_LABELS = ("audience", "talk", "audience and talk", "silence")


def is_room(s: dict) -> bool:
    """The room or silence after (or before) the music, not a section of it: no drone, pedal, chord or stem words,
    no energy rank among the music's sections, and no bars when it holds none (form.audience_labels sets room~)."""
    return bool(s.get("room~")) or (s.get("label") or "") in ROOM_LABELS


def has_bars(s: dict) -> bool:
    """False for a section that holds no bar (a room cut at the point the music stops: bar0 = bar1 + 1)."""
    return isinstance(s.get("bar0"), int) and isinstance(s.get("bar1"), int) and s["bar1"] >= s["bar0"]


def _sec_flags(track: dict, s: dict, chords: list[dict]) -> list[str]:
    f = []
    room = is_room(s)
    for tag in ("drone", "pedal"):
        if s.get(tag) and not room:   # a held note in applause or talk is the band's last chord, not a pedal
            f.append(f"{tag} on {s[tag].get('name') or '?'}~")
    ev = [e for e in audience_events(track) if min(e["end"], s["end"]) - max(e["start"], s["start"]) > 0.3]
    if ev:
        f.append("the room: " + ", ".join(dict.fromkeys(e["kind"] for e in ev)))
    if not (s.get("tonality") or {}).get("tonal", True):
        f.append("no clear chords (rhythm/texture)")
    if chords:
        no = sum(1 for c in chords if c.get("agree") == "no")
        if no / len(chords) > 0.5:
            f.append(f"chord readers disagree on {no} of {len(chords)}")
    return f


def form_line(track: dict, n: int, s: dict) -> str:
    chords = _own_chords(track, s)
    f: dict[str, str] = {} if _free(track) or not has_bars(s) else {"bars": f"{s['bar0']}-{s['bar1']}"}
    pat = s.get("pattern")
    if pat:
        f["pattern"] = pat + (f" {s['pattern_sim']:.2f}" if s.get("pattern_sim") is not None else "") \
            + (" by melody" if s.get("pattern_by") == "vocal melody" else "")
    if s.get("label"):
        src = _name_src(s, short=True)
        st = s.get("strain") or {}
        if st:
            src = f"{st.get('beats')} beats" + (", sung" if st.get("sung") else "")
        f["form~"] = s["label"] + (f" ({src})" if src else "")
    if chords:
        f["chords~"] = _one_line(compress([c["label"] for c in chords]), 140)
    if s.get("energy") is not None:
        f["energy"] = f"{s['energy']:.2f}" + (f" ({s['energy_db']:.1f}dB)" if s.get("energy_db") is not None else "")
    on = sorted(((k, v.get("db", -99)) for k, v in (s.get("stems") or {}).items() if v.get("on")), key=lambda kv: -kv[1])
    f["stems"] = " ".join(k for k, _ in on) or "none"
    if s.get("transition_in"):
        f["transition"] = transition_words(transition(track, n))
    fl = _sec_flags(track, s, chords)
    if fl:
        f["flag"] = ", ".join(fl)
    head = f"#{n:02d} {s['start']:.2f}-{s['end']:.2f}"
    return " | ".join([head] + [f"{k} {_one_line(f[k])}" for k in FORM_KEYS if f.get(k)])


FORM_SHORT = {"In": "intro", "V": "verse", "Pre": "pre-chorus", "C": "chorus", "Int": "interlude", "Br": "bridge",
              "Inst": "instrumental", "Solo": "solo", "Drop": "drop", "Bd": "breakdown", "S": "unnamed section", "Out": "outro",
              "Aud": "audience", "Talk": "talk", "Aud+Talk": "audience and talk", "Sil": "measured silence",
              "lead-in": "before the tune", "end": "after the tune",
              "1st": "first half", "2nd": "second half"}


def form_legend(form: str, track: dict | None = None) -> str:
    """Only the short names this form string uses: a fiddle tune's legend never lists `Drop drop`. A form of bare
    letters is pattern letters (free time) or the parts of a tune (strains), never `C chorus`."""
    got = list(dict.fromkeys(str(form or "").split("-")))
    if track is not None and (strains_on(track) or _free(track)):
        named = [x for x in got if x in FORM_SHORT and len(x) > 1]
        what = ("a letter = a part of the tune, played in rounds" if strains_on(track) else
                "free time: a letter = a stretch of material, the same letter = it comes back (measured)")
        return ", ".join([what] + [f"{x} {FORM_SHORT[x]}" for x in named])
    bits = [f"{x} {FORM_SHORT[x]}" for x in got if x in FORM_SHORT]
    if any(len(x) == 1 and x.isalpha() and x not in FORM_SHORT for x in got):
        bits.append("a bare letter = a part of a tune played in rounds")
    return ", ".join(bits) or "section names"


def _form_legend() -> list[str]:
    return [
        "One section per line: `#<n> start-end (seconds) | key value | ...`. A key ending in `~` is inferred; "
        "a bare key is measured.",
        "`bars` song bar numbers (bar 1 = first downbeat) - `pattern` sections that sound alike share a letter, the "
        "number is how alike (chroma similarity, 1.00 = identical; shown on repeats) - `form~` the section's name, a "
        "model's guess; `(rule; model said chorus)` = a rule renamed it, `(same music as #02)` = it took the name of the "
        "section it repeats, `section` = no name, `instrumental` = a section with no voice in it, `audience` / `talk` = the "
        "music has stopped and the room sounds, `part A` = one part of a tune played in rounds (its length in beats), "
        "`silence` = measured silence (under -60 dBFS); `pattern ... by melody` = letters from the sung melody, because "
        "one chord loop runs through the song - `chords~` chords heard in the section (a chord spanning a boundary counts where it mostly sits), `(A B)x4` = played 4 times - `energy` loudness "
        "rank within this song (0 quietest section, 1 loudest) and its level - `stems` separated parts that play, "
        "loudest first (names are the separator's buckets, not confirmed instruments) - `transition` how the section "
        "starts, from the loudness jump - `flag` look again.",
        f"Everything about one section: `{DIR}/sections/<n>.md` (e.g. `{DIR}/sections/05.md`).",
    ]


# ------------------------------------------------------------------ L3: sections ------------------------------------

def _section_file(track: dict, n: int, s: dict, line: str) -> str:
    key = _key(track)
    chords = _sec_chords_overlap(track, s)
    pat = s.get("pattern")
    same = [i for i, x in enumerate(_secs(track), 1) if x.get("pattern") == pat and i != n] if pat else []
    meta = {"part": "section", "section": n, "id": s.get("id"), "time": [round(s["start"], 3), round(s["end"], 3)],
            "bars": [s["bar0"], s["bar1"]], "pattern": pat, "form~": s.get("label"),
            "stems_on": [k for k, v in (s.get("stems") or {}).items() if v.get("on")]}
    nb = s["bar1"] - s["bar0"] + 1
    free = _free(track)
    if free or not has_bars(s):
        del meta["bars"]   # free time: the 2-second windows behind bar0/bar1 are a ruler, not bars; a room holds none
    L = [f"# Section {n:02d}: {_label(s)}~ - {_mmss(s['start'])} to {_mmss(s['end'])} "
         + ("(free time)" if free else f"(bars {s['bar0']}-{s['bar1']})" if has_bars(s) else "(no bars: the music has stopped)"), "",
         "Its line in the spine:", "", f"```{FORM_BLOCK}", line, "```", "", "## Measured", "",
         f"- **Time**: {s['start']:.2f}-{s['end']:.2f} s ({s['end'] - s['start']:.1f} s"
         + (", free time: no bars)" if free else f", {nb} bars)" if has_bars(s) else ", no bars)")]
    if s.get("energy_db") is not None:
        L.append(f"- **Loudness**: {s['energy_db']:.1f} dB average; energy rank {s.get('energy', 0):.2f} "
                 "(0 = the quietest section of this song, 1 = the loudest)")
    if pat:
        if s.get("pattern_sim") is not None:
            L.append(f"- **Pattern {pat}**: repeats earlier material (similarity {s['pattern_sim']:.2f}; 1.00 = the "
                     "same chroma, i.e. the same notes and chords)" + (f"; also sections {', '.join(f'{i:02d}' for i in same)}" if same else ""))
        else:
            L.append(f"- **Pattern {pat}**: first time this material appears" +
                     (f"; it comes back in sections {', '.join(f'{i:02d}' for i in same)}" if same else "; it does not come back"))
    tr = s.get("transition_in") or {}
    if tr:
        t = transition(track, n)
        L.append(f"- **How it starts**: {transition_words(t)}" +
                 ("" if t["type"] == "start" else " (loudness of its first 2 bars vs the 2 bars before; parts in or out "
                  "from the section levels in arrangement.md)"))
    ton = s.get("tonality") or {}
    if ton:
        L.append(f"- **Tonality**: chordness {ton.get('chordness')}, key strength {ton.get('key_strength')} "
                 f"({'clear chords' if ton.get('tonal') else 'no clear chords: no chords are written here'}; "
                 "flat noise scores about 0.5, tonal music 0.75-0.95)")
    st = s.get("stems") or {}
    if st:
        L += ["", "Separated parts (level vs that part's own loudest bar; on = within 18 dB of it; bars on = share of "
              "this section's bars where it is on):", "",
              "| stem | level | playing | bars on |", "|---|---|---|---|"]
        for k in _stems(track):
            if k in st:
                share = st[k].get("on_share")
                L.append(f"| {k} | {st[k].get('db', 0):+.1f} dB | {'on' if st[k].get('on') else 'off'} | "
                         f"{'-' if share is None else _pct(share)} |")
    L += ["", "## Inferred (~)", ""]
    if s.get("label"):
        L.append(f"- **Name~**: {s['label']}. Named by {_name_src(s) or s.get('label_by') or 'the tools'}. "
                 "A guess; the boundaries above are measured.")
    if s.get("pattern_by"):
        L.append(f"- **Pattern letter from**: {s['pattern_by']}"
                 + (" (the sung melody, beat by beat: the chords are one loop all through the song)" if s["pattern_by"] == "vocal melody" else ""))
    st = s.get("strain") or {}
    if st:
        L.append(f"- **Part {st.get('part')}** of the tune: {st.get('beats')} beats, {st.get('start'):.2f}-{st.get('end'):.2f} s"
                 + (", sung" if st.get("sung") else ", played (no voice)") + ".")
    room = is_room(s)
    for tag, words in (("drone", "the whole piece rests on one held low note"), ("pedal", "this section holds one low note under it")):
        if s.get(tag) and not room:
            L.append(f"- **{tag.title()}~ on {s[tag].get('name') or '?'}**: {words} ({_pct(s[tag].get('share') or 0) if isinstance(s[tag].get('share'), (int, float)) else 'measured'} of its low-register time).")
    ev = [e for e in audience_events(track) if min(e["end"], s["end"]) - max(e["start"], s["start"]) > 0.3]
    if ev:
        L.append("- **The room~**: " + "; ".join(f"{e['kind']} {_mmss(e['start'])}-{_mmss(e['end'])} ({_one_line(e.get('why'), 160)})"
                                                 for e in ev) + ".")
    if chords:
        kn = key.get("name") or "the key"
        L += [f"- **Chords~** (roman numerals are relative to {kn}~; I = home chord, V = the chord that pulls home). "
              "`agree`: full = both chord readers name this chord, root = same root note but a different type, "
              "no = they disagree. `template top-2` are the chroma reader's best matches as cosine scores "
              "(0-1 similarity, not probability).", "",
              "| time | bar | chord~ | roman~ | by | agree | template top-2 (cosine) |", "|---|---|---|---|---|---|---|"]
        for c in chords:
            held = " (held over)" if c["t0"] < s["start"] - 0.05 else ""
            tops = ", ".join(f"{x['label']} {x['cos']:.2f}" for x in (c.get("template_top") or [])[:2]) or "-"
            L.append(f"| {c['t0']:.2f}-{c['t1']:.2f}{held} | {c.get('bar') or '-'} | {c['label']} | {c.get('roman') or '-'} "
                     f"| {c.get('by', '?')} | {_agree(c)} | {tops} |")
        no = sum(1 for c in chords if c.get("agree") == "no")
        if all(c.get("agree") is None for c in chords):
            L += ["", "Only one chord reader ran (`agree` -): no chord here is cross-checked."]
        else:
            L += ["", f"Readers agree fully on {sum(1 for c in chords if c.get('agree') == 'full')} of {len(chords)} chords here"
                  + (f"; treat the {no} marked `no` as unconfirmed." if no else ".")]
    elif ton and not ton.get("tonal", True):
        L.append("- **Chords~**: none written; this section has no clear chords.")
    notes = track.get("_notes") or {}
    rows = []
    for part, ns in notes.items():
        inside = [x for x in ns if s["start"] <= x["start"] < s["end"]]
        if inside:
            lo, hi = min(x["pitch"] for x in inside), max(x["pitch"] for x in inside)
            rows.append(f"{part} {len(inside)} notes (MIDI pitch {lo}-{hi})" if part != "drums" else
                        f"drums {len(inside)} hits ({', '.join(f'{v} {c}' for v, c in Counter(x.get('voice', '?') for x in inside).most_common())})")
    if rows:
        L.append(f"- **Notes~** transcribed here (sketches, see `{DIR}/stems/`): " + "; ".join(rows))
    return _sized(meta, "\n".join(L))


# ------------------------------------------------------------------ L3: stems ---------------------------------------

def _stem_file(track: dict, stem: str) -> str:
    st = track.get("stems") or {}
    pres = (st.get("presence") or {}).get(stem) or {}
    per_bar = (st.get("per_bar_db") or {}).get(stem) or []
    rel = (st.get("files") or {}).get(stem)
    meta = {"part": "stem", "stem": stem, "file": rel, "model": st.get("model")}
    L = [f"# Stem: {stem}", "",
         f"What the separator ({st.get('model') or 'unknown model'}) put in its `{stem}` bucket. The name is the "
         "model's category, not a confirmed instrument: other sounds can leak in (bleed).", ""]
    if rel:
        L += [f"Audio: `{rel}`.", ""]
    L += ["## Measured", ""]
    if pres:
        L.append(f"- **Share of the mix**: {pres.get('share_db', 0):.1f} dB (0 = as loud as the whole mix)"
                 + (f"; plays in {_pct(pres['bars_on'])} of bars" if pres.get("bars_on") is not None else ""))
        if (pres.get("share_db") or 0) < -40:
            L.append("- Almost silent: probably not in the song at all; what is here is likely leakage from other parts.")
    rows = [(n, s) for n, s in enumerate(_secs(track), 1) if stem in (s.get("stems") or {})]
    if rows:
        L += ["", "Per section (level vs this stem's loudest bar; on = within 18 dB):", "",
              "| section | name~ | time | level | playing |", "|---|---|---|---|---|"]
        for n, s in rows:
            v = s["stems"][stem]
            L.append(f"| {n:02d} | {_label(s)} | {_mmss(s['start'])}-{_mmss(s['end'])} | {v.get('db', 0):+.1f} dB | "
                     f"{'on' if v.get('on') else 'off'} |")
    if per_bar:
        L += ["", "Level per bar, one digit per bar (9 = its loudest bar, 0 = 40 dB quieter or silent), "
              "lines start with their bar number:", "", "```", *_curve(per_bar), "```"]
    L += ["", "## Inferred (~)", ""]
    part = STEM_NOTES.get(stem)
    summ = ((track.get("notes") or {}).get(part) or {}) if part else {}
    if summ:
        bits = [f"{summ.get('n', 0)} notes by {summ.get('by', '?')}"]
        if summ.get("range"):
            bits.append(f"MIDI pitch range {summ['range'][0]}-{summ['range'][1]}")
        if part == "bass" and summ.get("root_agreement") is not None:
            bits.append(f"{_pct(summ['root_agreement'])} of them sit on the chord's root or bass note")
        if part == "drums" and summ.get("voices"):
            bits.append("voices " + ", ".join(f"{k} {v}" for k, v in summ["voices"].items()))
        if part == "melody":
            bits.append(f"{summ.get('vocal_notes', '?')} sung, {summ.get('instrumental_notes', '?')} instrumental lead notes")
        L.append(f"- **Notes~**: " + "; ".join(bits) + f". MIDI: `remake/midi/{part}.mid`.")
        if "sketch" in str(summ.get("by", "")):
            L.append("- This transcription is a sketch: good for timing and pattern, not for exact notes.")
    else:
        L.append("- No notes transcribed for this stem in this version.")
    return _sized(meta, "\n".join(L))


# ------------------------------------------------------------------ L2: topic files ---------------------------------

def _harmony_md(track: dict) -> str:
    h = track.get("harmony") or {}
    k = _key(track)
    chords = _chords(track)
    L = ["# Harmony", "", "Everything here is inferred (~): chord and key names come from readers that can be wrong. "
         "Two independent chord readers are compared; where they agree, trust it more.", "",
         "Plain words: the **key** is the song's home base (the chord the music wants to end on). **Roman numerals** "
         "number chords by their place in the key: I is home, IV and V are the strong neighbours, a lowercase numeral is "
         "a minor chord. A chord outside the key adds colour or surprise.", "", "## Key~", ""]
    if k:
        L.append(f"- **{k.get('name')}~**, confidence {k.get('confidence')} (decided by: {k.get('decided_by')})")
        L += ["", "Three key readers vote; each can be wrong. `relation` compares a reader's pick with another's: same, "
              "parallel (same home note, major vs minor), relative (same notes, different home) or other.", "",
              "| reader | how it decides | says |", "|---|---|---|"]
        L.append("| note histogram | correlates how often each note sounds with each key's profile (Krumhansl-Schmuckler) | "
                 + (", ".join(f"{x['name']} {x['score']:.2f}" for x in k["histogram_top"]) if k.get("histogram_top")
                    else "-") + " |")
        L.append("| SheetSage2 | a music model listening to the audio | "
                 + (f"{k['sheetsage2']} (relation to the histogram: {k.get('relation') or '?'})" if k.get("sheetsage2") else "-")
                 + " |")
        cr = k.get("chords_reader") or {}
        if cr:
            tells = cr.get("tells") or {}
            tell = ", ".join(f"{a} {b}" for a, b in tells.items() if b)
            share = cr.get("home_chord_share")
            L.append("| chords | which chord feels like home: first, last and most-held chord, and chord tones | "
                     f"{cr.get('name') or '-'}" + (f"; its home chord holds {_pct(share)} of chord time" if share is not None else "")
                     + (f"; {tell}" if tell else "") + (f" (relation: {cr['relation']})" if cr.get("relation") else "") + " |")
        else:
            L.append("| chords | which chord feels like home | - (not run) |")
        if k.get("tool_pick_before_chords"):
            L.append(f"\nThe chords switched the key: the tools first picked {k['tool_pick_before_chords']}.")
        cf = k.get("chord_fit") or {}
        if cf and _chords(track):
            L.append(f"\nHow the chords fit {k.get('name')}~ (every chord tone checked, by chord time): {_pct(cf.get('in', 0))} use only "
                     f"its scale's notes, {_pct(cf.get('raised', 0))} use the raised 6th or 7th of a minor key (harmonic / melodic "
                     f"minor, e.g. V7 in minor), {_pct(cf.get('borrowed', 0))} are borrowed from the parallel key, "
                     f"{_pct(cf.get('outside', 0))} are outside it. Low 'in + raised + borrowed' = the key or the chords are wrong.")
        elif k.get("chords_in_key_share") is not None and _chords(track):
            L.append(f"\n{_pct(k['chords_in_key_share'])} of chord time uses only notes of {k.get('name')}~'s scale.")
        if k.get("between"):
            L.append(f"\nThis copy sits far off A440, so its key reads between {k['between'][0]} and {k['between'][1]}~ "
                     "(confidence capped at 0.5): see the speed line under Tuning below.")
        if k.get("functional") is False:
            L.append(f"\nNot a key in the chord-to-chord sense: {k.get('drone') or 'the music rests on one note'}. The centre~ is "
                     f"{k.get('centre')}; the major/minor word above is a reader's label on music that does not move between chords.")
    dl = drone_line(track)
    if dl:
        L += ["", "## Drone~", "", dl + "."]
        od = h.get("chords_over_drone") or []
        if od:
            L.append(f"The chord readers still heard {len(od)} chord(s) over it (kept in track.json `harmony.chords_over_drone`, "
                     "not charted): they are the overtones and passing notes over the held note, not a progression.")
    tl = tuning_lines(track)
    if tl:
        L += ["", "## Tuning and the notes themselves", ""] + [f"- {x}." for x in tl]
        dt = degree_table(track)
        if dt:
            L += ["", "Each note of the scale as it is actually sung or played (measured on held notes, against the measured "
                  "reference pitch; 0 = exactly on the piano note):", ""] + dt
    ll = loop_line(track)
    if ll:
        L += ["", f"**One loop~**: {ll}."]
    ag = h.get("agreement") or {}
    if ag.get("segments") and _one_reader(track):
        L += ["", "## How sure the chords are", "",
              f"- {ag['segments']} chord changes, from one chord reader only ({', '.join(h.get('readers') or []) or 'unknown'}): "
              "nothing cross-checks them, treat every chord as unconfirmed."
              + (f" ({ag['note']})" if ag.get("note") else "")]
    elif ag.get("segments"):
        L += ["", "## How sure the chords are", "",
              f"- {ag['segments']} chord changes. Both readers name the same chord for {_pct(ag.get('full') or 0)}; "
              f"the same root note for {_pct(ag.get('root') or 0)}.",
              f"- Readers: {', '.join(h.get('readers') or []) or 'unknown'}. Chord types beyond major/minor (7ths, sus) come "
              "from SheetSage2 alone and are unconfirmed by the chroma reader, which only votes on triads."]
    if h.get("tonal_share") is not None and not (h.get("drone") or {}).get("is_drone"):
        # over a drone the chordness score measures the drone's steady harmonics, not chords: not printed then
        L.append(f"- Share of the song with clear chords (measured): {_pct(h['tonal_share'])}")
    # per pattern progression
    seen: dict[str, tuple[int, dict]] = {}
    count = Counter(s.get("pattern") for s in _secs(track))
    for n, s in enumerate(_secs(track), 1):
        if s.get("pattern") and s["pattern"] not in seen:
            seen[s["pattern"]] = (n, s)
    if seen:
        L += ["", "## Progression per pattern~", "",
              "Each distinct section pattern once (its first appearance); `(A B)x4` = played 4 times.", ""]
        for pat, (n, s) in seen.items():
            cs = _own_chords(track, s)
            if not cs:
                L.append(f"- **{pat}** ({_label(s)}~, {count[pat]}x): no chords")
                continue
            L.append(f"- **{pat}** ({_label(s)}~, {count[pat]}x, first at section {n:02d}): "
                     f"{compress([c['label'] for c in cs])}  |  {compress([c['label'] for c in cs], [c.get('roman') or '?' for c in cs])}")
    loops = Counter()
    for n, s in enumerate(_secs(track), 1):
        for unit, times in _loops([c["label"] for c in _own_chords(track, s)]):
            loops[unit] += times
    if loops and not loop_line(track):   # the One loop~ line above already names the loop: one loop, one size
        unit, times = loops.most_common(1)[0]
        L += ["", f"**Main loop~**: {' '.join(unit)}, played {times} times in total."]
    mode = k.get("mode", "major")
    outside = Counter()
    lab_of, why_of = {}, {}
    for c in chords:
        if (c.get("fit") in ("raised", "borrowed", "outside")) if c.get("fit") else _diatonic(c.get("roman", ""), mode) is False:
            r_ = c.get("roman") or c["label"]
            outside[r_] += 1
            lab_of.setdefault(r_, c["label"])
            if c.get("colour"):
                why_of.setdefault(r_, c["colour"])
    if outside:
        L += ["", f"## Chords outside the key's own scale~", "",
              f"Not built only from the notes of {k.get('name', 'the key')}'s scale: a raised 7th of a minor key, a borrowed "
              "chord or a chord from outside, each adding colour.", ""]
        L += [f"- {r} ({lab_of[r]}): {n}x" + (f" - {why_of[r]}" if r in why_of else "") for r, n in outside.most_common()]
    if chords:
        dur = Counter()
        for c in chords:
            dur[c["label"]] += c["t1"] - c["t0"]
        tot = sum(dur.values()) or 1
        L += ["", "## Most-used chords~ (by time)", "",
              ", ".join(f"{lab} {v / tot * 100:.0f}%" for lab, v in dur.most_common(8))]
    L += ["", f"Timed chord list for programs: `{DIR}/{LAB}`. Per-chord detail with reader agreement: `{DIR}/sections/<n>.md`."]
    return "\n".join(L)


def _rhythm_md(track: dict) -> str:
    rh = track.get("rhythm") or {}
    bars = track.get("bars") or []
    L = ["# Rhythm and tempo", "", "Measured by a beat tracker; the numbers are bare, the words describe them.", "",
         "Plain words: **BPM** = beats per minute, how fast you would tap your foot. **4/4** = count 1-2-3-4 per bar. "
         "A **downbeat** is the 1.", "", "## Tempo", ""]
    if _free(track):
        tr, ph, nom = rh.get("tracked") or {}, rh.get("phrases") or {}, rh.get("nominal") or {}
        L += ["- **Free time**: no steady pulse, so there is no BPM, no meter and no bar lines. The performer stretches and "
              "holds time (rubato), or the music was never on a grid.",
              f"- What the beat tracker found: {tr.get('beats', 0)} beats, {_pct(tr.get('regularity') or 0)} of the gaps between "
              f"them fit one pulse (a steady pulse needs 55%), covering {_pct(tr.get('cover') or 0)} of the clip. They are "
              "accents, not a tempo.",
              f"- Measured instead: {ph.get('n')} phrases (stretches of sound between silences), median {ph.get('median_s')} s, "
              f"longest {ph.get('longest_s')} s; {rh.get('onsets_per_s')} note starts per second while sounding.",
              f"- The MIDI and DAW files run on a ruler of {nom.get('bpm', 120):.0f} BPM (1 bar = {nom.get('window_s', 2.0):g} s) so "
              "they read in seconds. That number is not the music's tempo and must never be reported as one."]
    if rh.get("bpm"):
        tt = rh.get("tempo_trend") or {}
        L.append(f"- **{rh['bpm']:.1f} BPM**" + (" (the median: the tempo moves, see below)" if tt.get("trend") else "")
                 + f", {rh.get('meter', '?')}")
        L += [f"- {x}." for x in tempo_lines(track)]
        ob = odd_bars_line(track)
        if ob:
            L.append(f"- {ob}.")
        sl = silence_line(track)
        if sl:
            L.append(f"- The file: {sl}. Bars and sections stop where the sound stops; the silence is not music.")
    alt = rh.get("alt_tempo")
    if alt:
        L.append(f"- Second reader ({alt.get('reader')}): {alt.get('bpm')} BPM, relation `{alt.get('relation')}`"
                 + (" (half or double time: same music, different counting)" if alt.get("relation") in ("half", "double") else ""))
    tm = [x["bpm"] for x in rh.get("tempo_map") or [] if x.get("bpm")]
    if tm:
        tms = sorted(tm)
        L.append(f"- Per-bar tempo: median {tms[len(tms) // 2]:.1f}, range {tms[0]:.1f}-{tms[-1]:.1f} BPM "
                 "(odd bars at the very start or end are usually the tracker, not the band)")
    if rh.get("pickup_beats"):
        L.append(f"- Pickup: {rh['pickup_beats']} beat(s) before bar 1")
    if rh.get("irregular_bars"):
        L.append(f"- Bars with an unusual number of beats: {', '.join(map(str, rh['irregular_bars']))}")
    lf = rh.get("level_fixes") or {}
    if lf:
        L.append(f"- Tracker repairs: {lf.get('beats', 0)} beats and {lf.get('downbeats', 0)} downbeats filled in or moved "
                 "onto the regular grid")
    if bars and not _free(track):
        L.append(f"- {len(bars)} bars, first downbeat at {bars[0]['t0']:.2f} s")
    secs = _secs(track)
    if secs and tm:
        tmap = rh.get("tempo_map") or []
        per = []
        for n, s in enumerate(secs, 1):
            v = sorted(x["bpm"] for x in tmap if s["bar0"] <= x["bar"] <= s["bar1"] and x.get("bpm"))
            per.append((n, s, v[len(v) // 2] if v else None))
        got = [x for _, _, x in per if x is not None]
        L += ["", "## Tempo per section (median of its bars)", ""]
        if got and max(got) - min(got) < 1.0:
            L.append(f"Every section sits at {got[0]:.1f} BPM: the tempo never changes between sections.")
        else:
            L += ["| section | name~ | bars | BPM |", "|---|---|---|---|"]
            L += [f"| {n:02d} | {_label(s)} | {s['bar0']}-{s['bar1']} | {'-' if v is None else f'{v:.1f}'} |" for n, s, v in per]
    fl = feel_line(track)
    if fl:
        L += ["", "## Feel", "", f"- **{fl}**. Under ~10 ms feels machine-tight; 15-30 ms is a human or humanised feel; it "
              "cannot tell a human from a quantised-then-humanised computer part."]
        fe = rh.get("feel") or {}
        if fe.get("sixteenths"):
            L.append("- Accent on each 16th of the beat (1 = the strongest): " + " ".join(f"{v:.2f}" for v in fe["sixteenths"])
                     + (f"; {fe['onsets_per_beat']} note starts per beat" if fe.get("onsets_per_beat") is not None else "") + ".")
    al = accent_lines(track)
    if al:
        ac = rh.get("accents") or {}
        L += ["", "## How the accents group~", "",
              f"Measured per section on the {ac.get('measured_on') or 'drums'}: where the strongest pulse runs against the "
              "beat, and how often the accent pattern repeats on a 16th grid. A grouping is named only when both readings agree.", ""]
        L += [f"- {x}" for x in al]
    L += ["", f"Sidecars: `{DIR}/beats.csv` (every beat), `{DIR}/tempo.csv` (tempo per bar)."]
    return "\n".join(L)


def _arrangement_md(track: dict) -> str:
    secs = _secs(track)
    stems = _stems(track)
    pres = ((track.get("stems") or {}).get("presence") or {})
    L = ["# Arrangement", "", "Which separated parts play in each section (measured on the separator's stems). "
         "Numbers are the part's level vs its own loudest bar; `.` = off (more than 18 dB below it). "
         "Stem names are the separator's buckets, not confirmed instruments.", ""]
    if secs and stems:
        L += ["| # | name~ | " + " | ".join(stems) + " |", "|---|---|" + "---|" * len(stems)]
        for n, s in enumerate(secs, 1):
            cells = []
            for k in stems:
                v = (s.get("stems") or {}).get(k)
                cells.append("-" if v is None else f"{v.get('db', 0):+.0f}" if v.get("on") else ".")
            L.append(f"| {n:02d} | {_label(s)} | " + " | ".join(cells) + " |")
    if pres:
        L += ["", "## Each part over the whole song", ""]
        for k in stems:
            p = pres.get(k)
            if p:
                L.append(f"- **{k}**: {p.get('share_db', 0):.1f} dB vs the mix, plays in {_pct(p.get('bars_on', 0))} of bars"
                         + (" (almost silent: probably not in the song)" if (p.get("share_db") or 0) < -40 else ""))
    if secs and stems:
        L += ["", "## Entrances and exits", ""]
        prev = {k: None for k in stems}
        for n, s in enumerate(secs, 1):
            ins = [k for k in stems if ((s.get("stems") or {}).get(k) or {}).get("on") and prev[k] is False]
            outs = [k for k in stems if not ((s.get("stems") or {}).get(k) or {}).get("on") and prev[k] is True]
            if n == 1:
                first = [k for k in stems if ((s.get("stems") or {}).get(k) or {}).get("on")]
                L.append(f"- {n:02d} {_label(s)}~: starts with {', '.join(first) or 'nothing clear'}")
            elif ins or outs:
                L.append(f"- {n:02d} {_label(s)}~ at {_mmss(s['start'])}: "
                         + "; ".join(x for x in (("in: " + ", ".join(ins)) if ins else "", ("out: " + ", ".join(outs)) if outs else "") if x))
            for k in stems:
                prev[k] = bool(((s.get("stems") or {}).get(k) or {}).get("on"))
    L += ["", f"Per-part detail and per-bar levels: `{DIR}/stems/<stem>.md`."]
    return "\n".join(L)


SCALE = {"major": {0, 2, 4, 5, 7, 9, 11}, "minor": {0, 2, 3, 5, 7, 8, 10}}
BAR_CHARS = "▁▂▃▄▅▆▇█"
BAR_SPAN_DB = 6.0


def _tail_in_key(track: dict) -> tuple[str | None, bool | None]:
    """Where the kick's tail note sits in the CURRENT key~ (recomputed: the stored value was measured against the key
    as it stood when the sound pass ran, and a later reader may have changed the key). (relation, in the scale?)."""
    kick = (track.get("sound") or {}).get("kick") or {}
    k = _key(track)
    tail, tonic = kick.get("tail_hz"), k.get("tonic_pc")
    if not tail or tonic is None:
        return kick.get("tail_in_key"), None
    rel = tail_vs_key(tail, tonic)
    pc = int(round(69 + 12 * math.log2(tail / 440.0))) % 12
    return rel, ((pc - tonic) % 12) in SCALE.get(k.get("mode") or "major", SCALE["major"])


def _tail_words(track: dict) -> str | None:
    """`G1 (the key's home note in G minor~)`; None without a tail note."""
    kick = (track.get("sound") or {}).get("kick") or {}
    if not kick.get("tail_note"):
        return None
    rel, inside = _tail_in_key(track)
    kn = _key(track).get("name")
    if not rel or not kn:
        return kick["tail_note"]
    home = f"the home note of {kn}~"
    if rel == "root":
        words = home
    elif rel == "fifth":
        words = f"the fifth of {kn}~, its second most stable note"
    else:
        words = (rel.replace("the root", home) if "semitones" in rel else f"a {rel} above {home}")
        if inside is not None:
            words += ", in its scale" if inside else ", outside its scale"
    return f"{kick['tail_note']} ({words})"


def _pump_bar(profile: list) -> str:
    """16 steps across one beat as block characters: full block = the loudest step, empty = 6 dB or more below it."""
    out = []
    for v in profile:
        if not isinstance(v, (int, float)):
            out.append(" ")
            continue
        lvl = int(round((len(BAR_CHARS) - 1) * (1 + max(-BAR_SPAN_DB, min(0.0, v)) / BAR_SPAN_DB)))
        out.append(BAR_CHARS[lvl])
    return "".join(out)


def _sec_ref(track: dict, sid) -> str:
    for n, s in enumerate(_secs(track), 1):
        if s.get("id") == sid:
            return f"section {n:02d} ({_label(s)}~)"
    return str(sid or "?")


def _sound_line(track: dict) -> str | None:
    """One overview line: `Kick (measured, proxy): long (600 ms), sweeps 125->49 Hz in 60 ms, tail on G1 (...)`."""
    snd = track.get("sound")
    if not isinstance(snd, dict) or not snd:
        return None
    if snd.get("error"):
        return f"**Sound design**: not measured ({_one_line(snd['error'], 120)})."
    kick = snd.get("kick") or {}
    bits = []
    edm = electronic(track)
    td = track.get("tuned_drums") or {}
    if kick:
        b = [("long" if kick.get("long_tail") else "short") + (f" ({kick['length_ms']:.0f} ms)" if kick.get("length_ms") is not None else "")]
        if kick.get("start_hz") and kick.get("tail_hz"):
            b.append(f"sweeps {kick['start_hz']:.0f}->{kick['tail_hz']:.0f} Hz"
                     + (f" in {kick['sweep_ms']:.0f} ms" if kick.get("sweep_ms") else ""))
        tw = _tail_words(track) if edm else None
        if tw:
            b.append(f"tail on {tw}")
        if kick.get("character") and edm:
            b.append(kick["character"])
        if td.get("text"):
            b.append(td["text"])
        bits.append(("**Kick** (measured, proxy): " if edm else "**Lowest drum hit** (measured on the drums stem, proxy): ")
                    + ", ".join(b))
    kw = "a kick" if edm else "the lowest drum"
    if snd.get("kick_on_beat_share_in_loud_sections") is not None:
        bits.append(f"{kw} on {_pct(snd['kick_on_beat_share_in_loud_sections'])} of beats in the loud sections")
    elif snd.get("kick_on_beat_share") is not None:
        bits.append(f"{kw} on {_pct(snd['kick_on_beat_share'])} of beats")
    rb = snd.get("reverse_bass") or {}
    if rb.get("detected") and edm:
        bits.append("reverse bass detected")
    sc = snd.get("sidechain") or {}
    if sc.get("pumping"):
        bits.append(f"sidechain pump {sc.get('depth_db')} dB")
    ls = (snd.get("lead_synth") or {}).get("class")
    if ls and edm:
        bits.append(f"lead synth~ {ls}")
    if not edm and character_line(track):
        bits.append(f"production~: {character_line(track)}")
    if not bits:
        return None
    return "; ".join(bits) + f". Detail: `{DIR}/sound-design.md`."


def _sound_md(track: dict) -> str:
    snd = track.get("sound")
    L = ["# Sound design (proxy)", "",
         "How the sounds themselves are built. Every number is measured, and every one is a **proxy**: it stands in "
         "for a production choice, it is not the choice. \"Tail at 49 Hz\" is measured; \"the kick was tuned to the "
         "key\" is inferred from it.", ""]
    if not isinstance(snd, dict) or not snd:
        L.append("Not measured for this breakdown: it predates the sound-design pass, or the stems were missing.")
        return "\n".join(L)
    if snd.get("error"):
        L.append(f"Not measured: the sound-design pass failed ({_one_line(snd['error'], 300)}).")
        return "\n".join(L)
    if not any(snd.get(x) is not None for x in ("kick", "kick_on_beat_share", "reverse_bass", "sidechain", "lead_synth")):
        L.append("Not measured: the pass ran but found too few kick hits and no non-drum music to measure.")
        return "\n".join(L)
    kick = snd.get("kick") or {}
    edm = electronic(track)
    if not edm:
        L += ["**Production~**: " + (character_line(track) or "no measured evidence of electronic production") + ". So the "
              "lowest drum hit is described as a drum, not as a dance-music kick: whether its boom is tuned to the key, a "
              "reverse bass, and a lead-synth class are not reported (they describe programmed tracks).", ""]
        td = track.get("tuned_drums") or {}
        if td.get("text"):
            L += [f"**Low drum~**: {td['text']}. A drum whose boom holds one note (a timpani, a tuned tom) is an instrument "
                  "with a pitch, not a kick.", ""]
    L += ["## Kick (proxy)" if edm else "## Lowest drum hit (proxy)", ""]
    if kick:
        L += [f"The typical {'kick' if edm else 'lowest drum hit'}: the median of the strongest "
              f"{'kicks' if edm else 'low hits'} lined up on their hits"
              + (f", out of {kick['n_kicks']} found" if kick.get("n_kicks") else "")
              + f". Measured on the {kick.get('measured_on') or 'drums stem'}.", "",
              "| measure | value | what it means |", "|---|---|---|"]

        def row(name, val, what):
            if val is not None:
                L.append(f"| {name} | {val} | {what} |")

        row("attack", f"{kick['attack_ms']} ms" if kick.get("attack_ms") is not None else None,
            "time from the start of the hit to its peak; a few ms = a sharp click at the front")
        row("length", f"{kick['length_ms']:.0f} ms" if kick.get("length_ms") is not None else None,
            ("until it falls 30 dB below its peak; over 250 ms counts as a long, booming tail"
             + (" (this one is long)" if kick.get("long_tail") else " (this one is short)" if kick.get("long_tail") is False else ""))
            if edm else "until the low band falls 30 dB below the hit's peak; in a band the next hit and the bass under it "
                        "keep that band up, so this is an upper bound on the drum's own ring, not a tail length")
        row("start pitch", f"{kick['start_hz']} Hz" if kick.get("start_hz") else None,
            "pitch in the first 30 ms: the 'punch'")
        # a tuned drum's own notes are given above (tuning.tuned_drums, measured hit by hit); the median hit's low pitch
        # under them is the bass or the room, and printing it as the drum's note contradicts them (anthem: Eb2 vs 'B0')
        tuned = bool((track.get("tuned_drums") or {}).get("text")) and not edm
        row("tail pitch", f"{kick['tail_hz']} Hz ({kick.get('tail_note') or '?'})" if kick.get("tail_hz") and not tuned else None,
            "the note the boom settles on" if edm else
            "the strongest low pitch after the hit: the drum's ring, or a bass note sounding under it")
        row("pitch sweep", f"{kick['sweep_ms']:.0f} ms" if kick.get("sweep_ms") else None,
            "how long the pitch takes to drop from the punch to within 10% of the tail: the 'pew' of the kick" if edm else
            "how long the low pitch takes to settle after the hit")
        row("distortion" if edm else "energy above the 2nd harmonic", kick.get("distortion"),
            ("share of the kick body's energy above its own 2nd harmonic; a clean sine kick is about 0. Called heavily "
             "distorted only above 0.15 (untested across genres; snare/hat bleed raises it)"
             + (f" (this one: {kick['character']})" if kick.get("character") else "")) if edm else
            "share of the hit's energy above its own 2nd harmonic. An acoustic drum's membrane rings at many "
            "frequencies at once, and snare / cymbal bleed adds more, so this is not read as distortion here")
        if not kick.get("start_hz"):
            L.append("| start pitch / sweep | - | no clear pitch in the first 30 ms: no sweep measured |")
        tw = _tail_words(track) if edm else None
        if tw:
            rel, _ = _tail_in_key(track)
            L += ["", f"- **Tail note vs key~**: {tw}. The key is inferred (`{DIR}/harmony.md`); producers often tune "
                  "a long kick's tail to the root so it does not clash with the bass."]
            if kick.get("tail_in_key") and rel and kick["tail_in_key"] != rel:
                L.append(f"- The stored reading said `{kick['tail_in_key']}`: it was measured against the key as it stood "
                         "before a later reader changed it; the line above uses the current key.")
    else:
        L.append("- No kick measured (too few kick hits in the drum transcription).")
    if snd.get("kick_on_beat_share") is not None:
        L += ["", f"- **{'Kick' if edm else 'Lowest drum'} on the beat**: one lands within 50 ms of {_pct(snd['kick_on_beat_share'])} "
              "of beats" + (". Four-on-the-floor (a kick on every beat, as in house and hardstyle) is near 100%" if edm else "")
              + ". The hits come from the drum transcription (a sketch), so missed hits lower this number."]
        if snd.get("kick_on_beat_share_in_loud_sections") is not None:
            L.append(f"- **In the loud sections**: a kick on {_pct(snd['kick_on_beat_share_in_loud_sections'])} of beats. "
                     "This is the number that answers \"is it four-on-the-floor\"." if edm else
                     f"- **In the loud sections**: the lowest drum on {_pct(snd['kick_on_beat_share_in_loud_sections'])} "
                     "of beats.")
        if snd.get("kick_onsets_from"):
            L.append(f"- Kick hits found from: {snd['kick_onsets_from']}.")
    rb = snd.get("reverse_bass") or {}
    if rb and edm:
        L += ["", "## Reverse bass (proxy)", "",
              "A hardstyle 'reverse bass' is a low note between kicks that swells INTO the next kick instead of fading "
              "after the last one. Measured below 200 Hz in each gap between two kicks: is the second half louder?", ""]
        if rb.get("share") is None:
            L.append("- Not enough regular kick gaps to measure.")
        else:
            L.append(f"- **{'Detected' if rb.get('detected') else 'Not detected'}**: the low end swells into the next "
                     f"kick in {_pct(rb['share'])} of gaps (by more than 3 dB); median change across a gap "
                     f"{_db(rb.get('rise_db'))}. Detected = over 40% of gaps.")
    sc = snd.get("sidechain") or {}
    if sc and (edm or sc.get("pumping")):
        L += ["", "## Sidechain pump (proxy)", "",
              "A pump is the music ducking on every beat to make room for the kick (sidechain compression). Measured on "
              "the non-drum music (the separator's other/piano/guitar stems), its level folded onto one beat.", ""]
        if sc.get("depth_db") is None:
            L.append("- Too few beats to measure.")
        else:
            L.append(f"- **Depth {sc['depth_db']} dB**, deepest at {_pct(sc.get('dip_at_beat_fraction') or 0)} of the way "
                     f"through the beat. Pumping: **{'yes' if sc.get('pumping') else 'no'}** (a pump = over 3 dB deep "
                     "with its dip in the first quarter of the beat, right after the kick).")
            prof = sc.get("profile_db") or []
            if prof:
                L += ["", "One beat in 16 steps, left = on the beat (full block = the loudest step, each step down about "
                      f"{BAR_SPAN_DB / (len(BAR_CHARS) - 1):.1f} dB quieter, lowest = {BAR_SPAN_DB:.0f} dB or more below):", "",
                      "```", f"beat |{_pump_bar(prof)}|", "```"]
    ls = snd.get("lead_synth") or {}
    if ls and edm:
        L += ["", "## Lead synth (proxy)", ""]
        if not ls.get("class"):
            L.append("- No class: the lead layer was too quiet or had too few clear harmonics.")
        else:
            f0 = ls.get("f0_hz")
            L += [f"- **{ls['class']}~**, from the `other` stem in {_sec_ref(track, ls.get('section'))}, where it is "
                  "loudest. A guess from the numbers below, a proxy for the oscillator; the stem can hold several sounds.",
                  f"- Fundamental {f0} Hz" + (f" ({hz_note(f0)})" if f0 else "")
                  + f"; harmonic richness {ls.get('harmonic_richness')} (harmonics 2-12 added up vs the fundamental; "
                  "under 0.3 = sine-like)"
                  + f"; even/odd {ls.get('even_odd_ratio')} (under 0.35 = odd harmonics only = square-like)"
                  + f"; smear {ls.get('smear')} (how wide each harmonic peak is; over 0.45 = detuned voices = supersaw-like)."]
    return "\n".join(L)


def mix_lines(track: dict) -> list[str]:
    """Peaks, short-term loudness, PLR / PSR and clipping from the mix block (mix.measure: one float32 decode of the
    original, one BS.1770 meter). An older block (int16 copy) prints only what it has."""
    m = track.get("mix") or {}
    on = m.get("measured_on") or {}
    L = []
    tp = m.get("true_peak_dbtp")
    if tp is not None:
        L.append(f"True peak {tp} dBTP" + (" (above 0: will distort on some players)" if tp > 0 else "")
                 + (f", measured on a {on.get('decode')} decode of `{on.get('file')}`" if on.get("decode") else ""))
    ov = m.get("overshoot") or {}
    if ov.get("samples"):
        L.append(f"{ov['samples']} samples go above full scale (sample peak {ov.get('peak_dbfs')} dBFS): {ov.get('where')}")
    cl = m.get("clipping") or {}
    if cl.get("reading"):
        L.append(f"Clipping: {cl['reading']}" + (f" ({cl['flat_runs']} flat-topped runs)" if cl.get("flat_runs") else ""))
    elif m.get("clipped_samples"):
        L.append(f"{m['clipped_samples']} clipped samples (counted on the int16 work copy, which clips a lossy decoder's "
                 "overshoot: an older measurement)")
    ls = m.get("lufs_s") or {}
    if ls:
        L.append(f"Short-term loudness (LUFS-S, 3 s windows, the same meter as LUFS-I): 10th-90th percentile {ls.get('p10')} to "
                 f"{ls.get('p90')} LUFS, median {ls.get('p50')}, loudest {ls.get('max')}")
    elif (m.get("short_term_db") or {}):
        stt = m["short_term_db"]
        L.append(f"Short-term level, 10th-90th percentile: {stt.get('p10')} to {stt.get('p90')} dB (an older, unweighted "
                 "reading: not on the LUFS scale)")
    if m.get("plr_db") is not None:
        L.append(f"PLR {m['plr_db']} dB (true peak minus LUFS-I: how far the peaks stand over the average loudness; a "
                 "heavily limited master is under about 8)")
    ps = m.get("psr_db") or {}
    if ps:
        L.append(f"PSR {ps.get('median')} dB median, {ps.get('min')} at the most squeezed moment (true peak of each 3 s "
                 "window minus its LUFS-S)")
    for c in m.get("checks") or []:
        L.append(f"Check: {c}")
    if m.get("crest_db") is not None:
        L.append(f"Crest factor {m['crest_db']} dB (peak vs average; lower = more squashed)")
    return L


def _mix_md(track: dict) -> str:
    m = track.get("mix") or {}
    p = track.get("probe") or {}
    L = ["# Mix and master", "", "All measured on the file as given.", "", "## Loudness", ""]
    if m.get("lufs") is not None:
        lu = m["lufs"]
        word = "very loud (modern loud master)" if lu > -10 else "loud (typical streaming pop/rock)" if lu > -14 else "moderate" if lu > -20 else "quiet"
        L.append(f"- **{lu} LUFS** integrated: {word}. Streaming services turn anything above -14 down.")
    if m.get("lra") is not None:
        L.append(f"- Loudness range {m['lra']} LU: " + ("small, heavily compressed" if m["lra"] < 5 else "moderate" if m["lra"] < 10 else "wide, dynamic"))
    L += [f"- {x}." for x in mix_lines(track)]
    st = m.get("stereo") or {}
    if st:
        L += ["", "## Stereo", "", f"- Correlation {st.get('corr')} (1 = mono, 0 = unrelated sides), width {st.get('width')}"
              + (" - effectively mono" if st.get("mono") else "")]
    if m.get("bands"):
        L += ["", "## Frequency bands", "", "| band | Hz | level | width |", "|---|---|---|---|"]
        for b in m["bands"]:
            L.append(f"| {b['band']} | {b['hz'][0]}-{b['hz'][1]} | {b['level_db']} dB | {b.get('width')} |")
        L.append("")
        L.append("Width per band: 0 = mono. Low bands near mono is normal (bass and kick sit in the middle).")
    if m.get("tuning_cents") is not None:
        L += ["", f"- Tuning: {m['tuning_cents']:+} cents from A440 (100 cents = one semitone)"]
    if p:
        L += ["", "## Source file", "",
              f"- {p.get('container')} / {p.get('codec')}, {p.get('orig_sample_rate')} Hz, {p.get('orig_channels')} ch, "
              f"{'lossy' if p.get('lossy') else 'lossless'}" + (", transcoded by a platform" if p.get("transcoded") else "")]
        lp = p.get("lowpass") or {}
        if lp.get("cliff"):
            L.append(f"- Frequency cliff at {lp.get('hz')} Hz: a sign of lossy encoding somewhere upstream")
    if track.get("mix_per_bar_db"):
        L += ["", "## Loudness per bar", "", "One digit per bar (9 = the loudest bar, 0 = 40 dB quieter), lines start with their bar number:",
              "", "```", *_curve(track["mix_per_bar_db"]), "```"]
    return "\n".join(L)


REMAKE_WORDS = {
    "full.mid": "every part in one MIDI file, with the song's tempo map, key and time signatures and section markers",
    "melody.mid": "lead melody sketch (sung + instrumental lead)",
    "bass.mid": "bass line",
    "chords.mid": "chords as simple close-position piano voicings",
    "drums.mid": "drum sketch (kick/snare/hat timing)",
    "drone.mid": "the drone~: each drone section's held low note (and its fifth when that holds too), start to end",
}


def _remake_files(out: Path) -> list[str]:
    d = out / "remake"
    return sorted(p.relative_to(out).as_posix() for p in d.rglob("*") if p.is_file() and not p.name.endswith(".tmp")) if d.is_dir() else []


# ------------------------------------------------------------------ instruments: what the track is made of -----------

INST_DIR = "remake/instruments"
INST_MANIFEST = f"{INST_DIR}/instruments.json"
INST_SFZ = f"{INST_DIR}/kit.sfz"
KIT_DIR = "remake/kit"
MATCH_CLOSE, MATCH_FAMILY = 0.85, 0.6  # the instruments README's scale: 0.85 = close (~2 dB), 0.6 = same family
THEORY_KEY_CONF, THEORY_TONAL = 0.6, 0.6  # under either, the overview keeps harmony to one line
INST_FILES = ("sample", "best_hit", "recreated", "patch")
# rea_audio.synth's models, in plain words: the model name is how the sound is BUILT, not what it is
PATCH_WORDS = {"kick": "pitch-swept sine + drive", "snare": "noise + tone body", "clap": "noise bursts",
               "hat": "filtered noise", "tonal": "oscillator + filter + envelope", "riser": "swept noise"}
_RE_INST_HEAD = re.compile(r"^## (\d\d-[A-Za-z0-9-]+): ", re.M)
_RE_SFZ_SAMPLE = re.compile(r"\bsample=(\S+)")


def _inventory(out: Path) -> dict | None:
    """remake/instruments/instruments.json (written by rea_audio.instruments before AUDIO.md), or None."""
    p = Path(out) / INST_MANIFEST
    try:
        man = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except (OSError, ValueError):
        return None
    return man if isinstance(man, dict) and isinstance(man.get("instruments"), list) else None


def _short_label(i: dict) -> str:
    """`distorted moving lead (screech)~` -> `distorted moving lead~` (the parenthesis is detail, not the name)."""
    lab = str(i.get("label") or f"{i.get('role')}~")
    return re.sub(r"\s*\([^)]*\)", "", lab).strip() or lab


def _match_words(m) -> str:
    if not isinstance(m, (int, float)):
        return "not rebuilt"
    return "close" if m >= MATCH_CLOSE else "same family, clearly different" if m >= MATCH_FAMILY else \
        "far: a starting point only, use sample.wav"


def _patch(out: Path, i: dict) -> dict:
    """The fitted patch: patch.json as written next to the sample (the file a person opens), else the manifest's copy."""
    rc = i.get("recreation") or {}
    if rc.get("skipped"):
        return {}
    rel = (i.get("sample") or {}).get("patch")
    if isinstance(rel, str) and _safe(rel) and (out / rel).is_file():
        try:
            p = json.loads((out / rel).read_text(encoding="utf-8"))
            if isinstance(p, dict):
                return p
        except (OSError, ValueError):
            pass
    p = dict(rc.get("patch") or {})
    p.setdefault("how_to", rc.get("how_to"))
    p.setdefault("match", rc.get("match"))
    return p


def _sec_index(track: dict) -> dict:
    return {s.get("id"): (n, _label(s)) for n, s in enumerate(_secs(track), 1)}


def inst_sections(track: dict, i: dict) -> list[dict]:
    """[{id, label, hits}] of one instrument, counted from its hit times (hit_list) against the sections as they are
    NOW. The lab counted per section when it ran; sections rebuilt since (the strain reader, the audible trim, the
    audience split) keep their ids but not their spans, so those stored counts would land on the wrong sections
    (fiddle-stepp: 284 hits from 0:41-1:42 credited to part B at 0:09-0:17). Without hit times the stored counts
    are used only when every one names a section that still has that id and that label; else none are shown."""
    secs = _secs(track)
    ts = sorted(float(h["t"]) for h in i.get("hit_list") or [] if isinstance(h, dict) and isinstance(h.get("t"), (int, float)))
    if ts and secs:
        got = []
        for k, s in enumerate(secs):
            last = k == len(secs) - 1
            n = sum(1 for t in ts if s["start"] <= t < s["end"] or (last and t == s["end"]))
            if n:
                got.append({"id": s.get("id"), "label": s.get("label"), "hits": n})
        return got
    cur = {s.get("id"): s.get("label") for s in secs}
    old = (i.get("where") or {}).get("sections") or []
    same = all(x.get("id") in cur and (x.get("label") is None or x.get("label") == cur[x.get("id")]) for x in old)
    return list(old) if same else []


def _plays(track: dict, i: dict, top: int = 3) -> str:
    """`0:06-4:42; most in #13 drop (98), #11 drop (74), #15 drop (73) +12 more` (song) or the time span (sfx)."""
    w = i.get("where") or {}
    a, b = w.get("first"), w.get("last")
    if not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        return "time unknown"
    if track.get("kind") == "sfx":
        return f"{a:.2f}-{b:.2f} s"
    s = f"{_mmss(a)[:-2]}-{_mmss(b)[:-2]}"
    idx = _sec_index(track)
    per = sorted((x for x in inst_sections(track, i) if x.get("id") in idx), key=lambda x: -(x.get("hits") or 0))
    if per:
        bits = [f"#{idx[x['id']][0]:02d} {idx[x['id']][1]} ({x.get('hits')})" for x in per[:top]]
        s += "; most in " + ", ".join(bits) + (f" +{len(per) - top} more" if len(per) > top else "")
    return s


def _inst_summary_line(track: dict, out: Path, i: dict) -> str:
    """One overview line per instrument: what, where, and the folder to open."""
    pitch = (i.get("pitch") or {}).get("note")
    vr = (track.get("voice_ranges") or {}).get(i.get("stem") or "")
    if vr and str(i.get("role") or "").startswith("vocal"):
        pitch = None   # a voice: its range is printed below; the sampler's root note is not the singer's register
    rc = i.get("recreation") or {}
    head = f"- **{_short_label(i)}** ({i.get('stem')} stem, {i.get('hits')} hits" + (f", {pitch}" if pitch else "") \
        + f", {_plays(track, i, top=1)})"
    folder = Path(str((i.get("sample") or {}).get("sample") or f"{INST_DIR}/{i.get('id')}/")).parent.as_posix() + "/"
    short = re.split(r"[:,(]", _match_words(rc.get("match")))[0].strip()
    rebuild = f"not rebuilt, use the sample ({re.split(r'[:(]', str(rc['skipped']))[0].strip()})" if rc.get("skipped") else \
        f"rebuilt as {_patch_words((rc.get('patch') or {}).get('type'))}, match {rc.get('match', 0):.2f} ({short})"
    room = room_share(track, i)
    note = (f" **{_pct(room)} of its hits fall where the music has stopped and the room~ sounds (applause or talk): it is "
            "the audience, not an instrument of the piece.**" if room >= 0.5 else "")
    if vr and str(i.get("role") or "").startswith("vocal"):
        note += f" Voice range (measured on the held pitch): {vr.get('text')}."
    td = track.get("tuned_drums") or {}
    if i.get("role") == "kick" and td.get("label") and not electronic(track):
        note += f" **The pitch test reads the low hits as a {td['label']} ({td.get('text', '').split(':')[0]}), not a kick.**"
    return f"{head}: {rebuild} - `{folder}`{note}"


def room_share(track: dict, i: dict) -> float:
    """Share of an instrument's hits inside the audience~ spans (track["audience"]); 0 without hits or spans."""
    ev = audience_events(track)
    hl = [h for h in (i.get("hit_list") or []) if isinstance(h, dict) and isinstance(h.get("t"), (int, float))]
    if not ev or not hl:
        return 0.0
    return sum(1 for h in hl if _in_audience(h["t"], ev)) / len(hl)


def _patch_words(typ) -> str:
    """`noise + tone body (synth model snare)`: a model is named for its recipe, so a gravel step rebuilt with the
    snare model is not called a snare."""
    return f"{PATCH_WORDS.get(typ, 'a synth patch')} (synth model `{typ or '?'}`)"


def _projects(out: Path) -> list[tuple[str, str]]:
    """(relative path, what) for each ready-to-open project / kit that exists, LMMS first; REAPER is opt-in."""
    got = []
    if (out / f"{out.name}.mmp").is_file():
        got.append((f"{out.name}.mmp", "LMMS project: the remake parts on stock instruments, sections as patterns, the original "
                                       "muted for A/B - open it in LMMS"))
    if (out / KIT_DIR).is_dir():
        got.append((f"{KIT_DIR}/", "drag-in kit for FL Studio, Ableton, Logic, Cakewalk: padded WAVs + tempo-mapped MIDI, all "
                                   f"starting at bar 1 - steps in `{KIT_DIR}/README.txt`"))
    rpp = out / f"{out.name}.RPP"
    if rpp.is_file():
        ref = out / "remake" / "midi" / "full.mid"
        old = ref.is_file() and rpp.stat().st_mtime < ref.stat().st_mtime
        got.append((rpp.name, "REAPER project (opt-in: written only when REA_AUDIO_DAWS includes reaper)"
                    + ("; older than the current MIDI, so it may be out of date" if old else "")))
    return got


def _made_of(track: dict, out: Path) -> list[str]:
    """The overview's first block: every instrument, then where to get the sounds and the projects."""
    inv = _inventory(out)
    err = (track.get("instruments") or {}).get("error") if isinstance(track.get("instruments"), dict) else None
    if not inv or not inv["instruments"]:
        if not err and not inv:
            return []
        return ["", "## What it is made of", "",
                f"No instruments extracted{f' ({_one_line(err, 160)})' if err else ''}."]
    insts = inv["instruments"]
    L = ["", "## What it is made of", "",
         f"{len(insts)} sounds~, each cut from the {'clip' if set(inv.get('stems') or []) <= {'clip'} else 'separated stems'} "
         "as a sample and (except voices) rebuilt as a synth patch. "
         "Names are inferred from measurements; match = how close the rebuilt patch gets to the sample (0-1). "
         f"Detail per sound: `{DIR}/instruments.md`.", ""]
    L += [_inst_summary_line(track, out, i) for i in insts]
    if inv.get("dropped"):
        L.append("- Left out: " + ", ".join(f"{x.get('role')}~ on {x.get('stem')} ({x.get('hits')} hits)" for x in inv["dropped"])
                 + f" - {_one_line(inv['dropped'][0].get('why'), 80)}.")
    L.append("")
    use = [f"`{INST_SFZ}` (every sound on one key; needs an SFZ player such as sfizz)"] if (out / INST_SFZ).is_file() else []
    use += [f"`{p}` ({w.split(':')[0].split(' (')[0]})" for p, w in _projects(out)]
    if use:
        L.append("Load them: " + "; ".join(use) + ". How, step by step: `audio/remake.md`.")
    return L


def _inst_unconfirmed(out: Path) -> list[str]:
    inv = _inventory(out)
    if not inv or not inv["instruments"]:
        return []
    rebuilt = [i for i in inv["instruments"] if isinstance((i.get("recreation") or {}).get("match"), (int, float))]
    far = [_short_label(i) for i in rebuilt if i["recreation"]["match"] < MATCH_FAMILY]
    eg = ", ".join(dict.fromkeys(_short_label(i) for i in inv["instruments"]))
    return [f"Instrument names ({_one_line(eg, 80)}) are inferred from measured numbers; the hits, times, pitch and samples "
            f"are measured. {len(far)} of {len(rebuilt)} rebuilt patches match their sample under {MATCH_FAMILY}"
            + (f" ({', '.join(far)}): for those, use the sample." if far else ".")]


def _theory_light(track: dict) -> str | None:
    """Why the overview keeps harmony to one line (the tools are unsure of it, or most of the track has no chords);
    None = show harmony in full. Applies to songs only."""
    k, h = _key(track), track.get("harmony") or {}
    why = []
    ts = h.get("tonal_share")
    if isinstance(ts, (int, float)) and ts < THEORY_TONAL:
        why.append(f"only {_pct(ts)} of the sections have chords the tools can read")
    kc = k.get("confidence")
    if isinstance(kc, (int, float)) and kc < THEORY_KEY_CONF:
        why.append(f"the key is a weak guess (confidence {kc})")
    if not why:
        return None
    snd = track.get("sound") if isinstance(track.get("sound"), dict) else {}
    kob = snd.get("kick_on_beat_share_in_loud_sections", snd.get("kick_on_beat_share"))
    if isinstance(kob, (int, float)) and kob >= 0.6:
        why.append(f"a kick on {_pct(kob)} of beats: a beat-driven track, so its sounds say more than its chords")
    return "; ".join(why)


def _instruments_md(track: dict, out: Path, inv: dict) -> str:
    insts = inv["instruments"]
    stems = inv.get("stems") or sorted({i.get("stem") for i in insts if i.get("stem")})
    L = ["# Instruments: what the track is made of, and how to rebuild each sound", "",
         f"{len(insts)} sounds~ found on the separated stems ({', '.join(map(str, stems))}): every hit or note is measured "
         "(attack, length, pitch, brightness, how it moves) and hits that measure alike are grouped into one instrument. "
         "Times, hit counts, pitch and the sample are **measured**; the role name ("
         + ", ".join(f"`{r}`" for r in dict.fromkeys(_short_label(i) for i in insts[:3])) + "...) is **inferred** "
         "from those numbers, and each block says which numbers.", "",
         "## How to use one", "",
         "Each sound has a folder (`remake/instruments/NN-role/`): `sample.wav` = the sound itself, cut from the track "
         "(load this); `best_hit.wav` = one raw hit; `recreated.wav` = the fitted synth patch rendered; `patch.json` = every "
         "knob of that patch; `instrument.sfz` (pitched sounds) = the sample across the keyboard.", "",
         "- **The real sound**: `sample.wav` is cut from the track itself. FL Studio: drag it onto the Channel Rack (it opens "
         "in the Sampler). LMMS: drag it into a new AudioFileProcessor track. For a pitched sound, set the sampler's root "
         "(base) note to the pitch given below so the keys play in tune.",
         f"- **All at once**: `{INST_SFZ}` puts every sound on its own key (drums on General MIDI keys: kick 36, snare 38, "
         "clap 39, closed hat 42); it needs an SFZ player such as sfizz (free).",
         "- **Rebuild it in a synth**: `Rebuild~` is the fitted patch in plain words (works in Vital, Serum, FL 3xOsc / "
         "Sytrus, LMMS TripleOscillator); `patch.json` has every knob with its unit; `recreated.wav` is what those knobs "
         "sound like, so you can A/B it against `sample.wav` before you start.",
         f"- **Match** (measured): how close the rebuilt patch gets to the sample, 0-1. {MATCH_CLOSE} or more = close; "
         f"{MATCH_FAMILY}-{MATCH_CLOSE} = same family, clearly different; under {MATCH_FAMILY} = a starting point only, "
         "use the sample."]
    for i in insts:
        rc = i.get("recreation") or {}
        smp = i.get("sample") or {}
        pt = i.get("pitch") or {}
        L += ["", f"## {i.get('id')}: {i.get('label')}", "",
              f"- **Plays** (measured): {i.get('hits')} hits on the {i.get('stem')} stem, {_plays(track, i, top=3)}."]
        if room_share(track, i) >= 0.5:
            L.append(f"- **The room~**: {_pct(room_share(track, i))} of these hits fall inside the audience~ spans (the music has "
                     "stopped): this is applause or talk, not an instrument of the piece. Do not rebuild it as one.")
        if pt.get("note"):
            L.append(f"- **Pitch** (measured): {pt['note']} ({pt.get('hz')} Hz, MIDI {pt.get('midi')}): the sampler's root note.")
        L.append(f"- **Why {_short_label(i)}** (the evidence): {_one_line(i.get('why'), 400)}.")
        if smp.get("from"):
            lvl = f", {smp['rms_db']} dB RMS" if isinstance(smp.get("rms_db"), (int, float)) else ""
            ln = f"; {smp['length_ms']:.0f} ms" if isinstance(smp.get("length_ms"), (int, float)) else ""
            L.append(f"- **Sample** (measured): {_one_line(smp['from'], 300)}{ln}{lvl}; measured on the {i.get('measured_on') or i.get('stem')}.")
        if rc.get("skipped"):
            L.append(f"- **Rebuild**: none - {_one_line(rc['skipped'], 200)}.")
        else:
            p = _patch(out, i)
            m = p.get("match", rc.get("match"))
            how = p.get("how_to") or rc.get("how_to")
            L.append(f"- **Rebuild~** (patch.json: {_patch_words(p.get('type'))}, match "
                     + (f"{m:.2f}: {_match_words(m)}" if isinstance(m, (int, float)) else "?") + f"): {_one_line(how, 700) or 'no plain-words recipe'}")
        folder = f"{INST_DIR}/{i.get('id')}"
        files = [Path(smp[k]).name for k in INST_FILES
                 if isinstance(smp.get(k), str) and _safe(smp[k]) and (out / smp[k]).is_file() and not (k in ("recreated", "patch") and rc.get("skipped"))]
        if (out / folder / "instrument.sfz").is_file():
            files.append("instrument.sfz")
        key = f"; key {i['sfz_key']} in `kit.sfz`" if i.get("sfz_key") is not None and (out / INST_SFZ).is_file() else ""
        L.append(f"- **Files** in `{folder}/`: " + (", ".join(f"`{f}`" for f in files) or "none on disk") + key + ".")
    if inv.get("dropped"):
        L += ["", "## Left out", ""]
        L += [f"- {x.get('role')}~ on the {x.get('stem')} stem ({x.get('hits')} hits): {_one_line(x.get('why'), 160)}" for x in inv["dropped"]]
    return "\n".join(L)


def _rebuild_lines(track: dict, out: Path) -> list[str]:
    """The shared top of audio/remake.md (song and sfx): the sounds first, then the ready projects."""
    inv = _inventory(out)
    L = []
    if inv and inv["instruments"]:
        L += ["## The sounds (`remake/instruments/`)", "",
              f"{len(inv['instruments'])} sounds cut from the track, one folder each (`NN-role/`). Per sound, with its "
              f"evidence and the patch in plain words: `{DIR}/instruments.md`.", "",
              "- `sample.wav` is the real sound. FL Studio: drag it onto the Channel Rack (Sampler). LMMS: drag it into an "
              "AudioFileProcessor track. A pitched sound plays in tune once its root (base) note is set to the note in "
              f"`{DIR}/instruments.md`.",
              f"- `{INST_SFZ}`: every sound on one keyboard (drums on General MIDI keys); it needs an SFZ player such as sfizz.",
              "- `patch.json` + `recreated.wav`: the sound rebuilt from synth knobs, and what those knobs sound like.", ""]
    projects = _projects(out)
    if projects:
        L += ["## A project to build in", ""]
        L += [f"- `{p}`: {w}" for p, w in projects]
        L.append("")
    if (out / KIT_DIR).is_dir():
        L += ["FL Studio with the kit: File > Import > MIDI file, pick `remake/kit/full.mid` (it sets the tempo and makes one "
              "channel per part), then drag the WAVs from `remake/kit/` into the Playlist at bar 1. They are padded so "
              "bar lines land on the song's downbeats.", ""]
    return L


def _remake_md(track: dict, out: Path) -> str:
    files = _remake_files(out)
    L = ["# Remake", "", "How to rebuild the track yourself: the sounds first, then a project, then the parts as MIDI.", ""]
    L += _rebuild_lines(track, out)
    mids = [f for f in files if f.startswith("remake/midi/") and f.endswith(".mid")]
    L += ["## The parts as MIDI (`remake/midi/`)", ""]
    L += [f"- `{f}`: {REMAKE_WORDS.get(Path(f).name, 'written by rea-audio')}" for f in mids] or ["- none yet (run `rea-audio outputs <dir>`)"]
    stems = (track.get("stems") or {}).get("files") or {}
    have = [v for v in stems.values() if (out / v).is_file()]
    if have:
        L.append(f"- `{Path(have[0]).parent.as_posix()}/`: the separated stems as WAV ({', '.join(Path(v).stem for v in have)}); "
                 "use them as guide tracks or to hear one part alone")
    L += ["", "In a DAW with no kit: import `remake/midi/full.mid` at the very start and accept its tempo map, then put the "
          "original audio at 0:00. They line up: MIDI time zero is the first sample of the audio, and the tempo changes "
          "every bar to follow the real song."]
    try:
        from .remake.midi import Clock

        clock = Clock(track) if track.get("bars") else None
    except Exception:
        clock = None
    if clock and clock.first_bar_index:
        L += ["", f"Bar numbers: the audio before the first downbeat becomes {clock.first_bar_index} extra bar(s) at the "
                 f"start, so DAW bar {clock.first_bar_index + 1} = song bar 1 (the bar numbers used in this package)."]
    keys = [f for f in files if f.startswith("remake/keys/")]
    other = [f for f in files if f.startswith("remake/") and f.count("/") == 1]
    L += ["", "## Keys and the rest", ""]
    over_drone = ((track.get("harmony") or {}).get("drone") or {}).get("is_drone") and not _chords(track)
    L.append(f"- `{keys[0]}`: a two-hand piano part ("
             + ("the melody over the drone, held in the left hand" if over_drone else "melody + chords")
             + ") to open in Keys." if keys else
             "- No Keys piano part; Keys can open `remake/midi/melody.mid` or `remake/midi/chords.mid` as plain MIDI.")
    L += [f"- `{f}`: " + ("AI-music prompt plan (text only)" if "prompt" in f else "written by rea-audio") for f in other]
    L += ["", "The MIDI parts are transcriptions: chords and bass are usually close, the melody and drums are sketches. "
          "Check them by ear against the stems."]
    return "\n".join(L)


def _remake_map(out: Path) -> list[tuple[str, int | None, str]]:
    """Map lines for the sounds and the projects (only what exists; check() validates every one)."""
    got: list[tuple[str, int | None, str]] = []
    inv = _inventory(out)

    def text(rel: str) -> int:
        return tokens((out / rel).read_text(encoding="utf-8", errors="replace"))

    if inv is not None:
        got.append((INST_MANIFEST, text(INST_MANIFEST), "the instrument inventory with every measurement (evidence, sample, "
                                                         "fitted patch, match) - for programs; read audio/instruments.md instead"))
        if (out / INST_SFZ).is_file():
            got.append((INST_SFZ, text(INST_SFZ), "every sound on one key (SFZ; needs an SFZ player such as sfizz) - to play the kit"))
        for pat, about in (("sample.wav", "each sound cut from the track - load it in a sampler (FL Sampler, LMMS AudioFileProcessor)"),
                           ("recreated.wav", "each fitted synth patch rendered - to A/B against sample.wav"),
                           ("patch.json", "each fitted synth patch: every knob + a plain-words recipe - to rebuild a sound in a synth")):
            hits = sorted((out / INST_DIR).glob(f"*/{pat}"))
            if hits:
                n = sum(tokens(h.read_text(encoding="utf-8", errors="replace")) for h in hits) // len(hits) if pat.endswith(".json") else None
                got.append((f"{INST_DIR}/*/{pat}", n, about + (" (tokens: average per file)" if n else "")))
    for p, what in _projects(out):
        got.append((p, None, what))
    if (out / KIT_DIR / "README.txt").is_file():
        got.append((f"{KIT_DIR}/README.txt", text(f"{KIT_DIR}/README.txt"), "the kit's tempo, where song bar 1 is, and per-DAW steps"))
    return got


# ------------------------------------------------------------------ L4: sidecars ------------------------------------

def _csv(header: str, rows: list[list]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header.split(","))
    w.writerows(rows)
    return buf.getvalue()


def _chords_lab(track: dict) -> str:
    return "".join(f"{c['t0']:.3f}\t{c['t1']:.3f}\t{c.get('harte') or c['label']}\n" for c in _chords(track))


def _beats_csv(track: dict) -> str:
    rh = track.get("rhythm") or {}
    bars = track.get("bars") or []
    bpb = int(rh.get("beats_per_bar") or 4)
    beats = rh.get("beats") or []
    starts = [b["t0"] for b in bars]
    # a tracked beat within half a beat of a bar line is that bar's downbeat: when the bar grid follows smoothed
    # beats (a tune that speeds up), bar lines sit a little off the raw beats, and a 20 ms window put song bar 1
    # half a second apart in beats.csv and tempo.csv (fiddle-stepp: 1.16 s against 0.68 s)
    gaps = sorted(b - a for a, b in zip(beats, beats[1:]) if b > a)
    tol = min(0.25, 0.5 * gaps[len(gaps) // 2]) if gaps else 0.02
    rows, j, count = [], -1, 0
    pre = [t for t in beats if not starts or t < starts[0] - tol]
    for i, t in enumerate(pre):  # pickup beats: bar 0, numbered so the last one is the bar's last beat
        rows.append([f"{t:.3f}", 0, bpb - len(pre) + i + 1, 0])
    for t in beats[len(pre):]:
        while j + 1 < len(starts) and t >= starts[j + 1] - tol:
            j += 1
            count = 0
        count += 1
        rows.append([f"{t:.3f}", bars[j]["n"] if j >= 0 else 0, count, 1 if count == 1 else 0])
    return _csv(SIDECAR_HEADERS["beats.csv"], rows)


def _tempo_csv(track: dict) -> str:
    tm = (track.get("rhythm") or {}).get("tempo_map") or []
    return _csv(SIDECAR_HEADERS["tempo.csv"], [[x["bar"], f"{x['t']:.3f}", x["bpm"]] for x in tm if x.get("bpm")])


def _sections_csv(track: dict) -> str:
    rows = [[n, s.get("id", ""), f"{s['start']:.3f}", f"{s['end']:.3f}", s["bar0"], s["bar1"], s.get("pattern", ""),
             s.get("label", ""), s.get("label_by", ""), s.get("energy", ""), s.get("energy_db", ""),
             transition(track, n)["type"] if s.get("transition_in") else ""] for n, s in enumerate(_secs(track), 1)]
    return _csv(SIDECAR_HEADERS["sections.csv"], rows)


# ------------------------------------------------------------------ L0 + L1 ----------------------------------------

def _description(track: dict, out: Path) -> str:
    rh = track.get("rhythm") or {}
    k = _key(track)
    dur = length_s(track)
    pres = ((track.get("stems") or {}).get("presence") or {})
    parts = [s for s in _stems(track) if (pres.get(s) or {}).get("bars_on", 0) >= 0.3 and (pres.get(s) or {}).get("share_db", -99) > -40]
    bits = [f"\"{_title_short(track, out)}\": a {_mmss(dur)[:-2]} {track.get('kind', 'song')}"]
    made = _made_of_words(out)
    if made:
        bits.append(f"made of {made} (names inferred)")
    tt = rh.get("tempo_trend") or {}
    if rh.get("bpm") and tt.get("trend") and tt.get("words"):
        bits.append(f"that {tt['words']}")
    elif rh.get("bpm"):
        bits.append(f"at {rh['bpm']:.0f} BPM {rh.get('meter', '')}".rstrip())
    elif _free(track):
        bits.append("in free time (no steady beat)")
    if k.get("drone"):
        bits.append(f"over a {k['drone']}")
    elif k.get("name"):
        bits.append(f"in {k['name']} (inferred)")
    s = " ".join(bits)
    if parts and not made:
        s += f", with {', '.join(parts)}"
    s += (f". Form (inferred): {track.get('form')}." if track.get("form") and not made else ".")
    if silence_line(track):
        s += f" File: {silence_line(track)}."
    s += (" Breakdown: each sound as a sample + synth patch, sections, chords, MIDI, DAW projects."
          if made else " Breakdown: sections, chords, tempo map, separated stems, MIDI remake.")
    return _one_line(s, 600)


def _made_of_words(out: Path, limit: int = 6, mark: str = "") -> str | None:
    """`12 sounds (kick, snare, hat, 2 lead +6 more)` from the instrument inventory; None without one.
    `mark` ("~") is appended to every name when the text sits among other inferred values."""
    inv = _inventory(out)
    if not inv or not inv["instruments"]:
        return None
    names = Counter(_short_label(i).rstrip("~") for i in inv["instruments"])
    shown = [f"{n} x {name}{mark}" if n > 1 else f"{name}{mark}" for name, n in names.items()]
    more = f" +{len(shown) - limit} more" if len(shown) > limit else ""
    return f"{len(inv['instruments'])} sounds ({', '.join(shown[:limit])}{more})"


def _card(track: dict, out: Path, tracks: dict) -> dict:
    src = track.get("source") or {}
    pr = track.get("probe") or {}
    rh = track.get("rhythm") or {}
    k = _key(track)
    from . import __version__

    card = {FORMAT: VERSION, "kind": track.get("kind", "song"), "name": slug(out.name), "description": _description(track, out),
            "source": {"file": src.get("filename"), "sha256_head": src.get("sha256_head"), "duration": src.get("duration"),
                       "sample_rate": pr.get("orig_sample_rate") or src.get("sr"), "codec": pr.get("codec"), "lossy": bool(pr.get("lossy"))},
            "sections": len(_secs(track))}
    ae = audible_end(track)
    if (silence_line(track) or audible(track).get("trimmed")) and ae is not None:
        card["source"]["audible"] = [round(float(audible(track).get("start") or 0), 2), round(ae, 2)]
    if track.get("bars") is not None:
        card["bars"] = 0 if _free(track) else len(track["bars"])
    if rh.get("bpm"):
        card["tempo"] = {"bpm": rh["bpm"], "stability": rh.get("tempo_stability"), "meter": rh.get("meter")}
        tt = rh.get("tempo_trend") or {}
        if tt.get("trend") and tt.get("start_bpm"):
            card["tempo"]["from_to"] = [round(tt["start_bpm"]), round(tt["end_bpm"])]
        if rh.get("pulse"):
            card["tempo"]["pulse"] = rh["pulse"]
    elif _free(track):
        card["tempo"] = {"pulse": "free", "bpm": None}   # no BPM or meter is claimed
    if k:
        card["key~"] = {"name": k.get("name"), "confidence": k.get("confidence")}
        if k.get("drone"):
            card["key~"]["drone"] = k["drone"]
        if k.get("between"):
            card["key~"]["between"] = k["between"]
    if track.get("form"):
        card["form~"] = track["form"]
    card.update({"lang": "en", "confidence": _confidence(track), "readers": list(track.get("readers") or ["tools"]),
                 "open_questions": len(track.get("flags") or []), "tracks": tracks,
                 "generator": {"name": "rea-audio", "version": __version__}})
    return _medium_card(card, track)


def flags(track: dict) -> list[dict]:
    """track["flags"], with the medium speed flag worded again from the medium block as it stands (the speech words for a
    speech, both readings of off-frequency hum, the tuning reference that disagrees): a breakdown finalized before that
    wording still shows it. Every writer that prints the flags reads them here."""
    fl = list(track.get("flags") or [])
    md = track.get("medium")
    if not isinstance(md, dict) or not any(f.get("what") == "speed" and str(f.get("why", "")).startswith("the mains hum")
                                           for f in fl):
        return fl
    from .pipeline import medium_flag
    new = medium_flag(md, track.get("kind"))
    return [new if f.get("what") == "speed" and str(f.get("why", "")).startswith("the mains hum") else f
            for f in fl if new or not (f.get("what") == "speed" and str(f.get("why", "")).startswith("the mains hum"))]


def _unconfirmed(track: dict) -> list[str]:
    L = [f"**{f.get('what')}** ({f.get('priority', '?')}): {_one_line(f.get('why'), 700 if f.get('what') == 'speed' else 200)}" for f in flags(track)]
    secs = _secs(track)
    if _free(track):
        L.append("Sections are not named (free time): each is a stretch between two measured changes in the notes or the "
                 "level. The boundaries and the pattern letters are measured.")
    elif strains_on(track):
        L.append("Section names are the tune's part letters (A, B, C) from the strain reader: measured repetition of the "
                 "melody and its register, beat by beat. The boundaries are measured; a crooked or sung part can blur them.")
    elif any(s.get("label") for s in secs):
        by: dict[str, list[int]] = {}
        for n, s in enumerate(secs, 1):
            if s.get("label"):
                by.setdefault(name_source(s), []).append(n)
        names = "intro, verse, chorus" + (", drop" if electronic(track) else "")
        L.append(f"Section names ({names}...) are a reading~, not a measurement: named by "
                 + "; ".join(f"{who} ({_sec_list(ns)})" for who, ns in by.items())
                 + ". The boundaries and the pattern letters are measured.")
    ch = _chords(track)
    if ch and _one_reader(track):
        L.append(f"Chords: only one chord reader ran, so none of the {len(ch)} chords is cross-checked. "
                 "7ths, sus chords and inversions are that reader's alone.")
    elif ch:
        no = sum(1 for c in ch if c.get("agree") == "no")
        root = sum(1 for c in ch if c.get("agree") == "root")
        L.append(f"Chords: the two readers disagree on {no} of {len(ch)} chords and agree only on the root for {root}. "
                 "7ths, sus chords and inversions come from one reader alone.")
    notes = track.get("notes") or {}
    sk = [p for p, v in notes.items() if "sketch" in str((v or {}).get("by", "")) or p == "melody"]
    if sk:
        L.append(f"Note transcriptions ({', '.join(sk)}) are sketches: timing is close, exact notes are not guaranteed.")
    pres = ((track.get("stems") or {}).get("presence") or {})
    ghost = [k for k, v in pres.items() if (v.get("share_db") or 0) < -40]
    if ghost:
        L.append(f"Stem(s) {', '.join(ghost)} are almost silent: likely not in the song (separator leakage).")
    return L


def name_source(s: dict) -> str:
    """Who named a section, in a few plain words (the full reason stays in form.md)."""
    by = str(s.get("label_by") or "tools")
    if by == "sheetsage2":
        return "SheetSage2"
    if by.startswith("sheetsage2; sung in"):   # form.instrumental_labels kept the model's sung name: say why, briefly
        return "SheetSage2, kept because the voice carries the mix in places"
    if by.startswith("same music as"):
        return "the same music as an earlier section"
    if "events.audience" in by or by.startswith("measured: ") and "audience" in by:
        return ("the audience detector (talk before the tune)" if "before the tune starts" in by
                else "the audience detector (the music has stopped)")
    if by.startswith("measured"):
        return "a measurement"
    if by.startswith("rule"):
        return "a rule on the level or the vocal stem"
    if by in ("strains", "strain reader"):
        return "the strain reader"
    return by.split(":")[0]


def _sec_list(ns: list[int]) -> str:
    """`#02-#03, #05`: runs of section numbers."""
    runs, a = [], None
    for k, n in enumerate(ns):
        if a is None:
            a = n
        if k + 1 == len(ns) or ns[k + 1] != n + 1:
            runs.append(f"#{a:02d}" if a == n else f"#{a:02d}-#{n:02d}")
            a = None
    return ", ".join(runs)


PASS_FILE = "work/refine/passes.jsonl"
PASS_WORDS = {"chord_full": ("chords both readers name", True), "chord_consensus": ("chords relabelled by consensus", False),
              "bass_on_root": ("bass notes on the chord root", True), "flags": ("open flags", False)}


def _passes(track: dict, out: Path) -> list[str]:
    """A short `## Passes` block from work/refine/passes.jsonl (one JSON object per `refine` pass); [] if none."""
    p = Path(out) / PASS_FILE
    rows = []
    if p.is_file():
        for ln in p.read_text(encoding="utf-8").splitlines():
            try:
                x = json.loads(ln)
            except ValueError:
                continue
            if isinstance(x, dict):
                rows.append(x)
    if not rows:
        return []
    L = ["", "## Passes", "",
         f"`rea-audio refine` passes run on this breakdown (measured before/after each; history in `{PASS_FILE}`):", ""]
    for x in rows:
        res = x.get("result") or {}
        what = "; ".join(f"{k.replace('_', ' ')} {_one_line(v, 80)}" for k, v in res.items()) if isinstance(res, dict) else _one_line(res, 80)
        b, a = x.get("before") or {}, x.get("after") or {}
        moves = []
        for key, (words, pct) in PASS_WORDS.items():
            if isinstance(b.get(key), (int, float)) and isinstance(a.get(key), (int, float)) and a[key] != b[key]:
                fmt = _pct if pct else (lambda v: f"{v:g}")
                moves.append(f"{words} {fmt(b[key])} -> {fmt(a[key])}")
        L.append(f"- pass {x.get('pass', '?')} `{x.get('rung', '?')}`: {what or 'no result'}"
                 + (f" ({', '.join(moves)})" if moves else ""))
    rest = (rows[-1].get("remaining") if isinstance(rows[-1].get("remaining"), list) else None)
    if rest is not None:
        L.append(f"- Still untried: {', '.join(rest)}." if rest else "- Every refine step has been tried (`refine` is dry).")
    return L


def _overview(track: dict, out: Path, files: list[tuple[str, int | None, str]]) -> str:
    k = _key(track)
    rh = track.get("rhythm") or {}
    m = track.get("mix") or {}
    secs = _secs(track)
    dur = length_s(track)
    loops = Counter()
    for n, s in enumerate(secs, 1):
        for unit, times in _loops([c["label"] for c in _own_chords(track, s)]):
            loops[unit] += times
    main = loops.most_common(1)[0] if loops else None
    light = _theory_light(track)
    made = _made_of_words(out, limit=12, mark="~")
    v = [f"a {_mmss(dur)[:-2]} {track.get('kind', 'song')}"]
    if made:
        v.append(f"made of {made}")
    tt = rh.get("tempo_trend") or {}
    if rh.get("bpm") and tt.get("trend") and tt.get("words"):
        v.append(f"that {tt['words']} ({rh.get('meter')})")
    elif rh.get("bpm"):
        v.append(f"at about {rh['bpm']:.0f} BPM ({rh.get('meter')}, {rh.get('tempo_stability')})")
    elif _free(track):
        v.append("in free time (no steady beat: no BPM, meter or bars)")
    st_on = strains_on(track)
    if st_on:
        v.append(f"played as a tune in parts ({_one_line(st_on.get('words'), 160)})")
    if k.get("drone"):
        v.append(f"over a {k['drone']}")
    elif k.get("name"):
        v.append(f"probably in {k['name']}~" + (f" (a weak guess, {k.get('confidence')})" if light else ""))
    verdict = " ".join(v)
    ls = (track.get("harmony") or {}).get("loop_share") or {}
    if ls.get("loop") and (ls.get("share") or 0) >= 0.5:   # the loop the Structure line names: one loop, one size
        main = (tuple(ls["loop"]), 0)
    if main and not light and not k.get("drone"):
        romans = {c["label"]: c.get("roman") for c in _chords(track)}
        verdict += f", built mostly on one chord loop, {' '.join(main[0])} ({' '.join(romans.get(x) or '?' for x in main[0])})"
    chorus = next(((n, s) for n, s in enumerate(secs, 1) if s.get("label") == "chorus"), None)
    if chorus and not light:
        cs = _own_chords(track, chorus[1])
        if cs:
            verdict += f"; the chorus goes {compress([c['label'] for c in cs])}"
    L = [f"# {_title(track, out)}", "", f"**Verdict** (inferred; the readers agree on key, chords and tempo at "
                                        f"{_confidence(track)}, which says nothing about the sound names): {verdict}.", ""]
    src = track.get("source") or {}
    pr = track.get("probe") or {}
    L.append(f"**What it is**: `{src.get('filename')}`, {_mmss(dur)} of sound"
             + (f" ({silence_line(track)}; the silence is left out of every section, bar and number)" if silence_line(track) else "")
             + f", {pr.get('codec')} "
             f"{'(lossy)' if pr.get('lossy') else '(lossless)'}, {len(secs)} sections "
             + ("in free time (timed in seconds; there are no bars)." if _free(track) else f"over {len(track.get('bars') or [])} bars."))
    ke = track.get("kind_evidence") or {}
    if ke.get("why"):
        why = ke["why"]
        if ke.get("cover_basis") and isinstance(ke.get("cover"), (int, float)):   # coverage re-measured on the audible part
            from .pipeline import recover_why
            why = recover_why(why, ke["cover"], ke["cover_basis"])
        L.append(f"**Kind**: music (measured: {_one_line(why, 420)}).")
    L += _made_of(track, out)
    al = audience_lines(track)
    if al:
        L += [""] + al
    snd = _sound_line(track)
    if snd:
        L += ["", "## Sound design", "", snd]
    L += ["", "## Structure", ""]
    if track.get("form"):
        pats = "-".join(s.get("pattern") or "?" for s in secs)
        L.append(f"**Form~**: {track['form']} ({form_legend(track['form'], track)}; names inferred). **Patterns** (measured; same "
                 f"letter = same material): {pats}.")
    kk = []
    if k:
        said = [(w, x) for w, x in (("histogram", ((k.get("histogram_top") or [{}])[0]).get("name")),
                                    ("SheetSage2", k.get("sheetsage2")),
                                    ("chords", (k.get("chords_reader") or {}).get("name"))) if x]
        split = len({x for _, x in said}) > 1
        if k.get("drone"):
            rn = k.get("readers_name") or k.get("name")
            kk.append(f"**Centre~**: {k.get('centre')} ({k['drone']}; the readers' {rn} is a label on music that does "
                      "not move between chords" + (f"; {k['third']['text']}" if isinstance(k.get("third"), dict)
                                                   and k["third"].get("text") else "") + ")")
        else:
            kk.append(f"**Key~**: {k.get('name')} (confidence {k.get('confidence')}"
                      + (f"; readers disagree: {', '.join(f'{w} {x}' for w, x in said)}" if split else "") + ")")
    if rh.get("bpm"):
        kk.append(f"**Tempo**: {rh['bpm']:.1f} BPM, {rh.get('meter')}, {tempo_phrase(track)}"
                  + (f" (moves {rh['tempo_drift'] * 100:.1f}% before any grid)" if rh.get("tempo_drift") is not None else ""))
    elif _free(track):
        kk.append(f"**Tempo**: none (free time; `{DIR}/rhythm.md` says what was measured instead)")
    fe = rh.get("feel") or {}
    if fe.get("feel"):
        kk.append(f"**Feel**: {fe['feel']} (off-beat at {_pct(fe.get('offbeat_position') or 0)})"
                  + (f", hits {fe['groove_ms']:.0f} ms around the beat" if fe.get("groove_ms") is not None else ""))
    if kk:
        L.append(". ".join(kk) + ".")
    acc = accent_lines(track)
    ob = odd_bars_line(track)
    for x in strain_lines(track) + ([ob + "."] if ob else []) + acc[:3]:
        L.append(f"- {x}")
    if acc[3:]:
        L.append(f"- +{len(acc) - 3} more accent readings in `{DIR}/rhythm.md`.")
    ll = loop_line(track)
    if ll:
        L.append(f"- {ll}.")
    stems = _stems(track)
    pres = ((track.get("stems") or {}).get("presence") or {})
    if pres:
        L += ["", "## Arrangement", ""]
        unit = "of the time" if _free(track) else "of bars"
        ghost = {k for k in pres if (pres[k].get("share_db") or 0) < -40}   # separator leakage, not a part
        L.append("Parts (separated, measured; names are the separator's six buckets, not instruments): " + ", ".join(
            f"{k} {_pct(pres[k].get('bars_on', 0))} {unit}" for k in stems if k in pres and k not in ghost)
            + (f"; not in the recording (40 dB or more under the mix): {', '.join(k for k in stems if k in ghost)}" if ghost else "") + ".")
        quiet = [f"{n:02d} {_label(s)}" for n, s in enumerate(secs, 1) if not ((s.get("stems") or {}).get("drums") or {}).get("on", True)]
        if quiet and "drums" not in ghost and len(quiet) < len(secs):
            L.append(f"Drums sit out in: {', '.join(quiet)}.")
        tr = [f"{n:02d} {transition_words(t)}" for n, t in ((n, transition(track, n)) for n in range(1, len(secs) + 1))
              if big_change(t)]
        if tr:
            L.append(f"Big changes at section starts: {'; '.join(tr)}.")
    # harmony last: compact, and one line only when the tools are unsure of it
    seen = {}
    for n, s in enumerate(secs, 1):
        if s.get("pattern") and s["pattern"] not in seen:
            seen[s["pattern"]] = (n, s)
    dl = drone_line(track)
    tl = tuning_lines(track)
    if dl or tl:
        L += ["", "## Pitch and tuning", ""] + ([f"- {dl}."] if dl else []) + [f"- {x}." for x in tl[:4]]
        if len(tl) > 4:
            L.append(f"- More (every note's cents, voice ranges, drums): `{DIR}/harmony.md`.")
    if dl:
        pass
    elif light:
        L += ["", "## Harmony~ (kept short)", "",
              f"Key and chords are kept to one line here: {light}. Chords per pattern~: `{DIR}/harmony.md`."]
    elif seen:
        L += ["", "## Harmony~ per pattern", ""]
        for pat, (n, s) in seen.items():
            cs = _own_chords(track, s)
            L.append(f"- {pat} {_label(s)}: " + (_one_line(compress([c["label"] for c in cs]), 110) if cs else "no chords"))
    if m:
        L += ["", "## Mix", "",
              f"{m.get('lufs')} LUFS, true peak {m.get('true_peak_dbtp')} dBTP, loudness range {m.get('lra')} LU, crest "
              f"{m.get('crest_db')} dB, stereo width {(m.get('stereo') or {}).get('width')}"
              + (f", PLR {m['plr_db']} dB" if m.get("plr_db") is not None else "") + "."
              + (" A loud, compressed master." if (m.get("lufs") or -99) > -10 else "")
              + (f" {m['overshoot']['samples']} samples over full scale: {m['overshoot'].get('where')}."
                 if (m.get("overshoot") or {}).get("samples") else "")]
    L += _medium_lines(track, out)
    L += ["", "## Unconfirmed", ""] + ([f"- {x}" for x in _unconfirmed(track) + _inst_unconfirmed(out)] or ["- nothing flagged"])
    L += _passes(track, out)
    L += ["", "## Map", "",
          "Read this page first; open only the file you need. Each line is `path | ~tokens | what is in it - when to read it`; "
          "`-` = not text. Paths are relative to this directory.", "", f"```{MAP_BLOCK}"]
    L += [f"{p} | {n if n is not None else '-'} | {_one_line(about)}" for p, n, about in files] + ["```"]
    L += ["", "## How to read", "",
          "- Bare = measured by the tools (times, loudness, levels, tempo). `~` = inferred (key, chord and section names, "
          "instrument roles, notes).",
          "- A proxy (sound design) is a measured number that stands in for a production choice, not the choice itself.",
          "- Confidence is the mean agreement between independent readers (key, chord roots, tempo), not a probability.",
          (f"- How to make a sound: `{DIR}/instruments.md`. " if _inventory(out) else "- ")
          + f"The song's layout: `{DIR}/form.md` (one line per section), then `{DIR}/sections/<n>.md` for one section."]
    return "\n".join(L)


# ------------------------------------------------------------------ sfx: the events spine ----------------------------

def _events(track: dict) -> list[dict]:
    return (track.get("events") or {}).get("events") or []


def _families(track: dict) -> list[tuple[str, list[dict]]]:
    """[(letter, members)], biggest family first, ties in order of first appearance (as remake/prompts.md)."""
    fams: dict[str, list[dict]] = {}
    for e in _events(track):
        fams.setdefault(str(e.get("family") or "?"), []).append(e)
    return sorted(fams.items(), key=lambda kv: -len(kv[1]))


def _rep(members: list[dict]) -> dict:
    """A family's representative: the member its own recipe matches best (the one remake/prompts.md uses)."""
    return max(members, key=lambda e: e.get("recipe_match") or 0)


def _ev_path(e: dict) -> str:
    return f"{DIR}/events/{e['id']}.md"


def _median(vals: list) -> float | None:
    v = sorted(x for x in vals if isinstance(x, (int, float)))
    if not v:
        return None
    m = len(v) // 2
    return v[m] if len(v) % 2 else (v[m - 1] + v[m]) / 2


def _quartiles(vals: list) -> tuple[float, float] | None:
    v = sorted(x for x in vals if isinstance(x, (int, float)))
    return (v[len(v) // 4], v[(3 * len(v)) // 4]) if v else None


def _khz(hz) -> str:
    return "?" if not isinstance(hz, (int, float)) else f"{hz / 1000:.1f} kHz"


def _sfx_confidence(track: dict) -> float:
    """Mean recipe match: how close each event's own synthesis recipe gets when rendered (log-mel cosine)."""
    m = [e["recipe_match"] for e in _events(track) if isinstance(e.get("recipe_match"), (int, float))]
    return round(sum(m) / len(m), 2) if m else 0.0


def _texture(evs: list[dict]) -> dict:
    """What most events are, from their character words (which describe measured numbers)."""
    words = Counter(w for e in evs for w in (e.get("character") or []))
    n = len(evs) or 1
    body = Counter(w for e in evs for w in (e.get("character") or []) if w in ("noisy / broadband", "mixed tone + noise", "tonal"))
    rt = _median([e.get("rt60_proxy_s") for e in evs])
    return {"bright": words["bright"] / n > 0.5, "click": words["click"] / n > 0.5, "thump": words["low thump"] / n > 0.5,
            "body": body.most_common(1)[0][0] if body else None, "length": _median([e.get("length_ms") for e in evs]),
            "centre": _quartiles([e.get("centroid_hz") for e in evs]), "rt60": rt,
            "room": None if rt is None else "dry" if rt < 0.5 else "some room" if rt < 0.8 else "a long room/reverb tail"}


def _sfx_verdict(track: dict) -> str:
    evs = _events(track)
    dur = float((track.get("source") or {}).get("duration") or 0)
    fams = _families(track)
    if not evs:
        return f"{dur:.0f} s sound-effect / foley clip: no separate events found"
    tx = _texture(evs)
    adj = [w for w, on in (("short", (tx["length"] or 0) < 300), ("bright", tx["bright"]), ("clicky", tx["click"]),
                           ("low, thumping", tx["thump"])) if on]
    s = (f"{dur:.0f} s sound-effect / foley clip: {len(evs)} events in {len(fams)} families"
         + (f" (family {fams[0][0]} is heard {len(fams[0][1])} times)" if fams and len(fams[0][1]) > 1 else ""))
    s += f", mostly {', '.join(adj + [tx['body'] or 'mixed'])} hits"
    nums = []
    if tx["length"] is not None:
        nums.append(f"median {tx['length']:.0f} ms")
    if tx["centre"]:
        nums.append(f"centred ~{tx['centre'][0] / 1000:.1f}-{tx['centre'][1] / 1000:.1f} kHz")
    if nums:
        s += f" ({', '.join(nums)})"
    if tx["room"]:
        s += f", {tx['room']} (reverb proxy median {tx['rt60']:.2f} s)"
    return s


def event_line(e: dict, rep: bool = False) -> str:
    f = {"length": f"{e.get('length_ms', 0):.0f}ms", "peak": _db(e.get("peak_db")).replace(" ", ""),
         "centre": _khz(e.get("centroid_hz")).replace(" ", ""), "family": str(e.get("family") or "?"),
         "character~": ", ".join(e.get("character") or []),
         "match": f"{e['recipe_match']:.2f}" if isinstance(e.get("recipe_match"), (int, float)) else ""}
    if rep:
        f["detail"] = _ev_path(e)
    head = f"{e['id']} {e['start']:.3f}-{e['end']:.3f}"
    return " | ".join([head] + [f"{k} {_one_line(f[k])}" for k in EVENT_KEYS if f.get(k)])


def _events_legend() -> list[str]:
    return [
        "One event (a separate hit or sound) per line: `<id> start-end (seconds) | key value | ...`. A key ending in "
        "`~` is inferred; a bare key is measured.",
        "`length` from the onset until the level falls 40 dB under the event's peak or the next event starts - `peak` "
        "its loudest moment (short-window level, dB below full scale) - `centre` its spectral centroid, where its energy "
        "sits (higher = brighter) - `family` events that sound alike (similar energy per band, noisiness and length) share "
        "a letter; a measured grouping, not a confirmed same source - `character~` words for those numbers (bright = "
        "centre above 4 kHz; noisy / broadband, mixed tone + noise or tonal from spectral flatness; click = under 60 ms; "
        "layered = an attack twice as bright as its body); they never say what made the sound - `match` how close the "
        "event's synthesis recipe~ gets when rendered (spectral-shape cosine, 1.00 = identical; under "
        f"{RECIPE_OK:.2f} = a starting point only) - `detail` each family's representative (its best-matched event) "
        "has its own file.",
        f"Families with their typical anatomy: `{DIR}/families.md`.",
    ]


def _anatomy_rows(e: dict) -> list[tuple[str, str, str]]:
    b = e.get("bands") or {}
    rows = [
        ("time", f"{e['start']:.3f}-{e['end']:.3f} s", "onset to the end of the event"),
        ("length", f"{e.get('length_ms', 0):.0f} ms", "until the level falls 40 dB under its peak or the next event starts"),
        ("peak", _db(e.get("peak_db")), "its loudest moment, short-window level below full scale"),
        ("attack", f"{e['attack_ms']} ms" if e.get("attack_ms") is not None else None,
         "from 10% of the peak level up to the peak; a few ms = a sharp click at the front"),
        ("decay", f"{e['decay_ms']:.0f} ms" if e.get("decay_ms") is not None else None, "from the peak until 20 dB quieter"),
        ("tail (RT60 proxy)", f"{e['rt60_proxy_s']} s" if e.get("rt60_proxy_s") is not None else None,
         "60 dB divided by the tail's decay slope: stands in for room/reverb length (a proxy); under ~0.5 s reads as dry"),
        ("centre", f"{e['centroid_hz']:.0f} Hz" if e.get("centroid_hz") is not None else None,
         "spectral centroid: where the energy sits; above 4 kHz is called bright"),
        ("flatness", e.get("flatness"), "0 = a pure tone, 1 = white noise; above 0.3 = noisy / broadband, under 0.05 = tonal"),
        ("bands", " / ".join(f"{k} {_pct(b.get(k) or 0)}" for k in ("low", "mid", "high", "air")) if b else None,
         "share of energy: low 20-250 Hz, mid 250 Hz-2 kHz, high 2-8 kHz, air above 8 kHz"),
        ("attack vs body centre", f"{e['transient_centroid_hz']:.0f} / {e['body_centroid_hz']:.0f} Hz"
         if e.get("transient_centroid_hz") and e.get("body_centroid_hz") else None,
         "first 30 ms vs the next 200 ms; an attack twice as bright as the body = a layered design"),
        ("pitch", f"{e['f0_hz']} Hz ({hz_note(e['f0_hz'])})" if e.get("f0_hz") else None,
         "fundamental, only measured on fairly tonal events (flatness under 0.1)"),
    ]
    return [(k, str(v), w) for k, v, w in rows if v is not None]


def _event_file(track: dict, e: dict, members: list[dict]) -> str:
    fam = str(e.get("family") or "?")
    meta = {"part": "event", "id": e["id"], "family": fam, "members": len(members),
            "time": [round(e["start"], 3), round(e["end"], 3)]}
    L = [f"# Event {e['id']}: family {fam} ({len(members)} event{'s' if len(members) != 1 else ''}) at {_mmss(e['start'])}", "",
         f"The representative of family {fam}: the member its own synthesis recipe~ matches best. Its line in the spine:",
         "", f"```{EVENTS_BLOCK}", event_line(e, rep=True), "```", "", "## Measured", "",
         "| measure | value | what it means |", "|---|---|---|"]
    L += [f"| {k} | {v} | {w} |" for k, v, w in _anatomy_rows(e)]
    L += ["", "## Inferred (~)", ""]
    if e.get("character"):
        L.append(f"- **Character~**: {', '.join(e['character'])}. Words for the numbers above, not a claim about what "
                 "made the sound (a footstep, a door, gravel: that is a listener's call).")
    if e.get("recipe"):
        L.append(f"- **Recipe~**: {e['recipe']}. Rendered and compared with this event: match "
                 f"{e.get('recipe_match', 0):.2f} (spectral-shape cosine, 1.00 = identical)"
                 + ("." if (e.get("recipe_match") or 0) >= RECIPE_OK else "; under "
                    f"{RECIPE_OK:.2f}, so a starting point only (a layered or processed sound)."))
    rp = e.get("recipe_params") or {}
    if rp:
        L += ["", "Recipe parameters, for any synth (noise band-passed at centre +- width/2, plus a tone if given, "
              "then a linear attack and an exponential decay) or for `rea_audio.events.render(recipe_params, sr, seed)`:",
              "", "```json", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rp.items()}), "```"]
    others = [x for x in members if x is not e]
    if others:
        L += ["", f"The rest of family {fam}: " + ", ".join(f"{x['id']} at {x['start']:.2f} s" for x in others)
              + f". Typical anatomy of the family: `{DIR}/families.md`."]
    return _sized(meta, "\n".join(L))


def _families_md(track: dict) -> str:
    fams = _families(track)
    L = ["# Event families", "",
         "Events that sound alike share a family letter: similar energy per band, noisiness and length (a measured "
         "distance). A family is a grouping of numbers, not a confirmed same source: two footsteps and a pebble can "
         "land together. Biggest family first.", "",
         "Each block: how many events, their typical anatomy (median and range across members, all measured), the "
         "family representative's synthesis recipe~ and how close it gets, and where the family repeats.", ""]
    cols = ("length", "peak", "attack", "decay", "tail (RT60 proxy)", "centre", "flatness", "low/mid/high/air")

    def cells(es: list[dict], how) -> list[str]:
        """One table row: `how(values, fmt)` turns a column's values into one number string (median or range)."""
        def num(vals, fmt, unit=""):
            v = [x for x in vals if isinstance(x, (int, float))]
            return "-" if not v else how(v, fmt) + unit

        def col(key, fmt, unit):
            return num([e.get(key) for e in es], fmt, unit)

        bands = " / ".join(num([((e.get("bands") or {}).get(k) or 0) * 100 for e in es if (e.get("bands") or {}).get(k)
                                is not None], "{:.0f}") for k in ("low", "mid", "high", "air")) + " %"
        return [col("length_ms", "{:.0f}", " ms"), col("peak_db", "{:.1f}", " dB"), col("attack_ms", "{:.1f}", " ms"),
                col("decay_ms", "{:.0f}", " ms"), col("rt60_proxy_s", "{:.2f}", " s"), col("centroid_hz", "{:.0f}", " Hz"),
                col("flatness", "{:.3f}", ""), bands]

    def med(v, fmt):
        return fmt.format(_median(v))

    def rng(v, fmt):
        lo, hi = fmt.format(min(v)), fmt.format(max(v))
        return lo if lo == hi else f"{lo}-{hi}" if min(v) >= 0 else f"{lo} to {hi}"
    for fam, es in fams:
        rep = _rep(es)
        if len(es) == 1:
            L += [f"## Family {fam}: 1 event, heard once ({rep['id']} at {rep['start']:.2f} s, `{_ev_path(rep)}`)", ""]
        else:
            L += [f"## Family {fam}: {len(es)} events", "",
                  f"Representative: {rep['id']} at {rep['start']:.2f} s (`{_ev_path(rep)}`).", ""]
        L += ["| | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        if len(es) == 1:
            L.append("| value | " + " | ".join(cells(es, med)) + " |")
        else:
            L.append("| median | " + " | ".join(cells(es, med)) + " |")
            L.append("| range | " + " | ".join(cells(es, rng)) + " |")
        words = Counter(w for e in es for w in (e.get("character") or []))
        L += ["", "- **Character~**: " + (", ".join(w if len(es) == 1 else f"{w} {n}" for w, n in words.most_common()) or "-")]
        if rep.get("recipe"):
            L.append(f"- **Recipe~** (from {rep['id']}, match {rep.get('recipe_match', 0):.2f}): {rep['recipe']}")
        if len(es) > 1:
            m = [e["recipe_match"] for e in es if isinstance(e.get("recipe_match"), (int, float))]
            if m:
                L.append(f"- Members' own recipes match {min(m):.2f}-{max(m):.2f} (median {_median(m):.2f}).")
            gaps = [b["start"] - a["start"] for a, b in zip(es, es[1:])]
            at = ", ".join(f"{e['start']:.2f}" for e in es)
            L.append(f"- **Repeats at**: {at} s; time between repeats median "
                     f"{_median(gaps):.2f} s (range {min(gaps):.2f}-{max(gaps):.2f} s).")
        L.append("")
    if not fams:
        L.append("No events found.")
    return "\n".join(L)


def _sfx_remake_md(track: dict, out: Path) -> str:
    files = _remake_files(out)
    words = {"prompts.md": "sound-effect remake plan: per family, a prompt for a sound-effect generator plus the measured "
                           "synthesis recipe~ (text only)",
             "full.mid": "a timeline only: a sound effect has no notes to transcribe, so it holds no notes",
             "meta.json": "the MIDI file's clock facts, for programs"}
    L = ["# Remake", "", "Files rea-audio wrote to rebuild the sounds, and how to use them.", ""]
    L += _rebuild_lines(track, out)
    L += ["## Other files", ""]
    files = [f for f in files if not f.startswith((INST_DIR + "/", KIT_DIR + "/"))]
    L += [f"- `{f}`: {words.get(Path(f).name, 'written by rea-audio')}" for f in files] or ["- none yet (run `rea-audio outputs <dir>`)"]
    have = [v for v in ((track.get("stems") or {}).get("files") or {}).values() if (out / v).is_file()]
    if have:
        L.append(f"- `{Path(have[0]).parent.as_posix()}/`: the BandIt split as WAV ({', '.join(Path(v).stem for v in have)}); "
                 "to hear one part alone")
    L += ["", "## Rebuild one sound", "",
          f"1. Pick a family in `{DIR}/families.md` (the biggest first: it is the sound heard most).",
          f"2. Open its representative `{DIR}/events/<id>.md`: the recipe~ and its parameters.",
          "3. In any synth: a noise generator through a band-pass filter at the recipe's centre and width (plus a "
          "sine at the tone, if the recipe has one), then an envelope with the recipe's attack and decay. Or render "
          "it in Python: `rea_audio.events.render(recipe_params, 44100, seed)`.",
          "4. Compare by ear with the original at that time. A match under "
          f"{RECIPE_OK:.2f} means the real sound is layered or processed: use the recipe as a starting point.",
          "", "The prompts in `remake/prompts.md` are text only: pasting them into a paid generator costs money, so "
          "that is your call, not the tool's."]
    return "\n".join(L)


def _sfx_description(track: dict, out: Path) -> str:
    dur = float((track.get("source") or {}).get("duration") or 0)
    s = (f"\"{_title_short(track, out)}\": a {_mmss(dur)[:-2]} sound effect / foley clip (no steady beat). "
         f"{_sfx_verdict(track).split(': ', 1)[-1]}. Breakdown: events with anatomy, families of alike events, "
         "synthesis recipes~ scored by resynthesis, speech/music/effects split, a sound-effect prompt plan.")
    return _one_line(s, 600)


def _sfx_card(track: dict, out: Path, tracks: dict) -> dict:
    src = track.get("source") or {}
    pr = track.get("probe") or {}
    from . import __version__

    return _medium_card({FORMAT: VERSION, "kind": "sfx", "name": slug(out.name), "description": _sfx_description(track, out),
            "source": {"file": src.get("filename"), "sha256_head": src.get("sha256_head"), "duration": src.get("duration"),
                       "sample_rate": pr.get("orig_sample_rate") or src.get("sr"), "codec": pr.get("codec"), "lossy": bool(pr.get("lossy"))},
            "events": len(_events(track)), "families": len(_families(track)),
            "lang": "en", "confidence": _sfx_confidence(track), "readers": list(track.get("readers") or ["tools"]),
            "open_questions": len(track.get("flags") or []), "tracks": tracks,
            "generator": {"name": "rea-audio", "version": __version__}}, track)


def _sfx_unconfirmed(track: dict) -> list[str]:
    L = [f"**{f.get('what')}** ({f.get('priority', '?')}): {_one_line(f.get('why'), 700 if f.get('what') == 'speed' else 200)}" for f in flags(track)]
    evs = _events(track)
    if evs:
        L.append("Character words (bright, noisy, click...) describe the measured numbers; nothing here says what made "
                 "a sound. Naming the source (a footstep, gravel, a door) is a listener's call.")
        L.append("Families group events by measured likeness; a family is not a confirmed same source.")
        if not any(f.get("what") == "recipes" for f in track.get("flags") or []):  # that flag already gives the count
            weak = sum(1 for e in evs if (e.get("recipe_match") or 0) < RECIPE_OK)
            L.append(f"Recipes~ are inferred: {weak} of {len(evs)} events match their own recipe under {RECIPE_OK:.2f}.")
    return L


def _sfx_overview(track: dict, out: Path, files: list[tuple[str, int | None, str]]) -> str:
    evs = _events(track)
    ev = track.get("events") or {}
    m = track.get("mix") or {}
    src = track.get("source") or {}
    pr = track.get("probe") or {}
    dur = float(src.get("duration") or 0)
    L = [f"# {_title(track, out)}", "",
         f"**Verdict** (a summary of measured numbers; character words~ describe them, they do not name the source; "
         f"recipe confidence {_sfx_confidence(track)}): {_sfx_verdict(track)}.", ""]
    L.append(f"**What it is**: `{src.get('filename')}`, {_mmss(dur)} long, {pr.get('codec')} "
             f"{'(lossy)' if pr.get('lossy') else '(lossless)'}, {len(evs)} events"
             + (f" (the first {len(evs)} of {ev.get('detected')} found)" if ev.get("capped") else "")
             + f" measured on {ev.get('measured_on') or 'the clip'}.")
    ke = track.get("kind_evidence") or {}
    kw = f"**Kind**: a sound effect, not a song (measured: {ke.get('why') or 'no steady beat'}"
    if ke.get("beats") is not None:
        kw += f"; the beat tracker found {ke['beats']} beats"
        if isinstance(ke.get("regularity"), (int, float)):
            kw += f", {_pct(ke['regularity'])} of the gaps between them regular"
    L.append(kw + "). No tempo, key, chords or sections: the spine is events, not bars.")
    L += _made_of(track, out)
    split = (track.get("stems") or {}).get("split") or {}
    L += ["", "## What is in it (separated)", ""]
    if split:
        shares = ", ".join(f"{k} {_pct((v or {}).get('share') or 0)}" for k, v in split.items())
        L.append(f"{shares} of the clip's energy, from {(track.get('stems') or {}).get('model') or 'the separator'} (shares measured; "
                 "the names are the separator's three buckets, not confirmed sources).")
    else:
        L.append("Not separated (no speech/music/effects split): everything was measured on the whole clip.")
    fams = _families(track)
    if fams:
        L += ["", "## Families", "",
              "Events that sound alike share a letter (measured likeness). Repeated sounds:"]
        for fam, es in fams:
            if len(es) < 2:
                continue
            r = _rep(es)
            L.append(f"- **{fam}** {len(es)}x, e.g. {r['id']} at {r['start']:.2f} s: {r.get('length_ms', 0):.0f} ms, centre "
                     f"{_khz(r.get('centroid_hz'))}, character~ {', '.join(r.get('character') or []) or '-'}; recipe~ match "
                     f"{r.get('recipe_match', 0):.2f}")
        single = [fam for fam, es in fams if len(es) == 1]
        if single:
            L.append(f"- Heard once: {len(single)} famil{'y' if len(single) == 1 else 'ies'} ({', '.join(single)}).")
    if m:
        L += ["", "## Mix", "",
              f"{m.get('lufs')} LUFS, true peak {m.get('true_peak_dbtp')} dBTP, loudness range {m.get('lra')} LU, crest "
              f"{m.get('crest_db')} dB, stereo width {(m.get('stereo') or {}).get('width')}."
              + (" Integrated loudness averages the gaps between hits too, so a clip of short hits reads quiet."
                 if evs else "")]
    L += _medium_lines(track, out)
    L += ["", "## Unconfirmed", ""] + ([f"- {x}" for x in _sfx_unconfirmed(track) + _inst_unconfirmed(out)] or ["- nothing flagged"])
    L += _passes(track, out)
    L += ["", "## Map", "",
          "Read this page first; open only the file you need. Each line is `path | ~tokens | what is in it - when to read it`; "
          "`-` = not text. Paths are relative to this directory.", "", f"```{MAP_BLOCK}"]
    L += [f"{p} | {n if n is not None else '-'} | {_one_line(about)}" for p, n, about in files] + ["```"]
    L += ["", "## How to read", "",
          "- Bare = measured by the tools (times, levels, spectral numbers, families, recipe match). `~` = inferred "
          "(character words, recipes).",
          "- A proxy (the RT60 tail) is a measured number that stands in for a production choice (how much room or "
          "reverb), not the choice itself.",
          "- Confidence is the mean recipe match (how close each event's synthesis recipe gets when rendered), not a probability.",
          f"- Start at `{DIR}/events.md` (one line per event); `{DIR}/families.md` groups them; "
          f"`{DIR}/events/<id>.md` explains one family's representative."]
    return "\n".join(L)


def _write_sfx(track: dict, out: Path) -> dict:
    written: list[str] = []
    files: list[tuple[str, int | None, str]] = []

    def put(rel: str, text: str, about: str | None) -> None:
        write_text(out / rel, text)
        written.append(rel)
        if about is not None:
            files.append((rel, tokens(text), about))

    inv = _inventory(out)
    if inv and inv["instruments"]:
        put(f"{DIR}/instruments.md", _sized({"part": "instruments", "instruments": len(inv["instruments"])}, _instruments_md(track, out, inv)),
            "the sounds: one block per sound~ (hits, where, the evidence, the sample, the rebuilt patch in plain words + match, "
            "its files) - for 'how do I make that sound / give me the kit'")
    fams = _families(track)
    reps = {_rep(es)["id"] for _, es in fams}
    lines = [event_line(e, rep=e["id"] in reps) for e in _events(track)]
    body = "\n".join(["# Events", ""] + _events_legend() + ["", f"```{EVENTS_BLOCK}"] + lines + ["```"])
    put(f"{DIR}/events.md", _sized({"part": "events", "events": len(lines)}, body),
        "the spine: one line per event (time, length, peak, centre, family, character~, recipe match) - read first")
    put(f"{DIR}/families.md", _sized({"part": "families", "families": len(fams)}, _families_md(track)),
        "one block per family of alike events: count, typical anatomy (median + range), recipe~ + match, where it "
        "repeats - for 'what kinds of sound are in it'")
    put(f"{DIR}/mix.md", _sized({"part": "mix"}, _mix_md(track)), "loudness, peaks, stereo, frequency bands - for 'how it is mixed'")
    put(f"{DIR}/remake.md", _sized({"part": "remake"}, _sfx_remake_md(track, out)),
        "remake files (prompt plan, recipes, REAPER) and how to rebuild one sound")
    _medium_put(track, out, put, files)
    ev_tok = []
    for _, es in fams:
        rep = _rep(es)
        text = _event_file(track, rep, es)
        put(_ev_path(rep), text, None)
        ev_tok.append(tokens(text))
    if ev_tok:
        files.append((f"{DIR}/events/*.md", sum(ev_tok) // len(ev_tok),
                      "one per family representative (its best-matched event): full anatomy with plain meanings, "
                      "recipe~ and its render parameters - to rebuild or check one sound (tokens: average per file)"))
    if (out / "track.json").is_file():
        files.append(("track.json", tokens((out / "track.json").read_text(encoding="utf-8")),
                      "all raw data, every event's anatomy (schema rea_audio.track.v1) - for programs; a model rarely needs it"))
    files += _remake_map(out)
    for rel, about in (("remake/", "the prompt plan and other remake files, see audio/remake.md"),
                       ("work/bandit/", "the speech/music/effects split as WAV - to hear one part alone"),
                       ("report.html", "the human report with players"),):
        if (out / rel.rstrip("/")).exists():
            files.append((rel, None, about))
    tracks = {}
    if (out / "remake" / "midi" / "full.mid").is_file():
        tracks["midi"] = "remake/midi/full.mid"
    if inv is not None:
        tracks["instruments"] = INST_MANIFEST
    write_text(out / ENTRY, _front(_sfx_card(track, out, tracks), _sfx_overview(track, out, files)))
    return {"entry": ENTRY, "files": written}


# ------------------------------------------------------------------ speech: the delivery spine ----------------------
# A speech or broadcast (kind `speech`) has no bars and no event families: its spine is DELIVERY. L2 is
# audio/delivery.md (one line per phrase) + audio/layers.md (voice, music bed, crowd/room/noise, crowd events, call
# and response, voice groups) + audio/words.md (the transcript~ by phrase) + mix.md + remake.md. No L3 files.

def _sp(track: dict) -> dict:
    return track.get("speech") or {}


def _sp_summary(track: dict) -> dict:
    return (_sp(track).get("delivery") or {}).get("summary") or {}


def _sp_phrases(track: dict) -> list[dict]:
    return (_sp(track).get("delivery") or {}).get("phrases") or []


def _sp_room(track: dict) -> list[dict]:
    """Crowd events that are the room (a single voice in the effects track is the voice, not the room)."""
    return [e for e in (_sp(track).get("crowd") or {}).get("events") or [] if e.get("kind") != "single voice"]


def _sp_words(track: dict) -> dict:
    w = _sp(track).get("words") or {}
    return w if w.get("status") == "ok" else {}


def phrase_line(p: dict, crowd: dict | None = None) -> str:
    f = {"syl": str(p.get("syllables", 0)), "rate": f"{p['rate']:.1f}" if p.get("rate") is not None else "",
         "f0": f"{p['f0_hz']:.0f}" if p.get("f0_hz") else "", "contour~": p.get("contour") or "",
         "level": f"{p['level_db']:.1f}" if p.get("level_db") is not None else "",
         "pause": f"{p['pause_after']:.2f}" if p.get("pause_after") is not None else "",
         "crowd~": f"{crowd['kind']} {crowd['len_s']:.1f}" if crowd else "", "words~": _one_line(p.get("text") or "", 160)}
    head = f"{p['id']} {p['start']:.2f}-{p['end']:.2f}"
    return " | ".join([head] + [f"{k} {_one_line(f[k])}" for k in PHRASE_KEYS if f.get(k)])


def parse_phrase_line(line: str) -> dict | None:
    """`p003 12.30-15.82 | syl 14 | rate 4.4 | pause 0.92` -> {"id": "p003", "start": 12.3, "end": 15.82, "syl": "14", ...}."""
    m = _RE_PHRASE.match(line.strip())
    if not m:
        return None
    out: dict = {"id": m.group(1), "start": float(m.group(2)), "end": float(m.group(3))}
    for p in line.strip().split(" | ")[1:]:
        k, _, v = p.partition(" ")
        out[k] = v
    return out


def _delivery_legend() -> list[str]:
    return [
        "One phrase (a stretch of voice between pauses of 0.25 s or more) per line: `<id> start-end (seconds) | key value "
        "| ...`. A key ending in `~` is inferred; a bare key is measured.",
        "`syl` syllable nuclei counted in the phrase (peaks of the level on a pitched frame: an acoustic count that runs "
        "low on fast speech) - `rate` nuclei per second - `f0` median pitch in Hz - `contour~` where the pitch goes over "
        "the phrase (rising / falling = 2 semitones or more along a fitted line; rise-fall = the middle that far over both "
        "ends; flat) - `level` mean level in dB below full scale - `pause` seconds of silence after the phrase - `crowd~` "
        "a crowd event in that pause: its kind (applause, crowd voices, noise: inferred) and length in seconds - `words~` "
        "the transcript of the phrase (a speech model's reading: it can be wrong, most of all over noise).",
    ]


def _dist(d: dict | None, unit: str = "") -> str:
    return f"{d['p50']}{unit} (10th-90th percentile {d['p10']}-{d['p90']}{unit})" if d else "?"


def _sp_trend_words(track: dict) -> list[str]:
    tr = (_sp(track).get("delivery") or {}).get("trend") or {}
    L = []
    for key, name, unit in (("rate", "syllable rate", " syl/s"), ("f0_hz", "pitch", " Hz"), ("level_db", "level", " dB")):
        t = tr.get(key) or {}
        if t.get("first") is None:
            continue
        ch = t["change"]
        how = f"{ch * 100:+.0f}%" if t["unit"] == "ratio" else f"{ch:+.1f} {'semitones' if t['unit'] == 'st' else 'dB'}"
        L.append(f"- {name}: {t['first']}{unit} in the first third, {t['last']}{unit} in the last ({how}): {t['word']}~")
    pk = tr.get("peak")
    if pk:
        L.append(f"- Most intense stretch (highest pitch + fastest + loudest window): {_mmss(pk['start'])}-{_mmss(pk['end'])}, "
                 f"{pk['rate']} syl/s, {pk['f0_hz']:.0f} Hz, {pk['level_db']} dB.")
    return L


def _delivery_md(track: dict) -> str:
    sp, s = _sp(track), _sp_summary(track)
    d = sp.get("delivery") or {}
    ev = {e["id"]: e for e in (sp.get("crowd") or {}).get("events") or []}
    by_pause = {q["after"]: ev.get(q.get("crowd") or "") for q in d.get("pauses") or []}
    lines = [phrase_line(p, by_pause.get(p["id"])) for p in _sp_phrases(track)]
    w = _sp_words(track)
    L = ["# Delivery", "", f"Measured on {sp.get('measured_on')}.", "", "## Summary", "",
         f"- Voice on for {s.get('speech_s')} s of {sp.get('duration')} s ({_pct(s.get('speech_share') or 0)}), in "
         f"{s.get('phrases')} phrases with {s.get('pauses')} pauses between them.",
         f"- Rate: {s.get('articulation_rate')} syllable nuclei per second while speaking, {s.get('speaking_rate')} with the "
         f"pauses counted; per phrase {_dist(s.get('phrase_rate'))}."
         + (f" Words~: {w['wpm_speaking']:.0f} a minute while speaking, {w['wpm_overall']:.0f} overall." if w.get("wpm_speaking") else ""),
         f"- Phrases: {_dist(s.get('phrase_len_s'), ' s')}, longest {s.get('phrase_len_max_s')} s; lengths {s.get('phrase_rhythm')} "
         f"(coefficient of variation {s.get('phrase_len_cv')}).",
         f"- Pauses: {_dist(s.get('pause_len_s'), ' s')}, longest {s.get('pause_len_max_s')} s; {s.get('pauses_long')} of 1.5 s or "
         f"more; {s.get('pauses_per_min')} a minute; silence is {_pct(s.get('pause_share_of_span') or 0)} of the time between "
         "the first and last word."]
    if s.get("f0_hz"):
        rg = s.get("f0_range_hz") or [None, None]
        c = s.get("contours") or {}
        L.append(f"- Pitch: median {s['f0_hz']} Hz ({hz_note(s['f0_hz'])}), middle 90% from {rg[0]} to {rg[1]} Hz = "
                 f"{s.get('f0_range_st')} semitones; pitched on {_pct(s.get('pitched_share') or 0)} of the voiced time. Phrase "
                 f"contours~: {c.get('falling', 0)} falling, {c.get('rising', 0)} rising, {c.get('rise-fall', 0)} rise-fall, "
                 f"{c.get('flat', 0)} flat.")
    L.append(f"- Loudness: {s.get('level_db')} dB mean while speaking, moving over {s.get('level_range_db')} dB (10th-95th "
             f"percentile of the frames); {s.get('emphasis')} emphasis peaks ({s.get('emphasis_per_min')} a minute of speech).")
    if w.get("nuclei_per_text_syllable") is not None:
        L.append(f"- Check: {w['nuclei_per_text_syllable']} nuclei counted per written syllable of the transcript~ (1.00 = the "
                 "acoustic count and the words agree).")
    tw = _sp_trend_words(track)
    if tw:
        L += ["", "## Over time", "", f"Windows of {d.get('window_s')} s:", ""] + tw
        L += ["", "| window | voice on | syl/s | pitch Hz | level dB | crowd on |", "|---|---|---|---|---|---|"]
        for x in d.get("timeline") or []:
            L.append(f"| {_mmss(x['start'])}-{_mmss(x['end'])} | {_pct(x['speech_share'])} | {x['rate'] if x['rate'] is not None else '-'} | "
                     f"{x['f0_hz'] if x['f0_hz'] is not None else '-'} | {x['level_db'] if x['level_db'] is not None else '-'} | {_pct(x['crowd_share'])} |")
    emph = d.get("emphasis") or []
    if emph:
        L += ["", "## Emphasis", "",
              "Syllables the speaker leans on: louder and higher than the rest of their own phrase (score = dB over the "
              "phrase's median syllable / 3 + semitones over its median pitch / 3, 1.5 or more). Strongest first:", ""]
        for e in sorted(emph, key=lambda e: -e["score"])[:20]:
            L.append(f"- {_mmss(e['t'])} ({e['phrase']})" + (f" `{_one_line(e['word'])}`~" if e.get("word") else "")
                     + f": {e['db_over']:+.1f} dB, {e['st_over']:+.1f} semitones")
    L += ["", "## Phrases", ""] + _delivery_legend() + ["", f"```{DELIVERY_BLOCK}"] + lines + ["```"]
    return "\n".join(L)


def _layers_md(track: dict) -> str:
    sp = _sp(track)
    L = ["# Layers", "",
         "What sounds at once, from the speech / music / effects split (BandIt). Shares and levels are measured; what a "
         "layer IS (applause, a room, one voice or two) is inferred." if sp.get("split") else
         "No speech/music/effects split was made: the whole clip was measured as the voice.", "",
         "| layer | track | share of energy | level | present | status |", "|---|---|---|---|---|---|"]
    for x in sp.get("layers") or []:
        L.append(f"| {x['id']} | {x['stem']} | {_pct(x['share']) if x.get('share') is not None else '-'} | "
                 f"{_db(x.get('level_db'))} | {x.get('present_s')} s ({_pct(x.get('present_share') or 0)}) | {x.get('status')} |")
    notes = [f"- {x['id']}: {x['note']}." for x in sp.get("layers") or [] if x.get("note")]
    if notes:
        L += [""] + notes
    nz = sp.get("noise")
    if nz:
        L += ["", "## Background", "",
              f"On the original, the voice sits at {nz['voice_db']} dB and the pauses (crowd events left out) at {nz['pauses_db']} "
              f"dB: the voice is {nz['voice_over_pauses_db']} dB over what is behind it. The quietest tenth of the pauses reads "
              f"{nz['quietest_db']} dB: that is the floor of this copy (room, hiss, the recording medium)."]
    lk = sp.get("leak")
    if lk:
        L += ["", "## Voice in the effects track", "", f"{lk['seconds']} s: {lk['note']}.",
              "Ranges: " + ", ".join(f"{_mmss(a)}-{_mmss(b)}" for a, b in lk.get("ranges") or [])]
    cr = sp.get("crowd") or {}
    evs = cr.get("events") or []
    L += ["", "## Crowd events", ""]
    if not evs:
        L.append("None: the effects track never rises over its own floor for 0.7 s or more.")
    else:
        L.append(f"{cr.get('n')} event(s) of the room, {cr.get('total_s')} s in all (floor of the effects track {cr.get('floor_db')} dB, "
                 f"an event is {cr.get('threshold_db')} dB or more for 0.7 s). `kind~` is inferred from how noise-like "
                 "(flatness) and how pitched the event is; nothing confirms it. A `single voice` is not the room.")
        L += ["", "| id | time | length | level | kind~ | flatness | pitched | voice on | the speaker |", "|---|---|---|---|---|---|---|---|---|"]
        for e in evs:
            L.append(f"| {e['id']} | {_mmss(e['start'])}-{_mmss(e['end'])} | {e['len_s']} s | {e['level_db']} dB | {e['kind']} | "
                     f"{e['flatness']} | {_pct(e['pitched'])} | {_pct(e['over_voice'])} | {e.get('how') or '-'} |")
    rs = sp.get("response") or {}
    if rs.get("events"):
        L += ["", "## Call and response", "", f"**{rs.get('pattern')}**~.", ""]
        if rs.get("median_lag_s") is not None:
            L.append(f"- The room comes in {rs['median_lag_s']} s after the phrase it answers ends (median; negative = over the last words).")
        if rs.get("median_hold_s") is not None:
            L.append(f"- When the speaker waits, the pause is {rs['median_hold_s']} s (median) against {rs.get('median_pause_without_s')} s "
                     "for a pause with no crowd in it.")
        L.append(f"- Answers {rs.get('answers')}: waited {rs.get('waited')}, spoke over it {rs.get('spoke_over')}. Not answers: "
                 f"under the voice {rs.get('under_voice')}, before the first words {rs.get('opening')}, after the last {rs.get('closing')}.")
        rows = [x for x in rs.get("rows") or [] if x.get("how") in ("waited", "spoke over it")]
        if rows:
            L += ["", "| event | answers phrase | lag | speaker silent | back in (vs crowd end) | how |", "|---|---|---|---|---|---|"]
            for x in rows:
                L.append(f"| {x['event']} | {x.get('after')} | {x.get('lag_s')} s | {x.get('hold_s', '-')} s | {x.get('resume_s', '-')} s | {x['how']} |")
    g = sp.get("speakers") or {}
    L += ["", "## Voices", "",
          f"Voice groups~: {g.get('count') if g.get('count') else 'unconfirmed'}. {g.get('note') or ''}".rstrip() + ".",
          "A count from pitch and timbre per phrase. No one is ever named from a voice."]
    if g.get("turns") or g.get("count") == 2:
        for i, x in enumerate(g.get("groups") or [], 1):
            L.append(f"- {'main voice' if g.get('turns') and i == 1 else f'group {i}'}: {_pct(x['share'])} of the speaking time, "
                     f"{x['phrases']} phrases, median {x['f0_hz']} Hz, {_mmss(x['first_s'])}-{_mmss(x['last_s'])}")
    L += speaker_lines(track)
    ov = sp.get("overload") or {}
    if ov.get("reading~"):
        L += ["", "### Overload~", "", f"{ov['reading~']}."]
    return "\n".join(L)


def speaker_lines(track: dict) -> list[str]:
    """Who talks where: each stretch of a different voice~ (speech.speaker_turns), the method and the scores."""
    g = _sp(track).get("speakers") or {}
    turns = g.get("turns") or []
    tc = g.get("turn_check") or {}
    L = []
    if turns:
        L += ["", "### Speaker segments~", "",
              f"Stretches where a different voice~ speaks ({tc.get('method') or 'method unknown'}; {tc.get('checked')} of "
              f"{tc.get('segments')} stretches checked). Its phrases are left out of the delivery numbers, so the rates, "
              "pauses and pitch above are the main speaker's. Nobody is named from a voice.", "",
              "| turn | time | speech | voice | score vs the rest | bar | words~ that read like an introduction |",
              "|---|---|---|---|---|---|---|"]
        for x in turns:
            sc = x.get("similarity", x.get("distance"))
            L.append(f"| {x['id']} | {_mmss(x['start'])}-{_mmss(x['end'])} | {x.get('speech_s')} s ({len(x.get('phrases') or [])} phrases) "
                     f"| {x.get('voice')}~ | {sc} | {x.get('bar')} | {x.get('cue~') or '-'} |")
    elif tc.get("note") or tc.get("method"):
        L += ["", f"Short turns of another voice: none found ({tc.get('method') or 'not checked'}"
              + (f"; {tc['note']}" if tc.get("note") else f"; {tc.get('checked')} stretches checked") + ")."]
    return L


def _words_md(track: dict) -> str:
    sp = _sp(track)
    w = sp.get("words") or {}
    L = ["# Words", ""]
    if w.get("status") != "ok":
        L += [f"No transcript: {w.get('status', 'not run')} ({_one_line(w.get('why') or 'no reason recorded', 240)}).", "",
              "The words pass is optional (faster-whisper in rea-audio's own torch env: `rea-audio setup --with whisper`). "
              "Everything else in this package is measured without it; rates are in syllable nuclei instead of words."]
        return "\n".join(L)
    L += [f"A transcript~ by {w.get('model')} ({w.get('language')}, language probability {w.get('language_p')}), placed on the "
          "measured phrases. It is a model's reading, not a measurement: a speech model writes fluent text over noise, "
          "applause and old recordings, so check any line that matters against the audio.", "",
          f"- {w.get('n')} words; {w.get('wpm_speaking')} a minute while speaking, {w.get('wpm_overall')} with the pauses counted.",
          f"- Mean word probability {w.get('mean_p')}; {w.get('low_confidence')} words under 0.5; a phrase whose mean is under "
          "0.6 is marked `?`."]
    if w.get("unplaced"):
        L.append(f"- {w['unplaced']} words fell where no voice was measured (possibly invented): \"{_one_line(w.get('unplaced_text'), 200)}\".")
    if w.get("nuclei_per_text_syllable") is not None:
        L.append(f"- {w['nuclei_per_text_syllable']} acoustic syllable nuclei per written syllable ({w.get('text_syllables')} written "
                 "syllables counted by vowel groups, in phrases of 1 s or more without digits).")
    L += ["", "## By phrase", "", "`[m:ss.s] text` per phrase; `//` marks a pause of 1.5 s or more after it.", ""]
    for p in _sp_phrases(track):
        if not p.get("text"):
            continue
        q = " ?" if (p.get("word_p") or 1) < 0.6 else ""
        L.append(f"[{_mmss(p['start'])}] {_one_line(p['text'])}{q}" + (" //" if (p.get("pause_after") or 0) >= 1.5 else ""))
    return "\n".join(L)


def _speech_remake_md(track: dict, out: Path) -> str:
    ch = track.get("chain") or {}
    L = ["# Remake", "", f"**The rule**: {track.get('rule') or ''}", "",
         "A speech is rebuilt in two parts that do not touch each other:", "",
         "1. **The delivery**: `remake/delivery.md` is the speech as a script a person performs: every phrase with its start "
         "time, a pause mark and length after it, pace / level / pitch markers against the speaker's own usual, the "
         "leaned-on words in bold, and where the room answers. Read it aloud and record yourself.",
         "2. **The medium** (microphone, line, disc or tape, radio, the upload): "
         + (f"`{ch.get('file')}` lists the steps ({', '.join(ch.get('steps') or [])}), each from a measured descriptor of "
            f"this recording; reading~: {_one_line(ch.get('reading') or 'none', 240)}. Apply it to your own clean recording: "
            f"`{ch.get('apply')}`." if ch.get("status") == "ok" else
            f"not built for this breakdown ({_one_line(ch.get('why') or 'rea_audio.remake.chain missing', 120)}). When it is, "
            "it is applied to your own clean recording."), "",
         "Never part of a remake: cloning the voice, or a text-to-speech imitation of the person.", "",
         "## Files", ""]
    for rel, what in (("remake/delivery.md", "the delivery script"), ("remake/chain.json", "the medium chain: ordered steps with parameters"),
                      ("listen/voice.mp3", "the voice alone"), ("listen/crowd.mp3", "the effects track alone: crowd, room, noise"),
                      ("listen/bed.mp3", "the music track alone"), ("listen/pauses.mp3", "only the pauses of the original, joined")):
        if (out / rel).is_file():
            L.append(f"- `{rel}`: {what}")
    return "\n".join(L)


def _speech_confidence(track: dict) -> float:
    c = _sp(track).get("confidence")
    return round(float(c), 2) if isinstance(c, (int, float)) else 0.0


def _speech_verdict(track: dict) -> str:
    s, sp = _sp_summary(track), _sp(track)
    w = _sp_words(track)
    room = _sp_room(track)
    kinds = Counter(e["kind"] for e in room)
    bits = [f"{s.get('phrases')} phrases, voice on {_pct(s.get('speech_share') or 0)} of the time",
            f"{s.get('articulation_rate')} syllables/s while speaking"
            + (f" ({w['wpm_speaking']:.0f} words/min~)" if w.get("wpm_speaking") else ""),
            f"pauses {(s.get('pause_len_s') or {}).get('p50')} s median, longest {s.get('pause_len_max_s')} s",
            f"pitch {s.get('f0_hz')} Hz over {s.get('f0_range_st')} semitones"]
    if room:
        bits.append(", ".join(f"{n} {k}~" for k, n in kinds.most_common()) + f" ({(sp.get('response') or {}).get('pattern')}~)")
    else:
        bits.append("no crowd events")
    return "; ".join(bits)


def _speech_description(track: dict, out: Path) -> str:
    dur = float((track.get("source") or {}).get("duration") or 0)
    s = (f"\"{_title_short(track, out)}\": a {_mmss(dur)[:-2]} speech / broadcast. {_speech_verdict(track)}. Breakdown: delivery per "
         "phrase (pauses, rate, pitch, level, emphasis), layers, crowd events, transcript~, a delivery script to perform. "
         "Never a voice clone.")
    return _one_line(s, 640)


def _speech_card(track: dict, out: Path, tracks: dict) -> dict:
    src = track.get("source") or {}
    pr = track.get("probe") or {}
    w = _sp_words(track)
    from . import __version__

    card = {FORMAT: VERSION, "kind": "speech", "name": slug(out.name), "description": _speech_description(track, out),
            "source": {"file": src.get("filename"), "sha256_head": src.get("sha256_head"), "duration": src.get("duration"),
                       "sample_rate": pr.get("orig_sample_rate") or src.get("sr"), "codec": pr.get("codec"), "lossy": bool(pr.get("lossy"))},
            "phrases": len(_sp_phrases(track)), "pauses": len((_sp(track).get("delivery") or {}).get("pauses") or []),
            "crowd_events": len(_sp_room(track)), "words": int(w.get("n") or 0),
            "lang": "en", "confidence": _speech_confidence(track), "readers": list(track.get("readers") or ["tools"]),
            "open_questions": len(track.get("flags") or []), "tracks": tracks,
            "generator": {"name": "rea-audio", "version": __version__}}
    if w.get("language"):
        card["spoken~"] = w["language"]
    return _medium_card(card, track)


def _speech_overview(track: dict, out: Path, files: list[tuple[str, int | None, str]]) -> str:
    sp, s = _sp(track), _sp_summary(track)
    src = track.get("source") or {}
    pr = track.get("probe") or {}
    dur = float(src.get("duration") or 0)
    ke = track.get("kind_evidence") or {}
    w = _sp_words(track)
    L = [f"# {_title(track, out)}", "",
         f"**Verdict** (measured numbers; kinds of crowd sound, contour words and the transcript are inferred~; confidence "
         f"{_speech_confidence(track)}): {_speech_verdict(track)}.", "",
         f"**What it is**: `{src.get('filename')}`, {_mmss(dur)} long, {pr.get('codec')} "
         f"{'(lossy)' if pr.get('lossy') else '(lossless)'}. Delivery measured on {sp.get('measured_on')}.", "",
         f"**Kind**: speech, not a song and not a sound effect (measured: {ke.get('why') or 'voice in phrases'}). No tempo, "
         "key, chords or sections: the spine is phrases and pauses.", "",
         f"**The rule**: {track.get('rule') or ''}",
         "", "## Layers", ""]
    for x in sp.get("layers") or []:
        L.append(f"- **{x['id']}** ({x['stem']} track): " + (f"{_pct(x['share'])} of the energy, " if x.get("share") is not None else "")
                 + f"{_db(x.get('level_db'))}, present {x.get('present_s')} s; {x.get('status')}"
                 + (f" - {x['note']}" if x.get("note") else ""))
    room = _sp_room(track)
    L += ["", "## Delivery", "",
          f"- Rate: {s.get('articulation_rate')} syllables/s while speaking, {s.get('speaking_rate')} overall"
          + (f"; words~ {w['wpm_speaking']:.0f}/min speaking, {w['wpm_overall']:.0f}/min overall" if w.get("wpm_speaking") else "") + ".",
          f"- Pauses: {s.get('pauses')}; median {(s.get('pause_len_s') or {}).get('p50')} s, longest {s.get('pause_len_max_s')} s, "
          f"{s.get('pauses_long')} of 1.5 s or more; {_pct(s.get('pause_share_of_span') or 0)} of the speech is silence.",
          f"- Phrases: median {(s.get('phrase_len_s') or {}).get('p50')} s, longest {s.get('phrase_len_max_s')} s; lengths {s.get('phrase_rhythm')}.",
          f"- Pitch: {s.get('f0_hz')} Hz median over {s.get('f0_range_st')} semitones. Loudness moves over {s.get('level_range_db')} dB; "
          f"{s.get('emphasis')} emphasis peaks."]
    L += _sp_trend_words(track)
    L += ["", "## The room", ""]
    if room:
        rs = sp.get("response") or {}
        L.append(f"{len(room)} crowd event(s): " + "; ".join(
            f"{e['id']} {e['kind']}~ {_mmss(e['start'])} for {e['len_s']} s ({e.get('how') or '-'})" for e in room[:12])
            + (f"; +{len(room) - 12} more" if len(room) > 12 else "") + f". {rs.get('pattern')}~.")
    else:
        L.append("No crowd events.")
    g = sp.get("speakers") or {}
    L += ["", f"Voice groups~: {g.get('count') or 'unconfirmed'} ({_one_line(g.get('note') or '', 700)})."]
    if g.get("turns"):
        L.append("Speaker segments~: " + "; ".join(f"{x['id']} {_mmss(x['start'])}-{_mmss(x['end'])} {x.get('voice')}~"
                                                    for x in g["turns"]) + f" (detail: `{DIR}/layers.md`).")
    if (sp.get("words") or {}).get("status") == "ok":
        L.append(f"Captions: `{DIR}/words.srt` and `{DIR}/words.vtt` (the transcript~ timed to the measured phrases).")
    ov = sp.get("overload") or {}
    if ov.get("reading~"):
        L.append(f"Overload~ (the voice distorting when it is loudest, measured against its own quieter frames): "
                 f"{_one_line(ov['reading~'], 400)}.")
    L += _medium_lines(track, out)
    L += ["", "## Unconfirmed", ""] + ([f"- **{f.get('what')}** ({f.get('priority', '?')}): {_one_line(f.get('why'), 300)}"
                                        for f in flags(track)] or ["- nothing flagged"])
    L += _passes(track, out)
    L += ["", "## Map", "",
          "Read this page first; open only the file you need. Each line is `path | ~tokens | what is in it - when to read it`; "
          "`-` = not text. Paths are relative to this directory.", "", f"```{MAP_BLOCK}"]
    L += [f"{p} | {n if n is not None else '-'} | {_one_line(about)}" for p, n, about in files] + ["```"]
    L += ["", "## How to read", "",
          "- Bare = measured by the tools (times, pause lengths, syllable nuclei, pitch, levels, shares). `~` = inferred "
          "(crowd kinds, contour words, trend words, voice groups, the transcript).",
          "- Confidence is how cleanly the voice was isolated and tracked (the pitch tracker's strength, scaled down when "
          "voice-like sound stayed in the effects track), not a probability.",
          f"- Start at `{DIR}/delivery.md` (summary, then one line per phrase); `{DIR}/layers.md` for what else sounds and "
          f"the crowd; `{DIR}/words.md` for the transcript~.",
          "- No one is named from a voice, and nothing here is for cloning one."]
    return "\n".join(L)


def _write_speech(track: dict, out: Path) -> dict:
    written: list[str] = []
    files: list[tuple[str, int | None, str]] = []

    def put(rel: str, text: str, about: str) -> None:
        write_text(out / rel, text)
        written.append(rel)
        files.append((rel, tokens(text), about))

    from . import speech
    if not (out / speech.DELIVERY_MD).is_file():
        speech.write(track, out)
    n = len(_sp_phrases(track))
    put(f"{DIR}/delivery.md", _sized({"part": "delivery", "phrases": n, "pauses": len((_sp(track).get("delivery") or {}).get("pauses") or [])},
                                     _delivery_md(track)),
        "the spine: rate, pauses, pitch, loudness, emphasis, how it changes over time, then one line per phrase - read first")
    put(f"{DIR}/layers.md", _sized({"part": "layers", "crowd_events": len(_sp_room(track))}, _layers_md(track)),
        "voice, music bed, crowd/room/noise: share, level, presence; crowd events with times; call and response; voice "
        "groups~ - for 'what else is in it / where is the applause'")
    put(f"{DIR}/words.md", _sized({"part": "words", "words": int(_sp_words(track).get("n") or 0)}, _words_md(track)),
        "the transcript~ by phrase with times, words per minute, how far to trust it - for 'what is said'")
    for fmt, about in (("srt", "the transcript~ as SubRip captions, one cue per measured phrase - load it in a video editor or player"),
                       ("vtt", "the transcript~ as WebVTT captions (the same cues) - for a web player")):
        cap = speech.subtitles(track, fmt)
        if cap:
            put(f"{DIR}/words.{fmt}", cap, about)
    put(f"{DIR}/mix.md", _sized({"part": "mix"}, _mix_md(track)), "loudness, peaks, stereo, frequency bands - for 'how it is mixed'")
    put(f"{DIR}/remake.md", _sized({"part": "remake"}, _speech_remake_md(track, out)),
        "how to rebuild it: the delivery script and the medium chain; never the voice")
    _medium_put(track, out, put, files, list_chain=False)   # remake/chain.json is listed just below
    for rel, about in ((speech.DELIVERY_MD, "the delivery script: the speech as a script to perform (pause marks, pace, emphasis)"),
                       ("remake/chain.json", "the medium chain (format chain/1): the steps that put this recording's carrier "
                                             "sound on a clean recording - for `rea-audio chain apply`")):
        if (out / rel).is_file():
            files.append((rel, tokens((out / rel).read_text(encoding="utf-8")), about))
    if (out / "track.json").is_file():
        files.append(("track.json", tokens((out / "track.json").read_text(encoding="utf-8")),
                      "all raw data: every phrase, pause, crowd event and window (schema rea_audio.track.v1) - for programs"))
    for rel, about in (("work/bandit/", "the speech/music/effects split as WAV - to hear one layer alone"),
                       ("listen/", "voice, crowd, bed and pauses as MP3"), ("report.html", "the human report with players")):
        if (out / rel.rstrip("/")).exists():
            files.append((rel, None, about))
    write_text(out / ENTRY, _front(_speech_card(track, out, {"delivery": speech.DELIVERY_MD}), _speech_overview(track, out, files)))
    return {"entry": ENTRY, "files": written}


def _speech_errors(root: Path, card: dict, duration, tol: float) -> list[str]:
    """A speech package: the delivery spine matches the card, every phrase lies in the clip, in order and without
    overlap, a phrase's pause fits before the next phrase, and layers.md / words.md agree with the card."""
    rel = f"{DIR}/delivery.md"
    dp = root / DIR / "delivery.md"
    if not dp.is_file():
        return [f"{rel} missing"]
    fm, body = read_file(dp)
    lines = block(body, DELIVERY_BLOCK)
    if lines is None:
        return [f"{rel}: no ```{DELIVERY_BLOCK} block"]
    errs, rows = [], []
    for ln in lines:
        x = parse_phrase_line(ln)
        if x is None:
            errs.append(f"{rel}: not a phrase line: {ln[:80]}")
        else:
            rows.append(x)
    for n, where in ((card.get("phrases"), ENTRY), (fm.get("phrases"), rel)):
        if isinstance(n, int) and n != len(rows):
            errs.append(f"{where}: says {n} phrases, {rel} has {len(rows)} lines")
    with_pause = sum(1 for x in rows if x.get("pause") is not None)
    for n, where in ((card.get("pauses"), ENTRY), (fm.get("pauses"), rel)):
        if isinstance(n, int) and n != with_pause:
            errs.append(f"{where}: says {n} pauses, {rel} has {with_pause} phrases with a pause")
    end = (duration if isinstance(duration, (int, float)) else float("inf")) + tol
    seen, prev = set(), None
    for x in rows:
        tag = f"{rel}: {x['id']}"
        if x["id"] in seen:
            errs.append(f"{tag} appears twice")
        seen.add(x["id"])
        if x["end"] <= x["start"]:
            errs.append(f"{tag} ends before it starts")
        if not (-tol <= x["start"] and x["end"] <= end):
            errs.append(f"{tag} ({x['start']}-{x['end']}) is outside the clip")
        if prev is not None:
            if x["start"] < prev["end"] - 0.011:
                errs.append(f"{tag} starts before {prev['id']} ends")
            gap = None
            if prev.get("pause") is not None:
                try:
                    gap = float(prev["pause"])
                except ValueError:
                    errs.append(f"{rel}: {prev['id']} pause is not a number")
            if gap is not None and abs((x["start"] - prev["end"]) - gap) > 0.03:
                errs.append(f"{rel}: {prev['id']} says a pause of {gap} s, the next phrase starts {x['start'] - prev['end']:.2f} s later")
        prev = x
    crowds = sum(1 for x in rows if x.get("crowd~"))
    if isinstance(card.get("crowd_events"), int) and crowds > card["crowd_events"]:
        errs.append(f"{rel}: {crowds} phrases carry a crowd event, the card says {card['crowd_events']} in all")
    for name, key in (("layers", "crowd_events"), ("words", "words")):
        p = root / DIR / f"{name}.md"
        if not p.is_file():
            errs.append(f"{DIR}/{name}.md missing")
            continue
        pfm, _ = read_file(p)
        if isinstance(pfm.get(key), int) and isinstance(card.get(key), int) and pfm[key] != card[key]:
            errs.append(f"{DIR}/{name}.md: says {pfm[key]} {key.replace('_', ' ')}, the card says {card[key]}")
    if isinstance(card.get("words"), int) and card["words"] == 0 and any(x.get("words~") for x in rows):
        errs.append(f"{ENTRY}: says 0 words, {rel} has phrases with words~")
    if not (isinstance(card.get("tracks"), dict) and card["tracks"].get("delivery")):
        errs.append(f"{ENTRY}: tracks.delivery (the delivery script) missing")
    return errs



# ------------------------------------------------------------------ every kind: the medium layer --------------------
#
# How the audio was recorded and carried (rea_audio.medium -> track["medium"]) and the chain that puts that
# sound on another recording (rea_audio.remake.chain -> remake/chain.json). One part, audio/medium.md, written
# the same way for a song, a speech and a sound effect; the words come from rea_audio.medium_words.

MEDIUM_MD = f"{DIR}/medium.md"


def _free(track: dict) -> bool:
    """A song in free time: no beat grid, so nothing may be called a bar, a tempo or a meter."""
    return track.get("kind", "song") == "song" and (track.get("rhythm") or {}).get("pulse") == "free"


def _medium(track: dict) -> dict | None:
    from . import medium_words
    md = track.get("medium")
    return md if medium_words.ok(md) else None


def _chain(out: Path) -> dict | None:
    from . import medium_words
    p = Path(out) / medium_words.CHAIN_FILE
    try:
        ch = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return ch if isinstance(ch, dict) and isinstance(ch.get("steps"), list) else None


def _medium_card(card: dict, track: dict) -> dict:
    """Add `medium~` (the carrier reading, inferred) to a card; unchanged when the medium was not measured."""
    from . import medium_words
    mc = medium_words.card(track.get("medium") or {})
    if mc:
        card["medium~"] = mc
    return _fit_card(card)


def _fit_card(card: dict) -> dict:
    """Keep the card inside CARD_MAX_TOKENS by shortening its one free-text field, the description. The count is
    made the way check() makes it (on the YAML as written). Everything in the description is also in the body."""
    size = lambda: tokens(yaml.safe_dump(card, allow_unicode=True, sort_keys=False, width=1000).strip())  # noqa: E731
    d = str(card.get("description") or "")
    while size() > CARD_MAX_TOKENS - 4 and len(d) > 120:
        d = d[:max(120, len(d) - 40)].rstrip(" ,;:(") + "..."
        card["description"] = d
    return card


def generations_line(md: dict) -> str | None:
    """`first recorded on X~, last copied through Y~` when the reading names two generations; the source's own date
    when it conflicts with the reading. None when there is one generation and no conflict."""
    rd = (md or {}).get("reading") or {}
    o, g = rd.get("origin~") or {}, rd.get("last_generation~") or {}
    bits = []
    if g.get("medium~") and o.get("medium~") and g.get("key") != o.get("key"):
        bits.append(f"first carrier~: {o['medium~'].split(' (')[0]} ({o['era'][0]}-{o['era'][1]}); last analogue generation~: "
                    f"{g['medium~'].split(' (')[0]}" + (f" ({'; '.join(map(str, g.get('for') or []))[:220]})" if g.get("for") else ""))
    if rd.get("conflict~"):
        bits.append(f"date check~: {rd['conflict~']}")
    return "; ".join(bits) or None


def chain_variants_line(out: Path) -> str | None:
    """The two rebuild chains: as this copy (restorations kept) and as the carrier~ (what a restorer took out put back)."""
    ch = _chain(out) or {}
    ac = ch.get("as_carrier~") or {}
    if not ac.get("available"):
        return None
    filled = ", ".join(ac.get("filled") or []) or "nothing"
    return (f"Two chains: `as this copy` (the measured sound, restoration included) and `as the carrier~` "
            f"({(ac.get('label') or '').split(' (')[0]}: the measured steps kept, and what a restorer takes out put back at "
            f"typical values for that carrier: {filled}). Run the second with `rea-audio chain apply out/{Path(out).name} "
            f"<your.wav> --as carrier`")


def _medium_lines(track: dict, out: Path) -> list[str]:
    """The `## How it was recorded` block of AUDIO.md's body: the reading and what a listener hears, in three lines."""
    from . import medium_words
    md = _medium(track)
    if not md:
        return []
    rd = md["reading"]
    heard = {x["key"]: x["value"] for x in medium_words.rows(md, track.get("kind"))}
    summary = str(rd.get("summary~") or "")
    if summary.startswith("weak reading (") and "): " in summary:   # the confidence word is already in the lead-in
        summary = summary.split("): ", 1)[1]
    L = ["", "## How it was recorded", "",
         f"**Medium~** ({rd.get('confidence')} reading" + (": little carrier evidence in the audio" if rd.get("confidence") == "weak" else "")
         + f"; inferred from the measurements below; it names what the audio is consistent with, not what it is): {_one_line(summary, 420)}.",
         f"Measured: band {heard.get('band')}; hiss {heard.get('floor')}; hum {heard.get('hum')}; crackle "
         f"{heard.get('clicks')}; channels {heard.get('stereo')}."]
    gl = generations_line(md)
    if gl:
        L.append(f"Generations: {_one_line(gl, 400)}.")
    sp = (md.get("speed~") or {})
    if sp.get("references"):
        L.append(f"Speed~: {_one_line(sp.get('summary~'), 300)}.")
    ch = _chain(out)
    if ch:
        on = [s["op"] for s in ch["steps"] if s.get("enabled", True)]
        L.append(f"To put this sound on another recording: `rea-audio chain apply out/{Path(out).name} <your.wav>` "
                 f"({len(on)} steps: {', '.join(on)}). Every descriptor and step: `{MEDIUM_MD}`.")
        cv = chain_variants_line(out)
        if cv:
            L.append(cv + ".")
    return L


def _medium_md(track: dict, out: Path) -> str:
    from . import medium_words
    md = _medium(track) or {}
    rd = md.get("reading") or {}
    kind = track.get("kind", "song")
    L = ["# The medium: how it was recorded and carried", "",
         "Every recording carries the sound of what captured and carried it: a horn and a disc, a microphone and a radio "
         "line, a tape, a lossy upload. That is a layer of the audio, like an instrument is. Below: what was measured "
         "(bare), what it is read as (`~`, inferred), and the chain that rebuilds it on another recording.", "",
         "## The reading~", "",
         f"**{_one_line(rd.get('summary~'), 500)}** (confidence: {rd.get('confidence')}"
         + (f"; carrier era~ {rd['era~'][0]}-{rd['era~'][1]}" if rd.get("era~") else "") + ").", "",
         "A reading, not a measurement: it names the carriers the audio is consistent with. A careful imitation reads the "
         "same as the real thing, and a clean transfer hides the carrier. Candidates, each with its evidence:", ""]
    for c in rd.get("candidates") or []:
        L.append(f"- **{c.get('medium~')}~** {_pct(c.get('share') or 0)} of the evidence, era {c['era'][0]}-{c['era'][1]}")
        for sign, key in (("+", "for"), ("-", "against"), ("o", "neutral")):
            L += [f"  - `{sign}` {_one_line(x, 260)}" for x in c.get(key) or []]
    gl = generations_line(md)
    if gl:
        L += ["", f"**Generations~**: {gl}. A copy of a copy carries every carrier it passed through; the first one is "
              "what the performance was recorded on, the last one is the newest analogue step before the file."]
    proc = rd.get("processing") or []
    if proc:
        L += ["", "Done after the carrier~: " + "; ".join(
            f"{p.get('what~')}~ ({_one_line(p.get('evidence') if isinstance(p.get('evidence'), str) else '; '.join(map(str, p.get('evidence') or [])), 200)})"
            for p in proc) + "."]
    dl = rd.get("delivery") or {}
    if dl.get("codec"):
        L += ["", f"Delivered as (measured): {dl['codec']}" + (f" {dl['bitrate_kbps']} kbps" if dl.get("bitrate_kbps") else "")
              + (", lossy" if dl.get("lossy") else "") + "."]
    L += ["", "## Measured", "", "| descriptor | value | what it is |", "|---|---|---|"]
    for x in medium_words.rows(md, kind):
        mark = "" if x["state"] == "measured" else f" *({x['state']})*"
        L.append(f"| {x['name']} | {_one_line(x['value'], 300)}{mark} | {_one_line(x['plain'], 240)} |")
    L += ["", "Levels are dBFS (0 = the loudest a file can hold). Every number, its method and its limits: "
          "`track.json` -> `medium` (format `medium/1`)."]
    ch = _chain(out)
    L += ["", "## The rebuild chain", ""]
    if ch:
        L += [f"`remake/chain.json` (format `{ch.get('format')}`): ordered steps that put this recording's carrier on a clean "
              "recording of your own. It rebuilds the carrier only (band, noise, hum, crackle, wobble, level), never the "
              "performance, and only from what was measured: a step with nothing measured behind it is left out.", ""]
        rows = medium_words.chain_rows(ch)
        for n, x in enumerate((x for x in rows if x["state"] != "left out"), 1):
            L.append(f"{n}. `{x['op']}` [{x['state']}] {x['what']}"
                     + (f" - from {_one_line(x['from'], 150)}" if x["from"] else "")
                     + (f" - {_one_line(x['note'], 220)}" if x["note"] and x["state"] == "off" else ""))
        left = [x for x in rows if x["state"] == "left out"]
        if left:
            L += ["", "Left out, because nothing was measured that would call for them:", ""]
            L += [f"- `{x['op']}` [left out] {x['what']}: {_one_line(x['note'], 220)}" for x in left]
        cv = chain_variants_line(out)
        if cv:
            ac = (ch.get("as_carrier~") or {})
            L += ["", f"**{cv}.** {ac.get('note') or ''}"]
            if (out / "listen" / "medium-carrier.mp3").is_file():
                L.append("Hear it: `listen/medium-carrier.mp3` is the same clean phrase through the as-carrier~ chain.")
        L += ["", f"Run it: `rea-audio chain apply out/{Path(out).name} <your-recording.wav>` (add `--verify` to measure the "
              "result against this recording, `--enable room` or `--enable tilt` to turn on a step that is off, `--skip <op>` to "
              "leave one out). `rea-audio chain show` prints the chain with its parameters."]
        if (out / "listen" / "medium-rebuilt.mp3").is_file():
            from .listen import medium_phrase_words
            L.append(f"Hear it: `listen/medium-clean.mp3` is {medium_phrase_words(track, out)}, "
                     "`listen/medium-rebuilt.mp3` the same phrase through this chain.")
    else:
        L.append("Not built for this breakdown.")
    return "\n".join(L)


def _medium_put(track: dict, out: Path, put, files: list, list_chain: bool = True) -> None:
    """Write audio/medium.md through a writer's `put` and list remake/chain.json in its map. Nothing when the
    medium was not measured."""
    from . import medium_words
    if not _medium(track):
        return
    ch = _chain(out)
    text = _sized({"part": "medium", "reading~": medium_words.card(track["medium"])["reading"],
                   "steps": sum(1 for s in (ch or {}).get("steps") or [] if s.get("enabled", True))}, _medium_md(track, out))
    put(MEDIUM_MD, text, "how it was recorded and carried: the reading~ (acoustic 78, radio line, tape, modern digital...) "
        "with evidence, every measured descriptor (band, hiss, hum, crackle, wobble, channels), and the rebuild chain - for "
        "'why does it sound old / grainy', 'make mine sound like this'")
    if ch and list_chain:
        rel = medium_words.CHAIN_FILE
        files.append((rel, tokens((out / rel).read_text(encoding="utf-8")),
                      "the medium chain (format chain/1): ordered steps with parameters - for `rea-audio chain apply`"))


def _medium_errors(root: Path, card: dict) -> list[str]:
    """medium.md and the card's `medium~` come together and name the same reading; a chain.json beside them is a
    chain/1 chain whose enabled steps match the count medium.md gives."""
    errs = []
    p = root / MEDIUM_MD
    mc = card.get("medium~")
    if mc is not None and not (isinstance(mc, dict) and mc.get("reading")):
        errs.append(f"{ENTRY}: medium~ needs a reading")
    if p.is_file() != (mc is not None):
        errs.append(f"{ENTRY}: medium~ on the card and {MEDIUM_MD} must both be there or both be absent")
    if not p.is_file():
        return errs
    fm, _ = read_file(p)
    if isinstance(mc, dict) and fm.get("reading~") != mc.get("reading"):
        errs.append(f"{MEDIUM_MD}: reading~ {fm.get('reading~')!r} differs from the card's {mc.get('reading')!r}")
    cj = root / "remake" / "chain.json"
    if cj.is_file():
        try:
            ch = json.loads(cj.read_text(encoding="utf-8"))
            steps = [s for s in ch["steps"] if isinstance(s, dict) and s.get("op")]
            ok = str(ch.get("format", "")).startswith("chain/") and len(steps) == len(ch["steps"])
        except (OSError, ValueError, KeyError, TypeError):
            ok, steps = False, []
        if not ok:
            errs.append("remake/chain.json: not a chain (format chain/1 with a list of steps)")
        elif isinstance(fm.get("steps"), int) and fm["steps"] != sum(1 for s in steps if s.get("enabled", True)):
            errs.append(f"{MEDIUM_MD}: says {fm['steps']} steps, remake/chain.json has "
                        f"{sum(1 for s in steps if s.get('enabled', True))} enabled")
    return errs


# ------------------------------------------------------------------ write ------------------------------------------

def write(track: dict, out: Path) -> dict:
    """Write AUDIO.md + audio/ into `out` (the breakdown's directory). Returns {"entry", "files"} (paths relative to out)."""
    out = Path(out)
    d = out / DIR
    if d.is_dir() and d.resolve().parent == out.resolve():
        shutil.rmtree(d)  # generated: a re-run with fewer sections must not leave stale section files
    if track.get("kind") == "sfx":
        return _write_sfx(track, out)
    if track.get("kind") == "speech":
        return _write_speech(track, out)
    written: list[str] = []
    files: list[tuple[str, int | None, str]] = []

    def put(rel: str, text: str, about: str | None, size: int | None = None) -> None:
        write_text(out / rel, text)
        written.append(rel)
        if about is not None:
            files.append((rel, tokens(text) if size is None else size, about))

    inv = _inventory(out)
    if inv and inv["instruments"]:
        put(f"{DIR}/instruments.md", _sized({"part": "instruments", "instruments": len(inv["instruments"])}, _instruments_md(track, out, inv)),
            "what the track is made of: one block per sound~ (hits, where, the evidence, the sample, the rebuilt patch in "
            "plain words + match, its files) - for 'how do I make that kick / screech, give me the kit' - read first")
    secs = _secs(track)
    lines = [form_line(track, n, s) for n, s in enumerate(secs, 1)]
    body = "\n".join(["# Form", ""] + _form_legend() + ["", f"```{FORM_BLOCK}"] + lines + ["```"])
    put(f"{DIR}/form.md", _sized({"part": "form", "sections": len(lines)}, body),
        "the song's layout: one line per section (time, bars, pattern, name~, chords~, energy, stems, transition)")
    topics = [
        ("harmony", _harmony_md(track), "key~, chord readers' agreement, progression per pattern, chords outside the key - for 'what chords'"),
        ("rhythm", _rhythm_md(track), "tempo, meter, tempo per section, swing/groove feel - for 'how fast / how it grooves'"),
        ("arrangement", _arrangement_md(track), "section x stem matrix, entrances and exits - for 'what plays when / why it hits'"),
        ("sound-design", _sound_md(track), "kick anatomy (attack, length, pitch sweep, tail note vs key~, distortion), "
                                           "kick on the beat, reverse bass, sidechain pump, lead synth class - all proxies "
                                           "- for 'how the sounds are made / why the kick hits'" if electronic(track) else
                                           "the lowest drum hit (attack, length, pitch), a tuned drum when one holds a note, "
                                           "the production evidence - all proxies - for 'how the sounds are made'"),
        ("mix", _mix_md(track), "loudness, peaks, stereo, frequency bands, per-bar loudness - for 'how it is mixed'"),
        ("remake", _remake_md(track, out), "how to rebuild it: the sounds, the LMMS project / DAW kit (FL Studio...), MIDI, "
                                           "Keys - step by step"),
    ]
    for stem, text, about in topics:
        put(f"{DIR}/{stem}.md", _sized({"part": stem}, text), about)
    _medium_put(track, out, put, files)
    sec_tok = []
    for n, (s, ln) in enumerate(zip(secs, lines), 1):
        text = _section_file(track, n, s, ln)
        put(f"{DIR}/sections/{n:02d}.md", text, None)
        sec_tok.append(tokens(text))
    if secs:
        files.append((f"{DIR}/sections/*.md", sum(sec_tok) // len(sec_tok),
                      "one per section: measured facts, chords~ with romans and reader agreement, stems - to check one section (tokens: average per file)"))
    st_tok = []
    for stem in _stems(track):
        text = _stem_file(track, stem)
        put(f"{DIR}/stems/{stem}.md", text, None)
        st_tok.append(tokens(text))
    if st_tok:
        files.append((f"{DIR}/stems/*.md", sum(st_tok) // len(st_tok),
                      f"one per separated part ({', '.join(_stems(track))}): presence, per-section and per-bar level, notes~ (tokens: average)"))
    put(f"{DIR}/{LAB}", _chords_lab(track), "every chord~: start end Harte label (MIREX .lab, no header) - for programs")
    put(f"{DIR}/beats.csv", _beats_csv(track), "every beat: time,bar,beat,downbeat - for programs")
    put(f"{DIR}/tempo.csv", _tempo_csv(track), "tempo per bar: bar,time,bpm - for programs")
    put(f"{DIR}/sections.csv", _sections_csv(track), "sections as a table - for programs")
    files += _remake_map(out)
    if (out / "track.json").is_file():
        files.append(("track.json", tokens((out / "track.json").read_text(encoding="utf-8")),
                      "all raw data (schema rea_audio.track.v1) - for programs; a model rarely needs it"))
    for rel, about in (("remake/", "MIDI and other remake files, see audio/remake.md"),
                       ("work/stems/", "individual parts as WAV - to hear one part alone"),
                       ("studio.html", "loop, solo, edit the drum grid and save a WAV offline"),
                       ("native/native.mmp", "edit the notes, oscillator shapes and mix in LMMS"),
                       ("native/native.mid", "piano roll notes and relative pitch bends from the native project"),
                       ("native/light.mmp", "the same synth project without master EQ automation"),
                       ("native/try-presets.mmp", "write new patterns with the native instruments"),
                       ("native/presets/", "dry instruments from the native project"),
                       ("native/mix.wav", "the actual native LMMS render, aligned to song time"),
                       ("standalone/Presets.zip", "portable synths fitted to the mixed sound, ready for a blank LMMS project"),
                       ("standalone/keyboard.mmp", "play all the patches with plain notes and no mixer automation"),
                       ("standalone/new-melody.mmp", "hear the Lead preset on a new tune at a different tempo"),
                       ("standalone/compare/", "old dry instrument, synthesized solo through the mixer, then the new preset"),
                       ("playable/playable.mmp", "piano roll notes with reusable resynthesized LMMS instruments"),
                       ("playable/try-presets.mmp", "compare the instruments on a two-bar phrase in LMMS"),
                       ("playable/playable.mid", "the same notes, timing and velocities for other DAWs"),
                       ("playable/presets/", "LMMS instruments, synthesized SoundFonts and single-cycle waves"),
                       ("rebuild/mix.wav", "full generated performance from oscillators and noise"),
                       ("rebuild/studio.html", "mixer containing only the generated parts"),
                       ("rebuild/score/score.json", "performance controls for rea-audio render, keep adjacent banks"),
                       ("rebuild/generated.mmp", "LMMS multitrack of generated audio, no MIDI"),
                       ("source-stems.html", "mixer with parts separated from the recording"),
                       ("report.html", "the human report with players"),):
        if (out / rel.rstrip("/")).exists():
            files.append((rel, None, about))
    tracks = {"chords": f"{DIR}/{LAB}", "beats": f"{DIR}/beats.csv", "tempo": f"{DIR}/tempo.csv", "sections": f"{DIR}/sections.csv"}
    for name in ("full", "melody", "bass", "chords", "drums", "drone"):
        if (out / "remake" / "midi" / f"{name}.mid").is_file():
            tracks["midi" if name == "full" else f"midi_{name}"] = f"remake/midi/{name}.mid"
    if inv is not None:
        tracks["instruments"] = INST_MANIFEST
    card = _card(track, out, tracks)
    intro = ""
    if track.get("analysis", {}).get("quick"):
        card["analysis"] = "quick"
        intro = ("> Quick music pass. Steady 4/4 is assumed. The three parts overlap. "
                 "Bass and lead notes follow strong spectral peaks and can include overtones.\n\n")
    write_text(out / ENTRY, _front(card, intro + _overview(track, out, files)))
    return {"entry": ENTRY, "files": written}


# ------------------------------------------------------------------ read + check ------------------------------------

def read_file(path: Path) -> tuple[dict, str]:
    """(front matter, body) of one file in a package."""
    text = Path(path).read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return {}, text
    fm, _, body = text[4:].partition("\n---\n")
    try:
        data = yaml.safe_load(fm)
    except yaml.YAMLError:
        return {}, body.strip()
    return (data if isinstance(data, dict) else {}), body.strip()


def block(body: str, name: str) -> list[str] | None:
    """Non-empty lines of the fenced block with info string `name`; None if there is none."""
    m = re.search(rf"^```{re.escape(name)}[ \t]*\n(.*?)^```", body, re.S | re.M)
    return None if m is None else [x for x in m.group(1).split("\n") if x.strip()]


def parse_form_line(line: str) -> dict | None:
    """`#05 49.52-59.62 | bars 39-46 | form~ chorus` -> {"section": 5, "start": 49.52, "end": 59.62, "bars": "39-46", ...}."""
    if not _RE_LINE.match(line.strip()):
        return None
    parts = line.strip().split(" | ")
    m = _RE_HEAD.match(parts[0])
    out: dict = {"section": int(m.group(1)), "start": float(m.group(2)), "end": float(m.group(3))}
    for p in parts[1:]:
        k, _, v = p.partition(" ")
        out[k] = v
    return out


def parse_event_line(line: str) -> dict | None:
    """`ev_003 0.551-0.952 | length 401ms | family C` -> {"id": "ev_003", "start": 0.551, "end": 0.952, "length": ...}."""
    m = _RE_EVENT.match(line.strip())
    if not m:
        return None
    out: dict = {"id": m.group(1), "start": float(m.group(2)), "end": float(m.group(3))}
    for p in line.strip().split(" | ")[1:]:
        k, _, v = p.partition(" ")
        out[k] = v
    return out


def parse_map_line(line: str) -> dict | None:
    m = _RE_MAP.match(line.strip())
    if not m:
        return None
    return {"path": m.group(1), "tokens": None if m.group(2) == "-" else int(m.group(2)), "about": m.group(3).strip()}


def read(root: Path) -> dict:
    """The package as data: {"card", "map", "form": [section dicts], "sections": {n: front matter},
    "events": [event dicts] (sfx only, else [])}."""
    root = Path(root)
    card, body = read_file(root / ENTRY)
    form = []
    if (root / DIR / "form.md").is_file():
        form = [x for x in map(parse_form_line, block(read_file(root / DIR / "form.md")[1], FORM_BLOCK) or []) if x]
    sections = {}
    for p in sorted((root / DIR / "sections").glob("*.md")):
        fm, _ = read_file(p)
        sections[fm.get("section")] = fm
    events = []
    if (root / DIR / "events.md").is_file():
        events = [x for x in map(parse_event_line, block(read_file(root / DIR / "events.md")[1], EVENTS_BLOCK) or []) if x]
    return {"card": card, "map": [x for x in map(parse_map_line, block(body, MAP_BLOCK) or []) if x],
            "form": form, "sections": sections, "events": events}


def _safe(p: str) -> bool:
    return not p.startswith("/") and ".." not in Path(p).parts and ":" not in p


def _card_errors(card: dict, body_tokens: int) -> list[str]:
    errs = []
    sfx = card.get("kind") == "sfx"
    req = CARD_REQUIRED + (CARD_REQUIRED_SONG if card.get("kind") == "song" else ())
    if sfx:
        req = tuple(k for k in req if k != "sections") + CARD_REQUIRED_SFX
    speech = card.get("kind") == "speech"
    if speech:
        req = tuple(k for k in req if k != "sections") + CARD_REQUIRED_SPEECH
    for k in req:
        if k not in card or card[k] in (None, ""):
            errs.append(f"{ENTRY}: card field {k} missing")
    if card.get(FORMAT) != VERSION:
        errs.append(f"{ENTRY}: {FORMAT} must be {VERSION}")
    if card.get("kind") not in ("song", "sfx", "speech"):
        errs.append(f"{ENTRY}: kind must be song, sfx or speech")
    if "name" in card and not _RE_NAME.match(str(card["name"])):
        errs.append(f"{ENTRY}: name must be lowercase letters, digits and single hyphens")
    src = card.get("source")
    if "source" in card and not (isinstance(src, dict) and src.get("file") and isinstance(src.get("duration"), (int, float))):
        errs.append(f"{ENTRY}: source needs file and a numeric duration")
    for k in ("sections", "open_questions") + (("bars",) if card.get("kind") == "song" else ()) + (CARD_REQUIRED_SFX if sfx else ()) + (CARD_REQUIRED_SPEECH if speech else ()):
        if k in card and not (isinstance(card[k], int) and card[k] >= 0):
            errs.append(f"{ENTRY}: {k} must be a whole number")
    c = card.get("confidence")
    if "confidence" in card and not (isinstance(c, (int, float)) and 0 <= c <= 1):
        errs.append(f"{ENTRY}: confidence must be between 0 and 1")
    tp = card.get("tempo")
    if card.get("kind") == "song" and isinstance(tp, dict):
        if tp.get("pulse") == "free":   # free time claims no tempo, no meter and no bars
            if tp.get("bpm") is not None or tp.get("meter") is not None or card.get("bars") not in (0, None):
                errs.append(f"{ENTRY}: a free-time song (tempo.pulse free) has no bpm, no meter and bars 0")
        elif not isinstance(tp.get("bpm"), (int, float)):
            errs.append(f"{ENTRY}: tempo.bpm must be a number")
    if "key~" in card and not (isinstance(card["key~"], dict) and card["key~"].get("name")):
        errs.append(f"{ENTRY}: key~ needs a name")
    if "tracks" in card and not isinstance(card["tracks"], dict):
        errs.append(f"{ENTRY}: tracks must be a mapping")
    if body_tokens > CARD_MAX_TOKENS:
        errs.append(f"{ENTRY}: card is {body_tokens} tokens, over {CARD_MAX_TOKENS}")
    return errs


def _map_errors(root: Path, body: str) -> list[str]:
    lines = block(body, MAP_BLOCK)
    if lines is None:
        return [f"{ENTRY}: no ```{MAP_BLOCK} block"]
    errs, listed = [], set()
    for ln in lines:
        e = parse_map_line(ln)
        if e is None:
            errs.append(f"{ENTRY}: not a map line: {ln[:80]}")
            continue
        p = e["path"]
        if not _safe(p):
            errs.append(f"{ENTRY}: map path {p} is not relative to the package")
        elif any(c in p for c in "*?["):
            hits = [q for q in root.glob(p) if q.is_file()]
            if not hits:
                errs.append(f"{ENTRY}: map pattern {p} matches nothing")
            listed |= {q.resolve() for q in hits}
        elif not (root / p).exists() or (p.endswith("/") and not (root / p).is_dir()):
            errs.append(f"{ENTRY}: map lists {p}, which does not exist")
        else:
            listed.add((root / p).resolve())
    for q in sorted((root / DIR).rglob("*")):
        if q.is_file() and q.resolve() not in listed:
            errs.append(f"{ENTRY}: map does not list {q.relative_to(root).as_posix()}")
    return errs


def _remake_errors(root: Path, body: str) -> list[str]:
    """What the map lists under remake/instruments/, remake/kit/ and *.mmp is whole: the manifest parses and its count,
    samples and patches are on disk, kit.sfz points at real samples, audio/instruments.md has one block per instrument
    in the manifest's order, the kit README's file list exists, and an LMMS project is an <lmms-project> with a song."""
    listed = [e["path"] for e in map(parse_map_line, block(body, MAP_BLOCK) or []) if e]
    errs = []
    im = root / DIR / "instruments.md"
    if any(p.startswith(INST_DIR) for p in listed) or im.is_file():
        man = root / INST_MANIFEST
        try:
            inv = json.loads(man.read_text(encoding="utf-8"))
            insts = inv["instruments"]
            assert isinstance(insts, list) and all(isinstance(i, dict) for i in insts)
        except (OSError, ValueError, KeyError, TypeError, AssertionError):
            return [f"{INST_MANIFEST}: missing or not an instrument manifest"]
        if inv.get("n") != len(insts):
            errs.append(f"{INST_MANIFEST}: says n={inv.get('n')}, lists {len(insts)} instruments")
        for i in insts:
            smp = i.get("sample") or {}
            need = ("sample",) if (i.get("recreation") or {}).get("skipped") else ("sample", "patch")
            for k in need:
                p = smp.get(k)
                if not (isinstance(p, str) and _safe(p) and (root / p).is_file()):
                    errs.append(f"{INST_MANIFEST}: {i.get('id')} {k} {p} does not exist")
        sfz = root / INST_SFZ
        if sfz.is_file():
            for ln, s in ((n, m.group(1)) for n, line in enumerate(sfz.read_text(encoding="utf-8").splitlines(), 1)
                          if not line.lstrip().startswith("//") for m in [_RE_SFZ_SAMPLE.search(line)] if m):
                if not (_safe(s) and (sfz.parent / s).is_file()):
                    errs.append(f"{INST_SFZ}: line {ln} plays {s}, which does not exist")
        elif INST_SFZ in listed:
            errs.append(f"{INST_SFZ} missing")
        if im.is_file():
            fm, ib = read_file(im)
            ids = _RE_INST_HEAD.findall(ib)
            if ids != [i.get("id") for i in insts]:
                errs.append(f"{DIR}/instruments.md: blocks {', '.join(ids) or 'none'} differ from {INST_MANIFEST}")
            if isinstance(fm.get("instruments"), int) and fm["instruments"] != len(ids):
                errs.append(f"{DIR}/instruments.md: says {fm['instruments']} instruments, has {len(ids)} blocks")
    if any(p.startswith(KIT_DIR) for p in listed):
        rd = root / KIT_DIR / "README.txt"
        if not rd.is_file():
            errs.append(f"{KIT_DIR}/README.txt missing")
        else:
            lines = rd.read_text(encoding="utf-8").splitlines()
            at = next((n for n, x in enumerate(lines) if x.strip() == "Files:"), None)
            names = []
            for x in lines[at + 1:] if at is not None else []:
                if not x.startswith("  ") or not x.strip():
                    break
                names.append(x.strip())
            if at is None or not names:
                errs.append(f"{KIT_DIR}/README.txt: no `Files:` list")
            errs += [f"{KIT_DIR}/README.txt lists {n}, which is not in {KIT_DIR}/" for n in names if not (root / KIT_DIR / n).is_file()]
    for p in listed:
        if p.lower().endswith(".mmp") and _safe(p) and (root / p).is_file():
            try:
                x = ET.parse(root / p).getroot()
                ok = x.tag == "lmms-project" and x.find("song/trackcontainer") is not None
            except ET.ParseError:
                ok = False
            if not ok:
                errs.append(f"{p}: not an LMMS project (<lmms-project> with a song track container)")
    return errs


def _mix_errors(root: Path) -> list[str]:
    """mix.check on track.json's mix block: LUFS-I, LUFS-S and the true peak must come from one meter and agree."""
    try:
        t = json.loads((root / "track.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    m = t.get("mix") if isinstance(t, dict) else None
    if not isinstance(m, dict) or "meter" not in m:
        return []   # a mix block from before the one-meter measure: nothing to cross-check
    from . import mix
    return [f"track.json mix: {e}" for e in mix.check(m)]


OUTPUTS_MANIFEST = "work/outputs.json"   # = cli.MANIFEST
OUTPUT_GLOBS = ("listen/*.mp3", "remake/midi/*.mid", "remake/midi/instruments/*.mid", "remake/keys/*.mid",
                "remake/prompts.md", "remake/delivery.md", "*.RPP")


def _manifest_errors(root: Path) -> list[str]:
    """Stale outputs: every file in the places `rea-audio outputs` owns (listen/, remake/midi/, the Keys file, the prompt
    plan, the delivery script, the .RPP) must be listed in work/outputs.json, the record of the last run, and every
    file it lists must exist. A file left from an earlier run is what AUDIO.md or the page would publish as current.
    Packages without the record (written before it existed, or by a test) are not checked here."""
    try:
        man = json.loads((root / OUTPUTS_MANIFEST).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(man, dict) or man.get("format") != "outputs/1":
        return []
    listed = {f for fs in (man.get("files") or {}).values() for f in fs if isinstance(f, str)}
    errs = [f"{OUTPUTS_MANIFEST} lists {f}, which does not exist" for f in sorted(listed) if not (root / f).is_file()]
    for pat in OUTPUT_GLOBS:
        for q in sorted(root.glob(pat)):
            rel = q.relative_to(root).as_posix()
            if rel in listed or not q.is_file():
                continue
            if q.suffix == ".RPP" and man.get("rpp_sha256"):
                import hashlib
                if hashlib.sha256(q.read_bytes()).hexdigest() != man["rpp_sha256"]:
                    continue   # saved over in REAPER since rea-audio wrote it: the person's project, not a stale output
            errs.append(f"{rel}: stale, not written by the last `rea-audio outputs` run ({OUTPUTS_MANIFEST} does not list it)")
    return errs


def _part_errors(root: Path) -> list[str]:
    """Every .md part has front matter with audiomd: 1, a part name and a token count that matches its body."""
    errs = []
    for p in sorted((root / DIR).rglob("*.md")):
        rel = p.relative_to(root).as_posix()
        fm, body = read_file(p)
        if not fm:
            errs.append(f"{rel}: no front matter")
            continue
        if fm.get(FORMAT) != VERSION:
            errs.append(f"{rel}: {FORMAT} must be {VERSION}")
        if not fm.get("part"):
            errs.append(f"{rel}: no part name")
        n = fm.get("tokens")
        if not isinstance(n, int):
            errs.append(f"{rel}: no token count")
        elif abs(n - tokens(body)) > max(5, 0.1 * n):
            errs.append(f"{rel}: says {n} tokens, body has about {tokens(body)}")
    return errs


def _read_csv(path: Path) -> tuple[str, list[list[str]]]:
    text = path.read_text(encoding="utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    return (",".join(rows[0]) if rows else ""), rows[1:]


def _sidecar_errors(root: Path, duration: float | None, tol: float, form: list[dict]) -> list[str]:
    errs = []
    end = (duration if isinstance(duration, (int, float)) else float("inf")) + tol
    lab = root / DIR / LAB
    if not lab.is_file():
        errs.append(f"{DIR}/{LAB} missing")
    else:
        for i, ln in enumerate(lab.read_text(encoding="utf-8").splitlines(), 1):
            if not ln.strip() or ln.startswith("#"):
                continue
            f = ln.split("\t") if "\t" in ln else ln.split(None, 2)
            try:
                a, b = float(f[0]), float(f[1])
                ok = len(f) == 3 and f[2].strip()
            except (ValueError, IndexError):
                ok = False
            if not ok:
                errs.append(f"{DIR}/{LAB}: line {i} is not `start end label`")
            elif not (-tol <= a < b <= end):
                errs.append(f"{DIR}/{LAB}: line {i} ({a}-{b}) is outside the song or ends before it starts")
    for name, header in SIDECAR_HEADERS.items():
        p = root / DIR / name
        rel = f"{DIR}/{name}"
        if not p.is_file():
            errs.append(f"{rel} missing")
            continue
        got, rows = _read_csv(p)
        if got != header:
            errs.append(f"{rel}: header is `{got[:60]}`, expected `{header}`")
            continue
        try:
            if name == "beats.csv":
                ts = [float(r[0]) for r in rows]
                if any(not -tol <= t <= end for t in ts) or any(b <= a for a, b in zip(ts, ts[1:])):
                    errs.append(f"{rel}: beat times must rise and lie inside the song")
                if any(r[3] not in ("0", "1") for r in rows):
                    errs.append(f"{rel}: downbeat must be 0 or 1")
            elif name == "tempo.csv":
                ts = [float(r[1]) for r in rows]
                if any(float(r[2]) <= 0 for r in rows) or any(b <= a for a, b in zip(ts, ts[1:])):
                    errs.append(f"{rel}: times must rise and bpm must be positive")
            elif name == "sections.csv":
                if len(rows) != len(form):
                    errs.append(f"{rel}: {len(rows)} rows, {DIR}/form.md has {len(form)} lines")
                for r, x in zip(rows, form):
                    if abs(float(r[2]) - x["start"]) > tol or abs(float(r[3]) - x["end"]) > tol:
                        errs.append(f"{rel}: section {r[0]} times differ from {DIR}/form.md")
        except (ValueError, IndexError):
            errs.append(f"{rel}: a row does not parse")
    return errs


def _sfx_errors(root: Path, card: dict, duration, tol: float) -> list[str]:
    """An sfx package: the events spine matches the card, every event lies in the clip, families agree across
    events.md / families.md / the card, and each per-event file is a family representative with its line's time."""
    ep = root / DIR / "events.md"
    rel = f"{DIR}/events.md"
    if not ep.is_file():
        return [f"{rel} missing"]
    fm, body = read_file(ep)
    lines = block(body, EVENTS_BLOCK)
    if lines is None:
        return [f"{rel}: no ```{EVENTS_BLOCK} block"]
    errs, rows = [], []
    for ln in lines:
        x = parse_event_line(ln)
        if x is None:
            errs.append(f"{rel}: not an event line: {ln[:80]}")
        else:
            rows.append(x)
    for n, where in ((card.get("events"), ENTRY), (fm.get("events"), rel)):
        if isinstance(n, int) and n != len(rows):
            errs.append(f"{where}: says {n} events, {rel} has {len(rows)} lines")
    end = (duration if isinstance(duration, (int, float)) else float("inf")) + tol
    seen, prev = set(), None
    for x in rows:
        tag = f"{rel}: {x['id']}"
        if x["id"] in seen:
            errs.append(f"{tag} appears twice")
        seen.add(x["id"])
        if x["end"] <= x["start"]:
            errs.append(f"{tag} ends before it starts")
        if not (-tol <= x["start"] and x["end"] <= end):
            errs.append(f"{tag} ({x['start']}-{x['end']}) is outside the clip")
        if prev is not None and x["start"] < prev:
            errs.append(f"{tag} is out of time order")
        prev = x["start"]
        if not x.get("family"):
            errs.append(f"{tag} has no family")
    fams = Counter(x.get("family") for x in rows if x.get("family"))
    if isinstance(card.get("families"), int) and card["families"] != len(fams):
        errs.append(f"{ENTRY}: says {card['families']} families, {rel} has {len(fams)}")
    fp = root / DIR / "families.md"
    if not fp.is_file():
        errs.append(f"{DIR}/families.md missing")
    else:
        ffm, fbody = read_file(fp)
        heads = {m.group(1): int(m.group(2)) for m in _RE_FAMILY_HEAD.finditer(fbody)}
        if isinstance(ffm.get("families"), int) and ffm["families"] != len(heads):
            errs.append(f"{DIR}/families.md: says {ffm['families']} families, has {len(heads)} blocks")
        if heads != dict(fams):
            errs.append(f"{DIR}/families.md: family blocks and counts differ from {rel}")
    # per-event files: exactly the events whose line points at one, each with the same id and time
    pointed = {}
    for x in rows:
        p = x.get("detail")
        if p is None:
            continue
        if not (_safe(p) and (root / p).is_file()):
            errs.append(f"{rel}: {x['id']} points at {p}, which does not exist")
        else:
            pointed[(root / p).resolve()] = x
    reps = Counter(x.get("family") for x in pointed.values())
    for f in fams:
        if reps[f] != 1:
            errs.append(f"{rel}: family {f} has {reps[f]} representative files, expected 1")
    for q in sorted((root / DIR / "events").glob("*.md")):
        qrel = f"{DIR}/events/{q.name}"
        x = pointed.get(q.resolve())
        if x is None:
            errs.append(f"{qrel}: no line in {rel} points at it")
            continue
        qfm, _ = read_file(q)
        t = qfm.get("time")
        if qfm.get("id") != x["id"] or qfm.get("family") != x.get("family") \
                or not (isinstance(t, list) and len(t) == 2 and all(isinstance(v, (int, float)) for v in t)) \
                or abs(t[0] - x["start"]) > 0.01 or abs(t[1] - x["end"]) > 0.01:
            errs.append(f"{qrel}: id, family or time differs from {rel}")
    return errs


def check(root: Path) -> list[str]:
    """Every rule of the AUDIO.md format that `root` breaks; an empty list means it conforms (docs/audiomd.md)."""
    root = Path(root)
    entry = root / ENTRY
    if not entry.is_file():
        return [f"{ENTRY} missing"]
    text = entry.read_text(encoding="utf-8")
    card, body = read_file(entry)
    if not card:
        return [f"{ENTRY}: no front matter"]
    card_tokens = tokens(text[4:].partition("\n---\n")[0])
    errs = _card_errors(card, card_tokens) + _map_errors(root, body) + _part_errors(root) + _remake_errors(root, body)
    errs += _medium_errors(root, card) + _manifest_errors(root) + _mix_errors(root)
    for k, p in (card.get("tracks") or {}).items() if isinstance(card.get("tracks"), dict) else []:
        if not (isinstance(p, str) and _safe(p) and (root / p).is_file()):
            errs.append(f"{ENTRY}: tracks.{k} {p} does not exist")
    tol = _tol_from_bpm((card.get("tempo") or {}).get("bpm") if isinstance(card.get("tempo"), dict) else None)
    duration = (card.get("source") or {}).get("duration") if isinstance(card.get("source"), dict) else None
    if card.get("kind") == "sfx":
        return errs + _sfx_errors(root, card, duration, tol)
    if card.get("kind") == "speech":
        return errs + _speech_errors(root, card, duration, tol)
    fp = root / DIR / "form.md"
    if not fp.is_file():
        return errs + [f"{DIR}/form.md missing"]
    fm_form, fbody = read_file(fp)
    lines = block(fbody, FORM_BLOCK)
    if lines is None:
        return errs + [f"{DIR}/form.md: no ```{FORM_BLOCK} block"]
    rows = []
    for ln in lines:
        x = parse_form_line(ln)
        if x is None:
            errs.append(f"{DIR}/form.md: not a form line: {ln[:80]}")
        else:
            rows.append(x)
    for n, where in ((card.get("sections"), ENTRY), (fm_form.get("sections"), f"{DIR}/form.md")):
        if isinstance(n, int) and n != len(rows):
            errs.append(f"{where}: says {n} sections, {DIR}/form.md has {len(rows)} lines")
    # sections tile [0, duration]: no gaps, no overlaps, in order
    for i, x in enumerate(rows):
        tag = f"{DIR}/form.md: #{x['section']:02d}"
        if x["section"] != i + 1:
            errs.append(f"{tag} is out of order (expected #{i + 1:02d})")
        if x["end"] <= x["start"]:
            errs.append(f"{tag} ends before it starts")
        prev_end = rows[i - 1]["end"] if i else 0.0
        if abs(x["start"] - prev_end) > tol:
            what = "gap" if x["start"] > prev_end else "overlap"
            errs.append(f"{tag}: {what} of {abs(x['start'] - prev_end):.2f} s before it" + ("" if i else " (the song starts at 0)"))
    # sections tile [0, the end of the sound]: trailing silence (card source.audible) is not a section
    aud = (card.get("source") or {}).get("audible") if isinstance(card.get("source"), dict) else None
    song_end = aud[1] if isinstance(aud, list) and len(aud) == 2 and isinstance(aud[1], (int, float)) else duration
    if rows and isinstance(song_end, (int, float)) and abs(rows[-1]["end"] - song_end) > tol:
        errs.append(f"{DIR}/form.md: last section ends at {rows[-1]['end']}, the sound at {song_end}")
    # each section file matches its line
    numbers = set()
    for x in rows:
        n = x["section"]
        numbers.add(n)
        sp = root / DIR / "sections" / f"{n:02d}.md"
        rel = f"{DIR}/sections/{sp.name}"
        if not sp.is_file():
            errs.append(f"{rel} missing")
            continue
        fm, _ = read_file(sp)
        t = fm.get("time")
        if fm.get("section") != n or not (isinstance(t, list) and len(t) == 2 and all(isinstance(v, (int, float)) for v in t)) \
                or abs(t[0] - x["start"]) > tol or abs(t[1] - x["end"]) > tol:
            errs.append(f"{rel}: section number or time differs from {DIR}/form.md")
        b = fm.get("bars")
        if isinstance(b, list) and len(b) == 2 and x.get("bars") and x["bars"] != f"{b[0]}-{b[1]}":
            errs.append(f"{rel}: bars {b[0]}-{b[1]}, {DIR}/form.md says {x['bars']}")
    for q in sorted((root / DIR / "sections").glob("*.md")):
        if not (q.stem.isdigit() and int(q.stem) in numbers):
            errs.append(f"{DIR}/sections/{q.name}: no form line for this section")
    errs += _sidecar_errors(root, duration, tol, rows)
    return errs
