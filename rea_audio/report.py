"""report.html: one self-contained page that explains how a track was made, for a non-musician.

Order: dissect the track as what it is, instruments first, theory last.
  head (a verdict naming what the track IS: tempo, a style word only when its tests pass, its
  instruments, its drops or choruses; confidence; open questions) -> what it's made of (every
  instrument from rea_audio.instruments: in the song / sample / synth rebuild, how it is built, when
  it plays, files) -> layers over time (instruments x parts, the main map) -> how it is put together
  (parts in the music's own terms: a drop track's builds and breakdowns are read from what plays) ->
  stems -> sound design + mix numbers -> rhythm -> notes and chords (folded away when the track is
  drop-led or mostly non-tonal) -> remake files -> words used -> machine data.
A sound effect (kind "sfx") gets its own page instead: head -> what it's made of -> hear it (original
  + BandIt split) -> event timeline -> family by family (original vs recipe A/B, anatomy) -> mix ->
  remake -> words.
A speech or broadcast (kind "speech") gets its own page too: head -> hear it (original, voice, crowd,
  music bed, only the pauses) -> what sounds when (voice / music / crowd lanes + pitch) -> the delivery
  (rate, pauses, phrases, pitch, contour, emphasis, change over time) -> the room (crowd events, call
  and response) -> the script (the delivery script) -> mix -> remake -> words. Never a voice clone.

Honesty rules: measured values are bare; inferred values carry "~" and their confidence; a reading
with one source and no check is "unconfirmed". Chord match scores are cosine similarities and are
never shown as probabilities. Every jargon word links to its entry in
skills/rea-audio/references/explain.yaml, and the page carries those entries in "Words used here".

No JavaScript, no external fonts or files: inline CSS + SVG, relative links to files that exist.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path

import yaml

from . import audiomd as A, config
from .util import read_json, write_text

EXPLAIN_PATH = config.ROOT / "skills" / "rea-audio" / "references" / "explain.yaml"
if not EXPLAIN_PATH.exists():
    EXPLAIN_PATH = Path(__file__).with_name("guide") / "references" / "explain.yaml"

# Jargon as printed in the report -> explain.yaml key. Lowercase tokens match case-insensitively
# (with an optional plural s); tokens with capitals or symbols match exactly. Any token found in the
# page body pulls its entry into "Words used here"; tests/test_report.py checks every key exists.
JARGON: dict[str, str] = {
    "major key": "major_key", "minor key": "minor_key", "relative key": "relative_key_ambiguity",
    "tuning offset": "tuning_offset", "cents": "tuning_offset",
    "chord": "chord", "chord progression": "chord_progression", "loop": "chord_loop",
    "roman numeral": "roman_numerals", "I-V-vi-IV": "I_V_vi_IV", "ii-V-I": "ii_V_I",
    "borrowed chord": "borrowed_chord", "bVII": "flat_VII", "flat-seven": "flat_VII",
    "secondary dominant": "secondary_dominant", "diminished": "diminished_passing",
    "seventh chord": "seventh_chord", "suspended": "sus_chord", "slash chord": "slash_chord",
    "reader agreement": "chord_reader_agreement", "match score": "cosine_score",
    "tonality check": "tonality_gate",
    "BPM": "tempo_bpm", "tempo": "tempo_bpm", "tempo map": "tempo_map", "half time": "half_double_time",
    "double time": "half_double_time", "bar": "bar_and_beat", "beat": "bar_and_beat",
    "downbeat": "bar_and_beat", "4/4": "meter_4_4", "meter": "meter_4_4", "pickup": "pickup",
    "swing": "swing", "groove": "groove_ms", "four on the floor": "four_on_the_floor",
    "backbeat": "backbeat",
    "intro": "intro", "verse": "verse", "pre-chorus": "pre_chorus", "chorus": "chorus",
    "bridge": "bridge", "interlude": "interlude", "instrumental": "instrumental", "solo": "solo",
    "outro": "outro", "build": "build", "drop": "drop", "lift": "lift", "breakdown": "breakdown",
    "dip": "dip", "pattern": "pattern_letters", "energy": "energy_curve",
    "stem": "stems", "MIDI": "midi",
    "LUFS": "lufs", "true peak": "true_peak", "dBTP": "true_peak", "LRA": "lra", "LU": "lra",
    "crest factor": "crest_factor", "stereo width": "stereo_width", "correlation": "stereo_width",
    "mono bass": "mono_bass", "spectral balance": "spectral_balance", "lossy": "lossy_cutoff",
    "dB": "decibels", "Hz": "hertz", "kHz": "hertz",
    "~": "unconfirmed", "inferred": "unconfirmed", "unconfirmed": "unconfirmed", "measured": "measured",
    "proxy": "measured_proxy", "pitch sweep": "kick_pitch_sweep", "tail note": "kick_tail_note",
    "distortion": "drive", "distorted": "drive", "drive": "drive", "reverse bass": "reverse_bass",
    "sidechain": "sidechain_pump", "pumping": "sidechain_pump", "supersaw": "supersaw", "saw wave": "saw_wave",
    "square wave": "square_wave", "sine wave": "sine_wave", "semitone": "semitone", "harmonic": "harmonics",
    "energy split": "energy_split", "key readers": "key_reader_disagreement",
    # sound effects (kind "sfx"); none of these words appear on a song page
    "attack": "attack", "decay": "decay", "transient": "transient", "brightness": "spectral_centroid",
    "noisy": "noisy_vs_tonal", "room tail": "rt60", "reverb": "rt60", "layered": "layered_sound",
    # "recipe" alone is not a token: an instrument card says "plain-knob recipe" on a song page, which is a patch,
    # not the sound-effect finding. Sound-effect pages link the word themselves (ctx.term("recipe_match", ...))
    "recipe match": "recipe_match", "synthesis recipe": "recipe_match", "family": "event_family", "BandIt": "bandit_split",
    # instruments (what the track is made of)
    "hardstyle": "hardstyle", "kick": "drum_kit", "snare": "drum_kit", "clap": "drum_kit", "hat": "drum_kit",
    "sample": "instrument_sample", "patch": "synth_patch", "rebuild match": "rebuild_match", "SFZ": "sfz_kit",
    "low-pass": "low_pass", "unison": "unison_detune", "detune": "unison_detune", "detuned": "unison_detune",
    "envelope": "envelope", "glide": "glide", "lead": "lead_synth", "screech": "screech", "riser": "riser",
    "sub bass": "sub_bass", "pitched kick tail": "kick_tail_note",
    # the layers added in the expert round (time and form, pitch, the room, production, speech)
    "accent grouping": "accent_grouping", "tempo change": "tempo_change", "drone": "drone", "pitch set": "pitch_set",
    "off speed": "speed_flag", "voice range": "voice_range", "tuned drum": "tuned_drum", "parts of a tune": "tune_parts",
    "audience": "audience", "silence": "trailing_silence", "production": "production_character",
    "LUFS-S": "short_term_loudness", "PLR": "plr_psr", "PSR": "plr_psr", "overshoot": "codec_overshoot",
    "generations": "carrier_generations", "speaker segments": "speaker_segments", "captions": "captions",
    "melody letters": "melody_letters",
}

TAGS = ("composition", "production", "performance")
LABEL_KEY = {"intro": "intro", "verse": "verse", "pre-chorus": "pre_chorus", "prechorus": "pre_chorus",
             "chorus": "chorus", "bridge": "bridge", "interlude": "interlude", "inst": "instrumental",
             "instrumental": "instrumental", "solo": "solo", "outro": "outro", "build": "build",
             "drop": "drop", "breakdown": "breakdown"}
LABEL_WORD = {"pre-chorus": "Pre-chorus", "inst": "Instrumental"}
SHORT = {"intro": "In", "verse": "V", "pre-chorus": "Pre", "chorus": "C", "bridge": "Br",
         "interlude": "Int", "outro": "Out", "inst": "Inst", "solo": "Solo", "drop": "Drop", "breakdown": "Bd",
         "build": "Bld"}
SYNTH_KEY = (("supersaw", "supersaw"), ("saw", "saw_wave"), ("square", "square_wave"), ("sine", "sine_wave"))
PASS_METRIC = {"chord_full": ("chords both readers agree on", True), "chord_consensus": ("chords set by consensus", False),
               "bass_on_root": ("bass notes on the chord root", True), "flags": ("open questions", False)}
STEM_WORDS = {"vocals": "vocals", "drums": "drums", "bass": "bass", "guitar": "guitar", "piano": "piano",
              "other": "other sounds (synths, pads, effects)"}
STEM_ORDER = ("vocals", "drums", "bass", "guitar", "piano", "other")
PATTERN_COLORS = ["#FF5D1F", "#E9A93A", "#B9432B", "#8FA67E", "#D8C4A0", "#A9739F", "#6F93AE", "#E3788A",
                  "#C9B458", "#7E8C8A"]
ROMAN_RE = re.compile(r"^([b#]?)(VII|VI|IV|V|III|II|I|vii|vi|iv|v|iii|ii|i)")
DIATONIC_MAJOR = [(0, "I", "maj"), (2, "ii", "min"), (4, "iii", "min"), (5, "IV", "maj"), (7, "V", "maj"),
                  (9, "vi", "min"), (11, "vii°", "dim")]
DIATONIC_MINOR = [(0, "i", "min"), (2, "ii°", "dim"), (3, "III", "maj"), (5, "iv", "min"), (7, "v", "min"),
                  (8, "VI", "maj"), (10, "VII", "maj")]
SECONDARY_TARGET = {"II": "V", "III": "vi", "VI": "ii", "VII": "iii"}  # major chord on X points at Y (major key)


def load_explain(path: Path = EXPLAIN_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


# --------------------------------------------------------------------------- small helpers

def esc(x) -> str:
    return html.escape(str(x), quote=True)


def mmss(t: float) -> str:
    t = max(0.0, float(t))
    return f"{int(t // 60)}:{int(t % 60):02d}"


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def signed(x: float, n: int = 1) -> str:
    return f"{x:+.{n}f}"


def core_roman(roman: str) -> str:
    m = ROMAN_RE.match(roman or "")
    return (m.group(1) + m.group(2)) if m else (roman or "")


def collapse(seq: list) -> list:
    out = []
    for x in seq:
        if not out or out[-1] != x:
            out.append(x)
    return out


def find_loop(seq: list) -> tuple[list, float] | None:
    """Shortest period p (2..8) that repeats at least twice, matching itself one period later through
    >= 60% of the sequence (sections often start or end off the loop)."""
    n = len(seq)
    for p in range(2, min(8, n // 2) + 1):
        same = [seq[i] == seq[i + p] for i in range(n - p)]
        if sum(same) >= max(p, 0.6 * (n - p)):
            k = next((i for i, ok in enumerate(same) if ok), 0)
            return seq[k:k + p], n / p
    return None


def loop_tail(seq: list, lp: list) -> list:
    """What plays after the loop stops: walk the sequence against the loop and return the rest after
    the first two misses in a row (sections often end on a different turnaround)."""
    if not lp or lp[0] not in seq:
        return []
    k, p, miss = seq.index(lp[0]), len(lp), 0
    for i in range(k, len(seq)):
        miss = miss + 1 if seq[i] != lp[(i - k) % p] else 0
        if miss == 2:
            return seq[i - 1:]
    return []


def _jargon_re(tok: str) -> re.Pattern:
    body = re.escape(tok)
    if tok.islower() and tok.replace(" ", "").replace("-", "").isalpha():
        return re.compile(r"(?<![\w-])" + body + r"s?(?![\w-])", re.I)
    lead = r"(?<![\w])" if tok[0].isalnum() else ""
    tail = r"(?![\w])" if tok[-1].isalnum() else ""
    return re.compile(lead + body + tail)


_JRE = {tok: _jargon_re(tok) for tok in JARGON}


def visible_text(fragment: str) -> str:
    fragment = re.sub(r"<(style|title)[^>]*>.*?</\1>", " ", fragment, flags=re.S | re.I)
    return html.unescape(re.sub(r"<[^>]+>", " ", fragment))


def jargon_hits(text: str) -> dict[str, str]:
    """{token: explain key} for every jargon token that appears in `text` (plain text, not HTML)."""
    return {tok: key for tok, key in JARGON.items() if _JRE[tok].search(text)}


class Ctx:
    """Per-render state: the glossary entries used, and term links."""

    def __init__(self, explain: dict):
        self.ex = explain
        self.used: list[str] = []
        self.inst: dict = {"insts": [], "dropped": []}  # set by render_html from the instrument lab

    def entry(self, key: str) -> dict:
        if key not in self.ex:
            raise KeyError(f"explain.yaml has no entry {key!r}")
        if key not in self.used:
            self.used.append(key)
        return self.ex[key]

    def term(self, key: str, text: str | None = None) -> str:
        e = self.entry(key)
        return f'<a class="t" href="#g-{esc(key)}">{esc(text or e["title"])}</a>'


# --------------------------------------------------------------------------- reading the track

def title_of(track: dict, out: Path) -> str:
    t = (track.get("source") or {}).get("title") or ""
    if not t or t.lower() in ("source", "master", "audio", "track", "input"):
        t = out.name.replace("-", " ").replace("_", " ").title()
    return t


def label_word(label: str | None) -> str:
    if not label:
        return "Section"
    return LABEL_WORD.get(label, label.replace("-", " ").capitalize())


def section_chords(track: dict, s: dict) -> list[dict]:
    return [c for c in track["harmony"]["chords"] if s["start"] - 0.05 <= c["t0"] < s["end"]]


def chord_status(c: dict) -> str:
    by = c.get("by") or ""
    if by in ("user", "human"):
        return "you"
    if by in ("agent", "consensus"):
        return by
    if c.get("agree") is None:
        return "one"  # one chord reader only: nothing to agree or disagree with
    return {"full": "agree", "root": "root"}.get(c.get("agree"), "no")


def chord_kinds(c: dict, key: dict) -> list[str]:
    """explain.yaml keys that describe what this chord is doing in the key."""
    kinds = []
    rc, q = core_roman(c.get("roman", "")), c.get("quality", "")
    major = key.get("mode") == "major"
    if q.startswith(("dim", "hdim")):
        kinds.append("diminished_passing")
    elif major and rc == "bVII":
        kinds.append("flat_VII")
    elif major and rc in ("iv", "bVI", "bIII", "v"):
        kinds.append("borrowed_chord")
    elif major and (rc in SECONDARY_TARGET and q in ("maj", "7")):
        kinds.append("secondary_dominant")
    if c.get("bass_pc") is not None and c.get("bass_pc") != c.get("root_pc"):
        kinds.append("slash_chord")
    if q.startswith("sus"):
        kinds.append("sus_chord")
    return kinds


def drum_positions(track: dict) -> dict:
    """Where the sketch drum hits land in the bar: {voice: {pos: count}}, plus kick-on-beat share."""
    import numpy as np
    rh = track["rhythm"]
    beats = np.asarray(rh.get("beats") or [], dtype=float)
    dbs = np.asarray(rh.get("downbeats") or [], dtype=float)
    notes = track.get("_notes", {}).get("drums") or []
    if len(beats) < 8 or len(dbs) < 2 or not notes:
        return {}
    pos = np.full(len(beats), -1)
    for i, b in enumerate(beats):
        j = int(np.searchsorted(dbs, b + 0.05)) - 1
        if j >= 0:
            pos[i] = int(np.sum((beats >= dbs[j] - 0.05) & (beats < b - 0.05)))
    tol = 0.2 * float(np.median(np.diff(beats)))
    res: dict = {}
    for voice in ("kick", "snare"):
        hits = np.asarray([n["start"] for n in notes if n.get("voice") == voice], dtype=float)
        if not len(hits):
            continue
        idx = np.clip(np.searchsorted(beats, hits), 1, len(beats) - 1)
        near = np.where(np.abs(beats[idx] - hits) < np.abs(beats[idx - 1] - hits), idx, idx - 1)
        ok = np.abs(beats[near] - hits) < tol
        counts: dict[int, int] = {}
        for p in pos[near[ok]]:
            if p >= 0:
                counts[int(p)] = counts.get(int(p), 0) + 1
        res[voice] = {"hits": int(len(hits)), "on_beat": int(ok.sum()), "by_pos": counts,
                      "beats_hit": int(len(set(near[ok].tolist())))}
    drums_db = (track.get("stems", {}).get("per_bar_db") or {}).get("drums") or []
    if drums_db:
        pk = max(drums_db)
        on_bars = sum(1 for v in drums_db if v - pk > -18)
        res["drum_beats"] = on_bars * int(rh.get("beats_per_bar") or 4)
    return res


# --------------------------------------------------------------------------- page pieces

CSS = """
:root{color-scheme:dark;--bg:#0C0B09;--panel:#13110E;--ink:#F3E9DB;--mute:#A89B8C;--dim:#6F665C;
--rule:rgba(243,233,219,.14);--acc:#FF5D1F}
*{box-sizing:border-box}
html{background:var(--bg)}
body{margin:0 auto;max-width:1000px;padding:56px 32px 120px;color:var(--ink);background:var(--bg);
font:17px/1.6 "Instrument Serif",Georgia,serif}
.mono,.eyebrow,.val,.mark,.tag,table,.chip,.legend,nav,pre,.files,.meta{font-family:"Azeret Mono",Consolas,monospace}
h1,h2,h3{font-weight:400;font-style:italic;letter-spacing:-.01em}
h1{font-size:50px;line-height:1.04;margin:10px 0 18px}
h2{font-size:32px;line-height:1.1;margin:0 0 6px}
h3{font-size:23px;margin:0}
section{border-top:1px solid var(--rule);padding:40px 0 8px}
.eyebrow{font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--mute)}
.lede{color:var(--mute);margin:0 0 22px;max-width:720px}
.verdict{font-size:24px;font-style:italic;line-height:1.35;margin:0 0 22px;max-width:860px}
.meta{font-size:12.5px;line-height:1.7;color:var(--mute);display:grid;grid-template-columns:150px 1fr;gap:2px 18px;margin:0 0 18px}
.meta b{color:var(--ink);font-weight:400}
a{color:var(--ink);text-decoration:none;border-bottom:1px solid rgba(255,93,31,.55)}
a:hover{color:var(--acc)}
a.t{border-bottom:1px dotted var(--acc)}
.inf{color:var(--acc)}
.q{margin:0;padding:0;list-style:none}
.q li{border-left:2px solid var(--acc);padding:4px 0 4px 14px;margin:0 0 8px;max-width:860px}
.q li.low{border-left-color:var(--dim)}
.q .mono{font-size:11px;color:var(--mute);letter-spacing:.08em;text-transform:uppercase;margin-right:8px}
.legend{font-size:11.5px;color:var(--mute);margin:14px 0 0}
.players{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:14px 22px;margin:8px 0 26px}
.player{border-top:1px solid var(--rule);padding-top:10px}
.player .name{font-family:"Azeret Mono",Consolas,monospace;font-size:12.5px}
.player .what{color:var(--mute);font-size:14.5px;line-height:1.35;margin:2px 0 8px;min-height:20px}
audio{width:100%;height:32px;border-radius:2px}
audio::-webkit-media-controls-enclosure{border-radius:2px;background:#1E1B17}
audio::-webkit-media-controls-panel{border-radius:2px;background:#1E1B17}
svg{display:block;width:100%;height:auto}
svg text{font-family:"Azeret Mono",Consolas,monospace;fill:var(--ink)}
.sec{border-top:1px solid var(--rule);padding:22px 0 14px;display:grid;grid-template-columns:150px 1fr;gap:0 28px}
.sec .when{font-family:"Azeret Mono",Consolas,monospace;font-size:12px;color:var(--mute);line-height:1.8}
.sec .when .pat{display:inline-block;width:22px;height:22px;line-height:22px;text-align:center;border-radius:2px;
color:#0C0B09;font-weight:600;margin-right:8px}
.sec p{margin:6px 0 10px;max-width:760px}
.sec p.ex{color:var(--mute);font-size:15.5px}
.chips{margin:4px 0 4px}
.chip{display:inline-block;border:1px solid var(--rule);border-radius:2px;padding:3px 7px 2px;margin:0 4px 6px 0;
font-size:12px;line-height:1.25;vertical-align:top;min-width:40px}
.chip small{display:block;color:var(--mute);font-size:10px}
.chip.root{border-style:dashed}
.chip.no{border-style:dashed;border-color:rgba(255,93,31,.55)}
.chip.agent,.chip.you,.chip.consensus{border-color:rgba(243,233,219,.45)}
.f{display:grid;grid-template-columns:230px 1fr;gap:4px 28px;border-top:1px solid var(--rule);padding:18px 0}
.f h3{font-size:21px;line-height:1.2}
.f .val{font-size:14px;margin:6px 0 4px}
.f .mark,.f .tag{font-size:10.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--mute);margin-right:10px}
.f .mark.i{color:var(--acc)}
.f p{margin:0 0 8px;max-width:700px}
.f p.why{color:var(--mute);font-size:15.5px}
.f p.data{font-size:16px}
table{border-collapse:collapse;font-size:12px;margin:6px 0 10px;width:100%}
th,td{text-align:left;padding:5px 10px 5px 0;border-bottom:1px solid var(--rule);vertical-align:top}
th{font-weight:400;color:var(--mute)}
td.n{text-align:right}
.bar{display:inline-block;height:8px;background:var(--acc);vertical-align:middle;border-radius:1px}
details{border-top:1px solid var(--rule);padding:12px 0}
summary{cursor:pointer;font-family:"Azeret Mono",Consolas,monospace;font-size:12px;color:var(--mute);letter-spacing:.06em}
pre{font-size:11px;line-height:1.45;white-space:pre-wrap;word-break:break-word;color:var(--mute)}
.files{font-size:13px;line-height:1.9;margin:6px 0 18px}
.files .missing{color:var(--dim)}
.g{display:grid;grid-template-columns:230px 1fr;gap:2px 28px;border-top:1px solid var(--rule);padding:14px 0}
.g h3{font-size:20px}
.g p{margin:0 0 6px;max-width:700px}
.g p.why{color:var(--mute);font-size:15.5px}
.g .tag{font-family:"Azeret Mono",Consolas,monospace;font-size:10.5px;letter-spacing:.1em;text-transform:uppercase;color:var(--mute)}
.inst{border-top:1px solid var(--rule);padding:22px 0 16px;display:grid;grid-template-columns:150px 1fr;gap:0 28px}
.inst .when{font-family:"Azeret Mono",Consolas,monospace;font-size:12px;color:var(--mute);line-height:1.8}
.inst .num{display:block;width:30px;height:22px;line-height:22px;text-align:center;border-radius:2px;
background:var(--acc);color:#0C0B09;font-weight:600;margin-bottom:6px}
.inst h3{font-size:26px}
.inst p{margin:6px 0 8px;max-width:760px}
.inst p.built{font-size:19px;line-height:1.45}
.inst p.ex,.inst p.why{color:var(--mute);font-size:15px}
.inst .players{grid-template-columns:repeat(3,minmax(0,1fr));margin:10px 0 8px}
.inst .files{margin:8px 0 0}
.inst details{padding:8px 0}
.grp{margin:36px 0 2px;color:var(--acc)}
svg.strip{height:18px;margin:4px 0 6px}
nav{font-size:11.5px;letter-spacing:.06em;color:var(--mute);margin:26px 0 30px}
nav a{border:0;color:var(--mute);margin-right:16px}
@media (max-width:720px){.sec,.f,.g,.meta,.inst,.inst .players{grid-template-columns:1fr}h1{font-size:38px}}
"""


def _mark(ctx: Ctx, kind: str, conf: float | None = None, note: str = "") -> str:
    if kind == "measured":
        return f'<span class="mark">{ctx.term("measured", "measured")}</span>'
    if kind == "proxy":
        return f'<span class="mark">{ctx.term("measured_proxy", "measured proxy")}</span>'
    txt = "~ unconfirmed" if kind == "unconfirmed" else "~ inferred" + (f" {conf:.2f}" if conf is not None else "")
    if note:
        txt += f" ({note})"
    return f'<span class="mark i">{ctx.term("unconfirmed", txt)}</span>'


def finding(ctx: Ctx, key: str, value: str, kind: str, conf: float | None = None, data: str = "",
            conf_note: str = "", tag: str | None = None) -> str:
    """One finding: term, value (HTML), measured/inferred mark, tag, what this track shows, then the
    glossary's plain + why. `value` and `data` are trusted HTML built by this module."""
    e = ctx.entry(key)
    tag = tag or e.get("tag", "")
    return (f'<div class="f" id="f-{esc(key)}"><div><h3>{ctx.term(key)}</h3>'
            f'<div class="val">{value}</div>{_mark(ctx, kind, conf, conf_note)}'
            f'<span class="tag">{esc(tag)}</span></div><div>'
            + (f'<p class="data">{data}</p>' if data else "")
            + f'<p>{esc(e["plain"])}</p><p class="why">{esc(e["why_it_sounds_that_way"])}</p></div></div>')


def head(ctx: Ctx, track: dict, out: Path) -> str:
    rh, hk, sec = track["rhythm"], track["harmony"]["key"], track["sections"]
    title = title_of(track, out)
    insts = ctx.inst["insts"]
    style, evidence = style_reading(track, insts)
    light = theory_light(track)
    bpm = rh.get("bpm") or 0
    # the verdict names what the track IS: tempo, style (only with evidence), its instruments, its shape
    drops, chs = drop_runs(track), chorus_runs(track)
    strains = A.strains_on(track)
    shape = (f'{ctx.term("tune_parts", "a tune in parts")}: {esc(strains.get("words") or "")}' if strains else
             f'{drops} {ctx.term("drop", "drop" + ("s" if drops > 1 else ""))}' if drops else
             f'{chs} {ctx.term("chorus", "chorus" + ("es" if chs > 1 else ""))}' if chs else f'{len(sec)} parts')
    style_html = ((f'<span class="inf">~</span>' + (ctx.term("hardstyle", "hardstyle") if style == "hardstyle" else esc(style)))
                  if style else "track")
    key_bit = (f' over a <span class="inf">~</span>{ctx.term("drone", esc(hk["drone"]))}' if hk.get("drone") else
               f' in <span class="inf">~</span>{ctx.term(_key_entry(hk), hk["name"])}'
               if not light and hk.get("confidence") else "")
    what = _what_list(track, insts, style)
    free = rh.get("pulse") == "free"
    trend = (rh.get("tempo_trend") or {}) if not free else {}
    pace = (ctx.term("free_time", "Free-time") if free else
            f'{ctx.term("tempo_change", "Tempo-changing")} ({esc(trend["words"])})' if trend.get("trend") and trend.get("words") else
            f'{esc(f"{bpm:.0f}") if bpm else "?"} {ctx.term("tempo_bpm", "BPM")}')
    verdict = (f'{pace} {style_html}{key_bit}'
               + (f': <span class="inf">~</span>{esc(_and(what))}' if what else "") + f'; {shape}.')

    # confidence
    ag = track["harmony"].get("agreement") or {}
    readers_h = track["harmony"].get("readers") or []
    by = {"agree": "two readers agree", "agent": "set by agent review", "user": "set by you",
          "chords (home chord + chord tones)": "decided by the chords (home chord + chord tones)"}.get(
        hk.get("decided_by"), _decided_words(hk.get("decided_by")))
    if hk.get("tool_pick_before_chords"):
        by += f"; the tools first said {hk['tool_pick_before_chords']}"
    key_split = ""
    if key_readers_disagree(hk):
        key_split = (f'<br>{ctx.term("key_reader_disagreement", "key readers")} disagree: '
                     + " · ".join(f'{esc(who_)} <b>{esc(name)}</b>' for who_, name, _ in key_readers(hk)))
    alt = rh.get("alt_tempo") or {}
    tempo_conf = ("two readers agree" if alt.get("relation") == "same" else
                  f"second reader hears {alt.get('bpm', 0):.0f} ({alt.get('relation')})" if alt else "one reader")
    chord_conf = (f'{ctx.term("chord_reader_agreement", "readers")} agree fully on {pct(ag.get("full", 0))}, '
                  f'on the bottom note on {pct(ag.get("root", 0))} of {ag.get("segments", 0)} chords'
                  if len(readers_h) >= 2 and ag.get("full") is not None else "one reader only: every chord is unconfirmed")
    readers = set(track.get("readers") or [])
    tools = _tools(track)
    who = (f'<b>tools</b> ({esc(", ".join(tools))})'
           f' · agent review: <b>{"yes" if "agent" in readers else "not yet"}</b>'
           f' · your corrections: <b>{"yes" if ("human" in readers or "user" in readers) else "none"}</b>'
           + (' · cross-repetition consensus: <b>yes</b>' if "consensus" in readers else ""))
    refine = track.get("refine") or {}
    passes = read_passes(out)
    pass_row = ""
    if passes:
        pass_row = ("<span>refine passes</span><span>" + "<br>".join(esc(pass_line(x, i)) for i, x in enumerate(passes))
                    + "</span>")
    elif refine:
        pass_row = f'<span>refine passes</span><span>{esc(refine.get("passes", 0))}</span>'
    n_drop = len(ctx.inst.get("dropped") or [])
    made = (f'<span>made of</span><span><a href="#made"><b>{len(insts)}</b> instruments</a> cut out, each with a sample '
            f'and a synth rebuild' + (f'; {n_drop} more left out' if n_drop else "") + '</span>') if insts else ""
    style_row = (f'<span>why {esc(style)}</span><span>{esc(" · ".join(evidence))}</span>'
                 if style else "")
    trk = rh.get("tracked") or {}
    tempo_row = (f'<b>none</b>: free time, no steady beat ({trk.get("beats", 0)} beats tracked, '
                 f'{pct(trk.get("regularity") or 0)} of the gaps fit one pulse)' if free else
                 f'<b>{esc(f"{bpm:.1f}")} BPM</b>, {esc(tempo_conf)}'
                 + (f'; <b>{esc(trend["words"])}</b>' if trend.get("trend") and trend.get("words") else
                    f'; {esc(rh.get("tempo_stability") or "")}, moves {rh["tempo_drift"] * 100:.1f}% before any grid'
                    if rh.get("tempo_drift") is not None else ""))
    meta = (f'<div class="meta"><span>tempo</span><span>{tempo_row}</span>'
            + style_row + made
            + f'<span>key</span><span><b>~ {esc(hk["name"])}</b> {hk.get("confidence", 0):.2f}, {esc(by)}{key_split}</span>'
            + ("" if light else f'<span>chords</span><span>{chord_conf}</span>')
            + f'<span>section names</span><span>{label_conf(ctx, sec)}</span>'
            + (f'<span>the file</span><span>{ctx.term("trailing_silence", "silence")} trimmed: {esc(A.silence_line(track))}</span>'
               if A.silence_line(track) else "")
            + (f'<span>production</span><span><span class="inf">~</span>{esc(A.character_line(track))}</span>'
               if A.character_line(track) else "")
            + medium_meta(ctx, track)
            + f'<span>read by</span><span>{who}</span>'
            + pass_row + '</div>')
    orig = (f'<div class="players"><div class="player"><div class="name">the original</div><div class="what">The '
            f'track as analysed.</div><audio controls preload="none" src="listen/original.mp3"></audio></div></div>'
            if (out / "listen" / "original.mp3").exists() else "")
    qs = open_questions(ctx, track)
    li = lambda w, why, p: f'<li class="{esc(p)}"><span class="mono">{_flag_label(ctx, w, why)}</span>{why}</li>'  # noqa: E731
    # when notes and chords are folded away, so are the questions about them
    theory_q = [q for q in qs if light and q[0] in THEORY_FLAGS]
    q_html = "".join(li(*q) for q in qs if q not in theory_q)
    if theory_q:
        q_html += (f'<li class="low"><details><summary>{len(theory_q)} question{"s" if len(theory_q) > 1 else ""} '
                   f'about notes and chords</summary><ul class="q">{"".join(li(*q) for q in theory_q)}</ul></details></li>')
    return (f'<header><div class="eyebrow">rea-audio · how this was made</div>'
            f'<h1>How this was made: {esc(title)}</h1><p class="verdict">{verdict}</p>{meta}{orig}'
            f'<div class="eyebrow" style="margin:22px 0 10px">Open questions</div><ul class="q">{q_html}</ul>'
            f'<p class="legend">Bare numbers are {ctx.term("measured", "measured")}. '
            f'<span class="inf">~</span> marks an {ctx.term("unconfirmed", "inferred")} reading, with its confidence.'
            f'</p></header>')


def _key_entry(hk: dict) -> str:
    return "minor_key" if hk.get("mode") == "minor" else "major_key"


def _decided_words(by: str | None) -> str:
    """harmony.key.decided_by in words: 'sheetsage2 (parallel of histogram)' -> SheetSage2's pick, and why."""
    by = by or ""
    if by.startswith("sheetsage2 (") and " of histogram)" in by:
        rel = by[len("sheetsage2 ("):by.index(" of histogram)")]
        return f"SheetSage2's pick (the note count heard its {rel} key)"
    return {"histogram": "the note count alone", "none": "no reader", "": "one reader"}.get(by, f"decided by {by}")


def key_readers(hk: dict) -> list[tuple[str, str, str]]:
    """(reader, key it names, its evidence) for each key reader present in harmony.key."""
    rows = []
    top = hk.get("histogram_top") or []
    if top:
        rows.append(("note count", top[0].get("name", "?"), f'best profile match {top[0].get("score", 0):.2f}'))
    if hk.get("sheetsage2"):
        rows.append(("SheetSage2", hk["sheetsage2"], "model trained on songs"))
    cr = hk.get("chords_reader") or {}
    if cr.get("name"):
        t = cr.get("tells") or {}
        rows.append(("the chords", cr["name"],
                     f'first {t.get("first", "?")}, last {t.get("last", "?")}, most held {t.get("most held", "?")} '
                     f'({pct(cr.get("home_chord_share") or 0)} of chord time)'))
    return rows


def key_readers_disagree(hk: dict) -> bool:
    return len({name for _, name, _ in key_readers(hk)}) > 1


def label_source(s: dict) -> tuple[str, str]:
    """(short, kind) for who named a section. kind: model | agent | user | rule | split | inherit | other."""
    by = s.get("label_by") or "?"
    if by in ("energy split", "rule: energy split"):
        return "energy split", "split"
    if by.startswith("rule:"):
        return "rule", "rule"
    if by.startswith("same music as"):
        src = by.split()[3] if len(by.split()) > 3 else "?"
        return f"from {src}", "inherit"
    if by == "sheetsage2":
        return "SheetSage2", "model"
    if by in ("agent", "user", "human"):
        return ("agent review" if by == "agent" else "you"), ("agent" if by == "agent" else "user")
    return by, "other"


def label_conf(ctx: Ctx, secs: list[dict]) -> str:
    kinds = [label_source(s)[1] for s in secs]
    if set(kinds) == {"model"}:
        return "one reader (SheetSage2), unconfirmed"
    words = {"model": "SheetSage2", "agent": "agent review", "user": "you", "rule": "a rule",
             "split": ctx.term("energy_split", "energy split"),
             "inherit": ctx.term("pattern_inheritance", "same music as an earlier section"), "other": "other"}
    n = {k: kinds.count(k) for k in dict.fromkeys(kinds)}
    return " · ".join(f'{words[k]} {c}' for k, c in n.items())


def read_passes(out: Path) -> list[dict]:
    p = Path(out) / "work" / "refine" / "passes.jsonl"
    if not p.exists():
        return []
    rows = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        try:
            x = json.loads(ln)
        except json.JSONDecodeError:
            continue
        if isinstance(x, dict):
            rows.append(x)
    return rows


def pass_line(x: dict, i: int = 0) -> str:
    """One refine pass in words: what it tried and what it changed (plain text)."""
    res = x.get("result") or {}
    bits = []
    if res.get("rejected"):
        bits.append(f'rejected: {res["rejected"]}')
    else:
        bits += [f'{k.replace("_", " ")} {v}' for k, v in res.items() if v not in (0, None, False, "", [], {})]
    b, a = x.get("before") or {}, x.get("after") or {}
    for k, (word, is_share) in PASS_METRIC.items():
        if k in b and k in a and b[k] != a[k] and b[k] is not None and a[k] is not None:
            f = (lambda v: f"{v * 100:.1f}%") if is_share else str
            bits.append(f"{word} {f(b[k])} -> {f(a[k])}")
    return f'{x.get("pass", i + 1)} {x.get("rung", "?")}: ' + (", ".join(bits) if bits else "no change")


def _tools(track: dict) -> list[str]:
    tools = []
    rd = (track["rhythm"].get("reader") or "").split()
    if rd:
        tools.append({"beat_this": "Beat This!"}.get(rd[0], rd[0]))
    if "sheetsage2" in (track["harmony"].get("readers") or []):
        tools.append("SheetSage2")
    if track.get("stems", {}).get("model"):
        tools.append(track["stems"]["model"])
    b = (track.get("notes", {}).get("bass") or {}).get("by")
    if b:
        tools.append(b.split(" (")[0])
    if "chroma-template" in (track["harmony"].get("readers") or []):
        tools.append("chord templates")
    return tools


def open_questions(ctx: Ctx, track: dict) -> list[tuple[str, str, str]]:
    """(what, why HTML, priority) - the tool flags first, then standing caveats derived from the data."""
    order = {"high": 0, "medium": 1, "low": 2}
    flags = A.flags(track)
    whats = {f.get("what") for f in flags}
    if track.get("review_unsure") and "review" not in whats:
        flags.append({"what": "review", "why": f'{track["review_unsure"]} review item(s) answered unsure: still unconfirmed',
                      "priority": "medium"})
    qs = [(f.get("what", "?"), esc(f.get("why", "")), f.get("priority", "low"))
          for f in sorted(flags, key=lambda f: order.get(f.get("priority"), 3))]
    ch = track["harmony"]["chords"]
    nd = sum(1 for c in ch if chord_status(c) == "no")
    if ch and nd and "chords" not in whats:  # the tool's own chords flag already says it
        qs.append(("chords", f'{nd} of {len(ch)} {ctx.term("chord", "chords")}: the two readers name different chords. '
                   f'They are marked with a dashed outline and listed under {ctx.term("chord_reader_agreement")}.',
                   "medium"))
    if {s.get("label_by") for s in track["sections"]} == {"sheetsage2"}:
        qs.append(("sections", f'Section names (verse, chorus ...) come from one reader and are '
                   f'{ctx.term("unconfirmed", "unconfirmed")}. The {ctx.term("pattern_letters", "pattern letters")} '
                   f'are measured.', "low"))
    hk = track["harmony"]["key"]
    rel = _relative_candidate(hk)
    if rel:
        qs.append(("key", f'{esc(rel["name"])} uses the same notes as {esc(hk["name"])} '
                   f'({ctx.term("relative_key_ambiguity", "relative key")}); the readers chose {esc(hk["name"])}.', "low"))
    if "sketch" in ((track.get("notes", {}).get("drums") or {}).get("by") or ""):
        qs.append(("drums", f'Drum hits are a sketch (onsets by frequency band), so the drum {ctx.term("midi", "MIDI")} '
                   f'and the {ctx.term("backbeat", "backbeat")} reading are rough.', "low"))
    if not qs:
        qs.append(("none", "No open questions: the tools flagged nothing.", "low"))
    return qs


THEORY_FLAGS = ("key", "chords", "tonality")
FLAG_TERM = {"key": "key_reader_disagreement", "chords": "chord_reader_agreement", "tonality": "tonality_gate",
             "review": "unconfirmed", "clipping": "true_peak", "source": "lossy_cutoff", "tempo": "half_double_time",
             "sections": "pattern_letters", "drums": "backbeat", "recipes": "recipe_match", "events": "event_family"}


def _flag_label(ctx: Ctx, what: str, why: str) -> str:
    """The open question's label, linked to the glossary entry that explains that kind of question."""
    key = FLAG_TERM.get(what)
    if what == "key" and "disagree" not in why:
        key = ("chords_key_reader" if "chord" in why else "relative_key_ambiguity" if "relative" in why
               else "tonality_gate" if "tonal" in why else "major_key")
    if what == "bass":
        key = "kick_tail_note" if "kick" in why else None
    return ctx.term(key, what) if key else esc(what)


def _relative_candidate(hk: dict) -> dict | None:
    if hk.get("relation") == "relative":
        return {"name": hk.get("sheetsage2") or "?"}
    tonic, mode = hk.get("tonic_pc"), hk.get("mode")
    if tonic is None:
        return None
    want_pc, want_mode = ((tonic + 9) % 12, "minor") if mode == "major" else ((tonic + 3) % 12, "major")
    from . import theory
    for c in hk.get("histogram_top") or []:
        name = c.get("name", "")
        t, _, m = name.partition(" ")
        try:
            if m == want_mode and theory.pc_of(t) == want_pc:
                return c
        except (KeyError, IndexError):
            continue
    return None


def listen_section(ctx: Ctx, track: dict, out: Path, errors: dict | None) -> str:
    d = out / "listen"
    pres = track.get("stems", {}).get("presence") or {}
    groups = []
    stems = []
    for name in STEM_ORDER + tuple(sorted(set(pres) - set(STEM_ORDER))):
        p = pres.get(name) or {}
        on = p.get("bars_on")
        what = f'{esc(STEM_WORDS.get(name, name)).capitalize()}, as separated'
        if p and not A.stem_present(track, name):   # the same test as AUDIO.md: 40 dB or more under the mix
            what += (f'; not in the recording ({-(p.get("share_db") or 0):.0f} {ctx.term("decibels", "dB")} under the mix): '
                     'what is left here is leakage from the other parts')
        elif on is not None:
            what += (f'; on {pct(on)} of the time' if track["rhythm"].get("pulse") == "free" else f'; on in {pct(on)} of bars') \
                + (" (mostly silent here)" if on < 0.05 else "")
        stems.append((f"stem-{name}", f"{name} stem", what))
    nb, nm = track.get("notes", {}).get("bass") or {}, track.get("notes", {}).get("melody") or {}
    parts = [("chords", "chords", f'The chord reading played on piano: {ctx.term("unconfirmed", "~")} what the readers heard, not the original sound.'),
             ("bass", "bass line", f'Bass notes transcribed from the bass {ctx.term("stems", "stem")} '
              f'({esc(nb.get("by", "?"))}), a sketch.'),
             ("melody", "melody", f'Lead tune transcribed by {esc(nm.get("by", "?"))}, a sketch.'),
             ("drums", "drums", "Kick, snare and hat hits found in the drum stem, a sketch.")]
    for heading, rows in (("Separated stems", stems),
                          (f'Transcribed parts ({ctx.term("midi", "MIDI")} played on a stock sound set)', parts)):
        cells = []
        for fname, name, what in rows:
            f = d / f"{fname}.mp3"
            if f.exists():
                cells.append(f'<div class="player"><div class="name">{esc(name)}</div><div class="what">{what}</div>'
                             f'<audio controls preload="none" src="listen/{esc(fname)}.mp3"></audio></div>')
            elif errors and fname in errors:
                cells.append(f'<div class="player"><div class="name">{esc(name)}</div>'
                             f'<div class="what">Not rendered: {esc(errors[fname])}</div></div>')
        if cells:
            groups.append(f'<div class="eyebrow">{heading}</div><div class="players">{"".join(cells)}</div>')
    if not groups:
        groups.append('<p class="lede">No audio rendered yet: run <span class="mono">rea-audio outputs</span> on this folder.</p>')
    rows_ = "".join(
        f'<tr><td>{esc(STEM_WORDS.get(n, n))}</td><td class="n">{p.get("share_db", 0):+.1f} dB</td>'
        f'<td class="n">{pct(p.get("bars_on", 0))}</td>'
        f'<td><span class="bar" style="width:{max(1, int(160 * p.get("bars_on", 0)))}px"></span></td></tr>'
        for n, p in sorted(pres.items(), key=lambda kv: -kv[1].get("share_db", -99)))
    stem_f = finding(ctx, "stems", esc(track.get("stems", {}).get("model", "?")), "measured",
                     data=f'A {ctx.term("stems", "stem")} counts as on in a section when it is within 18 '
                          f'{ctx.term("decibels", "dB")} of its own loudest {ctx.term("bar_and_beat", "bar")}. Share = '
                          f'its level against the whole mix. The instruments above were cut from these stems.'
                          f'<table><tr><th>stem</th><th class="n">share</th><th class="n">bars on</th><th></th></tr>{rows_}</table>'
                     ) if pres else ""
    return (f'<section id="listen"><h2>Hear it in pieces</h2><p class="lede">The separated stems the instruments were '
            f'cut from, and the notes the tools wrote down (played on a stock sound set, so they show what was '
            f'heard, not how it sounded).</p>' + "".join(groups) + stem_f + "</section>")


def _energy_story(ctx: Ctx, track: dict) -> str:
    secs = track["sections"]
    if not secs:
        return ""
    music = [s for s in secs if not A.is_room(s)] or secs
    top = max(music, key=lambda s: s.get("energy", 0))    # the loudest MUSIC: applause after the tune is not a section of it
    low = min(music, key=lambda s: s.get("energy", 0))
    tr = {s["id"]: A.transition(track, n) for n, s in enumerate(secs, 1)}
    jumps = [s for s in secs if tr[s["id"]]["type"] in ("drop", "lift", "rise")]
    txt = (f'Loudest: the {esc(label_word(top.get("label")).lower())} at {mmss(top["start"])} '
           f'({top.get("energy_db", 0):.1f} {ctx.term("decibels", "dB")} average). Quietest: the '
           f'{esc(label_word(low.get("label")).lower())} at {mmss(low["start"])} ({low.get("energy_db", 0):.1f} dB).')
    if jumps:
        txt += " Biggest steps up: " + ", ".join(
            f'{mmss(s["start"])} ({signed(tr[s["id"]].get("jump_db") or 0)} dB)' for s in
            sorted(jumps, key=lambda s: -(tr[s["id"]].get("jump_db") or 0))[:3]) + "."
    return txt


def _energy_words(e: float) -> str:
    return ("at the song's top energy" if e >= 0.95 else "near full energy" if e >= 0.75 else
            "middle energy" if e >= 0.45 else "low energy" if e > 0.02 else "the quietest part of the song")


def _layers_in(ctx: Ctx, s: dict) -> list[str]:
    insts = ctx.inst["insts"]
    if insts:
        return list(dict.fromkeys(inst_name(i) for i in insts if plays_in(i, s["id"])))
    return [STEM_WORDS.get(n, n) for n in STEM_ORDER if (s.get("stems") or {}).get(n, {}).get("on")]


def _structure_findings(ctx: Ctx, track: dict) -> str:
    secs = track["sections"]
    letters = sorted({s.get("pattern") or "?" for s in secs}, key=lambda L: (len(L), L))
    color = {L: PATTERN_COLORS[i % len(PATTERN_COLORS)] for i, L in enumerate(letters)}
    by_letter: dict[str, list[str]] = {}
    for s in secs:
        by_letter.setdefault(s.get("pattern") or "?", []).append(label_word(s.get("label")).lower())
    legend = " · ".join(
        f'<span style="color:{color[L]}">{esc(L)}</span> {esc(", ".join(dict.fromkeys(by_letter[L])))}' for L in letters)
    vals = track.get("mix_per_bar_db") or []
    extra = ""
    if A.strains_on(track):
        extra += finding(ctx, "tune_parts", esc(A.strains_on(track).get("words") or ""), "measured",
                         data=esc(" ".join(A.strain_lines(track))))
    if A.audience_events(track):
        extra += finding(ctx, "audience", f'{len(A.audience_events(track))} stretch(es)', "inferred", None,
                         data=esc(" ".join(A.audience_lines(track))))
    if A.silence_line(track):
        extra += finding(ctx, "trailing_silence", esc(A.silence_line(track)), "measured",
                         data="Leading and trailing silence is part of the file, not of the music: no section, bar or "
                              "number includes it.")
    return extra + (finding(ctx, "pattern_letters", f'{len(letters)} blocks for {len(secs)} sections', "measured",
                    data=f'Same letter, same music: {legend}. Section names are a separate reading '
                         f'({ctx.term("unconfirmed", "unconfirmed")}).')
            + finding(ctx, "energy_curve", f'{min(vals):.1f} to {max(vals):.1f} {ctx.term("decibels", "dB")} per bar'
                      if vals else "none", "measured", data=_energy_story(ctx, track)))


def sections_part(ctx: Ctx, track: dict) -> str:
    secs, hk = track["sections"], track["harmony"]["key"]
    light = theory_light(track)
    risers = _riser_secs(ctx.inst["insts"])
    seen_labels: set[str] = set()
    seen_trans: set[str] = set()
    first_of: dict[str, dict] = {}
    blocks = []
    colors = {L: PATTERN_COLORS[i % len(PATTERN_COLORS)]
              for i, L in enumerate(sorted({s.get("pattern") or "?" for s in secs}, key=lambda L: (len(L), L)))}
    prev_layers: list[str] | None = None
    for i, s in enumerate(secs):
        lab, was = music_label(track, i, risers)
        lk = LABEL_KEY.get(lab)
        L = s.get("pattern") or "?"
        chords = section_chords(track, s)
        layers = _layers_in(ctx, s)
        parts = [f'{esc(_energy_words(s.get("energy", 0)).capitalize())} '
                 f'({s.get("energy_db", 0):.1f} {ctx.term("decibels", "dB")} average). '
                 + (f'Playing: {esc(", ".join(layers))}.' if layers else "Nothing clearly on: very sparse.")]
        if prev_layers is not None:
            come, go = [x for x in layers if x not in prev_layers], [x for x in prev_layers if x not in layers]
            if come or go:
                parts.append(" ".join(x for x in (f'Comes in: {esc(", ".join(come))}.' if come else "",
                                                  f'Drops out: {esc(", ".join(go))}.' if go else "") if x))
        prev_layers = layers
        parts.append(_transition_text(ctx, A.transition(track, i + 1), seen_trans))
        if L in first_of:
            f = first_of[L]
            sim = s.get("pattern_sim")
            parts.append(f'Same music as the {esc(label_word(f.get("label")).lower())} at {mmss(f["start"])} '
                         f'({ctx.term("pattern_letters", "pattern")} {esc(L)}'
                         + (f', similarity {sim:.2f}' if sim else "") + ").")
        else:
            first_of[L] = s
            if i:
                parts.append(f'New music: {ctx.term("pattern_letters", "pattern")} {esc(L)} appears here first.')
        tonal = (s.get("tonality") or {}).get("tonal", True)
        if not light:
            if not tonal:
                parts.append(f'No clear chords here: this section is rhythm and texture (it failed the '
                             f'{ctx.term("tonality_gate", "tonality check")}).')
            elif chords:
                first = first_of.get(L)
                if first is not None and first is not s:
                    parts.append(_repeat_harmony(ctx, chords, section_chords(track, first), hk, first))
                else:
                    parts.append(_harmony_text(ctx, chords, hk))
        explain = ""
        if lk and lab not in seen_labels:
            seen_labels.add(lab)
            explain = f'<p class="ex">{ctx.term(lk)}: {esc(ctx.entry(lk)["plain"])}</p>'
        chips = "".join(_chip(c) for c in chords) if tonal and not light else ""
        by = s.get("label_by") or "?"
        short, kind = label_source(s)
        label_mark = "" if by in ("user", "agent") and not was else '<span class="inf">~</span>'
        named = _named_how(ctx, s, kind)
        if was:
            why = "it runs straight into a drop" if lab == "build" else "low energy between the loud parts"
            named = (named + " " if named else "") + (
                f'SheetSage2 heard a {esc(label_word(was).lower())}; read here as a '
                f'{ctx.term(LABEL_KEY[lab], lab)} by what it does: {why}.')
        blocks.append(
            f'<div class="sec" id="{esc(s["id"])}"><div class="when"><span class="pat" style="background:{colors[L]}">'
            f'{esc(L)}</span>{mmss(s["start"])}-{mmss(s["end"])}<br>'
            + ("free time" if track["rhythm"].get("pulse") == "free" else f'{ctx.term("bar_and_beat", "bars")} {s["bar0"]}-{s["bar1"]}')
            + f'<br><span title="{esc(by)}">name: {esc(short if not was else "by what it does")}</span></div>'
            f'<div><h3 title="named by {esc(by)}">{label_mark}{ctx.term(lk, label_word(lab)) if lk else esc(label_word(lab))}</h3>'
            + (f'<p class="ex">{named}</p>' if named else "")
            + f'<p>{" ".join(p for p in parts if p)}</p>{explain}'
            + (f'<div class="chips">{chips}</div>' if chips else "") + "</div></div>")
    legend = ("" if light else
              f'<p class="legend">Chord boxes: name over {ctx.term("roman_numerals", "roman numeral")}. '
              f'Solid = both readers agree. Dashed = they agree on the bottom note only. '
              f'Orange dashed with ~ = they disagree ({ctx.term("unconfirmed", "unconfirmed")}).</p>')
    return (f'<section id="sections"><h2>How it is put together</h2><p class="lede">Each part in order: how loud it '
            f'is, which layers play, and what changes at the boundary.</p>'
            f'{legend}{"".join(blocks)}{_structure_findings(ctx, track)}</section>')


def _named_how(ctx: Ctx, s: dict, kind: str) -> str:
    """One line on where a rule-made section name came from (HTML), empty for model/agent/user names."""
    by, lab = s.get("label_by") or "", s.get("label") or "section"
    word = label_word(lab).lower()
    name = ctx.term(LABEL_KEY[lab], word) if lab in LABEL_KEY else esc(word)
    if kind == "rule":
        txt = f'Named {name} by a rule: {esc(by[5:].strip())}.'
        if s.get("model_label"):
            txt += f' SheetSage2 called it {esc(label_word(s["model_label"]).lower())}.'
        return txt
    if kind == "split":
        cut = f'Cut from a longer section where the loudness jumps ({ctx.term("energy_split", "energy split")})'
        return cut + (f'; named {name} from that jump.' if lab != "section" else '; no name fits, so it is just a section.')
    if kind == "inherit":
        src = by.split()[3] if len(by.split()) > 3 else "?"
        return (f'Name taken from {esc(src)}: same {ctx.term("pattern_letters", "pattern")} {esc(s.get("pattern") or "?")} '
                f'({ctx.term("pattern_inheritance", "same music, same name")}).')
    return ""


def _repeat_harmony(ctx: Ctx, chords: list[dict], before: list[dict], hk: dict, first: dict) -> str:
    known = {c["label"] for c in before}
    new = list(dict.fromkeys(c["label"] for c in chords if c["label"] not in known))
    if not new:
        return ""  # "Same music as ..." already says it
    extra = [c for c in chords if c["label"] in new]
    notes = _chord_notes(ctx, extra, hk, chords)
    return (f'Chords as before, plus {esc(", ".join(new))}.' + (" " + " ".join(notes) if notes else ""))


def _transition_text(ctx: Ctx, t: dict, seen: set) -> str:
    """How a section starts, from audiomd.transition(): the same kind and the same parts in / out that AUDIO.md and
    arrangement.md print (a level change under 3 dB carries on; parts from the per-section stem levels)."""
    kind = t.get("type") or ""
    j = t.get("jump_db")
    dB = ctx.term("decibels", "dB")
    if kind == "start":
        return "The song starts here."
    ins, outs = t.get("in") or [], t.get("out") or []
    one = lambda xs: len(xs) == 1 and xs[0] not in ("drums", "vocals")  # noqa: E731
    moves = " ".join(x for x in (f'The {" and ".join(ins)} come{"s" if one(ins) else ""} in.' if ins else "",
                                 f'The {" and ".join(outs)} go{"es" if one(outs) else ""} out.' if outs else "") if x)
    if kind in ("drop", "lift", "breakdown", "dip"):
        seen.add(kind)
        word = ctx.term(kind, kind)
        txt = (f'It arrives as a {word}: the mix jumps {signed(j or 0)} {dB}.' if kind in ("drop", "lift") else
               f'A {word} into it: the mix falls {signed(j or 0)} {dB}.')
    elif kind in ("rise", "fall"):
        txt = f'The level {"jumps" if kind == "rise" else "falls"} {signed(j or 0)} {dB} as it starts.'
    elif j is not None:
        txt = f'Carries straight on from the section before ({signed(j)} {dB}).'
    else:
        txt = ""
    return " ".join(x for x in (txt, moves) if x)


def _harmony_text(ctx: Ctx, chords: list[dict], hk: dict) -> str:
    seq = collapse([(c["label"], c.get("roman", "")) for c in chords])
    loop = find_loop(seq)
    if loop:
        lp, reps = loop
        tail = loop_tail(seq, lp)
        reps = (len(seq) - len(tail)) / len(lp) if tail else reps
        txt = (f'Chords: a {ctx.term("chord_loop", "loop")} of {esc(" - ".join(a for a, _ in lp))} '
               f'({esc(" - ".join(b for _, b in lp))}), about {max(2, round(reps))} times round.')
        if len(tail) >= 3:
            txt += (f' Then: {esc(" - ".join(a for a, _ in tail[:8]))} ({esc(" - ".join(b for _, b in tail[:8]))})'
                    + (" ..." if len(tail) > 8 else "") + ".")
    else:
        shown = seq[:8]
        txt = (f'Chords move through a longer order: {esc(" - ".join(a for a, _ in shown))}'
               + (" ..." if len(seq) > 8 else "") + f' ({esc(" - ".join(b for _, b in shown))}' + (" ..." if len(seq) > 8 else "") + ").")
    notes = _chord_notes(ctx, chords, hk, chords)
    return txt + (" " + " ".join(notes) if notes else "")


def _chord_notes(ctx: Ctx, pick: list[dict], hk: dict, context: list[dict]) -> list[str]:
    """One sentence per kind of colour chord in `pick`. A kind is shown on a chord both readers agree
    on when there is one; otherwise the sentence says the chord itself is unconfirmed."""
    by_kind: dict[str, list[dict]] = {}
    for c in pick:
        for k in chord_kinds(c, hk):
            by_kind.setdefault(k, []).append(c)
    notes = []
    labels = [c["label"] for c in context]
    for k, cs in by_kind.items():
        c = next((x for x in cs if chord_status(x) != "no"), cs[0])
        i = next(j for j, x in enumerate(context) if x is c)
        shaky = chord_status(c) == "no"
        lab, rn = esc(c["label"]), esc(c.get("roman", ""))
        if k == "secondary_dominant":
            tgt = SECONDARY_TARGET.get(core_roman(c.get("roman", "")), "")
            notes.append(f'{lab} ({rn}) is a {ctx.term(k, "secondary dominant")} pointing at the {esc(tgt)} chord.')
        elif k == "borrowed_chord":
            notes.append(f'{lab} ({rn}) is a {ctx.term(k, "borrowed chord")} from the minor side of the key.')
        elif k == "flat_VII":
            notes.append(f'{lab} ({rn}) is the {ctx.term(k, "flat-seven")} chord, from outside the key.')
        elif k == "diminished_passing":
            a = labels[i - 1] if i else None
            b = labels[i + 1] if i + 1 < len(labels) else None
            between = f' between {esc(a)} and {esc(b)}' if a and b else ""
            notes.append(f'{lab} is a {ctx.term(k, "diminished")} passing chord{between}.')
        elif k == "slash_chord":
            notes.append(f'{lab} is a {ctx.term(k, "slash chord")}: the bass plays its other note.')
        elif k == "sus_chord":
            notes.append(f'{lab} is a {ctx.term(k, "suspended")} chord, neither major nor minor.')
        if shaky:
            notes[-1] = notes[-1][:-1] + f' ({ctx.term("unconfirmed", "~ unconfirmed")}: the readers disagree on {lab}).'
    return notes


def _chip(c: dict) -> str:
    st = chord_status(c)
    lab = esc(c["label"])
    if st == "no":
        alt = (c.get("template_top") or [{}])[0]
        title = f'second reader heard {alt.get("label", "?")} (match {alt.get("cos", 0):.2f}, not a probability)'
        return f'<span class="chip no" title="{esc(title)}"><span class="inf">~</span>{lab}<small>{esc(c.get("roman", ""))}</small></span>'
    if st == "one":
        return (f'<span class="chip root" title="one chord reader only: unconfirmed"><span class="inf">~</span>{lab}'
                f'<small>{esc(c.get("roman", ""))}</small></span>')
    cls = {"agree": "", "root": "root"}.get(st, st)
    return f'<span class="chip {cls}">{lab}<small>{esc(c.get("roman", ""))}</small></span>'


# --------------------------------------------------------------------------- findings

def harmony_part(ctx: Ctx, track: dict) -> str:
    hm = track["harmony"]
    hk, ch = hm["key"], hm["chords"]
    from . import theory
    spell = hk.get("spell_as") or hk.get("tonic") or "C"
    out = []
    # key
    cands = ", ".join(f'{esc(c["name"])} {c.get("score", 0):.2f}' for c in (hk.get("histogram_top") or [])[:3])
    by = {"agree": "SheetSage2 and the note-count profile both say "
                   f'{esc(hk["name"])}.', "agent": "Set by agent review.", "user": "Set by you.",
          "chords (home chord + chord tones)": f'Decided by {ctx.term("chords_key_reader", "the chords")}.'}.get(
        hk.get("decided_by"), f'Key: {esc(_decided_words(hk.get("decided_by")))}.')
    if hk.get("tool_pick_before_chords"):
        by += f' The note count and SheetSage2 pointed to {esc(hk["tool_pick_before_chords"])} first; the chords moved it.'
    split = ""
    if key_readers_disagree(hk):
        rows = "".join(f'<tr><td>{esc(w)}</td><td>{esc(n)}</td><td>{esc(e)}</td></tr>' for w, n, e in key_readers(hk))
        split = (f' The {ctx.term("key_reader_disagreement", "key readers")} disagree:'
                 f'<table><tr><th>reader</th><th>says</th><th>evidence</th></tr>{rows}</table>')
    inkey = hk.get("chords_in_key_share")
    cf = hk.get("chord_fit") or {}
    inkey_txt = ""
    if cf and ch:
        fits = cf.get("in", 0) + cf.get("raised", 0) + cf.get("borrowed", 0)
        inkey_txt = (f' Every chord tone checked: {pct(cf.get("in", 0))} of chord time uses only the scale of {esc(hk["name"])}, '
                     f'{pct(cf.get("raised", 0))} the raised 7th of a minor key, {pct(cf.get("borrowed", 0))} borrowed chords, '
                     f'{pct(cf.get("outside", 0))} outside' + (": low, so either the key or the chords are off." if fits < 0.6 else "."))
    elif inkey is not None and ch:
        inkey_txt = (f' {pct(inkey)} of chord time sits inside the scale of {esc(hk["name"])}'
                     + (": low, so either the key or the chords are off." if inkey < 0.6 else "."))
    if hk.get("between"):
        inkey_txt += f' This copy sits far off A440, so the key reads between {esc(hk["between"][0])} and {esc(hk["between"][1])}.'
    dl = A.drone_line(track)
    if dl:
        out.append(finding(ctx, "drone", f'<span class="inf">~</span>{esc(hk.get("drone") or "drone")}', "inferred",
                           hk.get("confidence"), data=esc(dl) + "."))
    tu = track.get("tuning") or {}
    if tu.get("ref_hz"):
        out.append(finding(ctx, "tuning_offset", f'A = {tu["ref_hz"]} Hz ({int(round(tu["cents"])):+d} cents)', "measured",
                           data=esc(f'Measured from the spectral peaks. {(tu.get("grid") or {}).get("median_abs_cents", "?")} '
                                    f'cents median distance of the held notes from the 12-step grid.')))
        sp = tu.get("speed_flag")
        if sp:
            out.append(finding(ctx, "speed_flag", f'<span class="inf">~</span>{abs(sp["cents"]):.0f} cents off', "inferred",
                               None, data=esc(f'{sp.get("text")}. Play it x{sp.get("rate_to_upper")} or x{sp.get("rate_to_lower")} '
                                              f'to land on A440. {sp.get("why")}.')))
        ps = tu.get("pitch_set") or []
        if ps:
            rows_ = "".join(f'<tr><td>{esc(d.get("name"))}</td><td>{esc(d.get("degree") or "-")}</td><td class="n">{pct(d.get("share") or 0)}</td>'
                            f'<td class="n">{d.get("cents"):+.0f}</td><td>{"yes" if d.get("inflected") else ""}</td></tr>'
                            for d in sorted(tu.get("degrees") or [], key=lambda d: -d.get("share", 0)))
            th = (tu.get("third") or {}).get("text")
            out.append(finding(ctx, "pitch_set", esc(", ".join(f'{x["name"]} {x["cents"]:.0f}' + (" (drone)" if x.get("drone") else "")
                                                               for x in ps if isinstance(x.get("cents"), (int, float)))), "measured",
                               data=esc(f'Cents above {(tu.get("centre") or {}).get("name") or "the most-used note"}; a piano\'s '
                                        f'12 steps are multiples of 100'
                                        + (f'; measured on {A._on(tu["source"])}' if tu.get("source") else "") + '. '
                                        + (f'Third~: {th}. ' if th else "")
                                        + f'Sounding key: {tu.get("sounding_key") or "none"}; the key a player fingers is '
                                        f'unconfirmed. ')
                               + f'<table><tr><th>note</th><th>degree</th><th class="n">share</th><th class="n">cents off</th>'
                                 f'<th>inflected</th></tr>{rows_}</table>'))
    for sid, v in (track.get("voice_ranges") or {}).items():
        out.append(finding(ctx, "voice_range", f'<span class="inf">~</span>{esc(v.get("text"))}', "inferred", None,
                           data=esc(f'From {v.get("voiced_s")} s of held pitch on the {v.get("stem") or sid} stem: the 10th to '
                                    f'90th percentile and the median.')))
    out.append(finding(ctx, _key_entry(hk), f'<span class="inf">~</span>{esc(hk["name"])}', "inferred",
                       hk.get("confidence"), data=f'{by}{inkey_txt} Note-count profile, best matches: {cands} '
                       f'({ctx.term("cosine_score", "match score")}, not a probability).{split}'))
    rel = _relative_candidate(hk)
    if rel:
        out.append(finding(ctx, "relative_key_ambiguity", f'{esc(hk["name"])} or {esc(rel["name"])}', "inferred",
                           hk.get("confidence"), data=f'Both use the same seven notes. The readers hear '
                           f'{esc(hk["name"])} as home; {esc(rel["name"])} is the darker reading of the same notes.'))
    # roman numerals: the key's own chords
    dia = DIATONIC_MAJOR if hk.get("mode") != "minor" else DIATONIC_MINOR
    tpc = hk.get("tonic_pc", 0)
    suffix = {"maj": "", "min": "m", "dim": "dim"}
    row = " · ".join(f'{esc(rn)} {esc(theory.pc_name((tpc + iv) % 12, spell) + suffix[q])}' for iv, rn, q in dia)
    if hk.get("functional", True):   # a drone has a centre, not seven chords to move between
        out.append(finding(ctx, "roman_numerals", f'{esc(hk["name"])}', "inferred", hk.get("confidence"),
                           conf_note="follows the key",
                           data=f'The seven chords that belong to {esc(hk["name"])}: {row}.'))
    if A.loop_line(track):
        out.append(finding(ctx, "melody_letters", "letters from the sung melody", "measured", data=esc(A.loop_line(track)) + "."))
    if ch:
        # progressions per pattern
        rows, done = [], set()
        for s in track["sections"]:
            L = s.get("pattern") or "?"
            if L in done or not (s.get("tonality") or {}).get("tonal", True):
                continue
            done.add(L)
            seq = collapse([(c["label"], c.get("roman", "")) for c in section_chords(track, s)])
            if not seq:
                continue
            loop = find_loop(seq)
            seq_show = loop[0] if loop else seq[:10]
            rows.append(f'<tr><td>{esc(L)}</td><td>{esc(label_word(s.get("label")).lower())}</td>'
                        f'<td>{esc(" - ".join(b for _, b in seq_show))}{" (loop)" if loop else (" ..." if len(seq) > 10 else "")}</td>'
                        f'<td>{esc(" - ".join(a for a, _ in seq_show))}</td></tr>')
        out.append(finding(ctx, "chord_progression", f'{len(rows)} distinct', "inferred", hm.get("agreement", {}).get("full"),
                           conf_note="reader agreement",
                           data=f'<table><tr><th>pattern</th><th>first as</th><th>numerals</th><th>chords</th></tr>{"".join(rows)}</table>'))
        out += named_progressions(ctx, track)
        out += chord_colour(ctx, track)
        out.append(agreement_finding(ctx, track))
    nt = [s for s in track["sections"] if not (s.get("tonality") or {}).get("tonal", True)]
    out.append(finding(ctx, "tonality_gate", f'{len(track["sections"]) - len(nt)} of {len(track["sections"])} sections tonal',
                       "measured", data=("Every section has clear enough pitched sound to name chords." if not nt else
                                         "No chords named in: " + ", ".join(
                                             f'{esc(label_word(s.get("label")).lower())} at {mmss(s["start"])}' for s in nt) + ".")))
    light = theory_light(track)
    if light:
        return (f'<section id="harmony"><h2>Notes and chords</h2><p class="lede">Folded away: {esc(light)}. All of it '
                f'is {ctx.term("unconfirmed", "inferred")}.</p><details><summary>key and chord readings</summary>'
                f'{"".join(out)}</details></section>')
    return (f'<section id="harmony"><h2>Notes and chords</h2><p class="lede">Which notes and chords the song is built '
            f'from. All of it is {ctx.term("unconfirmed", "inferred")}: two readers, compared honestly.</p>{"".join(out)}</section>')


def named_progressions(ctx: Ctx, track: dict) -> list[str]:
    ch = track["harmony"]["chords"]
    if track["harmony"]["key"].get("mode") == "minor":
        return []
    seq = collapse([(core_roman(c.get("roman", "")), c) for c in ch])
    cores = [a for a, _ in seq]
    found = {"I_V_vi_IV": [], "ii_V_I": []}
    pop = ["I", "V", "vi", "IV"]
    rots = [pop[k:] + pop[:k] for k in range(4)]
    i = 0
    while i < len(cores):  # non-overlapping: one stretch of the loop counts once per 4 chords
        if any(cores[i:i + 4] == r_ for r_ in rots):
            found["I_V_vi_IV"].append(seq[i][1])
            i += 4
            continue
        i += 1
    for i in range(len(cores)):
        if cores[i:i + 3] == ["ii", "V", "I"]:
            found["ii_V_I"].append(seq[i][1])
    out = []
    for key, hits in found.items():
        if not hits:
            continue
        where = sorted({mmss(c["t0"]) for c in hits})
        first = hits[0]
        j = ch.index(first)
        n = 4 if key == "I_V_vi_IV" else 3
        sample = collapse([c["label"] for c in ch[j:j + 8]])[:n]
        out.append(finding(ctx, key, f'{len(hits)} time{"s" if len(hits) > 1 else ""}', "inferred",
                           track["harmony"].get("agreement", {}).get("full"), conf_note="reader agreement",
                           data=f'Heard as {esc(" - ".join(sample))}, at {esc(", ".join(where[:6]))}'
                                + (" ..." if len(where) > 6 else "") + "."))
    return out


def chord_colour(ctx: Ctx, track: dict) -> list[str]:
    hk, ch = track["harmony"]["key"], track["harmony"]["chords"]
    by_kind: dict[str, list[int]] = {}
    for i, c in enumerate(ch):
        for k in chord_kinds(c, hk):
            by_kind.setdefault(k, []).append(i)
    out = []
    order = ["borrowed_chord", "flat_VII", "secondary_dominant", "diminished_passing", "slash_chord", "sus_chord"]
    for k in order:
        idx = by_kind.get(k)
        if not idx:
            continue
        names = list(dict.fromkeys(f'{ch[i]["label"]} ({ch[i].get("roman", "")})' for i in idx))
        data = f'{esc(", ".join(names[:5]))}: {len(idx)} time{"s" if len(idx) > 1 else ""}, first at {mmss(ch[idx[0]]["t0"])}.'
        if k == "slash_chord":
            walk = _bass_walk(track, idx)
            if walk:
                data += f' Example: {walk}.'
        if k == "secondary_dominant":
            hit = sum(1 for i in idx if i + 1 < len(ch) and core_roman(ch[i + 1].get("roman", "")) ==
                      SECONDARY_TARGET.get(core_roman(ch[i].get("roman", ""))))
            data += f' It goes to the chord it points at {hit} of {len(idx)} times.'
        if k == "diminished_passing":
            pairs = list(dict.fromkeys(f'{ch[i - 1]["label"]} - {ch[i]["label"]} - {ch[i + 1]["label"]}'
                                       for i in idx if 0 < i < len(ch) - 1))
            if pairs:
                data += f' Heard as {esc(pairs[0])}.'
        out.append(finding(ctx, k, esc(names[0]), "inferred", _mean_agree(ch, idx), conf_note="reader agreement",
                           data=data))
    n7 = sum(1 for c in ch if "7" in (c.get("quality") or "") and not (c.get("quality") or "").startswith("sus"))
    if n7:
        kinds = list(dict.fromkeys(c["label"] for c in ch if "7" in (c.get("quality") or "")))
        out.append(finding(ctx, "seventh_chord", f'{n7} of {len(ch)} chords', "inferred",
                           track["harmony"].get("agreement", {}).get("full"), conf_note="reader agreement",
                           data=f'Mostly {esc(", ".join(kinds[:4]))}.'))
    return out


def _mean_agree(ch: list[dict], idx: list[int]) -> float | None:
    if all(ch[i].get("agree") is None for i in idx):
        return None  # one chord reader: no agreement to report
    return sum(1.0 if ch[i].get("agree") == "full" else 0.5 if ch[i].get("agree") == "root" else 0.0
               for i in idx) / max(1, len(idx))


def _bass_walk(track: dict, idx: list[int]) -> str:
    from . import theory
    ch = track["harmony"]["chords"]
    spell = track["harmony"]["key"].get("spell_as") or "C"
    for i in idx:
        if 0 < i < len(ch) - 1:
            a, b, c = ch[i - 1], ch[i], ch[i + 1]
            pa = a.get("bass_pc", a["root_pc"])
            pb = b.get("bass_pc", b["root_pc"])
            pc_ = c.get("bass_pc", c["root_pc"])
            d1, d2 = (pb - pa) % 12, (pc_ - pb) % 12
            if (d1 in (10, 11) and d2 in (10, 11)) or (d1 in (1, 2) and d2 in (1, 2)):
                notes = [theory.pc_name(p, spell) for p in (pa, pb, pc_)]
                return (f'{esc(a["label"])} - {esc(b["label"])} - {esc(c["label"])}: the lowest note walks '
                        f'{esc(", ".join(notes))}')
    return ""


def _tops(c: dict) -> str:
    return ", ".join(f"{t.get('label', '?')} {t.get('cos', 0):.2f}" for t in (c.get("template_top") or [])[:3])


def agreement_finding(ctx: Ctx, track: dict) -> str:
    hm = track["harmony"]
    ch, ag = hm["chords"], hm.get("agreement") or {}
    readers = hm.get("readers") or []
    if len(readers) < 2 or ag.get("full") is None:
        return finding(ctx, "chord_reader_agreement", "one reader", "unconfirmed",
                       data="Only the chord templates read this track, so every chord is unconfirmed.")
    dis = [c for c in ch if chord_status(c) == "no"]
    rows = "".join(
        f'<tr><td>{mmss(c["t0"])}</td><td>{esc(c["label"])}</td>'
        f'<td>{esc(_tops(c))}</td></tr>'
        for c in dis)
    table = (f'<details><summary>{len(dis)} chords where they disagree</summary><table><tr><th>at</th><th>SheetSage2</th>'
             f'<th>template best matches ({ctx.term("cosine_score", "match score")})</th></tr>{rows}</table></details>'
             if dis else "")
    return finding(ctx, "chord_reader_agreement",
                   f'full {pct(ag.get("full", 0))} · root {pct(ag.get("root", 0))} · {ag.get("segments", 0)} chords',
                   "measured", data=f'Both readers name the same chord {pct(ag.get("full", 0))} of the time, and the same '
                   f'bottom note {pct(ag.get("root", 0))} of the time. The template scores are a {ctx.term("cosine_score", "match score")} '
                   f'from 0 to 1, not a chance of being right.{table}')


def rhythm_part(ctx: Ctx, track: dict) -> str:
    rh = track["rhythm"]
    out = []
    if rh.get("pulse") == "free":
        trk, ph, nom = rh.get("tracked") or {}, rh.get("phrases") or {}, rh.get("nominal") or {}
        data = (f'The beat tracker found {trk.get("beats", 0)} beats, but only {pct(trk.get("regularity") or 0)} of the gaps '
                f'between them fit one pulse (a steady beat needs 55%), and they cover {pct(trk.get("cover") or 0)} of the '
                f'recording. Measured instead: {ph.get("n", 0)} phrases, the middle one {ph.get("median_s")} s long, and '
                f'{rh.get("onsets_per_s")} note starts a second while sounding. The remake files run on a ruler of '
                f'{nom.get("bpm", 120):.0f} per minute so they read in seconds; that number is not this music\'s speed.')
        return (f'<section id="rhythm"><h2>Rhythm</h2><p class="lede">No steady beat to count: time is stretched and held '
                f'by the performer.</p>{finding(ctx, "free_time", "no fixed speed, no count", "measured", data=data)}</section>')
    bpm = rh.get("bpm") or 0
    alt = rh.get("alt_tempo") or {}
    tm = [p["bpm"] for p in rh.get("tempo_map") or []]
    agree = (f'Beat This! and SheetSage2 both hear {bpm:.0f}.' if alt.get("relation") == "same"
             else f'SheetSage2 hears {alt.get("bpm", 0):.1f} ({esc(alt.get("relation"))}).' if alt else "One reader.")
    out.append(finding(ctx, "tempo_bpm", f'{bpm:.1f} BPM', "measured",
                       data=f'{agree} That is {bpm / 60:.2f} beats per second.'))
    feel_tempo = rh.get("feel_tempo")
    half = bpm / 2
    if alt.get("relation") in ("double", "half") or feel_tempo or bpm >= 150 or bpm <= 80:
        data = (f'A listener may tap along at {half:.0f} instead of {bpm:.0f}: same music, counted at half speed.'
                if bpm >= 150 else f'A listener may tap along at {bpm * 2:.0f} instead of {bpm:.0f}.')
        if feel_tempo:
            data += f' Review picked {feel_tempo["bpm"]:.0f} as the counting tempo.'
        out.append(finding(ctx, "half_double_time", f'{half:.0f} / {bpm:.0f}' if bpm >= 150 else f'{bpm:.0f} / {bpm * 2:.0f}',
                           "inferred", 0.5 if not feel_tempo else 0.75, data=data))
    tl = A.tempo_lines(track)
    trend = rh.get("tempo_trend") or {}
    if trend.get("trend") or (rh.get("tempo_drift") or 0) >= 0.05:
        curve = [v for _, v in (rh.get("tempo_curve") or [])]
        out.append(finding(ctx, "tempo_change", esc(trend.get("words") or f'{rh.get("tempo_stability")}, '
                                                    f'{rh.get("tempo_drift", 0) * 100:.1f}%'), "measured",
                           data=(_sparkline(curve) if len(curve) >= 3 else "") + esc(". ".join(tl)) + "."))
    if tm:
        spark = _sparkline(tm)
        out.append(finding(ctx, "tempo_map", f'{min(tm):.1f} - {max(tm):.1f} BPM, {esc(A.tempo_phrase(track) or "?")}',
                           "measured", data=f'{spark}Bar by bar over {len(tm)} bars'
                           + (f'; {len(rh.get("irregular_bars") or [])} bars have an odd length (usually the first and last)'
                              if rh.get("irregular_bars") else "") + ". "
                           + esc(". ".join(x for x in tl if not x.startswith("Tempo "))
                                 + (". " + A.odd_bars_line(track) if A.odd_bars_line(track) else "")) ))
    meter = rh.get("meter") or "?"
    out.append(finding(ctx, "meter_4_4" if meter == "4/4" else "bar_and_beat", esc(meter), "measured",
                       data=f'{rh.get("beats_per_bar", 4)} beats to the bar, {len(track.get("bars") or [])} bars.'))
    if rh.get("pickup_beats"):
        out.append(finding(ctx, "pickup", f'{rh["pickup_beats"]} beat{"s" if rh["pickup_beats"] > 1 else ""}', "measured",
                           data=f'The first downbeat is at {track["bars"][0]["t0"]:.2f} s.' if track.get("bars") else ""))
    fe = rh.get("feel") or {}
    if fe.get("offbeat_position") is not None:
        out.append(finding(ctx, "swing", f'{esc(fe.get("feel"))} ({fe["offbeat_position"]:.3f})', "measured",
                           data=f'Measured on {fe.get("n_offbeats", 0)} in-between notes, against beats refined to the onsets. '
                                f'0.50 is straight, 0.67 a full long-short swing. {esc(A.feel_line(track) or "")}.'))
    al = A.accent_lines(track)
    if al:
        out.append(finding(ctx, "accent_grouping", f'{len(al)} section{"s" if len(al) > 1 else ""}', "inferred", None,
                           conf_note="two readings agree",
                           data="<br>".join(esc(x) for x in al)))
    if fe.get("groove_ms") is not None:
        out.append(finding(ctx, "groove_ms", f'{fe["groove_ms"]:.1f} ms', "measured",
                           data=f'Typical distance from hits to the beat grid; the measurement resolution is '
                                f'{fe.get("resolution_ms", 0):.1f} ms.'))
    dp = drum_positions(track)
    sn, kk = dp.get("snare"), dp.get("kick")
    if sn and sn["on_beat"]:
        bp = sn["by_pos"]
        tot = sum(bp.values()) or 1
        share24 = (bp.get(1, 0) + bp.get(3, 0)) / tot
        dist = " · ".join(f'beat {p + 1}: {pct(bp.get(p, 0) / tot)}' for p in range(int(rh.get("beats_per_bar") or 4)))
        out.append(finding(ctx, "backbeat", ("yes" if share24 >= 0.6 else "no") + f', {pct(share24)} on 2 and 4',
                           "inferred", round(min(0.7, share24), 2), conf_note="drum sketch",
                           data=f'Snare hits by beat ({sn["on_beat"]} on the grid): {dist}.'))
    if kk and dp.get("drum_beats") and (track.get("sound") or {}).get("kick_on_beat_share") is None and A.electronic(track):
        # with a sound layer this finding lives in "How the sounds are built"
        share = kk["beats_hit"] / max(1, dp["drum_beats"])
        out.append(finding(ctx, "four_on_the_floor", ("yes" if share >= 0.6 else "no") + f', kick on {pct(share)} of beats',
                           "inferred", 0.5, conf_note="drum sketch",
                           data=f'{kk["hits"]} kick hits found across {dp["drum_beats"]} beats where the drums play.'))
    return (f'<section id="rhythm"><h2>Rhythm</h2><p class="lede">How fast, how it is counted, and how it feels.</p>'
            f'{"".join(out)}</section>')


def _sparkline(vals: list[float]) -> str:
    W, H = 420, 34
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 1.0)
    pts = " ".join(f'{W * i / max(1, len(vals) - 1):.1f},{H - 3 - (H - 6) * (v - lo) / span:.1f}' for i, v in enumerate(vals))
    return (f'<svg viewBox="0 0 {W} {H}" style="max-width:{W}px;margin:2px 0 8px" role="img" aria-label="tempo per bar">'
            f'<polyline points="{pts}" fill="none" stroke="#FF5D1F" stroke-width="1.4"/></svg>')


# --------------------------------------------------------------------------- how the sounds are built

def _sec_by_id(track: dict, sid: str | None) -> dict | None:
    return next((s for s in track["sections"] if s.get("id") == sid), None)


def _sec_words(s: dict | None) -> str:
    return f'the {label_word(s.get("label")).lower()} at {mmss(s["start"])}' if s else "an unknown section"


def _root_near(hz: float, tonic_pc: int) -> tuple[float, str]:
    """The key's home note in the octave nearest `hz`: (Hz, note name)."""
    import math
    from .sound import hz_note
    m = 69 + 12 * math.log2(hz / 440.0)
    k = min((round(m) + d for d in range(-6, 7) if (round(m) + d) % 12 == tonic_pc), key=lambda x: abs(x - m))
    f = 440.0 * 2 ** ((k - 69) / 12)
    return f, hz_note(f) or "?"


def _kick_svg(k: dict, root: tuple[float, str] | None) -> str:
    import math
    W, H = 560, 178
    x0, x1, y0, y1 = 54, 540, 18, 138
    tail, start, sweep = k["tail_hz"], k.get("start_hz"), k.get("sweep_ms")
    length = float(k.get("length_ms") or 300)
    tmax = max(100.0, length)
    fs = [f for f in (tail, start, root[0] if root else None) if f]
    fmin, fmax = max(15.0, min(fs) / 1.7), max(fs) * 1.5
    X = lambda ms: x0 + (x1 - x0) * min(ms, tmax) / tmax  # noqa: E731
    Y = lambda hz: y1 - (y1 - y0) * math.log(hz / fmin) / math.log(fmax / fmin)  # noqa: E731
    el = [f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="rgba(243,233,219,.14)"/>']
    step = 100 if tmax > 300 else 50
    for ms in range(0, int(tmax) + 1, step):
        el.append(f'<line x1="{X(ms):.1f}" y1="{y0}" x2="{X(ms):.1f}" y2="{y1}" stroke="rgba(243,233,219,.06)"/>'
                  f'<text x="{X(ms):.1f}" y="{y1 + 14}" font-size="9.5" fill="#A89B8C" text-anchor="middle">{ms}</text>')
    el.append(f'<text x="{x1}" y="{y1 + 30}" font-size="9.5" fill="#6F665C" text-anchor="end">ms after the hit</text>')
    el.append(f'<text x="0" y="{y0 + 4}" font-size="9.5" fill="#6F665C">pitch</text>'
              f'<text x="0" y="{y0 + 16}" font-size="9.5" fill="#6F665C">(Hz)</text>')
    if root:
        el.append(f'<line x1="{x0}" y1="{Y(root[0]):.1f}" x2="{x1}" y2="{Y(root[0]):.1f}" stroke="#A89B8C" '
                  f'stroke-dasharray="3 4" stroke-opacity=".6"/>'
                  f'<text x="{x1}" y="{Y(root[0]) + 13:.1f}" font-size="9.5" fill="#A89B8C" text-anchor="end">'
                  f'key home note {esc(root[1])} {root[0]:.0f} Hz</text>')
    pts = [(0.0, start), (float(sweep), tail), (length, tail)] if start and sweep else [(0.0, tail), (length, tail)]
    poly = " ".join(f"{X(t):.1f},{Y(f):.1f}" for t, f in pts)
    el.append(f'<polyline points="{poly}" fill="none" stroke="#FF5D1F" stroke-width="2" stroke-linejoin="round"'
              + ('' if start and sweep else ' stroke-dasharray="6 4"') + '/>')
    if start and sweep:
        el.append(f'<circle cx="{X(0):.1f}" cy="{Y(start):.1f}" r="3.2" fill="#FF5D1F"/>'
                  f'<text x="{X(0) + 8:.1f}" y="{Y(start) + 4:.1f}" font-size="10.5">starts {start:.0f} Hz</text>'
                  f'<circle cx="{X(sweep):.1f}" cy="{Y(tail):.1f}" r="3.2" fill="#FF5D1F"/>'
                  f'<text x="{X(sweep) + 8:.1f}" y="{Y(tail) - 8:.1f}" font-size="10.5">settles {tail:.0f} Hz '
                  f'({esc(k.get("tail_note") or "?")}) after {sweep:.0f} ms</text>')
    else:
        el.append(f'<text x="{X(0) + 8:.1f}" y="{Y(tail) - 8:.1f}" font-size="10.5">tail {tail:.0f} Hz '
                  f'({esc(k.get("tail_note") or "?")}); no clear sweep measured</text>')
    capped = length >= 600
    el.append(f'<line x1="{X(length):.1f}" y1="{Y(tail) - 10:.1f}" x2="{X(length):.1f}" y2="{Y(tail) + 10:.1f}" stroke="#F3E9DB"/>'
              f'<text x="{X(length) - 4:.1f}" y="{Y(tail) - 14:.1f}" font-size="9.5" fill="#A89B8C" text-anchor="end">'
              + ("still ringing at the window end" if capped else f"-30 dB at {length:.0f} ms") + '</text>')
    return (f'<svg viewBox="0 0 {W} {H}" style="max-width:{W}px;margin:4px 0 6px" role="img" '
            f'aria-label="Kick pitch over time">' + "".join(el) + "</svg>")


def _pump_svg(prof: list[float]) -> str:
    W, H = 560, 150
    x0, x1, y0, y1 = 54, 540, 14, 110
    lo = min(min(prof), -6.0)
    n = len(prof)
    bw = (x1 - x0) / n
    dip = prof.index(min(prof))
    el = []
    for i, v in enumerate(prof):
        h = max(1.0, (y1 - y0) * (v - lo) / -lo)
        fill = 'fill="#FF5D1F"' if i == dip else 'fill="#F3E9DB" fill-opacity=".35"'
        el.append(f'<rect x="{x0 + i * bw + 1:.1f}" y="{y1 - h:.1f}" width="{bw - 2:.1f}" height="{h:.1f}" rx="1" {fill}>'
                  f'<title>{i}/{n} of the beat: {v:+.1f} dB</title></rect>')
    el.append(f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="rgba(243,233,219,.14)"/>'
              f'<text x="0" y="{y0 + 8}" font-size="9.5" fill="#6F665C">0 dB</text>'
              f'<text x="0" y="{y1}" font-size="9.5" fill="#6F665C">{lo:.0f} dB</text>')
    for frac, word, anchor in ((0, "beat", "start"), (.25, "1/4", "middle"), (.5, "1/2", "middle"), (.75, "3/4", "middle"),
                               (1, "next beat", "end")):
        el.append(f'<text x="{x0 + (x1 - x0) * frac:.1f}" y="{y1 + 15}" font-size="9.5" fill="#A89B8C" '
                  f'text-anchor="{anchor}">{word}</text>')
    el.append(f'<text x="{x1}" y="{y1 + 32}" font-size="9.5" fill="#6F665C" text-anchor="end">'
              f'level of the music through one beat, averaged over every beat</text>')
    return (f'<svg viewBox="0 0 {W} {H}" style="max-width:{W}px;margin:4px 0 6px" role="img" '
            f'aria-label="Music level across one beat">' + "".join(el) + "</svg>")


def _kick_player(ctx: Ctx, track: dict, out: Path, errors: dict | None) -> str:
    from . import listen
    win = listen.kick_window(track)
    if not win:
        return ""
    s = _sec_by_id(track, win["section"])
    src = "drums and bass stems" if win["with_bass"] else "drums stem"
    what = (f'{win["seconds"]:.0f} seconds of the {src} from {mmss(win["t0"])}, just before '
            + (f'the loudest {ctx.term("drop", "drop")}' if win["drop"] else "the loudest section with drums")
            + f' ({esc(_sec_words(s))}).')
    if (out / "listen" / "kick.mp3").exists():
        body = f'<audio controls preload="none" src="listen/kick.mp3"></audio>'
    elif errors and "kick" in errors:
        body = f'<div class="what">Not rendered: {esc(errors["kick"])}</div>'
    else:
        return ""
    return (f'<div class="players"><div class="player"><div class="name">hear the kick</div>'
            f'<div class="what">{what}</div>{body}</div></div>')


def sound_part(ctx: Ctx, track: dict, out: Path, errors: dict | None = None) -> str:
    snd = track.get("sound")
    if not snd:
        return ""
    head_ = (f'<section id="sound"><h2>Sound design numbers</h2><p class="lede">The kick, the low end between '
             f'kicks, the pump and the lead synth, read from the separated {ctx.term("stems", "stems")}. Every number '
             f'here is a {ctx.term("measured_proxy", "measured proxy")}: measured on the audio, standing in for a '
             f'production choice the tool cannot see.</p>')
    if snd.get("error"):
        return head_ + f'<p class="lede">Not measured: {esc(snd["error"])}</p></section>'
    edm = A.electronic(track)
    if not edm:
        head_ = (f'<section id="sound"><h2>Sound design numbers</h2><p class="lede">The lowest drum hit, read from the '
                 f'separated {ctx.term("stems", "stems")}. Every number is a {ctx.term("measured_proxy", "measured proxy")}. '
                 f'<span class="inf">~</span>{ctx.term("production_character", "Production")}: '
                 f'{esc(A.character_line(track) or "no evidence of electronic production")}. So no dance-music readings '
                 f'(a kick tuned to the key, reverse bass, a lead-synth class) are made here.</p>')
        td = track.get("tuned_drums") or {}
        if td.get("text"):
            head_ += finding(ctx, "tuned_drum", f'<span class="inf">~</span>{esc(td["label"])}', "inferred", None,
                             conf_note=f'{td["tuned_hits"]} of {td["low_hits"]} low hits', data=esc(td["text"]) + ".")
    from .sound import hz_note, tail_vs_key
    hk = track["harmony"]["key"]
    dB, Hz = ctx.term("decibels", "dB"), ctx.term("hertz", "Hz")
    out_ = [_kick_player(ctx, track, out, errors)]
    k = snd.get("kick") or {}
    if k.get("tail_hz"):
        root = _root_near(k["tail_hz"], hk["tonic_pc"]) if hk.get("tonic_pc") is not None and hk.get("confidence") else None
        length = float(k.get("length_ms") or 0)
        ring = (f'at least {length:.0f} ms (the measuring window ends there)' if length >= 600 else f'{length:.0f} ms')
        val = (f'{k["start_hz"]:.0f} to {k["tail_hz"]:.0f} Hz in {k["sweep_ms"]:.0f} ms' if k.get("start_hz") and k.get("sweep_ms")
               else f'tail {k["tail_hz"]:.0f} Hz, no clear sweep')
        out_.append(finding(ctx, "kick_pitch_sweep", val, "proxy", data=(
            f'{_kick_svg(k, root)}The typical kick: the middle of the {k.get("n_kicks", "?")} kicks found, lined up '
            f'and averaged, measured on the {esc(k.get("measured_on") or "drums stem")}. It hits in '
            f'{k.get("attack_ms", 0):.1f} ms and rings for {ring} before falling 30 {dB}'
            + ('; a long tail like this works as a bass note.' if k.get("long_tail") else '.')
            + ' The line joins the measured points; the curve between them is not drawn.')))
        rel = tail_vs_key(k["tail_hz"], hk.get("tonic_pc")) if hk.get("confidence") else None
        if rel == "root":
            rel_txt = (f'It sits on the home note of <span class="inf">~</span>{esc(hk["name"])}, so '
                       f'<span class="inf">~</span>the kick was tuned to the key (the usual hardstyle habit).')
        elif rel:
            rel_txt = (f'It sits on the {esc(rel.replace("the root", "the home note"))} of <span class="inf">~</span>'
                       f'{esc(hk["name"])}' + (', which still fits the key.' if rel in ("fifth", "fourth") else
                                              ': not the home note. Either the kick was not tuned to this key, '
                                              'or the key reading is off.'))
        else:
            rel_txt = "No key to compare it with."
        if edm:
            out_.append(finding(ctx, "kick_tail_note", f'{esc(k.get("tail_note") or "?")} ({k["tail_hz"]:.1f} {Hz})', "proxy",
                                data=rel_txt + (f' A {ctx.term("semitone", "semitone")} is one piano key.'
                                                if rel and "semitone" in rel else "")))
        dist = k.get("distortion")
        if dist is not None:
            word = (f'{ctx.term("kick_distortion", "heavily distorted")}' if k.get("character") else
                    "below that line, so this reading does not call it distorted; snare and hat bleed in the stem "
                    "raise this number too, so small values prove nothing")
            drive = _kick_drive(ctx.inst["insts"])
            second = (f' The kick rebuild under What it\'s made of needed {drive:.0f} {dB} of drive to match the sample, '
                      f'which reads it the other way: <span class="inf">~</span>distorted.'
                      if drive is not None and drive >= 20 and not k.get("character") else "")
            out_.append(finding(ctx, "kick_distortion", f'{dist:.3f}' + (" · heavily distorted" if k.get("character") else ""),
                                "proxy", data=f'Share of the kick body\'s energy above its own second '
                                f'{ctx.term("harmonics", "harmonic")}. A clean {ctx.term("sine_wave", "sine wave")} kick '
                                f'is near 0; above 0.15 counts as heavily distorted here. This one: {word}.{second}'))
    rb = snd.get("reverse_bass") or {}
    if rb and edm:
        if rb.get("share") is None:
            data = "Too few gaps between kicks to measure."
        else:
            data = (f'In {pct(rb["share"])} of the gaps between kicks the low end swells by more than 3 {dB} into the '
                    f'next kick (typical change {signed(rb.get("rise_db") or 0)} {dB}). Over 40% counts as reverse bass.')
        out_.append(finding(ctx, "reverse_bass", ("yes" if rb.get("detected") else "no")
                            + (f', {pct(rb["share"])} of gaps' if rb.get("share") is not None else ""), "proxy", data=data))
    share = snd.get("kick_on_beat_share")
    if share is not None and edm:   # "is it four on the floor" is a dance-music question (AUDIO.md keeps the number)
        dp = drum_positions(track)
        kk = dp.get("kick")
        extra = (f' Counting only bars where the drums play, the kick lands on {pct(kk["beats_hit"] / max(1, dp["drum_beats"]))} '
                 f'of beats.' if kk and dp.get("drum_beats") else "")
        if snd.get("kick_on_beat_share_in_loud_sections") is not None:
            extra += (f' In the loud sections (drops and loud choruses) it is '
                      f'{pct(snd["kick_on_beat_share_in_loud_sections"])}, the number that answers "is it four on the floor".')
        out_.append(finding(ctx, "four_on_the_floor", f'kick on {pct(share)} of beats', "proxy", data=(
            f'Share of every beat in the song with a kick within 50 ms of it. A club four on the floor sits near 90% '
            f'while the drums play; sections without drums pull the whole-song number down.{extra}')))
    sc = snd.get("sidechain") or {}
    if sc.get("depth_db") is not None and (edm or sc.get("pumping")):
        frac = sc.get("dip_at_beat_fraction") or 0
        if sc.get("pumping"):
            verdict = (f'It ducks {sc["depth_db"]:.1f} {dB} right after the beat: <span class="inf">~</span> the '
                       f'{ctx.term("sidechain_pump", "sidechain")} shape.')
        elif sc["depth_db"] <= 3:
            verdict = f'It moves only {sc["depth_db"]:.1f} {dB} across the beat: no clear pump.'
        else:
            verdict = (f'It moves {sc["depth_db"]:.1f} {dB}, but the low point is {pct(frac)} of the way through the beat, '
                       f'not right after the kick, so it is not the duck-after-the-kick shape.')
        svg = _pump_svg(sc["profile_db"]) if len(sc.get("profile_db") or []) >= 4 else ""
        out_.append(finding(ctx, "sidechain_pump", f'{sc["depth_db"]:.1f} {dB} · ' + ("pumping" if sc.get("pumping") else "no pump"),
                            "proxy", data=f'{svg}Level of the music (every stem except drums, vocals and bass) through one '
                            f'beat, averaged over every beat; the orange bar is the lowest point. {verdict}'))
    ls = (snd.get("lead_synth") or {}) if edm else {}
    if ls.get("class"):
        key = next((v for pre, v in SYNTH_KEY if ls["class"].startswith(pre)), None)
        s = _sec_by_id(track, ls.get("section"))
        f0 = ls.get("f0_hz")
        val = f'<span class="inf">~</span>{ctx.term(key, ls["class"]) if key else esc(ls["class"])}'
        out_.append(finding(ctx, key or "harmonics", val, "proxy", data=(
            f'Read where the other-sounds stem is loudest, {esc(_sec_words(s))}. That stem holds every synth at once, '
            f'so this is the blend, led by its loudest layer. '
            + (f'Base pitch {f0:.0f} {Hz} ({esc(hz_note(f0) or "?")}); ' if f0 else "")
            + f'{ctx.term("harmonics", "harmonic")} richness {ls.get("harmonic_richness", 0):.2f}, even/odd balance '
            f'{ls.get("even_odd_ratio", 0):.2f}, smear {ls.get("smear", 0):.2f}. Rule: richness under 0.3 is a sine, '
            f'even harmonics under 0.35 of the odd ones a square, smear over 0.45 a supersaw, else a saw.')))
    elif ls:
        out_.append(finding(ctx, "harmonics", "no steady tone to read", "proxy",
                            data="The other-sounds stem had no sustained pitched layer loud enough to classify."))
    return head_ + "".join(out_) + "</section>"


def mix_part(ctx: Ctx, track: dict) -> str:
    mx, pr = track.get("mix") or {}, track.get("probe") or {}
    out = []
    if mx.get("lufs") is not None:
        diff = mx["lufs"] + 14
        out.append(finding(ctx, "lufs", f'{mx["lufs"]:.1f} LUFS', "measured",
                           data=(f'{diff:.1f} dB louder than the -14 streaming services play at, so they turn it down by about that much.'
                                 if diff > 0.5 else "At or below the streaming level, so it plays as mastered.")))
    if mx.get("true_peak_dbtp") is not None:
        tp = mx["true_peak_dbtp"]
        clip = mx.get("clipped_samples")
        cl = mx.get("clipping") or {}
        on = mx.get("measured_on") or {}
        out.append(finding(ctx, "true_peak", f'{tp:+.1f} dBTP', "measured",
                           data=("Above 0: it can clip on playback or conversion." if tp > 0 else
                                 "Under 0 but above -1: little headroom." if tp > -1 else "Leaves the usual headroom.")
                           + (f' Measured on a {esc(on["decode"])} decode of the file itself.' if on.get("decode") else "")
                           + (f' Clipping: {esc(cl["reading"])}.' if cl.get("reading") else
                              f' {clip} samples sit at full scale on the int16 work copy (an older count).' if clip else "")))
    ov = mx.get("overshoot") or {}
    if ov.get("samples"):
        out.append(finding(ctx, "codec_overshoot", f'{ov["samples"]} samples over full scale', "measured",
                           data=esc(f'Sample peak {ov.get("peak_dbfs")} dBFS. {ov.get("where")}.')))
    ls_ = mx.get("lufs_s") or {}
    if ls_:
        out.append(finding(ctx, "short_term_loudness", f'{ls_.get("p10")} to {ls_.get("p90")} LUFS-S', "measured",
                           data=f'10th to 90th percentile of the 3-second loudness, median {ls_.get("p50")}, loudest '
                                f'{ls_.get("max")}: the same meter as the overall figure, so the two can be compared.'))
    if mx.get("plr_db") is not None:
        ps = mx.get("psr_db") or {}
        out.append(finding(ctx, "plr_psr", f'PLR {mx["plr_db"]:.1f} dB' + (f' · PSR {ps.get("median")} dB' if ps else ""),
                           "measured", data=esc("; ".join(x for x in A.mix_lines(track) if x.startswith(("PLR", "PSR")))) + "."))
    if mx.get("lra") is not None:
        out.append(finding(ctx, "lra", f'{mx["lra"]:.1f} LU', "measured",
                           data="Small range: loud the whole way through." if mx["lra"] < 6 else
                           "Moderate range." if mx["lra"] < 12 else "Wide range: quiet and loud parts differ a lot."))
    if mx.get("crest_db") is not None:
        out.append(finding(ctx, "crest_factor", f'{mx["crest_db"]:.1f} dB', "measured",
                           data=f'Peaks {mx["crest_db"]:.1f} dB above the average level (average {mx.get("rms_dbfs", 0):.1f} dB).'))
    st = mx.get("stereo") or {}
    if st:
        out.append(finding(ctx, "stereo_width", f'width {st.get("width", 0):.2f} · correlation {st.get("corr", 0):.2f}',
                           "measured", data="Mono." if st.get("mono") else "Real stereo: the two sides differ."))
    bands = mx.get("bands") or []
    sub = next((b for b in bands if b.get("band") == "sub"), None)
    if sub:
        is_mono = sub.get("corr", 0) >= 0.9
        out.append(finding(ctx, "mono_bass", ("yes" if is_mono else "no") + f', sub correlation {sub["corr"]:.2f}',
                           "measured", data=f'Below {sub["hz"][1]} {ctx.term("hertz", "Hz")} the width is {sub.get("width", 0):.2f}'
                           + (" against " + f'{max(b.get("width", 0) for b in bands):.2f} at the widest band.' if bands else ".")))
    if bands:
        top = max(b.get("level_db", -99) for b in bands)
        rows = "".join(
            f'<tr><td>{esc(b["band"])}</td><td>{b["hz"][0]}-{b["hz"][1]} Hz</td><td class="n">{b.get("level_db", 0):.1f} dB</td>'
            f'<td><span class="bar" style="width:{max(2, int(6 * (40 + b.get("level_db", -40) - top)))}px"></span></td>'
            f'<td class="n">{b.get("width", 0):.2f}</td></tr>' for b in bands)
        loudest = max(bands, key=lambda b: b.get("level_db", -99))
        out.append(finding(ctx, "spectral_balance", f'peak band: {esc(loudest["band"])}', "measured",
                           data=f'<table><tr><th>band</th><th>range</th><th class="n">level</th><th></th><th class="n">width</th></tr>{rows}</table>'))
    if (track.get("tuning") or {}).get("ref_hz"):
        pass   # the reference pitch has its own finding under Notes and chords
    elif mx.get("tuning_cents") is not None:
        c = mx["tuning_cents"]
        out.append(finding(ctx, "tuning_offset", f'{c:+.0f} cents', "measured",
                           data=f'A = {440 * 2 ** (c / 1200):.1f} {ctx.term("hertz", "Hz")} instead of 440. Corrected before naming notes.'))
    lp = pr.get("lowpass") or {}
    codec = f'{pr.get("codec", "?")}, {pr.get("bitrate_kbps", "?")} kbps'
    if lp:
        cliff = lp.get("cliff")
        out.append(finding(ctx, "lossy_cutoff", (f'wall at {lp.get("hz", 0) / 1000:.1f} kHz' if cliff else "none found"),
                           "measured", data=(f'{esc(codec)}. ' + (
                               "The high end was cut by an encoder: treat high-frequency and loudness numbers as describing this copy."
                               if cliff or pr.get("transcoded") else
                               ("Lossless file with full bandwidth." if not pr.get("lossy") else "Lossy file, but no hard wall found.")))))
    return (f'<section id="mix"><h2>Mix and master</h2><p class="lede">How loud, how wide, how bright: measured on the '
            f'file itself.</p>{"".join(out)}</section>')


def remake_part(ctx: Ctx, track: dict, out: Path) -> str:
    rows, seen = [], set()

    def link(rel: str, what: str):
        p = out / rel
        if p.exists() and rel.lower() not in seen:  # Windows globs are case-insensitive: *.RPP == *.rpp
            seen.add(rel.lower())
            rows.append(f'<a href="{esc(rel)}">{esc(rel)}</a> <span class="missing">{esc(what)}</span>')

    for p in sorted(out.glob("*.mmp")):
        link(p.relative_to(out).as_posix(), "LMMS project: the remake, ready to open")
    link("remake/instruments/", "every extracted instrument: one folder each with sample, rebuild and patch")
    link("remake/instruments/kit.sfz", "every extracted instrument on its own key (SFZ kit)")
    link("remake/instruments/README.txt", "the instruments folder: samples, rebuilds and patches, and how to load them")
    link("remake/kit/", "DAW-ready folder: the stems as audio plus the MIDI parts")
    link("remake/kit/README.txt", "what is in that folder")
    for name, what in (("full", "every part in one file, with tempo map and section markers"),
                       ("melody", "lead tune (sketch)"), ("bass", "bass line"), ("chords", "chords, close voicing"),
                       ("drums", "drums (sketch)")):
        link(f"remake/midi/{name}.mid", what)
    for p in sorted(out.glob("*.RPP")) + sorted(out.glob("*.rpp")):
        link(p.relative_to(out).as_posix(), "REAPER project: stems as guide tracks, MIDI on stock synths")
    for p in sorted(out.glob("remake/keys/*-piano.mid")):
        link(p.relative_to(out).as_posix(), "two-hand piano part for Keys")
    for p in sorted(out.glob("remake/prompts*.md")) + sorted(out.glob("remake/prompts/*.md")):
        link(p.relative_to(out).as_posix(), "AI-music prompt plan, text only")
    link("AUDIO.md", "the full breakdown an agent reads")
    if not rows:
        rows.append('<span class="missing">No remake files yet.</span>')
    align = ""
    try:
        from .remake.midi import Clock
        clk = Clock(track)
        if clk.first_bar_index:
            align = (f'<p>Drop the original audio at the very start of the project and everything lines up. The '
                     f'{ctx.term("pickup", "pickup")} gets its own short bar, so song bar 1 is DAW bar '
                     f'{clk.first_bar_index + 1}.</p>')
    except Exception:  # alignment note is a nicety; never fail the report over it
        align = ""
    lmms = ", an LMMS project" if any(out.glob("*.mmp")) else ""
    audition_link = ""
    if (out / "audition/comparison.json").is_file():
        from .audition import files
        if (files(out) or {}).get("player"):
            audition_link = '<p><a href="audition/index.html">Compare the original and the LMMS renders by ear</a></p>'
    return (f'<section id="remake"><h2>Remake</h2><p class="lede">Files to rebuild the song: the instruments as '
            f'samples and synth patches{lmms}, {ctx.term("midi", "MIDI")} with the real '
            f'{ctx.term("tempo_map", "tempo map")}, a piano part.</p>'
            f'{audition_link}{align}<div class="files">{"<br>".join(rows)}</div></section>')


def passes_part(out: Path) -> str:
    lines = read_passes(out)
    if not lines:
        return ""
    return (f'<details><summary>refine pass history ({len(lines)})</summary><pre>'
            + esc("\n".join(json.dumps(x, ensure_ascii=False) for x in lines)) + "</pre></details>")


# Dance-music terms: in "Words used here" only on electronic music (track["character"]), or where the page itself links
# one. On a folk band, an anthem or a 1925 record a stray word ("the full breakdown", "as in a hardstyle kick") must
# not pull in a definition that frames the music as EDM.
DANCE_KEYS = ("hardstyle", "drop", "lift", "breakdown", "dip", "build", "sidechain_pump", "four_on_the_floor",
              "reverse_bass", "supersaw")


def glossary(ctx: Ctx, body_text: str, electronic: bool = True, body_html: str = "") -> str:
    keys = list(ctx.used)
    for k in jargon_hits(body_text).values():
        if k not in keys:
            ctx.entry(k)
            keys.append(k)
    if not electronic:
        keys = [k for k in keys if k not in DANCE_KEYS or f'href="#g-{k}"' in body_html]
    order = list(ctx.ex)
    keys.sort(key=lambda k: order.index(k))
    items = "".join(
        f'<div class="g" id="g-{esc(k)}"><div><h3>{esc(ctx.ex[k]["title"])}</h3><span class="tag">{esc(ctx.ex[k]["tag"])}</span></div>'
        f'<div><p>{esc(ctx.ex[k]["plain"])}</p><p class="why">{esc(ctx.ex[k]["why_it_sounds_that_way"])}</p></div></div>'
        for k in keys)
    return f'<section id="words"><h2>Words used here</h2><p class="lede">Every term on this page, in plain language.</p>{items}</section>'


def machine_part(track: dict, listen: dict | None) -> str:
    rh = {k: v for k, v in track["rhythm"].items() if k not in ("beats", "downbeats", "tempo_map")}
    hm = {k: v for k, v in track["harmony"].items() if k not in ("chords", "chroma_hist")}
    data = {"schema": track.get("schema"), "tool": track.get("tool"), "source": track.get("source"),
            "probe": track.get("probe"), "mix": track.get("mix"), "rhythm": rh, "harmony": hm,
            "form": track.get("form"), "stems": {"model": track.get("stems", {}).get("model"),
                                                 "presence": track.get("stems", {}).get("presence")},
            "notes": track.get("notes"), "flags": track.get("flags"), "readers": track.get("readers"),
            "refine": track.get("refine"), "review": track.get("review"), "review_unsure": track.get("review_unsure"),
            "analysis": track.get("analysis"), "sound": track.get("sound"), "listen": listen}
    return (f'<section id="machine"><h2>Machine data</h2><details><summary>track.json summary (beats, chords and '
            f'notes are in track.json and AUDIO.md)</summary><pre>{esc(json.dumps(data, ensure_ascii=False, indent=1))}</pre>'
            f'</details></section>')


# --------------------------------------------------------------------------- what it's made of (instruments)
# The instrument lab (rea_audio.instruments) cuts every instrument it can find out of the stems, fits a
# small synth patch to each, and writes remake/instruments/. The page leads with that inventory: the
# sound in the song, the sample, the rebuild, and how the rebuild is made. Roles are inferred (~); the
# patch is a model of the sound, not the producer's preset.

INST_GROUPS = (("kit", "The kit", ("kick", "pitched kick tail", "snare-clap", "hat", "ride-crash", "tom", "perc")),
               ("low", "Low end", ("sub bass", "bass", "reverse bass")),
               ("lead", "Leads and synths", ("lead", "screech", "pluck", "stab", "pad")),
               ("guitar", "Guitar", ("guitar",)), ("keys", "Keys", ("piano/keys",)),
               ("voice", "Voice", ("vocal", "vocal chop")), ("fx", "Effects", ("riser-FX", "impact", "FX")),
               ("sfx", "Sounds", ("sfx-thump", "sfx-noise", "sfx-click", "sfx-tonal")))
RARE_ROLES = ("riser-FX", "impact")  # a song has a handful of these: one hit in a section counts
NUM_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


def load_instruments(track: dict, out: Path) -> dict:
    """{"insts": [...], "dropped": [...], "kind", "error"}: the full manifest on disk, else the compact
    list in track.json (no per-section hit counts, no patch), else empty."""
    from . import listen
    man, _ = listen.instruments_manifest(out)
    if man:
        insts = []
        for i in man.get("instruments") or []:   # per-section counts from the hit times, against today's sections
            if isinstance(i, dict) and track.get("kind") != "sfx" and track.get("sections"):
                i = {**i, "where": {**(i.get("where") or {}), "sections": A.inst_sections(track, i)}}
            insts.append(i)
        return {"insts": insts, "dropped": man.get("dropped") or [], "kind": man.get("kind")}
    ti = track.get("instruments") or {}
    insts = []
    for x in ti.get("list") or []:
        insts.append({"id": x.get("id"), "role": None, "label": x.get("role") or "?", "stem": x.get("stem"),
                      "hits": x.get("hits") or 0, "why": x.get("why") or "", "sfz_key": x.get("sfz_key"),
                      "pitch": {"note": x.get("pitch")} if x.get("pitch") else None,
                      "where": {"sections": [{"id": s, "hits": None} for s in x.get("sections") or []],
                                "first": x.get("first"), "last": x.get("last")},
                      "recreation": {"match": x.get("match")}, "sample": {"sample": x.get("sample")}})
    return {"insts": insts, "dropped": [], "kind": ti.get("kind"), "error": ti.get("error")}


def _role(i: dict) -> str:
    return i.get("role") or (i.get("label") or "").split("~")[0].strip()


def inst_name(i: dict) -> str:
    """Short plain name for a row: 'kick', 'pitched kick tail', 'riser' (no ~, no aside)."""
    n = (i.get("label") or _role(i) or "?").split("~")[0].split(" (")[0].strip()
    if len(n) > 18:
        n = {"screech": "screech", "riser-FX": "riser"}.get(_role(i), n[:18])
    return n


def inst_label(i: dict) -> str:
    """The label as HTML, its ~ marked."""
    return esc(i.get("label") or "?").replace("~", '<span class="inf">~</span>')


def _inst_secs(i: dict) -> dict[str, int | None]:
    return {s["id"]: s.get("hits") for s in (i.get("where") or {}).get("sections") or []}


def plays_in(i: dict, sid: str) -> bool:
    n = _inst_secs(i).get(sid, 0)
    if n is None:  # compact list: present, count unknown
        return True
    return n >= (1 if _role(i) in RARE_ROLES else 2)


def _patch(i: dict) -> dict:
    return (i.get("recreation") or {}).get("patch") or {}


def _kick_drive(insts: list[dict]) -> float | None:
    k = next((i for i in insts if _role(i) == "kick"), None)
    return _patch(k).get("drive_db") if k else None


def _drive_words(db: float) -> str:
    return ("pushed hard into distortion" if db >= 20 else "with some distortion" if db >= 8
            else "clean, almost no distortion")


def built_words(patch: dict, sfx: bool = False) -> str:
    """The fitted patch as one plain sentence (no knob names): what to build, not how to set it.
    `sfx`: a sound clip, so a snare-type patch is a tone under noise, never a 'drum'."""
    from .sound import hz_note
    p, t = patch, patch.get("type")
    try:
        if t == "kick":
            move = "dropping" if p["pitch_start_hz"] > p["pitch_end_hz"] else "rising"
            return (f'a sine wave {move} from {p["pitch_start_hz"]:.0f} to {p["pitch_end_hz"]:.0f} Hz '
                    f'({hz_note(p["pitch_end_hz"]) or "?"}) in {p["sweep_ms"]:.0f} ms, {_drive_words(p["drive_db"])}'
                    + (", with a click on top" if p.get("click_db", -60) >= -30 else "")
                    + f'; about {p.get("length_ms", 0):.0f} ms long')
        if t == "snare":
            tone = ("a faint" if p["body_db"] < -15 else "a") + f' {p["body_hz"]:.0f} Hz {"tone" if sfx else "drum tone"}'
            return (f'{tone} under a burst of noise around {p["noise_hz"] / 1000:.1f} kHz, the noise fading in '
                    f'{p["noise_decay_ms"]:.0f} ms, {_drive_words(p["drive_db"])}')
        if t == "clap":
            n = int(p["bursts"])
            return (f'{NUM_WORDS.get(n, str(n)) if n > 1 else "one"} quick burst{"s" if n > 1 else ""} of noise '
                    + (f'{p["spacing_ms"]:.0f} ms apart, ' if n > 1 else "")
                    + f'centred around {p["noise_hz"] / 1000:.1f} kHz, then a {p["tail_decay_ms"]:.0f} ms tail')
        if t == "hat":
            return (f'white noise with everything below {p["highpass_hz"] / 1000:.1f} kHz cut, fading in '
                    f'{p["decay_ms"]:.0f} ms' + (", with a metallic ring" if p.get("metal_db", -40) > -20 else ""))
        if t == "riser":
            top = p["cutoff_start_hz"] * 2 ** p["sweep_oct"]
            return (f'noise through a resonant filter that sweeps up from {p["cutoff_start_hz"]:.0f} to {top:.0f} Hz '
                    f'while it swells in')
        if t == "tonal":
            from .synth import WAVES
            wave = p.get("wave_name") or WAVES[int(p.get("wave", 0))]
            v = int(p.get("voices", 1))
            osc = (f'{NUM_WORDS.get(v, str(v))} {wave} waves slightly out of tune with each other '
                   f'({p["detune_cents"]:.0f} cents apart)' if v > 1 and p.get("detune_cents", 0) >= 3
                   else f'a {wave} wave')
            note = p.get("note") or hz_note(p.get("f0_hz") or 0) or "?"
            txt = f'{osc} playing {note}'
            if p.get("cutoff_hz", 20000) < 12000:
                txt += f', through a low-pass at {p["cutoff_hz"]:.0f} Hz'
            txt += (", starting at once" if p.get("attack_ms", 0) < 10 else f', fading in over {p["attack_ms"]:.0f} ms')
            txt += (" and holding" if p.get("sustain", 0) >= 0.5 else f' and dying away in {p["decay_ms"]:.0f} ms')
            txt += f', {_drive_words(p.get("drive_db", 0))}'
            g = p.get("glide_st", 0)
            if abs(g) >= 0.5:
                txt += (f'; each note slides in from {abs(g):.0f} semitone{"s" if abs(g) >= 1.5 else ""} '
                        f'{"below" if g < 0 else "above"} over {p.get("glide_ms", 0):.0f} ms')
            return txt
    except (KeyError, TypeError, ValueError, IndexError):
        return ""
    return ""


def _rebuild_words(m: float) -> str:
    return ("close: hard to tell apart" if m >= 0.85 else "good: the same character, details differ" if m >= 0.7
            else "rough: the right shape, not the detail; start from the sample" if m >= 0.55
            else "poor: one simple synth cannot copy it; use the sample")


def _knob_table(patch: dict) -> str:
    from .synth import SPECS, WAVES
    spec = SPECS.get(patch.get("type") or "", {})
    rows = []
    if patch.get("f0_hz"):
        rows.append(f'<tr><td>pitch</td><td>{patch["f0_hz"]:.1f} Hz ({esc(patch.get("note") or "?")})</td>'
                    f'<td>the note the sample plays</td></tr>')
    for k, (_lo, _hi, sc, unit, words) in spec.items():
        if k not in patch:
            continue
        v = patch[k]
        val = WAVES[int(v)] if k == "wave" else (f"{v:.0f}" if sc == "int" or abs(v) >= 100 else f"{v:.2f}".rstrip("0").rstrip("."))
        rows.append(f'<tr><td>{esc(k.replace("_", " "))}</td><td>{esc(val)} {esc(unit if k != "wave" else "")}</td>'
                    f'<td>{esc(words)}</td></tr>')
    return f'<table><tr><th>knob</th><th>value</th><th>what it does</th></tr>{"".join(rows)}</table>' if rows else ""


def _strip(i: dict, track: dict, dur: float, kind: str) -> str:
    """One thin row over the whole song: where this instrument plays. Song: per section, brighter =
    more hits per second. Sound clip: the stretches of hits."""
    W, H, x0 = 1000, 22, 0
    X = lambda t: x0 + (W - x0) * max(0.0, min(dur, t)) / max(dur, 1e-6)  # noqa: E731
    el = [f'<rect x="0" y="5" width="{W}" height="12" fill="none" stroke="rgba(243,233,219,.10)"/>']
    wh = i.get("where") or {}
    if kind == "sfx" or not track.get("sections"):
        for a, b in wh.get("spans") or []:
            el.append(f'<rect x="{X(a):.1f}" y="5" width="{max(3.0, X(b) - X(a)):.1f}" height="12" fill="#FF5D1F" '
                      f'fill-opacity=".85"><title>{a:.2f}-{b:.2f} s</title></rect>')
    else:
        secs = {s["id"]: s for s in track["sections"]}
        dens = {}
        for sid, n in _inst_secs(i).items():
            s = secs.get(sid)
            if s and plays_in(i, sid):
                dens[sid] = (n or 1) / max(0.5, s["end"] - s["start"])
        top = max(dens.values(), default=1.0)
        for sid, d in dens.items():
            s = secs[sid]
            op = 0.25 + 0.75 * d / top
            el.append(f'<rect x="{X(s["start"]) + .5:.1f}" y="5" width="{max(1.0, X(s["end"]) - X(s["start"]) - 1):.1f}" '
                      f'height="12" fill="#FF5D1F" fill-opacity="{op:.2f}"><title>{esc(label_word(s.get("label")))} '
                      f'{mmss(s["start"])}: {_inst_secs(i)[sid] if _inst_secs(i)[sid] is not None else "some"} hits</title></rect>')
    return (f'<svg class="strip" viewBox="0 0 {W} {H}" preserveAspectRatio="none" role="img" '
            f'aria-label="Where {esc(inst_name(i))} plays">' + "".join(el) + "</svg>")


def _inst_files(i: dict, out: Path) -> str:
    smp = i.get("sample") or {}
    links = []
    for k, what in (("sample", "sample.wav"), ("best_hit", "best_hit.wav"), ("recreated", "recreated.wav"),
                    ("patch", "patch.json")):
        rel = smp.get(k)
        if rel and (out / rel).exists():
            links.append(f'<a href="{esc(rel)}">{esc(what)}</a>')
    sfz = f'remake/instruments/{i.get("id")}/instrument.sfz'
    if i.get("id") and (out / sfz).exists():
        links.append(f'<a href="{esc(sfz)}">instrument.sfz</a>')
    return f'<div class="files">{" · ".join(links)}</div>' if links else ""


def _inst_card(ctx: Ctx, i: dict, track: dict, out: Path, errors: dict | None, dur: float, kind: str) -> str:
    from . import listen
    smp, rc = i.get("sample") or {}, i.get("recreation") or {}
    patch = _patch(i)
    wh = i.get("where") or {}
    t = (lambda x: f"{x:.2f} s") if kind == "sfx" or dur < 120 else mmss
    left = [f'<span class="num">{esc((i.get("id") or "?").split("-")[0])}</span>{i.get("hits", 0)} hits']
    if wh.get("first") is not None:
        left.append(f'{t(wh["first"])} to {t(wh["last"])}')
    left.append("the whole clip" if i.get("stem") == "clip" else f'{esc(i.get("stem") or "?")} {ctx.term("stems", "stem")}')
    if (i.get("pitch") or {}).get("note"):
        left.append(f'pitch {esc(i["pitch"]["note"])}')
    if i.get("sfz_key") is not None:
        left.append(f'kit key {i["sfz_key"]}')
    # three players: in the song / cut out / rebuilt
    win = listen.instrument_window(i)
    at = smp.get("best_hit_at_s")
    p_song = _player("in the clip" if kind == "sfx" else "in the song", (f'{win[1]:.0f} s of the original around the hit at {t(at)}' if win and at is not None
                                     else "the original around this sound"),
                     f'listen/inst-{i.get("id")}.mp3', out, errors, f'inst-{i.get("id")}')
    how = (smp.get("from") or "").split(" (")[0]
    p_cut = _player("cut out", f'The {ctx.term("instrument_sample", "sample")}'
                    + (f': {esc(how)}' if how else "") + (f', {smp["length_ms"]:.0f} ms' if smp.get("length_ms") else ""),
                    smp.get("sample") or "", out, errors, "-") if smp.get("sample") else ""
    p_reb = ""
    if smp.get("recreated") and rc.get("match") is not None:
        p_reb = _player("rebuilt", f'<span class="inf">~</span>The synth {ctx.term("synth_patch", "patch")} below, '
                        f'{ctx.term("rebuild_match", "match")} {rc["match"]:.2f}', smp["recreated"], out, errors, "-")
    elif rc.get("skipped"):
        p_reb = (f'<div class="player"><div class="name">rebuilt</div><div class="what">No synth rebuild: '
                 f'{esc(rc["skipped"])}.</div></div>')
    players = p_song + p_cut + p_reb
    body = [f'<h3>{inst_label(i)}</h3>']
    built = built_words(patch, kind == "sfx") if patch else ""
    if built:
        body.append(f'<p class="built"><span class="inf">~</span>Built like this: {esc(built)}.</p>')
    if players:
        body.append(f'<div class="players">{players}</div>')
    if rc.get("match") is not None:
        body.append(f'<p class="ex">{ctx.term("rebuild_match", "Rebuild match")} {rc["match"]:.2f} (0 to 1, not a '
                    f'probability): {esc(_rebuild_words(rc["match"]))}.</p>')
    if track.get("sections") or wh.get("spans"):
        body.append(f'<div class="eyebrow">when it plays</div>{_strip(i, track, dur, kind)}')
    if i.get("why"):
        body.append(f'<p class="why">Why this name: {esc(i["why"])}.</p>')
    if patch:
        body.append(f'<details><summary>every knob, and how to set it up in any synth</summary>'
                    f'<p>{esc(rc.get("how_to") or "")}</p>{_knob_table(patch)}</details>')
    body.append(_inst_files(i, out))
    return (f'<div class="inst" id="inst-{esc(i.get("id"))}"><div class="when">{"<br>".join(left)}</div>'
            f'<div>{"".join(body)}</div></div>')


def made_of(ctx: Ctx, track: dict, out: Path, errors: dict | None, kind: str = "song") -> str:
    data = ctx.inst
    insts = data["insts"]
    lede = ('<p class="lede">'
            + ("Every sound the tools could cut out of the clip" if kind == "sfx" else
               "Every instrument the tools could cut out of the song")
            + f'. For each: the sound in place, the {ctx.term("instrument_sample", "sample")} cut from it, and a synth '
              f'rebuild of that sample, with how the rebuild is made. Names with ~ are read from measurements; '
              f'the rebuild is one way to make the sound, not the producer\'s preset.</p>')
    head_ = f'<section id="made"><h2>What it\'s made of</h2>{lede}'
    if not insts:
        why = data.get("error") or "no instruments extracted yet: run rea-audio outputs on this folder"
        return head_ + f'<p class="lede">None listed: {esc(why)}.</p></section>'
    top = []
    for rel, what in (("remake/instruments/kit.sfz", f'every sound on its own key ({ctx.term("sfz_kit", "SFZ")} kit)'),
                      ("remake/instruments/README.txt", "how to load them in FL Studio or LMMS"),
                      ("remake/instruments/instruments.json", "everything above, for a program")):
        if (out / rel).exists():
            top.append(f'<a href="{esc(rel)}">{esc(rel.rsplit("/", 1)[1])}</a> <span class="missing">{what}</span>')
    dur = float((track.get("source") or {}).get("duration") or max((s["end"] for s in track.get("sections") or []),
                                                                     default=1.0))
    groups, seen = [], set()
    for _key, title, roles in INST_GROUPS:
        members = [i for i in insts if _role(i) in roles]
        seen.update(id(i) for i in members)
        if members:
            groups.append(f'<div class="eyebrow grp">{esc(title)}</div>'
                          + "".join(_inst_card(ctx, i, track, out, errors, dur, kind) for i in members))
    rest = [i for i in insts if id(i) not in seen]
    if rest:
        groups.append('<div class="eyebrow grp">Other</div>'
                      + "".join(_inst_card(ctx, i, track, out, errors, dur, kind) for i in rest))
    dropped = data.get("dropped") or []
    left_out = ""
    if dropped:
        rows = "".join(f'<li>{esc(x.get("role"))} on the {esc(x.get("stem"))} stem, {x.get("hits")} hits: '
                       f'{esc(x.get("why"))}</li>' for x in dropped)
        left_out = f'<details><summary>{len(dropped)} more found but left out</summary><ul>{rows}</ul></details>'
    return (head_ + (f'<div class="files">{"<br>".join(top)}</div>' if top else "") + "".join(groups) + left_out
            + "</section>")


# --------------------------------------------------------------------------- what the track is (verdict)

def drop_runs(track: dict) -> int:
    n, prev = 0, False
    for s in track.get("sections") or []:
        d = s.get("label") == "drop"
        n += d and not prev
        prev = d
    return n


def chorus_runs(track: dict) -> int:
    n, prev = 0, False
    for s in track.get("sections") or []:
        c = s.get("label") == "chorus"
        n += c and not prev
        prev = c
    return n


def style_reading(track: dict, insts: list[dict]) -> tuple[str | None, list[str]]:
    """(style word, evidence) - a genre word only when every test for it passes, else None.
    hardstyle: 140-165 BPM, a kick the rebuild must distort (or measured distorted), kick on most beats
    of the loud sections, at least one drop. band arrangement: a kick, a snare and a guitar, no drops."""
    bpm = (track.get("rhythm") or {}).get("bpm") or 0
    snd = track.get("sound") or {}
    roles = {_role(i) for i in insts}
    drive = _kick_drive(insts)
    dist = (drive is not None and drive >= 20) or bool((snd.get("kick") or {}).get("character"))
    four = snd.get("kick_on_beat_share_in_loud_sections") or snd.get("kick_on_beat_share_where_drums_play")
    drops = drop_runs(track)
    if 140 <= bpm <= 165 and dist and four is not None and four >= 0.75 and drops:
        ev = [f"{bpm:.0f} BPM", f"kick on {pct(four)} of beats in the loud sections"]
        ev.append(f"the kick rebuild needs {drive:.0f} dB of drive" if drive is not None and drive >= 20
                  else "kick measured as distorted")
        ev.append(f"{drops} drop{'s' if drops > 1 else ''}")
        return "hardstyle", ev
    if {"kick", "snare-clap", "guitar"} <= roles and not drops:
        return "band arrangement", ["a kick, a snare and a guitar were cut out", "no drops"]
    return None, []


def _what_list(track: dict, insts: list[dict], style: str | None) -> list[str]:
    from .sound import hz_note
    roles = [_role(i) for i in insts]
    parts = []
    k = next((i for i in insts if _role(i) == "kick"), None)
    if k:
        drive = _patch(k).get("drive_db")
        hard = drive is not None and drive >= 20
        note = None
        if hard or "pitched kick tail" in roles:  # a tuned kick: its note is part of what it is
            end = _patch(k).get("pitch_end_hz")
            note = (hz_note(end) if end else None) or (k.get("pitch") or {}).get("note")
        if hard or note:  # a kick that is a feature of the track, not just the drummer's bass drum
            parts.append("a " + ("distorted " if hard else "") + (f"{note} " if note else "") + "kick")
        else:
            parts.append("drums")
    elif any(r in roles for r in INST_GROUPS[0][2]):
        parts.append("drums")
    if any(r in roles for r in INST_GROUPS[1][2]) and not (style == "hardstyle" and "pitched kick tail" in roles):
        parts.append("bass")
    n_s, n_l = roles.count("screech"), roles.count("lead")
    synth = A.electronic(track)   # "synth" only with evidence of electronic production; else it is a lead line
    if n_s:
        parts.append(f"{NUM_WORDS.get(n_s, str(n_s))} distorted moving leads" if n_s > 1 else "a distorted moving lead")
    if n_l:
        word = "lead synth" if synth else "lead line"
        parts.append(f"{NUM_WORDS.get(n_l, str(n_l))} {word}s" if n_l > 1 else f"a {word}")
    for r, w in (("pluck", "plucks"), ("stab", "stabs"), ("pad", "pads"), ("guitar", "guitar"), ("piano/keys", "keys")):
        if r in roles:
            parts.append(w)
    if "vocal" in roles:
        parts.append("a vocal")
    elif "vocal chop" in roles:
        parts.append("vocal chops")
    return parts


def _and(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def theory_light(track: dict) -> str | None:
    """Why the notes-and-chords part is folded away, or None when it belongs in full view."""
    secs = track.get("sections") or []
    if not secs:
        return None
    tonal = [s for s in secs if (s.get("tonality") or {}).get("tonal", True)]
    share = sum(s["end"] - s["start"] for s in tonal) / max(1e-6, sum(s["end"] - s["start"] for s in secs))
    if drop_runs(track):
        return (f"this track is built on its kick, its drops and its sound design; clear chords show up in "
                f"{len(tonal)} of {len(secs)} sections")
    if share < 0.5:
        return f"this track is mostly rhythm and texture: clear chords show up in {len(tonal)} of {len(secs)} sections"
    return None


def music_label(track: dict, i: int, riser_secs: set) -> tuple[str, str | None]:
    """(label, the reader's label it replaces or None). In a track with drops, a non-drop section is
    read by what it does: a build when it leads into a drop (with some energy or a riser), else a
    breakdown when the energy is low. Intro/outro and every name in a track without drops stay as read."""
    secs = track["sections"]
    s = secs[i]
    lab = s.get("label") or ""
    if not drop_runs(track) or lab in ("drop", "intro", "outro", "build", "breakdown"):
        return lab, None
    nxt = secs[i + 1] if i + 1 < len(secs) else None
    if nxt is not None and nxt.get("label") == "drop" and (s.get("energy", 0) >= 0.3 or s["id"] in riser_secs):
        return "build", lab
    if s.get("energy", 0) < 0.5:
        return "breakdown", lab
    return lab, None


def _riser_secs(insts: list[dict]) -> set:
    return {sid for i in insts if _role(i) in RARE_ROLES for sid in _inst_secs(i)}


def layer_map(ctx: Ctx, track: dict) -> str:
    """The main map: the song's parts across the top, then one row per instrument (brighter = more hits
    per second there). Without an inventory, one row per stem instead."""
    secs, bars = track["sections"], track.get("bars") or []
    insts = ctx.inst["insts"]
    dur = float(track["source"].get("duration") or (secs[-1]["end"] if secs else 1.0))
    W, x0 = 1000, 150
    pw = W - x0 - 6
    X = lambda t: x0 + pw * max(0.0, min(dur, t)) / dur  # noqa: E731
    risers = _riser_secs(insts)
    labels = [music_label(track, k, risers) for k in range(len(secs))]
    rows: list[tuple[str, dict]] = []
    if insts:
        for i in insts:
            dens = {}
            for s in secs:
                if plays_in(i, s["id"]):
                    n = _inst_secs(i).get(s["id"])
                    dens[s["id"]] = ((n or 1) / max(0.5, s["end"] - s["start"]), f'{n if n is not None else "some"} hits')
            top = max((d for d, _ in dens.values()), default=1.0)
            rows.append((f'{(i.get("id") or "?").split("-")[0]} {inst_name(i)}',
                         {k: (0.25 + 0.75 * d / top, tip) for k, (d, tip) in dens.items()}))
    else:
        for name in [n for n in STEM_ORDER if any(n in (x.get("stems") or {}) for x in secs)]:
            cells = {}
            for s in secs:
                st = (s.get("stems") or {}).get(name) or {}
                if st.get("on"):
                    cells[s["id"]] = (0.3 + 0.7 * max(0.0, min(1.0, 1 + st.get("db", -18) / 18)),
                                      f'on, {st.get("db", 0):+.1f} dB vs its loudest bar')
            rows.append((f"{name} stem", cells))
    y_sec, h_sec = 22, 40
    y_en, h_en = 70, 50
    y_r, h_row = 132, 16
    H = y_r + len(rows) * (h_row + 3) + 8
    el = []
    step = 30 if dur > 120 else 15 if dur > 45 else 5
    t = 0.0
    while t <= dur + 0.01:
        el.append(f'<line x1="{X(t):.1f}" y1="14" x2="{X(t):.1f}" y2="{H - 4}" stroke="rgba(243,233,219,.07)"/>'
                  f'<text x="{X(t):.1f}" y="10" font-size="9.5" fill="#A89B8C" text-anchor="middle">{mmss(t)}</text>')
        t += step
    el.append(f'<text x="0" y="{y_sec + 24}" font-size="10" fill="#A89B8C">parts</text>')
    shade = {"drop": "#FF5D1F", "build": "#E9A93A", "breakdown": "#6F93AE", "intro": "#8FA67E", "outro": "#8FA67E",
             "chorus": "#E3788A", "verse": "#C9B458"}
    for s, (lab, was) in zip(secs, labels):
        a, b = X(s["start"]), X(s["end"])
        word = label_word(lab)
        tip = (f'{word} {mmss(s["start"])}-{mmss(s["end"])}, energy {s.get("energy", 0):.2f}'
               + (f'; SheetSage2 heard a {was}' if was else "") + f'; same music letter {s.get("pattern") or "?"}')
        short = SHORT.get(lab, word[:4]) if b - a > 30 else ""
        el.append(f'<g><title>{esc(tip)}</title><rect x="{a + .5:.1f}" y="{y_sec}" width="{max(1.0, b - a - 1):.1f}" '
                  f'height="{h_sec}" rx="2" fill="{shade.get(lab, "#D8C4A0")}" fill-opacity="{.9 if lab in ("drop", "chorus") else .6}"/>'
                  + (f'<text x="{a + 5:.1f}" y="{y_sec + 25}" font-size="11" fill="#0C0B09" font-weight="600">{esc(short)}</text>'
                     if short else "") + "</g>")
    vals = track.get("mix_per_bar_db") or []
    if vals and bars:
        hi = max(vals)
        lo = max(min(vals), hi - 30)
        pts = [f'{X((bars[k]["t0"] + bars[k]["t1"]) / 2):.1f},'
               f'{y_en + h_en - h_en * (max(lo, v) - lo) / max(hi - lo, 1e-6):.1f}' for k, v in enumerate(vals[:len(bars)])]
        poly = " ".join(pts)
        fx, lx = pts[0].split(",")[0], pts[-1].split(",")[0]
        el.append(f'<text x="0" y="{y_en + 28}" font-size="10" fill="#A89B8C">loudness</text>'
                  f'<polygon points="{fx},{y_en + h_en} {poly} {lx},{y_en + h_en}" fill="#FF5D1F" fill-opacity=".12"/>'
                  f'<polyline points="{poly}" fill="none" stroke="#FF5D1F" stroke-width="1.4" stroke-linejoin="round"/>')
    for r_, (name, cells) in enumerate(rows):
        y = y_r + r_ * (h_row + 3)
        el.append(f'<text x="0" y="{y + 12}" font-size="10" fill="#A89B8C">{esc(name)}</text>')
        for s in secs:
            a, b = X(s["start"]), X(s["end"])
            if s["id"] in cells:
                op, tip = cells[s["id"]]
                el.append(f'<rect x="{a + .5:.1f}" y="{y}" width="{max(1.0, b - a - 1):.1f}" height="{h_row}" rx="1" '
                          f'fill="#F3E9DB" fill-opacity="{op:.2f}"><title>{esc(name)}, {esc(label_word(s.get("label")))} at '
                          f'{mmss(s["start"])}: {esc(tip)}</title></rect>')
            else:
                el.append(f'<rect x="{a + .5:.1f}" y="{y + .5}" width="{max(1.0, b - a - 1):.1f}" height="{h_row - 1}" '
                          f'rx="1" fill="none" stroke="rgba(243,233,219,.07)"/>')
    svg = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Which layers play in each part of the song">'
           + "".join(el) + "</svg>")
    present = {lab for lab, _ in labels}
    key = " · ".join(f'<span style="color:{c}">{esc(w)}</span>' for w, c, labs in
                     (("drop", shade["drop"], {"drop"}), ("build", shade["build"], {"build"}),
                      ("chorus", shade["chorus"], {"chorus"}), ("verse", shade["verse"], {"verse"}),
                      ("breakdown", shade["breakdown"], {"breakdown"}), ("intro / outro", shade["intro"], {"intro", "outro"}),
                      ("other parts", "#D8C4A0", present - set(shade)))
                     if labs & present)
    what = "instrument" if insts else ctx.term("stems", "stem")
    return (f'<section id="layers"><h2>Layers over time</h2><p class="lede">The song\'s parts across the top, its '
            f'loudness under them, then one row per {what}: a filled cell means it plays in that part, brighter means '
            f'more hits per second. Hover a cell for the count.</p>{svg}<p class="legend">{key}</p></section>')


# --------------------------------------------------------------------------- sound effects (kind "sfx")
# A clip with no steady beat: the spine is events grouped into families, not sections. Same honesty
# rules: event anatomy is measured (bare), the room tail is a measured proxy, the clip/song call and
# every recipe are inferred (~). Families sort by size; one-off sounds fold away.

SFX_CSS = """
.fam{border-top:1px solid var(--rule);padding:22px 0 14px;display:grid;grid-template-columns:150px 1fr;gap:0 28px}
.fam .when{font-family:"Azeret Mono",Consolas,monospace;font-size:12px;color:var(--mute);line-height:1.8}
.fam .pat{display:inline-block;width:22px;height:22px;line-height:22px;text-align:center;border-radius:2px;
color:#0C0B09;font-weight:600;margin-right:8px}
.fam p{margin:6px 0 10px;max-width:760px}
.fam p.ex{color:var(--mute);font-size:15.5px}
.fam .players{margin:6px 0 10px}
.fam table td:first-child{width:150px;color:var(--mute)}
@media (max-width:720px){.fam{grid-template-columns:1fr}}
"""
SPLIT_WORDS = {"speech": "speech: voices and talking", "music": "music: anything with notes and a beat",
               "effects": "effects: everything else, the sounds themselves"}
ONE_OFF = "#6F665C"


def _secs(t: float, dur: float) -> str:
    return f"{t:.2f} s" if dur < 120 else mmss(t)


def _families(track: dict) -> list[tuple[str, list[dict]]]:
    """[(letter, events)] biggest family first, then in order of first appearance."""
    fams: dict[str, list[dict]] = {}
    for e in (track.get("events") or {}).get("events") or []:
        fams.setdefault(e.get("family") or "?", []).append(e)
    return sorted(fams.items(), key=lambda kv: (-len(kv[1]), kv[1][0]["start"]))


def _fam_colors(fams: list[tuple[str, list[dict]]]) -> dict[str, str]:
    rep = [f for f, es in fams if len(es) > 1]
    return {f: (PATTERN_COLORS[rep.index(f) % len(PATTERN_COLORS)] if f in rep else ONE_OFF) for f, _ in fams}


def _attack_words(ms: float) -> str:
    return "a sharp hit" if ms < 5 else "a quick start" if ms < 20 else "a soft push in"


def _decay_words(ms: float) -> str:
    return "gone almost at once" if ms < 30 else "short" if ms < 120 else "lingers"


def _bright_words(hz: float) -> str:
    return "dark" if hz < 800 else "middle" if hz < 2500 else "bright" if hz < 5000 else "very bright, hissy"


def _noise_words(flat: float) -> str:
    return "noisy: no clear pitch" if flat > 0.3 else "tonal: a clear pitch" if flat < 0.05 else "a mix of tone and noise"


def _tail_words(rt: float | None) -> str:
    return ("none measured: dry" if not rt else "short: close to dry" if rt < 0.5 else "some room" if rt < 0.8
            else "a long room tail")


def _match_words(m: float) -> str:
    return ("close" if m >= 0.9 else "good" if m >= 0.8 else "rough: a starting point" if m >= 0.6
            else "poor: this sound is layered or processed beyond one recipe")


def _fam_summary(e: dict) -> str:
    """One plain line for a family's representative event (measured words only)."""
    return (f'{_attack_words(e.get("attack_ms") or 0)}, {_noise_words(e.get("flatness") or 0).split(":")[0]}, '
            f'{_bright_words(e.get("centroid_hz") or 0)}, about {e.get("length_ms", 0):.0f} ms long')


def sfx_head(ctx: Ctx, track: dict, out: Path) -> str:
    title = title_of(track, out)
    ev = track.get("events") or {}
    evs = ev.get("events") or []
    fams = _families(track)
    dur = float(track["source"].get("duration") or 0)
    rep_f = [f for f, es in fams if len(es) > 1]
    fam_t = ctx.term("event_family", "families" if len(fams) != 1 else "family")
    if fams:
        f0, es0 = fams[0]
        e0 = listen_reps(track)[f0][1]
        top = (f' The most common, family {esc(f0)}, comes {len(es0)} time{"s" if len(es0) > 1 else ""}: '
               f'{esc(_fam_summary(e0))}.')
    else:
        top = ""
    verdict = (f'<span class="inf">~</span>A {dur:.1f} s sound clip, not a song: {len(evs)} separate sounds in '
               f'{len(fams)} {fam_t}, {len(rep_f)} of them repeating.{top}')
    ke = track.get("kind_evidence") or {}
    why = (f'{esc(ke.get("why") or "no steady beat")}'
           + (f' ({ke["beats"]} found, regularity {ke["regularity"]:.2f})' if ke.get("beats") is not None
              and ke.get("regularity") is not None else ""))
    split = (track.get("stems") or {}).get("split") or {}
    split_txt = (" · ".join(f'{esc(k)} <b>{pct((v or {}).get("share", 0))}</b>' for k, v in split.items())
                 + f' ({ctx.term("bandit_split", "BandIt")})') if split else "not run"
    good = sum(1 for e in evs if (e.get("recipe_match") or 0) >= 0.8)
    readers = set(track.get("readers") or [])
    who = ('<b>tools</b> (' + ("BandIt, " if split else "") + 'onset detection, event measurements)'
           f' · agent review: <b>{"yes" if "agent" in readers else "not yet"}</b>'
           f' · your corrections: <b>{"yes" if ("human" in readers or "user" in readers) else "none"}</b>')
    meta = (f'<div class="meta"><span>why a clip</span><span><span class="inf">~</span>{why}</span>'
            f'<span>sounds found</span><span><b>{len(evs)}</b>, measured on {esc(ev.get("measured_on") or "the clip")}'
            + (f'; {ev.get("detected")} found, only the first {len(evs)} measured' if ev.get("capped") else "")
            + f'</span><span>split</span><span>{split_txt}</span>'
            f'<span>recipes</span><span><b>{good} of {len(evs)}</b> score 0.80 or better '
            f'({ctx.term("recipe_match", "recipe match")} from 0 to 1, not a probability)</span>'
            + medium_meta(ctx, track)
            + f'<span>read by</span><span>{who}</span></div>')
    qs = open_questions(ctx, track)
    q_html = "".join(f'<li class="{esc(p)}"><span class="mono">{_flag_label(ctx, w, why_)}</span>{why_}</li>'
                     for w, why_, p in qs)
    return (f'<header><div class="eyebrow">rea-audio · how this was made · sound clip</div>'
            f'<h1>How this was made: {esc(title)}</h1><p class="verdict">{verdict}</p>{meta}'
            f'<div class="eyebrow" style="margin:22px 0 10px">Open questions</div><ul class="q">{q_html}</ul>'
            f'<p class="legend">Bare numbers are {ctx.term("measured", "measured")}. '
            f'<span class="inf">~</span> marks an {ctx.term("unconfirmed", "inferred")} reading.</p></header>')


def listen_reps(track: dict) -> dict:
    from . import listen
    return listen.family_reps(track)


def _player(name: str, what: str, rel: str, out: Path, errors: dict | None, key: str) -> str:
    if (out / rel).exists():
        body = f'<audio controls preload="none" src="{esc(rel)}"></audio>'
    elif errors and key in errors:
        body = f'<div class="what">Not rendered: {esc(errors[key])}</div>'
    else:
        return ""
    return f'<div class="player"><div class="name">{esc(name)}</div><div class="what">{what}</div>{body}</div>'


def sfx_listen(ctx: Ctx, track: dict, out: Path, errors: dict | None) -> str:
    cells = [_player("original", "The clip as analysed.", "listen/original.mp3", out, errors, "original")]
    split = (track.get("stems") or {}).get("split") or {}
    tracks = []
    for name in ("speech", "music", "effects"):
        share = (split.get(name) or {}).get("share")
        what = esc(SPLIT_WORDS[name].capitalize()) + (
            f'; {pct(share)} of the clip' + (" (mostly silent)" if share < 0.05 else "") if share is not None else "")
        tracks.append(_player(f"{name} track", what, f"listen/split-{name}.mp3", out, errors, f"split-{name}"))
    groups = []
    if any(cells):
        groups.append(f'<div class="eyebrow">The original</div><div class="players">{"".join(cells)}</div>')
    if any(tracks):
        groups.append(f'<div class="eyebrow">Split by {ctx.term("bandit_split", "BandIt")}</div>'
                      f'<div class="players">{"".join(tracks)}</div>')
    if not groups:
        groups.append('<p class="lede">No audio rendered yet: run <span class="mono">rea-audio outputs</span> on this folder.</p>')
    split_f = ""
    if split:
        rows = "".join(f'<tr><td>{esc(k)}</td><td class="n">{pct((v or {}).get("share", 0))}</td>'
                       f'<td><span class="bar" style="width:{max(1, int(160 * (v or {}).get("share", 0)))}px"></span></td></tr>'
                       for k, v in split.items())
        used = (track.get("events") or {}).get("measured_on") or "the clip"
        split_f = finding(ctx, "bandit_split", " · ".join(f'{esc(k)} {pct((v or {}).get("share", 0))}' for k, v in split.items()),
                          "measured", data=f'Share of the clip\'s sound in each track. The sounds below were measured '
                          f'on {esc(used)}: the effects track is used when it holds between 15% and 90% of the clip.'
                          f'<table><tr><th>track</th><th class="n">share</th><th></th></tr>{rows}</table>')
    return (f'<section id="listen"><h2>Hear it</h2><p class="lede">The clip, and the same clip pulled apart into '
            f'speech, music and effects. Each sound family below has its own A/B pair.</p>'
            + "".join(groups) + split_f + "</section>")


def sfx_timeline(ctx: Ctx, track: dict) -> str:
    evs = (track.get("events") or {}).get("events") or []
    fams = _families(track)
    color = _fam_colors(fams)
    dur = float(track["source"].get("duration") or (max((e["end"] for e in evs), default=1.0)))
    lanes = [f for f, es in fams if len(es) > 1] + (["one-offs"] if any(len(es) == 1 for _, es in fams) else [])
    lane_of = {f: (f if len(es) > 1 else "one-offs") for f, es in fams}
    W, x0, y0, h_row = 1000, 96, 22, 20
    pw = W - x0 - 6
    X = lambda t: x0 + pw * max(0.0, min(dur, t)) / max(dur, 1e-6)  # noqa: E731
    H = y0 + len(lanes) * (h_row + 4) + 8
    el = []
    step = next((s for s in (0.5, 1, 2, 5, 10, 15, 30, 60, 120) if dur / s <= 12), 300)
    t = 0.0
    while t <= dur + 1e-6:
        lab = f"{t:g} s" if dur < 120 else mmss(t)
        el.append(f'<line x1="{X(t):.1f}" y1="14" x2="{X(t):.1f}" y2="{H - 4}" stroke="rgba(243,233,219,.07)"/>'
                  f'<text x="{X(t):.1f}" y="10" font-size="9.5" fill="#A89B8C" text-anchor="middle">{esc(lab)}</text>')
        t += step
    peaks = [e.get("peak_db") for e in evs if e.get("peak_db") is not None]
    hi, lo = (max(peaks), min(peaks)) if peaks else (0.0, -1.0)
    for r_, lane in enumerate(lanes):
        y = y0 + r_ * (h_row + 4)
        name = "one-offs" if lane == "one-offs" else f"family {lane}"
        el.append(f'<text x="0" y="{y + 14}" font-size="10" fill="#A89B8C">{esc(name)}</text>')
    for e in evs:
        f = e.get("family") or "?"
        y = y0 + lanes.index(lane_of[f]) * (h_row + 4)
        a, b = X(e["start"]), X(e["end"])
        op = 0.35 + 0.65 * ((e.get("peak_db", lo) - lo) / max(hi - lo, 1e-6))
        tip = (f'{e["id"]} family {f}, {_secs(e["start"], dur)}-{_secs(e["end"], dur)}, peak {e.get("peak_db", 0):.1f} dB, '
               f'recipe match {e.get("recipe_match", 0):.2f}')
        el.append(f'<rect x="{a:.1f}" y="{y}" width="{max(2.0, b - a - 1):.1f}" height="{h_row}" rx="1" fill="{color[f]}" '
                  f'fill-opacity="{op:.2f}"><title>{esc(tip)}</title></rect>')
    svg = (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Timeline: every sound in the clip, coloured by family">'
           + "".join(el) + "</svg>")
    return (f'<section id="timeline"><h2>Timeline</h2><p class="lede">Every sound the tools found, one row per '
            f'{ctx.term("event_family", "family")} of alike sounds; sounds heard once share the last row. Brighter block '
            f'= louder.</p>{svg}</section>')


def _anatomy_rows(ctx: Ctx, e: dict) -> str:
    from .sound import hz_note
    rows = []

    def row(key: str, text: str, val: str, words: str):
        rows.append(f'<tr><td>{ctx.term(key, text)}</td><td>{val}</td><td>{esc(words)}</td></tr>')

    row("attack", "attack", f'{e.get("attack_ms", 0):.1f} ms', _attack_words(e.get("attack_ms") or 0))
    row("decay", "decay", f'{e.get("decay_ms", 0):.0f} ms to -20 dB', _decay_words(e.get("decay_ms") or 0))
    bands = e.get("bands") or {}
    where = " · ".join(f'{k} {pct(v)}' for k, v in bands.items())
    row("spectral_centroid", "brightness", f'{(e.get("centroid_hz") or 0) / 1000:.1f} kHz',
        _bright_words(e.get("centroid_hz") or 0) + (f"; by band: {where}" if where else ""))
    f0 = e.get("f0_hz")
    row("noisy_vs_tonal", "noisy or tonal", f'flatness {e.get("flatness", 0):.3f}',
        _noise_words(e.get("flatness") or 0) + (f"; pitch reading {f0:.0f} Hz ({hz_note(f0) or '?'})" if f0 else ""))
    ct, cb = e.get("transient_centroid_hz"), e.get("body_centroid_hz")
    if ct and cb:
        layered = ct > 2 * cb
        rows.append(f'<tr><td>{ctx.term("transient", "transient")}</td><td>{ct / 1000:.1f} kHz over {cb / 1000:.1f} kHz</td>'
                    f'<td>' + (f'click much brighter than the body: {ctx.term("layered_sound", "layered")}' if layered
                               else "first 30 ms about as bright as the rest: one layer") + '</td></tr>')
    rt = e.get("rt60_proxy_s")
    rows.append(f'<tr><td>{ctx.term("rt60", "room tail")}</td><td>{f"{rt:.2f} s" if rt else "none"} '
                f'<span class="mark">{ctx.term("measured_proxy", "proxy")}</span></td><td>{esc(_tail_words(rt))}</td></tr>')
    return f'<table>{"".join(rows)}</table>'


def _family_block(ctx: Ctx, track: dict, out: Path, errors: dict | None, fam: str, es: list[dict], e: dict,
                  color: str, dur: float) -> str:
    lens = [x.get("length_ms") or 0 for x in es]
    pks = [x.get("peak_db") for x in es if x.get("peak_db") is not None]
    at = ", ".join(f'{x["start"]:.2f}s' if dur < 120 else mmss(x["start"]) for x in es[:10]) + (" ..." if len(es) > 10 else "")
    spread = (f'Across its {len(es)} sounds: {min(lens):.0f}-{max(lens):.0f} ms long, peaks {min(pks):.0f} to '
              f'{max(pks):.0f} {ctx.term("decibels", "dB")}. ' if len(es) > 1 and pks else "")
    m = e.get("recipe_match") or 0
    players = (_player("original", f'{esc(e["id"])} cut from the clip, with a little air around it.',
                       f"listen/family-{fam}-original.mp3", out, errors, f"family-{fam}-original")
               + _player("recipe", f'<span class="inf">~</span>The recipe below, rendered at the same level.',
                         f"listen/family-{fam}-recipe.mp3", out, errors, f"family-{fam}-recipe"))
    chars = ", ".join(e.get("character") or [])
    return (f'<div class="fam" id="fam-{esc(fam)}"><div class="when"><span class="pat" style="background:{color}">'
            f'{esc(fam)}</span>{len(es)} sound{"s" if len(es) > 1 else ""}<br>at {esc(at)}</div>'
            f'<div><h3>Family {esc(fam)}' + (f' · {esc(chars)}' if chars else "") + '</h3>'
            f'<p>{spread}Shown: {esc(e["id"])} at {_secs(e["start"], dur)}, the one its recipe matches best. '
            f'In short: {esc(_fam_summary(e))}.</p>'
            + (f'<div class="players">{players}</div>' if players else "")
            + _anatomy_rows(ctx, e)
            + f'<p><span class="inf">~</span>{ctx.term("recipe_match", "Recipe")}: {esc(e.get("recipe") or "?")}.</p>'
            f'<p class="ex">{ctx.term("recipe_match", "Match")} {m:.2f} (0 to 1, not a probability): '
            f'{esc(_match_words(m))}.</p></div></div>')


def sfx_families(ctx: Ctx, track: dict, out: Path, errors: dict | None) -> str:
    fams = _families(track)
    color = _fam_colors(fams)
    reps = listen_reps(track)
    dur = float(track["source"].get("duration") or 0)
    rep = [_family_block(ctx, track, out, errors, f, es, reps[f][1], color[f], dur) for f, es in fams if len(es) > 1]
    one = [_family_block(ctx, track, out, errors, f, es, reps[f][1], color[f], dur) for f, es in fams if len(es) == 1]
    body = "".join(rep)
    if one:
        body += (f'<details{"" if rep else " open"}><summary>{len(one)} one-off sound{"s" if len(one) > 1 else ""}, '
                 f'heard once each</summary>{"".join(one)}</details>')
    if not fams:
        body = '<p class="lede">No separate sounds found in this clip.</p>'
    return (f'<section id="families"><h2>The sounds, family by family</h2><p class="lede">Each '
            f'{ctx.term("event_family", "family")} is one kind of sound. Play the original, then the recipe: the '
            f'difference is what one layer of filtered noise and tone cannot copy. Numbers are measured on the sound '
            f'shown; the recipe is inferred.</p>{body}</section>')


def sfx_remake(ctx: Ctx, track: dict, out: Path) -> str:
    rows, seen = [], set()

    def link(rel: str, what: str):
        if (out / rel).exists() and rel.lower() not in seen:
            seen.add(rel.lower())
            rows.append(f'<a href="{esc(rel)}">{esc(rel)}</a> <span class="missing">{esc(what)}</span>')

    link("remake/instruments/kit.sfz", "every extracted sound on its own key (SFZ kit)")
    link("remake/instruments/README.txt", "the sounds as samples, rebuilds and patches, and how to load them")
    for p in sorted(out.glob("*.mmp")):
        link(p.relative_to(out).as_posix(), "LMMS project with the clip")
    for p in sorted(out.glob("remake/prompts*.md")) + sorted(out.glob("remake/prompts/*.md")):
        link(p.relative_to(out).as_posix(), "per family: a generator prompt and the synthesis recipe, text only")
    for p in sorted(out.glob("*.RPP")) + sorted(out.glob("*.rpp")):
        link(p.relative_to(out).as_posix(), "REAPER project: the clip and its speech, music and effects tracks")
    link("AUDIO.md", "the full write-up an agent reads")
    if not rows:
        rows.append('<span class="missing">No remake files yet.</span>')
    return (f'<section id="remake"><h2>Remake</h2><p class="lede">Two routes per sound: a text prompt for a '
            f'sound-effect generator, or the free {ctx.term("recipe_match", "recipe")} on any synth (noise, a filter, '
            f'a volume shape). Paid generators need a stated cost and your yes.</p>'
            f'<div class="files">{"<br>".join(rows)}</div></section>')


def sfx_machine(track: dict, listen: dict | None) -> str:
    ev = {k: v for k, v in (track.get("events") or {}).items() if k != "events"}
    data = {"schema": track.get("schema"), "tool": track.get("tool"), "kind": track.get("kind"),
            "kind_evidence": track.get("kind_evidence"), "source": track.get("source"), "probe": track.get("probe"),
            "mix": track.get("mix"), "stems": {k: (track.get("stems") or {}).get(k) for k in ("model", "files", "split")},
            "events": ev, "flags": track.get("flags"), "readers": track.get("readers"),
            "analysis": track.get("analysis"), "listen": listen}
    return (f'<section id="machine"><h2>Machine data</h2><details><summary>track.json summary (every sound with its '
            f'measurements is in track.json and AUDIO.md)</summary><pre>{esc(json.dumps(data, ensure_ascii=False, indent=1))}'
            f'</pre></details></section>')


def render_sfx(ctx: Ctx, track: dict, out: Path, listen: dict | None, errors: dict | None) -> str:
    mix_track = {**track, "mix": {k: v for k, v in (track.get("mix") or {}).items() if k != "tuning_cents"}}
    medium = medium_part(ctx, track, out, errors)
    body = (sfx_head(ctx, track, out)
            + '<nav><a href="#made">what it\'s made of</a><a href="#listen">hear it</a><a href="#timeline">timeline</a>'
              '<a href="#families">sound families</a><a href="#mix">mix</a>' + ('<a href="#medium">how it was recorded</a>' if medium else "")
            + '<a href="#remake">remake</a><a href="#words">words</a><a href="#machine">machine data</a></nav>'
            + made_of(ctx, track, out, errors, "sfx") + sfx_listen(ctx, track, out, errors) + sfx_timeline(ctx, track) + sfx_families(ctx, track, out, errors)
            + mix_part(ctx, mix_track) + medium + sfx_remake(ctx, track, out))
    words = glossary(ctx, visible_text(body), A.electronic(track), body)
    title = title_of(track, out)
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>How this was made: {esc(title)}</title><style>{CSS}{SFX_CSS}{MEDIUM_CSS}</style></head><body>"
            + body + words + sfx_machine(track, listen) + "</body></html>\n")


# --------------------------------------------------------------------------- speech (kind "speech")
# A speech or broadcast: the spine is delivery (phrases and pauses), not sections and not event families.
# Same honesty rules: times, pause lengths, syllable counts, pitch and levels are measured (bare); the kind of
# a crowd event, contour and trend words, voice groups and the transcript are inferred (~). The page never
# names a speaker from the voice, and the remake is a script for a person to read, never a voice clone.
# Speech terms are explained here (SPEECH_WORDS), not in explain.yaml, and listed under "Words used here".

SPEECH_CSS = """
.lanes text{font-size:11px;fill:var(--mute)}
.script{font-size:16px;line-height:1.75;max-width:820px}
.script .t{font-family:"Azeret Mono",Consolas,monospace;font-size:11px;color:var(--dim);margin-right:8px}
.script .p{font-family:"Azeret Mono",Consolas,monospace;font-size:11px;color:var(--acc);margin:0 6px}
.script .c{font-family:"Azeret Mono",Consolas,monospace;font-size:11px;color:var(--mute);border:1px solid var(--rule);
border-radius:2px;padding:1px 6px;margin:0 6px}
.script .m{font-family:"Azeret Mono",Consolas,monospace;font-size:10.5px;color:var(--mute);margin-left:6px}
.script b{font-weight:400;border-bottom:2px solid var(--acc)}
.script .lowp{color:var(--mute)}
"""
SPEECH_WORDS: dict[str, dict] = {
    "phrase": {"title": "Phrase", "tag": "performance",
               "plain": "A stretch of voice between two pauses of a quarter of a second or more. Shorter gaps are the "
                        "tiny stops inside words, so they do not split a phrase.",
               "why": "A speaker thinks and breathes in phrases. Short, even phrases sound deliberate and quotable; long "
                      "ones sound like explaining, or like someone who cannot stop."},
    "pause": {"title": "Pause", "tag": "performance",
              "plain": "Silence from the voice for a quarter of a second or more. Its length is measured between the end "
                       "of one phrase and the start of the next.",
              "why": "Pauses are the punctuation you can hear. A long pause before or after a line marks it as the one "
                     "to remember, and gives a room time to answer."},
    "syllable_rate": {"title": "Syllable rate", "tag": "performance",
                      "plain": "Syllables per second, counted from the sound itself: every bump in loudness that sits on "
                               "a pitched (voiced) moment counts as one syllable. 'While speaking' leaves the pauses out; "
                               "'overall' counts them.",
                      "why": "It is the speed of the mouth, separate from how much silence there is. The count runs a "
                             "little low on fast or mumbled speech, where two syllables blur into one bump."},
    "words_per_minute": {"title": "Words per minute", "tag": "performance",
                         "plain": "Words from the transcript divided by time. A reading, because the transcript is a "
                                  "model's reading.",
                         "why": "The everyday measure of pace: public speeches usually sit between 100 and 150 with the "
                                "pauses counted; sports commentary and excited talk run well over 160."},
    "pitch": {"title": "Pitch (f0)", "tag": "performance",
              "plain": "How high the voice is, in Hz: the rate the vocal folds vibrate. The range in semitones is how far "
                       "the voice travels between its low and high moments (12 semitones = one octave).",
              "why": "A voice projected to a crowd or under stress sits higher than the same person talking quietly. A "
                     "wide range sounds animated; a narrow one sounds flat or controlled."},
    "contour": {"title": "Pitch contour", "tag": "performance",
                "plain": "Where the pitch goes over one phrase: falling, rising, up then down, or flat. Worked out by "
                         "fitting a line through the pitch of the phrase.",
                "why": "Falling phrases sound finished and certain. Rising ones sound open: a question, a list, or a "
                       "line that is building to something."},
    "emphasis": {"title": "Emphasis peak", "tag": "performance",
                 "plain": "A syllable the speaker leans on: clearly louder and higher than the rest of its own phrase.",
                 "why": "Stress tells the listener which word carries the meaning. Where the peaks fall is most of what "
                        "makes a line sound like that speaker."},
    "crowd_event": {"title": "Crowd event", "tag": "production",
                    "plain": "A stretch where everything that is not the voice or music gets clearly louder for most of a "
                             "second or more. Its kind is a reading: noise-like with no pitch reads as applause; pitched "
                             "but noisy reads as many voices; the rest is 'noise'.",
                    "why": "Rain, an engine or a crash can read as applause, and laughter is not told apart from "
                           "cheering. Listen to the crowd track before trusting the word."},
    "call_response": {"title": "Call and response", "tag": "performance",
                      "plain": "The speaker says a line, the room answers, the speaker waits and goes on. Measured by "
                               "lining up each crowd event with the pause it sits in: how soon the room comes in, and "
                               "whether the speaker stays silent until it dies away.",
                      "why": "A speaker who waits lets the room finish the thought, and the applause becomes part of the "
                             "rhythm. Talking over it sounds urgent, or like a joke thrown into the noise."},
    "voice_group": {"title": "Voice groups", "tag": "performance",
                    "plain": "Phrases grouped by pitch and tone colour. Two clean groups can mean two speakers, or one "
                             "speaker whose voice changes (calm, then shouting), or one voice through two microphones.",
                    "why": "The tool counts kinds of voice. It never says whose voice it is."},
    "layer": {"title": "Layer", "tag": "production",
              "plain": "One of the things sounding at once: the voice, a music bed, and everything else (crowd, room, "
                       "hiss, noise). They come from a separation model, so a little of one can end up in another.",
              "why": "Old recordings and live broadcasts are one microphone mix. Pulling the layers apart is what lets "
                     "the voice be measured without the applause in it."},
    "delivery_script": {"title": "Delivery script", "tag": "performance",
                        "plain": "The speech written out for a person to perform: the words, a mark and a length for "
                                 "every pause, where it is fast, slow, loud or high, and which words are leaned on.",
                        "why": "What makes a speech land is timing and stress, and those can be learned and performed. "
                               "The voice itself is the speaker's own and is not copied."},
}
CROWD_COLORS = {"applause": "#E9A93A", "crowd voices": "#8FA67E", "noise": "#6F93AE", "single voice": "#6F665C"}


def _spw(ctx: Ctx, key: str, text: str | None = None) -> str:
    """A link to a speech term; the term is listed under 'Words used here'."""
    used = ctx.__dict__.setdefault("speech_used", [])
    if key not in used:
        used.append(key)
    return f'<a class="t" href="#g-sp-{esc(key)}">{esc(text or SPEECH_WORDS[key]["title"])}</a>'


def _sp_finding(ctx: Ctx, key: str, value: str, kind: str, data: str = "", conf: float | None = None, note: str = "") -> str:
    e = SPEECH_WORDS[key]
    return (f'<div class="f" id="f-sp-{esc(key)}"><div><h3>{_spw(ctx, key)}</h3><div class="val">{value}</div>'
            f'{_mark(ctx, kind, conf, note)}<span class="tag">{esc(e["tag"])}</span></div><div>'
            + (f'<p class="data">{data}</p>' if data else "")
            + f'<p>{esc(e["plain"])}</p><p class="why">{esc(e["why"])}</p></div></div>')


def _sp_data(track: dict) -> tuple[dict, dict, dict]:
    sp = track.get("speech") or {}
    d = sp.get("delivery") or {}
    return sp, d, d.get("summary") or {}


def _sp_room(sp: dict) -> list[dict]:
    return [e for e in (sp.get("crowd") or {}).get("events") or [] if e.get("kind") != "single voice"]


def _pace_words(w: dict) -> str:
    """A pace word from words per minute with the pauses counted (public speaking usually runs 100-150)."""
    x = w.get("wpm_overall")
    if not x:
        return ""
    return "slow and deliberate" if x < 100 else "measured" if x < 150 else "quick" if x < 180 else "very fast"


def speech_head(ctx: Ctx, track: dict, out: Path) -> str:
    sp, d, s = _sp_data(track)
    title = title_of(track, out)
    dur = float(track["source"].get("duration") or 0)
    w = sp.get("words") or {}
    ok = w.get("status") == "ok"
    room = _sp_room(sp)
    rs = sp.get("response") or {}
    g = sp.get("speakers") or {}
    pace = _pace_words(w) if ok else ""
    v = (f'<span class="inf">~</span>A {mmss(dur)} speech or broadcast, not a song: the voice is on for '
         f'{pct(s.get("speech_share") or 0)} of it, in {s.get("phrases")} {_spw(ctx, "phrase", "phrases")} with '
         f'{s.get("pauses")} {_spw(ctx, "pause", "pauses")}. ')
    v += (f'The pace is {pace}: {w["wpm_overall"]:.0f} words a minute with the pauses counted, '
          f'{w["wpm_speaking"]:.0f} while actually speaking. ' if pace else
          f'{s.get("articulation_rate")} syllables a second while speaking. ')
    if room:
        kinds = {}
        for e in room:
            kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
        v += (f'The room is heard {len(room)} time{"s" if len(room) != 1 else ""} ('
              + ", ".join(f"{n} {esc(k)}" for k, n in kinds.items()) + f'): {esc(rs.get("pattern") or "")}.')
    else:
        v += "No crowd is heard answering."
    tr = d.get("trend") or {}
    pk = tr.get("peak")
    if (tr.get("f0_hz") or {}).get("word") == "higher" and pk:
        v += (f' The voice climbs {tr["f0_hz"]["change"]:.0f} semitones from start to end; the most intense stretch is '
              f'{mmss(pk["start"])}-{mmss(pk["end"])}.')
    ke = track.get("kind_evidence") or {}
    lay = " · ".join(f'{esc(x["id"])} <b>{pct(x["share"])}</b>' for x in sp.get("layers") or [] if x.get("share") is not None)
    readers = set(track.get("readers") or [])
    who = ('<b>tools</b> (' + ("BandIt split, " if sp.get("split") else "") + 'pitch tracker, syllable counter'
           + (f', {esc(w.get("model") or "")} transcript' if ok else "") + ')'
           f' · agent review: <b>{"yes" if "agent" in readers else "not yet"}</b>'
           f' · your corrections: <b>{"yes" if ("human" in readers or "user" in readers) else "none"}</b>')
    meta = (f'<div class="meta"><span>why speech</span><span><span class="inf">~</span>{esc(ke.get("why") or "voice in phrases")}</span>'
            f'<span>measured on</span><span>{esc(sp.get("measured_on") or "")}</span>'
            f'<span>{_spw(ctx, "layer", "layers")}</span><span>{lay or "not split"}</span>'
            f'<span>voices</span><span><span class="inf">~</span><b>{g.get("count") or "unconfirmed"}</b> '
            f'{_spw(ctx, "voice_group", "voice group" + ("" if g.get("count") == 1 else "s"))}; no one is named from a voice'
            + ("".join(f'<br>a different voice~ at <b>{mmss(x["start"])}-{mmss(x["end"])}</b> ({x.get("speech_s")} s, '
                       f'{esc(x.get("voice"))}): left out of the delivery numbers' for x in g.get("turns") or []))
            + '</span>'
            f'<span>words</span><span>' + (f'<span class="inf">~</span><b>{w.get("n")}</b> words, {esc(str(w.get("language")))}, mean '
                                           f'probability {w.get("mean_p")}' if ok else f'no transcript ({esc(w.get("status") or "not run")})')
            + f'</span><span>confidence</span><span><b>{sp.get("confidence")}</b> (how cleanly the voice was isolated and tracked; '
            f'not a probability)</span>' + medium_meta(ctx, track) + f'<span>read by</span><span>{who}</span></div>')
    qs = [(f.get("what", ""), f.get("why", ""), f.get("priority", "low")) for f in A.flags(track)]
    q_html = "".join(f'<li class="{esc(p)}"><span class="mono">{esc(w_)}</span>{esc(why_)}</li>' for w_, why_, p in qs)
    return (f'<header><div class="eyebrow">rea-audio · how this was made · speech</div>'
            f'<h1>How this was delivered: {esc(title)}</h1><p class="verdict">{v}</p>{meta}'
            f'<div class="eyebrow" style="margin:22px 0 10px">Open questions</div><ul class="q">{q_html}</ul>'
            f'<p class="legend">Bare numbers are {ctx.term("measured", "measured")}. <span class="inf">~</span> marks an '
            f'{ctx.term("unconfirmed", "inferred")} reading. {esc(track.get("rule") or "")}</p></header>')


def speech_listen(ctx: Ctx, track: dict, out: Path, errors: dict | None) -> str:
    sp, d, s = _sp_data(track)
    lay = {x.get("stem"): x for x in sp.get("layers") or []}

    def share(stem: str) -> str:
        x = lay.get(stem) or {}
        return f' {pct(x["share"])} of the sound.' if x.get("share") is not None else ""

    moved = (sp.get("leak") or {}).get("moved_back")
    cells = [
        _player("original", "The recording as analysed.", "listen/original.mp3", out, errors, "original"),
        _player("voice alone", ("The speech track plus the parts of the voice the separator had put in the effects track."
                                if moved else "The voice with the crowd, music and noise taken out.") + share("speech"),
                "listen/voice.mp3", out, errors, "voice"),
        _player("crowd, room and noise alone", "Everything that is not voice or music: applause, the room, hiss."
                + share("effects"), "listen/crowd.mp3", out, errors, "crowd"),
        _player("music bed alone", "Anything with notes under or between the voice." + share("music"),
                "listen/bed.mp3", out, errors, "bed"),
        _player("only the pauses", f'Every pause of the original, joined end to end (up to 6 s of each): what is left when '
                f'the voice stops. {s.get("pauses", 0)} pauses in the speech.', "listen/pauses.mp3", out, errors, "pauses"),
    ]
    body = (f'<div class="players">{"".join(cells)}</div>' if any(cells) else
            '<p class="lede">No audio rendered yet: run <span class="mono">rea-audio outputs</span> on this folder.</p>')
    return (f'<section id="listen"><h2>Hear it</h2><p class="lede">The recording, then each {_spw(ctx, "layer", "layer")} on its '
            f'own. The pauses clip is the quickest way to hear the room and the recording itself.</p>{body}</section>')


def speech_lanes(ctx: Ctx, track: dict) -> str:
    """Three lanes over time: voice phrases, music, crowd events; and the pitch of each window as a line."""
    sp, d, s = _sp_data(track)
    dur = float(track["source"].get("duration") or 1.0)
    W, L, R = 1000, 86, 8
    x = lambda t: L + (W - L - R) * max(0.0, min(dur, t)) / dur
    y_voice, y_music, y_crowd, h = 34, 62, 90, 16
    parts = [f'<svg class="lanes" viewBox="0 0 {W} 150" role="img" aria-label="voice, music and crowd over time">']
    step = 30 if dur <= 300 else 60 if dur <= 900 else 300
    t = 0.0
    while t <= dur:
        parts.append(f'<line x1="{x(t):.1f}" y1="24" x2="{x(t):.1f}" y2="112" stroke="rgba(243,233,219,.10)"/>'
                     f'<text x="{x(t):.1f}" y="16" text-anchor="middle">{int(t // 60)}:{int(t % 60):02d}</text>')
        t += step
    for name, yy in (("voice", y_voice), ("music", y_music), ("crowd", y_crowd)):
        parts.append(f'<text x="0" y="{yy + 12}">{name}</text>'
                     f'<rect x="{L}" y="{yy}" width="{W - L - R}" height="{h}" fill="rgba(243,233,219,.04)"/>')
    for p in d.get("phrases") or []:
        parts.append(f'<rect x="{x(p["start"]):.1f}" y="{y_voice}" width="{max(1.0, x(p["end"]) - x(p["start"])):.1f}" height="{h}" fill="#FF5D1F"/>')
    music = next((m for m in sp.get("layers") or [] if m.get("stem") == "music"), None)
    if music and music.get("status") != "absent":
        for a, b in music.get("present") or []:
            parts.append(f'<rect x="{x(a):.1f}" y="{y_music}" width="{max(1.0, x(b) - x(a)):.1f}" height="{h}" fill="#A9739F" opacity=".8"/>')
    for e in (sp.get("crowd") or {}).get("events") or []:
        parts.append(f'<rect x="{x(e["start"]):.1f}" y="{y_crowd}" width="{max(1.5, x(e["end"]) - x(e["start"])):.1f}" height="{h}" '
                     f'fill="{CROWD_COLORS.get(e["kind"], "#6F665C")}"><title>{esc(e["id"])} {esc(e["kind"])} {e["len_s"]} s</title></rect>')
    rows = [r_ for r_ in d.get("timeline") or [] if r_.get("f0_hz")]
    if len(rows) >= 2:
        lo, hi = min(r_["f0_hz"] for r_ in rows), max(r_["f0_hz"] for r_ in rows)
        yy = lambda f: 144 - 26 * ((f - lo) / (hi - lo) if hi > lo else 0.5)
        pts = " ".join(f'{x((r_["start"] + r_["end"]) / 2):.1f},{yy(r_["f0_hz"]):.1f}' for r_ in rows)
        parts.append(f'<text x="0" y="136">pitch</text><polyline points="{pts}" fill="none" stroke="#F3E9DB" stroke-width="1.5"/>'
                     f'<text x="{W - R}" y="124" text-anchor="end">{hi:.0f} Hz</text><text x="{W - R}" y="149" text-anchor="end">{lo:.0f} Hz</text>')
    parts.append("</svg>")
    kinds = sorted({e["kind"] for e in (sp.get("crowd") or {}).get("events") or []})
    key = " · ".join(f'<span style="color:{CROWD_COLORS.get(k, "#6F665C")}">■</span> {esc(k)}~' for k in kinds)
    rows_l = "".join(
        f'<tr><td>{esc(m["id"])}</td><td class="n">{pct(m["share"]) if m.get("share") is not None else "-"}</td>'
        f'<td class="n">{m["level_db"] if m.get("level_db") is not None else "-"} dB</td><td class="n">{m.get("present_s")} s</td>'
        f'<td>{esc(m.get("status") or "")}{(": " + esc(m["note"])) if m.get("note") else ""}</td></tr>' for m in sp.get("layers") or [])
    nz = sp.get("noise")
    noise = (f'<p class="lede">On the original the voice sits {nz["voice_over_pauses_db"]} dB over what is behind it in the pauses '
             f'({nz["voice_db"]} against {nz["pauses_db"]} dB); the quietest pauses read {nz["quietest_db"]} dB, the floor of this copy.</p>'
             if nz else "")
    return (f'<section id="layers"><h2>What sounds when</h2><p class="lede">Orange is the voice, phrase by phrase; the gaps are '
            f'the pauses. The crowd lane shows every {_spw(ctx, "crowd_event", "crowd event")}; the line is the pitch of the voice, '
            f'window by window.</p>{"".join(parts)}<p class="legend">{key}</p>'
            f'<table><tr><th>layer</th><th class="n">share</th><th class="n">level</th><th class="n">present</th><th>status</th></tr>{rows_l}</table>'
            f'{noise}</section>')


def _bar(v: float, top: float, width: int = 140) -> str:
    return f'<span class="bar" style="width:{max(1, int(width * v / top)) if top else 1}px"></span>'


def speech_delivery(ctx: Ctx, track: dict) -> str:
    sp, d, s = _sp_data(track)
    w = sp.get("words") or {}
    ok = w.get("status") == "ok"
    out = []
    pr = s.get("phrase_rate") or {}
    rate_val = f'{s.get("articulation_rate")} syllables/s speaking · {s.get("speaking_rate")} overall'
    data = (f'Phrase by phrase it runs from {pr.get("p10")} to {pr.get("p90")} syllables a second (middle {pr.get("p50")}).'
            if pr else "")
    if ok and w.get("nuclei_per_text_syllable") is not None:
        data += (f' Checked against the transcript: {w["nuclei_per_text_syllable"]} counted syllables for each written one, so '
                 f'the count {"agrees with the words" if 0.9 <= w["nuclei_per_text_syllable"] <= 1.1 else "runs low by about that factor" if w["nuclei_per_text_syllable"] < 0.9 else "runs high by about that factor"}.')
    out.append(_sp_finding(ctx, "syllable_rate", rate_val, "measured", data))
    if ok and w.get("wpm_overall"):
        out.append(_sp_finding(ctx, "words_per_minute", f'{w["wpm_overall"]:.0f} overall · {w["wpm_speaking"]:.0f} speaking', "inferred",
                               f'{w["n"]} words~ in {s.get("span_s")} s from first word to last; {s.get("speech_s")} s of that is voice.',
                               conf=w.get("mean_p"), note="mean word probability"))
    pl = s.get("pause_len_s") or {}
    longest = sorted(d.get("pauses") or [], key=lambda q: -q["len_s"])[:5]
    ev = {e["id"]: e for e in (sp.get("crowd") or {}).get("events") or []}
    rows = "".join(f'<tr><td>{mmss(q["start"])}</td><td class="n">{q["len_s"]} s</td><td>{_bar(q["len_s"], longest[0]["len_s"])}</td>'
                   f'<td>{(esc(ev[q["crowd"]]["kind"]) + "~") if q.get("crowd") in ev else ""}</td></tr>' for q in longest)
    out.append(_sp_finding(
        ctx, "pause", f'{s.get("pauses")} pauses · middle {pl.get("p50")} s · longest {s.get("pause_len_max_s")} s', "measured",
        f'{pct(s.get("pause_share_of_span") or 0)} of the time between the first and last word is silence; {s.get("pauses_long")} '
        f'pauses last 1.5 s or more; {s.get("pauses_per_min")} pauses a minute. The longest:'
        f'<table><tr><th>at</th><th class="n">length</th><th></th><th>in it</th></tr>{rows}</table>' if longest else ""))
    ph = s.get("phrase_len_s") or {}
    out.append(_sp_finding(ctx, "phrase", f'{s.get("phrases")} phrases · middle {ph.get("p50")} s · longest {s.get("phrase_len_max_s")} s',
                           "measured", f'Most phrases last between {ph.get("p10")} and {ph.get("p90")} s. Their lengths are '
                           f'{esc(s.get("phrase_rhythm") or "?")} (spread {s.get("phrase_len_cv")}; 0 would be a metronome).'))
    if s.get("f0_hz"):
        rg = s.get("f0_range_hz") or [0, 0]
        out.append(_sp_finding(ctx, "pitch", f'{s["f0_hz"]:.0f} {ctx.term("hertz", "Hz")} · range {s.get("f0_range_st")} semitones', "measured",
                               f'The voice spends 90% of its time between {rg[0]:.0f} and {rg[1]:.0f} Hz. The tracker found a clear '
                               f'pitch on {pct(s.get("pitched_share") or 0)} of the voice (strength {s.get("pitch_strength")}).'))
        c = s.get("contours") or {}
        tot = sum(c.get(k, 0) for k in ("falling", "rising", "rise-fall", "flat")) or 1
        top = max(c.get(k, 0) for k in ("falling", "rising", "rise-fall", "flat")) or 1
        rows = "".join(f'<tr><td>{k}</td><td class="n">{c.get(k, 0)}</td><td>{_bar(c.get(k, 0), top)}</td><td class="n">{pct(c.get(k, 0) / tot)}</td></tr>'
                       for k in ("falling", "rising", "rise-fall", "flat"))
        out.append(_sp_finding(ctx, "contour", " · ".join(f'{c.get(k, 0)} {k}' for k in ("falling", "rising", "rise-fall", "flat")), "inferred",
                               f'<table><tr><th>shape</th><th class="n">phrases</th><th></th><th class="n">share</th></tr>{rows}</table>'))
    emph = sorted(d.get("emphasis") or [], key=lambda e: -e["score"])[:10]
    if emph:
        rows = "".join(f'<tr><td>{mmss(e["t"])}</td><td>{esc(e.get("word") or "-")}</td><td class="n">{e["db_over"]:+.1f} dB</td>'
                       f'<td class="n">{e["st_over"]:+.1f} semitones</td></tr>' for e in emph)
        out.append(_sp_finding(ctx, "emphasis", f'{s.get("emphasis")} peaks · {s.get("emphasis_per_min")} a minute', "measured",
                               f'Loudness while speaking moves over {s.get("level_range_db")} dB. The strongest (word~ from the transcript):'
                               f'<table><tr><th>at</th><th>word~</th><th class="n">louder by</th><th class="n">higher by</th></tr>{rows}</table>'))
    tl = d.get("timeline") or []
    arc = ""
    if tl:
        tr = d.get("trend") or {}
        bits = []
        for key, name in (("rate", "pace"), ("f0_hz", "pitch"), ("level_db", "level")):
            t = tr.get(key) or {}
            if t.get("first") is not None:
                bits.append(f'{name} {esc(t["word"])}~ ({t["first"]} to {t["last"]})')
        top_r = max((x["rate"] or 0) for x in tl) or 1
        top_f = max((x["f0_hz"] or 0) for x in tl) or 1
        rows = "".join(
            f'<tr><td>{mmss(x["start"])}-{mmss(x["end"])}</td><td class="n">{pct(x["speech_share"])}</td>'
            f'<td class="n">{x["rate"] if x["rate"] is not None else "-"}</td><td>{_bar(x["rate"] or 0, top_r, 70)}</td>'
            f'<td class="n">{round(x["f0_hz"]) if x["f0_hz"] else "-"}</td><td>{_bar(x["f0_hz"] or 0, top_f, 70)}</td>'
            f'<td class="n">{x["level_db"] if x["level_db"] is not None else "-"}</td><td class="n">{pct(x["crowd_share"])}</td></tr>' for x in tl)
        pk = tr.get("peak")
        arc = (f'<div class="eyebrow" style="margin:26px 0 8px">How it changes over time</div><p class="lede">First third against last '
               f'third: {"; ".join(bits) or "too short to say"}.'
               + (f' The most intense stretch (highest, fastest and loudest together) is {mmss(pk["start"])}-{mmss(pk["end"])}.' if pk else "")
               + f'</p><table><tr><th>window</th><th class="n">voice on</th><th class="n">syllables/s</th><th></th><th class="n">pitch Hz</th><th></th>'
               f'<th class="n">level dB</th><th class="n">crowd on</th></tr>{rows}</table>')
    return (f'<section id="delivery"><h2>The delivery</h2><p class="lede">How it is said: speed, silence, pitch and stress, measured on '
            f'the voice alone.</p>{"".join(out)}{arc}</section>')


def speech_crowd(ctx: Ctx, track: dict) -> str:
    sp, d, s = _sp_data(track)
    evs = (sp.get("crowd") or {}).get("events") or []
    rs = sp.get("response") or {}
    if not evs:
        return (f'<section id="crowd"><h2>The room</h2><p class="lede">No {_spw(ctx, "crowd_event", "crowd events")}: nothing but the '
                f'voice rises over the background for most of a second.</p></section>')
    rows = "".join(
        f'<tr><td>{esc(e["id"])}</td><td>{mmss(e["start"])}</td><td class="n">{e["len_s"]} s</td><td class="n">{e["level_db"]} dB</td>'
        f'<td><span style="color:{CROWD_COLORS.get(e["kind"], "#6F665C")}">■</span> {esc(e["kind"])}~</td>'
        f'<td>{esc(e.get("how") or ("the voice itself" if e["kind"] == "single voice" else "-"))}</td><td>{esc(e["why"])}</td></tr>' for e in evs)
    resp = ""
    if rs.get("events"):
        data = []
        if rs.get("median_lag_s") is not None:
            data.append(f'The room comes in {rs["median_lag_s"]} s after the line it answers (middle value).')
        if rs.get("median_hold_s") is not None:
            data.append(f'When the speaker waits, the silence lasts {rs["median_hold_s"]} s, against {rs.get("median_pause_without_s")} s '
                        'for an ordinary pause.')
        data.append(f'Answers: {rs.get("answers")} (waited {rs.get("waited")}, spoke over it {rs.get("spoke_over")}). Not answers: '
                    f'{rs.get("under_voice")} under the voice, {rs.get("opening")} before the first words, {rs.get("closing")} after the last.')
        resp = _sp_finding(ctx, "call_response", esc(rs.get("pattern") or ""), "inferred", " ".join(data))
    lk = sp.get("leak")
    leak = (f'<p class="lede">{lk["seconds"]} s of the effects track is one clear voice, not the room: {esc(lk["note"])}.</p>' if lk else "")
    return (f'<section id="crowd"><h2>The room</h2><p class="lede">Every {_spw(ctx, "crowd_event", "crowd event")}, with what the speaker '
            f'did. The kind is a reading of two numbers; the reason is in the last column.</p>'
            f'<table><tr><th>id</th><th>at</th><th class="n">length</th><th class="n">level</th><th>kind~</th><th>the speaker</th><th>why that kind</th></tr>{rows}</table>'
            f'{leak}{resp}</section>')


def speech_script(ctx: Ctx, track: dict, out: Path) -> str:
    """The delivery script on the page: words (when there are any), pause marks with lengths, the leaned-on words."""
    sp, d, s = _sp_data(track)
    from . import speech as sp_mod
    w = sp.get("words") or {}
    ok = w.get("status") == "ok"
    ev = {e["id"]: e for e in (sp.get("crowd") or {}).get("events") or []}
    pauses = {q["after"]: q for q in d.get("pauses") or []}
    emph = d.get("emphasis") or []
    lines = []
    for p in d.get("phrases") or []:
        text = esc(p.get("text") or "") if ok else ""
        for word in {e["word"] for e in emph if e.get("phrase") == p["id"] and e.get("word")}:
            text = re.sub(rf"(?<![\w>'])({re.escape(esc(word))})(?![\w<'])", r"<b>\1</b>", text, count=1)
        if not text:
            text = f'<span class="lowp">(phrase: {p["len_s"]} s, {p["syllables"]} syllables)</span>'
        elif (p.get("word_p") or 1) < 0.6:
            text = f'<span class="lowp">{text} ?</span>'
        tags = sp_mod.pace_tags(p, s)
        line = f'<span class="t">{mmss(p["start"])}</span>{text}' + (f'<span class="m">{esc(" · ".join(tags))}</span>' if tags else "")
        q = pauses.get(p["id"])
        if q:
            line += f'<span class="p">{sp_mod.pause_mark(q["len_s"])} {q["len_s"]}</span>'
            e = ev.get(q.get("crowd") or "")
            if e:
                line += f'<span class="c">{esc(e["kind"])}~ {e["len_s"]} s</span>'
        lines.append(line + ("<br><br>" if q and q["len_s"] >= 1.5 else "<br>"))
    link = (f'<div class="files"><a href="{esc(sp_mod.DELIVERY_MD)}">{esc(sp_mod.DELIVERY_MD)}</a> <span class="missing">the same '
            f'script as a text file</span>' if (out / sp_mod.DELIVERY_MD).exists() else "")
    for rel in (sp_mod.WORDS_SRT, sp_mod.WORDS_VTT):
        if (out / rel).exists():
            link += (("<br>" if link else '<div class="files">') + f'<a href="{esc(rel)}">{esc(rel)}</a> <span class="missing">the '
                     f'transcript~ as timed captions for a video editor or player</span>')
    link += "</div>" if link else ""
    return (f'<section id="script"><h2>The script</h2><p class="lede">The {_spw(ctx, "delivery_script", "delivery script")}: read it '
            f'aloud. <span class="mono">/</span> is a short pause, <span class="mono">//</span> a full one, <span class="mono">///</span> a long '
            f'one, each with its length in seconds; underlined words are leaned on; the small words after a line say how it differs from '
            f'this speaker\'s usual pace, level and pitch.' + (" The words~ are a model's transcript and can be wrong." if ok else
                                                               " There is no transcript, so each line is a phrase with its length.")
            + f'</p>{link}<details open><summary>the whole script ({len(lines)} phrases)</summary><p class="script">{"".join(lines)}</p></details></section>')


def speech_remake(ctx: Ctx, track: dict, out: Path) -> str:
    rows = []
    for rel, what in (("remake/delivery.md", "the delivery script: perform it yourself"), ("remake/chain.json", "the medium chain: the steps that put this recording's sound on your own clean reading"),
                      ("AUDIO.md", "the full write-up an agent reads")):
        if (out / rel).exists():
            rows.append(f'<a href="{esc(rel)}">{esc(rel)}</a> <span class="missing">{esc(what)}</span>')
    ch = track.get("chain") or {}
    chain = ("The sound of the recording itself (microphone, line, disc or tape, radio) is rebuilt separately as the medium chain"
             + (f' ({", ".join(ch.get("steps") or [])}): record your reading clean, then run {ch.get("apply")}.'
                if ch.get("status") == "ok" else ", which is not built for this breakdown yet."))
    return (f'<section id="remake"><h2>Remake</h2><p class="lede">Two parts: the {_spw(ctx, "delivery_script", "delivery")}, which a '
            f'person performs from the script, and the medium. {esc(chain)} {esc(track.get("rule") or "")}</p>'
            f'<div class="files">{"<br>".join(rows) or "<span class=missing>No remake files yet.</span>"}</div></section>')


def speech_glossary(ctx: Ctx) -> str:
    order = list(ctx.ex)
    keys = sorted(ctx.used, key=lambda k: order.index(k))
    items = "".join(
        f'<div class="g" id="g-sp-{esc(k)}"><div><h3>{esc(SPEECH_WORDS[k]["title"])}</h3><span class="tag">{esc(SPEECH_WORDS[k]["tag"])}</span></div>'
        f'<div><p>{esc(SPEECH_WORDS[k]["plain"])}</p><p class="why">{esc(SPEECH_WORDS[k]["why"])}</p></div></div>'
        for k in SPEECH_WORDS if k in ctx.__dict__.get("speech_used", []))
    items += "".join(
        f'<div class="g" id="g-{esc(k)}"><div><h3>{esc(ctx.ex[k]["title"])}</h3><span class="tag">{esc(ctx.ex[k]["tag"])}</span></div>'
        f'<div><p>{esc(ctx.ex[k]["plain"])}</p><p class="why">{esc(ctx.ex[k]["why_it_sounds_that_way"])}</p></div></div>'
        for k in keys)
    return f'<section id="words"><h2>Words used here</h2><p class="lede">Every term on this page, in plain language.</p>{items}</section>'


def speech_machine(track: dict, listen: dict | None) -> str:
    sp = track.get("speech") or {}
    d = sp.get("delivery") or {}
    data = {"schema": track.get("schema"), "tool": track.get("tool"), "kind": track.get("kind"),
            "kind_evidence": track.get("kind_evidence"), "source": track.get("source"), "probe": track.get("probe"),
            "mix": track.get("mix"), "speech": {**{k: v for k, v in sp.items() if k not in ("delivery", "crowd", "response")},
                                                "delivery": {k: v for k, v in d.items() if k not in ("phrases", "pauses", "emphasis")},
                                                "crowd": {k: v for k, v in (sp.get("crowd") or {}).items() if k != "events"},
                                                "response": {k: v for k, v in (sp.get("response") or {}).items() if k != "rows"}},
            "chain": track.get("chain"), "flags": track.get("flags"), "readers": track.get("readers"),
            "analysis": track.get("analysis"), "listen": listen}
    return (f'<section id="machine"><h2>Machine data</h2><details><summary>track.json summary (every phrase, pause and crowd event '
            f'is in track.json and AUDIO.md)</summary><pre>{esc(json.dumps(data, ensure_ascii=False, indent=1))}</pre></details></section>')


def render_speech(ctx: Ctx, track: dict, out: Path, listen: dict | None, errors: dict | None) -> str:
    mix_track = {**track, "mix": {k: v for k, v in (track.get("mix") or {}).items() if k != "tuning_cents"}}
    medium = medium_part(ctx, track, out, errors)
    body = (speech_head(ctx, track, out)
            + '<nav><a href="#listen">hear it</a><a href="#layers">what sounds when</a><a href="#delivery">the delivery</a>'
              '<a href="#crowd">the room</a><a href="#script">the script</a><a href="#mix">mix</a>'
            + ('<a href="#medium">how it was recorded</a>' if medium else "")
            + '<a href="#remake">remake</a><a href="#words">words</a><a href="#machine">machine data</a></nav>'
            + speech_listen(ctx, track, out, errors) + speech_lanes(ctx, track) + speech_delivery(ctx, track)
            + speech_crowd(ctx, track) + speech_script(ctx, track, out) + mix_part(ctx, mix_track) + medium
            + speech_remake(ctx, track, out))
    title = title_of(track, out)
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>How this was delivered: {esc(title)}</title><style>{CSS}{SFX_CSS}{SPEECH_CSS}{MEDIUM_CSS}</style></head><body>"
            + body + speech_glossary(ctx) + speech_machine(track, listen) + "</body></html>\n")



# --------------------------------------------------------------------------- how it was recorded (every kind)
# The medium layer: what captured and carried the audio (horn and disc, microphone and radio line, tape, a lossy
# upload), measured by rea_audio.medium, read~ as a carrier, and rebuilt by remake/chain.json. Same section on a
# song, a speech and a sound clip; the words come from rea_audio.medium_words.

MEDIUM_CSS = """
.cand{border-left:2px solid var(--acc);padding:2px 0 2px 14px;margin:0 0 12px;max-width:860px}
.cand.alt{border-left-color:var(--dim)}
.cand .ev{font-size:14.5px;color:var(--mute);line-height:1.45;margin:2px 0 0}
.cand .ev b{color:var(--ink);font-weight:400}
table.med td{vertical-align:top;padding:5px 12px 5px 0;border-top:1px solid var(--rule)}
table.med td.w{color:var(--mute);font-family:"Instrument Serif",Georgia,serif;font-size:14.5px;line-height:1.35}
.chain{font-size:15.5px;line-height:1.5;max-width:860px;padding-left:22px}
.chain li.off{color:var(--mute)}
.chain li.out{color:var(--dim)}
.chain .mono{font-size:12px}
"""
MEDIUM_TERMS = {"band": "band_limit", "floor": "noise_floor", "hum": "mains_hum", "clicks": "crackle", "wow": "wow_flutter"}


def medium_meta(ctx: Ctx, track: dict) -> str:
    """One row for a page head's meta grid: the carrier reading~, linking to the section."""
    from . import medium_words
    md = track.get("medium") or {}
    s = medium_words.short(md)
    if not s:
        return ""
    rd = md["reading"]
    era = f', era {rd["era~"][0]}-{rd["era~"][1]}' if rd.get("era~") else ""
    return (f'<span>recorded on</span><span><span class="inf">~</span><a href="#medium"><b>{esc(s.rstrip("~"))}</b></a> '
            f'({esc(rd.get("confidence"))} reading{esc(era)}; from the band, hiss, hum and crackle that were measured)</span>')


def medium_part(ctx: Ctx, track: dict, out: Path, errors: dict | None = None) -> str:
    from . import medium_words
    md = track.get("medium") or {}
    if not medium_words.ok(md):
        return ""
    rd = md["reading"]
    cands = rd.get("candidates") or []
    blocks = []
    for n, c in enumerate(cands):
        ev = "".join(f'<div class="ev"><b>{sign}</b> {esc(x)}</div>'
                     for sign, key in (("for", "for"), ("against", "against"), ("says nothing", "neutral")) for x in c.get(key) or [])
        blocks.append(f'<div class="cand{" alt" if n else ""}"><span class="inf">~</span><b>{esc(c.get("medium~"))}</b> '
                      f'<span class="mono">{pct(c.get("share") or 0)} of the evidence · {c["era"][0]}-{c["era"][1]}</span>{ev}</div>')
    proc = rd.get("processing") or []
    proc_html = ""
    gl = A.generations_line(md)
    if gl:
        proc_html += f'<p>{ctx.term("carrier_generations", "Generations")}: <span class="inf">~</span>{esc(gl)}.</p>'
    if proc:
        proc_html = ('<p>Done to it afterwards: ' + "; ".join(
            f'<span class="inf">~</span>{esc(p.get("what~"))}' for p in proc) + '.</p>')
    rows = []
    for x in medium_words.rows(md, track.get("kind")):
        name = ctx.term(MEDIUM_TERMS[x["key"]], x["name"]) if x["key"] in MEDIUM_TERMS else esc(x["name"])
        mark = "" if x["state"] == "measured" else f' <span class="inf">({esc(x["state"])})</span>'
        rows.append(f'<tr><td>{name}</td><td>{esc(x["value"])}{mark}</td><td class="w">{esc(x["plain"])}</td></tr>')
    ch = read_json(out / medium_words.CHAIN_FILE) if (out / medium_words.CHAIN_FILE).is_file() else None
    chain_html = ""
    if isinstance(ch, dict) and ch.get("steps"):
        lis, left = [], []
        for x in medium_words.chain_rows(ch):
            what = esc(x["what"][0].upper() + x["what"][1:])
            if x["state"] == "left out":   # not a step of this chain: listed apart, with the reason
                left.append(f'<li class="out">{what}. <span class="mono">{esc(x["note"])}</span></li>')
                continue
            why = (' <span class="mono">off by default</span>' if x["state"] == "off" else
                   f' <span class="mono">from {esc(x["from"])}</span>')
            lis.append(f'<li class="{"off" if x["state"] == "off" else ""}">{what}.{why}</li>')
        left_html = (f'<p class="lede" style="margin:14px 0 4px">Left out, because nothing was measured that would call '
                     f'for them:</p><ul class="chain">{"".join(left)}</ul>') if left else ""
        from .listen import PHRASE_WORDS, medium_phrase_words
        src_words = medium_phrase_words(track, out)
        voice = src_words != PHRASE_WORDS["band"]
        cells = [_player("a clean voice" if voice else "a clean phrase",
                         (src_words[0].upper() + src_words[1:] + ": no room, no noise, the full band.") if voice else
                         "Piano, guitar and a hi-hat from a software instrument: no room, no noise, the full band.",
                         "listen/medium-clean.mp3", out, errors, "medium"),
                 _player("the same phrase through the chain", "What this recording's equipment would have done to it. "
                         "Only the carrier is rebuilt: the notes and the playing are untouched.",
                         "listen/medium-rebuilt.mp3", out, errors, "medium")]
        if (out / "listen" / "medium-carrier.mp3").is_file():
            cells.append(_player("the same phrase as the original carrier~", "The as-carrier chain: what a restorer took out "
                                 "(crackle, hiss, wobble) put back at typical values for the carrier the reading names. Inferred.",
                                 "listen/medium-carrier.mp3", out, errors, "medium"))
        players = f'<div class="players">{"".join(cells)}</div>' if any(cells) else ""
        chain_html = (f'<h3 style="margin:26px 0 8px">The {ctx.term("rebuild_chain", "rebuild chain")}</h3>'
                      f'<p class="lede">The steps that put this recording\'s sound on a clean recording of your own, in '
                      f'order. Each step comes from one number above; a step with nothing measured behind it is left out, '
                      f'so no crackle is added to a recording that has none.</p>{players}<ol class="chain">{"".join(lis)}</ol>{left_html}'
                      f'<pre>rea-audio chain apply out/{esc(Path(out).name)} your-recording.wav</pre>'
                      + (f'<p>{esc(A.chain_variants_line(out))}.</p>' if A.chain_variants_line(out) else "")
                      + f'<div class="files"><a href="{esc(medium_words.CHAIN_FILE)}">{esc(medium_words.CHAIN_FILE)}</a> '
                      f'<span class="missing">the chain with every parameter</span></div>')
    era = f' Carrier era {rd["era~"][0]}-{rd["era~"][1]}.' if rd.get("era~") else ""
    return (f'<section id="medium"><h2>How it was recorded</h2><p class="lede">Every recording carries the sound of what '
            f'captured and carried it. That {ctx.term("medium_carrier", "medium")} is a layer of the audio, like an '
            f'instrument is. The reading is {ctx.term("unconfirmed", "inferred")} ({esc(rd.get("confidence"))}) from the '
            f'{ctx.term("measured", "measured")} numbers in the table: it names what the audio is consistent with. A clean '
            f'transfer hides the carrier, and a careful imitation reads the same as the real thing.{esc(era)}</p>'
            f'{"".join(blocks)}{proc_html}'
            f'<table class="med"><tr><th>what</th><th>this recording</th><th>what it is</th></tr>{"".join(rows)}</table>'
            f'{chain_html}</section>')


# --------------------------------------------------------------------------- entry points

def render_html(track: dict, out: Path, listen: dict | None = None, explain: dict | None = None) -> str:
    out = Path(out)
    ctx = Ctx(explain or load_explain())
    ctx.inst = load_instruments(track, out)
    errors = (listen or {}).get("errors") if isinstance(listen, dict) else None
    if track.get("kind") == "sfx":
        return render_sfx(ctx, track, out, listen, errors)
    if track.get("kind") == "speech":
        return render_speech(ctx, track, out, listen, errors)
    # what it is -> what it's made of -> layers over time -> structure -> pieces -> sound + mix -> rhythm ->
    # notes and chords (folded away when the track is not chord-led) -> remake
    sound = sound_part(ctx, track, out, errors)
    medium = medium_part(ctx, track, out, errors)
    studio = ('<a href="studio.html" style="font-weight:700">Open the listening room ↗</a>'
              if (out / "studio.html").is_file() else "")
    if (out / "rebuild/studio.html").is_file():
        studio += (' · <a href="rebuild/studio.html">Synthesized parts only</a>'
                   ' · <a href="rebuild/mix.wav">Generated WAV</a>'
                   ' · <a href="source-stems.html">Original stems</a>')
    if (out / "native/native.mmp").is_file():
        studio += ('<p><a href="native/native.mmp">Edit the synths in LMMS</a>'
                   ' · <a href="native/try-presets.mmp">Play the instruments</a>'
                   ' · <a href="native/mix.wav">Hear the native mix</a></p>')
    if (out / "standalone/Presets.zip").is_file():
        studio += ('<p><a href="standalone/Presets.zip">Standalone LMMS presets</a>'
                   ' · <a href="standalone/keyboard.mmp">Play the patches</a>')
        if (out / "standalone/new-melody.mmp").is_file():
            studio += (' · <a href="standalone/new-melody.mmp">Edit a new melody</a>'
                       ' · <a href="standalone/compare/Lead.wav">Compare the three lead sounds</a>')
        studio += '</p>'
    if (out / "playable/playable.mmp").is_file():
        studio += ('<p><a href="playable/playable.mmp">Edit the notes in LMMS</a>'
                   ' · <a href="playable/playable.mid">MIDI</a>')
        if (out / "playable/try-presets.mmp").is_file():
            studio += ' · <a href="playable/try-presets.mmp">Try the presets</a>'
        studio += ' · <a href="playable/presets/">Reusable presets</a></p>'
    quick = ('<p>Quick pass · Steady 4/4 assumed. The three parts are overlapping spectral estimates. '
             'The melody follows a dominant pitch and can include overtones.</p>'
             if track.get("analysis", {}).get("quick") else "")
    body = (head(ctx, track, out) + quick + studio
            + '<nav><a href="#made">what it\'s made of</a><a href="#layers">layers</a><a href="#sections">structure</a>'
              '<a href="#listen">stems</a>' + ('<a href="#sound">sound design</a>' if sound else "")
            + '<a href="#mix">mix</a>' + ('<a href="#medium">how it was recorded</a>' if medium else "") + '<a href="#rhythm">rhythm</a><a href="#harmony">notes and chords</a>'
              '<a href="#remake">remake</a><a href="#words">words</a><a href="#machine">machine data</a></nav>'
            + made_of(ctx, track, out, errors) + layer_map(ctx, track) + sections_part(ctx, track)
            + listen_section(ctx, track, out, errors) + sound + mix_part(ctx, track) + medium
            + rhythm_part(ctx, track) + harmony_part(ctx, track)
            + remake_part(ctx, track, out) + passes_part(out))
    words = glossary(ctx, visible_text(body), A.electronic(track), body)
    title = title_of(track, out)
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>How this was made: {esc(title)}</title><style>{CSS}{MEDIUM_CSS}</style></head><body>"
            + body + words + machine_part(track, listen) + "</body></html>\n")


def write(track: dict, out: Path, render_audio: bool = True) -> str:
    """Render the hear-it-alone audio (skipped when fresh), then write out/report.html atomically."""
    out = Path(out)
    listen_res: dict | None = None
    if render_audio:
        try:
            from . import listen
            listen_res = listen.render(track, out)
        except Exception as e:  # the report still renders; the players say what is missing
            listen_res = {"errors": {"original": f"listen.render failed: {e}"}}
    write_text(out / "report.html", render_html(track, out, listen_res))
    return "report.html"
