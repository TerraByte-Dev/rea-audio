"""A REAPER project (.RPP, plain text) that opens with the analysis lined up on the original audio.

Layout (out/<slug>.RPP, at the top of the breakdown so every media file sits below it):
- the tempo map from midi.Clock (one square tempo point per bar, so REAPER's bar lines sit on the
  song's real downbeats; a time signature is written on the first point and wherever it changes);
- "Original mix" (work/master.wav), unmuted;
- folder "Stems (guides)": one muted track per separated stem;
- Melody / Bass / Chords / Drums MIDI tracks, each one item that references remake/midi/<part>.mid.
  Melodic parts get ReaSynth with its default state, copied verbatim from projects REAPER saved.
  Drums get no instrument: ReaSynDr has no state chunk this module could verify, and it does not
  play the General MIDI drum notes the drum sketch uses, so the notes show but stay silent;
- section regions ("Chorus [E]") and one marker per chord change. Both are inferred; a chord
  ending in "?" is one the two chord readers disagreed on.

Format facts and where they come from (REAPER-saved .RPP files; the Cockos chunk wiki is offline):
- PT lines: `PT <seconds> <bpm> <shape> [<timesig> 0 1]`; shape 1 = square; timesig is packed
  numerator + (denominator << 16), e.g. 262148 = 4/4, 262147 = 3/4.
- Regions: `MARKER <id> <start> "<name>" 1` then `MARKER <id> <end> "" 1`; plain markers use flag 0.
- An external MIDI file: `<SOURCE MIDI` with `FILE "<path>" QN`.
- Media paths are written relative to the .RPP's folder. REAPER itself writes relative paths only
  for files at or below the project folder, so the project lives at the top of the breakdown and
  every path (work\\..., remake\\midi\\...) stays inside it.
"""

from __future__ import annotations

import os
import time
import uuid
from pathlib import Path

from ..util import write_text
from . import midi

GUID_NS = uuid.UUID("6f1f3c52-1c55-4f5e-9a57-6c3e2a4b8d10")
PART_ORDER = ("melody", "bass", "chords", "drums", "drone")
MIDI_VOL = 0.5  # -6 dB, so the original mix stays on top when everything plays together

# Default ReaSynth (stereo out, "Program 1"), byte for byte as REAPER 7.40/win64 saves a fresh instance.
REASYNTH = [
    '<VST "VSTi: ReaSynth (Cockos)" reasynth.dll 0 "" 1919251321<5653547265737972656173796E746800> ""',
    "  eXNlcu9e7f4AAAAAAgAAAAEAAAAAAAAAAgAAAAAAAABEAAAAAAAAAAAAEAA=",
    "  776t3g3wrd6mm8Q7F7fROlg59D4AAAAAAAAAAM5NAD/pZ4g9AAAAAAAAAD8AAIA/AACAPwAAAD8AAAAAAAAAAAAAAAA=",
    "  AFByb2dyYW0gMQAQAAAA",
    ">",
]

NOTES = """What this project is: the original song with the analysis laid on top, all lined up.
- Original mix: the song itself.
- Stems (guides): the song split into parts by a separation model (muted; unmute one to hear it alone).
- Melody, Bass, Chords, Drums: MIDI sketches the analysis guessed. Melody, Bass and Chords play
  through REAPER's built-in ReaSynth. Drums has no instrument loaded: add one (any drum sampler that
  follows General MIDI: kick 36, snare 38, closed hat 42) to hear it.
- Regions on the ruler: song sections. Names are the analysis's guess; the letter in brackets is
  which sections sound alike (same letter = same material).
- Markers: chord names, guessed. A '?' means the two chord detectors disagreed, so treat it as unconfirmed.
- Tempo: one tempo point per bar, measured from the beats, so the grid follows the band.
  DAW bar 1 is the audio before the first downbeat."""


def _q(s: str) -> str:
    """REAPER string quoting: double quotes, else single, else backticks (no escapes exist)."""
    s = " ".join(str(s).split())
    for d in ('"', "'", "`"):
        if d not in s:
            return f"{d}{s}{d}"
    return '"' + s.replace('"', "'") + '"'


def _guid(*parts) -> str:
    return "{" + str(uuid.uuid5(GUID_NS, "/".join(map(str, parts)))).upper() + "}"


def _f(x: float, n: int = 12) -> str:
    return f"{x:.{n}f}"


def _rel(target: Path, base: Path) -> str:
    return os.path.relpath(target, base)


def _audio_len(p: Path, fallback: float) -> float:
    try:
        import soundfile as sf
        info = sf.info(str(p))
        return info.frames / info.samplerate
    except Exception:
        return fallback


def tempo_lines(track: dict) -> list[str]:
    """PT lines, one per Clock segment. BPM is taken from the gap to the next point (beats * 60 / gap)
    so each bar lasts exactly what its stored position says; the last point keeps the Clock's BPM."""
    pts = midi.Clock(track).tempo_points()
    out, last_sig = [], None
    for i, p in enumerate(pts):
        bpm = p["bpm"]
        if i + 1 < len(pts) and pts[i + 1]["t"] > p["t"]:
            bpm = p["num"] * 60.0 / (pts[i + 1]["t"] - p["t"])
        line = f"PT {_f(p['t'])} {_f(bpm, 10)} 1"
        sig = (p["num"], p["den"])
        if sig != last_sig:
            line += f" {p['num'] + (p['den'] << 16)} 0 1"
            last_sig = sig
        out.append(line)
    return out


def marker_lines(track: dict) -> tuple[list[str], int, int]:
    """Regions for sections and markers for chord changes, sorted by time like REAPER writes them."""
    ev = []  # (time, order, lines)
    for i, s in enumerate(track.get("sections", []), 1):
        name = f"{(s.get('label') or 'section').title()} [{s.get('pattern', '?')}]"
        ev.append((s["start"], 0, [f"MARKER {i} {_f(s['start'])} {_q(name)} 1",
                                   f"MARKER {i} {_f(s['end'])} \"\" 1"]))
    n_reg = len(ev)
    prev, k = None, 0
    for c in track.get("harmony", {}).get("chords", []):
        name = c["label"] + ("?" if c.get("agree") == "no" else "")
        if name == prev:
            continue
        prev = name
        k += 1
        ev.append((c["t0"], 1, [f"MARKER {k} {_f(c['t0'])} {_q(name)} 0"]))
    ev.sort(key=lambda e: (e[0], e[1]))
    return [ln for _, _, lines in ev for ln in lines], n_reg, k


def _track(name: str, key: str, items: list[list[str]], *, mute: bool = False, isbus: str = "0 0",
           vol: float = 1.0, fx: list[str] | None = None) -> list[str]:
    g = _guid("track", key)
    L = [f"<TRACK {g}", f"  NAME {_q(name)}", "  PEAKCOL 16576", "  BEAT -1", "  AUTOMODE 0",
         f"  VOLPAN {vol:g} 0 -1 -1 1", f"  MUTESOLO {1 if mute else 0} 0 0", "  IPHASE 0",
         f"  ISBUS {isbus}", "  NCHAN 2", "  FX 1", f"  TRACKID {g}", "  MAINSEND 1 0"]
    if fx:
        L += ["  <FXCHAIN", "    SHOW 0", "    LASTSEL 0", "    DOCKED 0", "    BYPASS 0 0 0"]
        L += ["    " + ln for ln in fx]
        L += ["    FLOATPOS 0 0 0 0", f"    FXID {_guid('fx', key)}", "    WAK 0 0", "  >"]
    for it in items:
        L += ["  " + ln for ln in it]
    L.append(">")
    return L


def _item(key: str, name: str, length: float, source: list[str], pos: float = 0.0) -> list[str]:
    return ["<ITEM", f"  POSITION {_f(pos)}", "  SNAPOFFS 0", f"  LENGTH {_f(length)}", "  LOOP 0", "  ALLTAKES 0",
            "  FADEIN 1 0 0 1 0 0 0", "  FADEOUT 1 0 0 1 0 0 0", "  MUTE 0 0", "  SEL 0",
            f"  IGUID {_guid('item', key)}", f"  NAME {_q(name)}", "  VOLPAN 1 0 1 -1", "  SOFFS 0 0",
            "  PLAYRATE 1 1 0 -1 0 0.0025", "  CHANMODE 0", f"  GUID {_guid('take', key)}",
            *["  " + ln for ln in source], ">"]


def _wave(rel: str) -> list[str]:
    return ["<SOURCE WAVE", f"  FILE {_q(rel)}", ">"]


def _midi(rel: str) -> list[str]:
    return ["<SOURCE MIDI", f"  FILE {_q(rel)} QN", "  CCINTERP 32", "  IGNTEMPO 0 120 4 4", ">"]


def build(track: dict, out: Path) -> str:
    rdir = out
    dur = float(track.get("source", {}).get("duration") or (track["bars"][-1]["t1"] if track.get("bars") else 0))
    clk = midi.Clock(track)
    pts = clk.tempo_points()
    first = pts[0] if pts else {"bpm": 120.0, "num": 4, "den": 4}
    pt = tempo_lines(track)  # the project TEMPO line repeats the first point (the first DAW bar)

    L = [f'<REAPER_PROJECT 0.1 "6.0/win64" {int(time.time())}', "  <NOTES 0 2"]
    L += ["    |" + ln for ln in NOTES.splitlines()]
    L += ["  >", "  RIPPLE 0 0", "  AUTOXFADE 129", "  PEAKGAIN 1", "  PANLAW 1.41421356", "  PANMODE 3",
          "  TIMEMODE 1 5 -1 30 0 0 -1", "  CURSOR 0",
          f"  TEMPO {float(pt[0].split()[2]) if pt else first['bpm']:.6f} {first['num']} {first['den']}",
          "  PLAYRATE 1 0 0.25 4",
          "  MASTERAUTOMODE 0", "  MASTER_NCH 2 2", "  MASTER_VOLUME 1 0 -1 -1 1",
          "  <TEMPOENVEX", f"    EGUID {_guid('tempo')}", "    ACT 1 -1", "    VIS 1 0 1", "    LANEHEIGHT 0 0",
          "    ARM 0", "    DEFSHAPE 1 -1 -1"]
    L += ["    " + ln for ln in pt]
    L.append("  >")
    L += ["  " + ln for ln in marker_lines(track)[0]]

    tracks: list[list[str]] = []
    master = out / "work" / "master.wav"
    tracks.append(_track("Original mix", "original", [
        _item("original", "Original mix", _audio_len(master, dur), _wave(_rel(master, rdir)), pos=clk.shift)]))

    stems = [(k, out / v) for k, v in track.get("stems", {}).get("files", {}).items()]
    if stems:
        tracks.append(_track("Stems (guides)", "stems-folder", [], isbus="1 1"))
        for i, (name, p) in enumerate(stems):
            last = i == len(stems) - 1
            tracks.append(_track(f"{name.title()} stem", f"stem-{name}", [
                _item(f"stem-{name}", f"{name} (separated)", _audio_len(p, dur), _wave(_rel(p, rdir)), pos=clk.shift)],
                mute=True, isbus="2 -1" if last else "0 0"))

    for part in PART_ORDER:
        p = out / "remake" / "midi" / f"{part}.mid"
        if not p.exists():
            continue
        tname = midi.PARTS[part][2]
        tracks.append(_track(tname, f"midi-{part}", [_item(f"midi-{part}", tname, dur + clk.shift, _midi(_rel(p, rdir)))],
                             vol=MIDI_VOL, fx=None if part == "drums" else REASYNTH))

    for t in tracks:
        L += ["  " + ln for ln in t]
    L.append(">")
    return "\n".join(L) + "\n"


def write(track: dict, out: Path) -> str:
    out = Path(out)
    p = out / f"{out.name}.RPP"
    write_text(p, build(track, out))
    return str(p.relative_to(out)).replace("\\", "/")
