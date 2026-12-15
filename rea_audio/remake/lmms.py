"""An LMMS 1.2.2 project (out/<slug>.mmp, plain XML): the remake you can play with, in the song's own sounds.

Layout (when the instrument lab found instruments; lmms_instruments.py decides every sound):
- "Original (reference)": a sample track holding remake/kit/00-original.wav (else work/master.wav),
  placed where midi.Clock puts the audio and MUTED: the remake is what plays; unmute or solo it to A/B.
- "Melody: <lead> sound (...)" and "Chords: <pad / lead> sound (...)": the melody and chord notes as
  before, played by the rebuilt sound of the instrument that plays there in the song.
- one track per instrument, named in plain words with where its sound comes from:
  "Kick (from the song)" = Audio File Processor playing the hit cut out of the song, as step notes
  (one-shots); "Pumping bass (rebuilt synth)" = TripleOscillator set from the fitted patch;
  "... (rebuilt synth, as a sample)" = that patch rendered to one long note and played by AFP.
  Which of the three a pitched instrument gets is MEASURED (lmms_instruments.audition: LMMS renders
  each candidate, the one closest to the separated stem wins, and its level is set to the stem's).
- "Pump: ..." automation tracks: a part whose level moves the same way on every beat (a ducked
  bass; a lead that breathes with the beat) has its track volume driven by the measured
  level-over-a-beat curve.
- muted alternatives: the lead on "its own notes" (the Melody already plays it), a vocal chop.
- "<stem> only (from the song)": the separated stems as muted sample tracks, to A/B one part.
- Mixer: every rebuilt track plays into its own channel (fader = the staged trim, a Stereo Matrix
  when its sides were narrowed), all of them into "Remake bus (limiter)" (SWH Fast Lookahead
  Limiter, LADSPA, ceiling -1 dBFS, input gain set to the master's loudness), then the master at
  100; the muted references go to the master directly. lmms_instruments.stage sets the numbers.
- Every part is cut into one pattern per song section, named like the RPP's regions ("Chorus [E]");
  LMMS 1.2 has no timeline markers, so the section list is also written into the project notes.
Without lab instruments (or for build_gm) the old layout is written: Melody / Bass / Chords / Drums
through the stock Sf2 Player with GeneralUser GS.

Format facts, read from the LMMS v1.2.2 sources (github.com/LMMS/lmms, tag v1.2.2):
- DataFile.cpp: root <lmms-project version="1.0" type="song" creator="LMMS" creatorversion=...>,
  children <head> and <song>; <song> holds <trackcontainer type="song"> and <projectnotes> (HTML
  text, read by the GUI only; Song::loadProject); a project whose creatorversion equals the running LMMS is not upgraded.
- Song.cpp: head attributes bpm, timesig_numerator, timesig_denominator (MeterModel.cpp),
  mastervol, masterpitch. The tempo is an IntModel (Song.h), range 10..999: WHOLE BPM ONLY.
- MidiTime.h: DefaultTicksPerTact = 192 in 4/4, and Song::ticksPerTact = 192 * num / den, so a
  quarter note is always 48 ticks (Engine.cpp: framesPerTick = rate * 60 / (48 * bpm)).
- Track.h: track type 0 = instrument, 2 = sample, 5 = automation. Track.cpp: <track type name muted
  solo> + one child named after the track kind + one child per clip.
- Note.cpp / Note.h: <note pos len key vol pan>; key 0..107 with key 57 = A4 = 440 Hz, and
  MidiImport.cpp imports MIDI note n as key n - 12. vol is 0..200 (100 = default) and MidiImport
  maps velocity v to v * 200 / 127; Sf2 Player plays vol * basevelocity(63) / 100, so the MIDI
  velocity comes back within 1.
- Pattern.cpp: <pattern pos name type muted steps>; note pos is relative to the pattern; the length
  is not stored (it is recomputed: last note end rounded up to whole bars). For a Beat pattern
  (all notes are step notes) that only holds while `steps` equals the meter's steps per bar
  (MidiTime::stepsPerTact = bar ticks / 12); otherwise the length is steps * bar / steps-per-bar.
- sf2_player.cpp: <instrument name="sf2player"><sf2player src bank patch gain reverbOn chorusOn .../>.
- SampleTrack.cpp: <sampletco pos len muted src>; the sample plays at its own speed (no stretch).
- SampleBuffer::tryToMakeAbsolute: a RELATIVE src/sf2 path is looked up in LMMS's own sample
  folders, never next to the project, so every path here is absolute.
- AutomatableModel.cpp / AutomationPattern.cpp: an automated model is saved as an element
  <bpm value id/>; an <automationpattern> on an automation track lists <time pos value/> points and
  <object id/> links (resolved by that id).

Timing: note positions follow the song's own grid (midi.Clock ticks, 480 PPQ, scaled to 48 per
quarter). Whole BPM values are chosen bar by bar, even for a constant fractional tempo, so
rounding error stays local instead of accumulating across the song.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from .. import config
from ..util import write_text
from . import lmms_instruments as li
from . import midi

LMMS_VERSION = "1.2.2"
TPQ = 48                       # LMMS ticks per quarter note (MidiTime.h)
KEY_OFFSET = 12                # LMMS key = MIDI note - 12 (MidiImport.cpp)
NUM_KEYS = 108                 # Note.h: 9 octaves
TEMPO_ID = 1900001             # journalling id linking the tempo automation to <bpm>; < 2^23 like saved ids
DUCK_ID = 1900010              # first id of the track volumes the pump automation drives
PART_ORDER = ("melody", "bass", "chords", "drums")
NAMES = {"melody": "Melody", "bass": "Bass", "chords": "Chords", "drums": "Drums"}
TRACK_VOL = {"melody": 90, "bass": 100, "chords": 60, "drums": 100}   # LMMS track volume, 100 = unity


def lmms_tick(clock: midi.Clock, t: float) -> int:
    """Audio seconds -> LMMS ticks on the song's grid (DAW tick 0 = LMMS tick 0)."""
    return int(round(clock.tick(t) * TPQ / midi.PPQ))


def tempo_map(clock: midi.Clock) -> list[tuple[int, int]]:
    """Emit changes only. Clock.tempo_points() merges equal bars, losing the opportunity
    to repay rounding error on the next bar of a long fractional-BPM passage."""
    out, elapsed = [], 0.0
    for start, end, tick, _, beats in clock.segs:
        gap = clock.daw_time(end) - elapsed
        ideal = 60 * beats / max(1e-6, gap if gap > 0 else end - start)
        lo = min(999, max(10, math.floor(ideal)))
        bpm = min((lo, min(lo + 1, 999)), key=lambda b: abs(60 * beats / b - gap))
        elapsed += 60 * beats / bpm
        if not out or out[-1][1] != bpm:
            out.append((tick * TPQ // midi.PPQ, bpm))
    return out or [(0, 120)]


def seconds_to_ticks(tmap: list[tuple[int, int]], start_tick: int, seconds: float) -> int:
    """How many LMMS ticks `seconds` of real time spans from start_tick under the LMMS tempo map."""
    tick, left = float(start_tick), float(seconds)
    for i, (k0, bpm) in enumerate(tmap):
        k1 = tmap[i + 1][0] if i + 1 < len(tmap) else math.inf
        if tick >= k1:
            continue
        spt = 60.0 / (bpm * TPQ)
        n = min(k1 - tick, left / spt)
        tick += n
        left -= n * spt
        if left <= 1e-9:
            break
    return int(math.ceil(tick - start_tick))


def _key(pitch: int) -> int:
    k = int(pitch) - KEY_OFFSET
    while k < 0:
        k += 12
    while k >= NUM_KEYS:
        k -= 12
    return k


def _vol(vel) -> int:
    return int(round(max(1, min(127, int(vel if vel is not None else 90))) * 200 / 127))


def _section_name(s: dict) -> str:
    return f"{(s.get('label') or 'section').title()} [{s.get('pattern', '?')}]"


def _patterns(notes: list[dict], sections: list[dict], clock: midi.Clock, tpb: int) -> list[ET.Element]:
    """One <pattern> per section that holds notes. A note belongs to the section its start falls in
    (before the first section -> the first, after the last -> the last). Patterns start on a bar."""
    secs = sorted(sections, key=lambda s: s["start"]) or [{"start": 0.0, "label": "whole song", "pattern": "A"}]
    buckets: list[list[dict]] = [[] for _ in secs]
    starts = [s["start"] for s in secs]
    for n in notes:
        i = 0
        for j, st in enumerate(starts):
            if n["start"] >= st:
                i = j
        buckets[i].append(n)
    out = []
    for s, ns in zip(secs, buckets):
        if not ns:
            continue
        placed = []
        for n in sorted(ns, key=lambda n: (n["start"], n["pitch"])):
            a = lmms_tick(clock, n["start"])
            b = max(a + 1, lmms_tick(clock, n["end"]))
            placed.append((a, b - a, _key(n["pitch"]), _vol(n.get("vel"))))
        pos = min(lmms_tick(clock, s["start"]), placed[0][0]) // tpb * tpb
        el = ET.Element("pattern", {"pos": str(pos), "name": _section_name(s), "type": "1",
                                    "muted": "0", "steps": "16"})
        for a, ln, key, vol in placed:
            ET.SubElement(el, "note", {"pos": str(a - pos), "len": str(ln), "key": str(key),
                                       "vol": str(vol), "pan": "0"})
        out.append(el)
    return out


def _sf2(bank: int, patch: int) -> ET.Element:
    inst = ET.Element("instrument", {"name": "sf2player"})
    ET.SubElement(inst, "sf2player", {
        "src": Path(config.SOUNDFONT).absolute().as_posix(), "bank": str(bank), "patch": str(patch),
        "gain": "1", "reverbOn": "0", "reverbRoomSize": "0.2", "reverbDamping": "0", "reverbWidth": "0.5",
        "reverbLevel": "0.9", "chorusOn": "0", "chorusNum": "3", "chorusLevel": "2", "chorusSpeed": "0.3",
        "chorusDepth": "8"})
    return inst


def _instrument_track(part: str, notes: list[dict], track: dict, clock: midi.Clock, tpb: int) -> ET.Element:
    _, prog, _ = midi.PARTS[part]
    bank, patch = (128, 0) if part == "drums" else (0, prog)
    tr = ET.Element("track", {"type": "0", "name": NAMES[part], "muted": "0", "solo": "0"})
    it = ET.SubElement(tr, "instrumenttrack", {"vol": str(TRACK_VOL[part]), "pan": "0", "pitch": "0",
                                              "pitchrange": "1", "fxch": "0", "basenote": "57",
                                              "usemasterpitch": "0" if part == "drums" else "1"})
    it.append(_sf2(bank, patch))
    for p in _patterns(notes, track.get("sections") or [], clock, tpb):
        tr.append(p)
    return tr


def reference_audio(out: Path) -> Path | None:
    for p in (out / "remake" / "kit" / "00-original.wav", out / "work" / "master.wav"):
        if p.exists():
            return p
    return None


def _audio_seconds(p: Path, fallback: float) -> float:
    try:
        import soundfile as sf
        info = sf.info(str(p))
        return info.frames / info.samplerate
    except Exception:
        return fallback


def part_notes(track: dict) -> dict[str, list[dict]]:
    notes = track.get("_notes") or {}
    return {"melody": notes.get("melody", []), "bass": notes.get("bass", []),
            "chords": midi.chord_notes(track), "drums": notes.get("drums", [])}


def _project_notes(track: dict, clock: midi.Clock, tmap, tpb: int, ref: Path | None, base_bpm: int) -> str:
    from html import escape
    rh = track.get("rhythm") or {}
    lines = [
        "<b>What this is</b>: a remake of the song you can play with. Every part is a guess the analysis made.",
        "Original (reference) is the song itself and starts MUTED. Click its green light to hear it, "
        "or solo it to compare with the remake.",
        "Melody, Bass, Chords and Drums play through the Sf2 Player (GeneralUser GS). Double-click a "
        "block to open its notes in the Piano Roll.",
        "Each block is one song section; its name is the section's guess, and the letter in brackets "
        "says which sections sound alike (same letter = same music).",
        f"Tempo: the song measures {rh.get('bpm')} BPM; LMMS only takes whole numbers, so this project uses "
        f"{base_bpm}" + (" with a tempo track that follows the song bar by bar." if len(tmap) > 1 else "."),
        f"Bar 1 is the {'audio before the first downbeat' if clock.first_bar_index else 'first bar'}; "
        f"the song's bar 1 is LMMS bar {clock.first_bar_index + 1}.",
        "",
        "<b>Sections</b>",
    ]
    for s in track.get("sections") or []:
        bar = lmms_tick(clock, s["start"]) // tpb + 1
        m, sec = divmod(int(round(s["start"])), 60)
        lines.append(f"{escape(_section_name(s))}: bar {bar} ({m}:{sec:02d} in the song)")
    if ref is None:
        lines.append("")
        lines.append("No reference audio was found, so the Original track is missing.")
    body = "".join(f"<p>{ln if ln.startswith('<b>') else escape(ln)}</p>" if ln else "<p></p>" for ln in lines)
    return f"<html><body>{body}</body></html>"


def _head(track: dict, clock: midi.Clock, mastervol: int = 100):
    pts = clock.tempo_points()
    num, den = (pts[0]["num"], pts[0]["den"]) if pts else (4, 4)
    tpb = 192 * num // den
    tmap = tempo_map(clock)
    base_bpm = Counter(b for _, b in tmap).most_common(1)[0][0] if len(tmap) > 1 else tmap[0][1]
    root = ET.Element("lmms-project", {"version": "1.0", "type": "song", "creator": "LMMS",
                                       "creatorversion": LMMS_VERSION})
    head = ET.SubElement(root, "head", {"timesig_numerator": str(num), "timesig_denominator": str(den),
                                        "mastervol": str(mastervol), "masterpitch": "0"})
    if len(tmap) > 1:
        ET.SubElement(head, "bpm", {"value": str(base_bpm), "id": str(TEMPO_ID), "scale_type": "linear"})
    else:
        head.set("bpm", str(base_bpm))
    song = ET.SubElement(root, "song")
    tc = ET.SubElement(song, "trackcontainer", {"type": "song"})
    return root, song, tc, tpb, tmap, base_bpm


def _sample_track(tc, name: str, src: Path, track: dict, clock: midi.Clock, tmap) -> None:
    dur = _audio_seconds(src, float((track.get("source") or {}).get("duration") or 0))
    # the kit's copies are already padded by the clock's audio offset (kit.py: "every file starts at
    # time 0"), so they go at tick 0; work/master.wav is the bare song and goes where the song starts
    pos = 0 if Path(src).parent.name == "kit" else lmms_tick(clock, 0.0)
    tr = ET.SubElement(tc, "track", {"type": "2", "name": name, "muted": "1", "solo": "0"})
    ET.SubElement(tr, "sampletrack", {"vol": "100", "pan": "0"})
    ET.SubElement(tr, "sampletco", {"pos": str(pos), "len": str(seconds_to_ticks(tmap, pos, dur) + 1),
                                    "muted": "0", "src": Path(src).absolute().as_posix()})


def _tempo_track(tc, clock: midi.Clock, tmap, tpb: int) -> None:
    tr = ET.SubElement(tc, "track", {"type": "5", "name": "Tempo (follows the song)", "muted": "0", "solo": "0"})
    ET.SubElement(tr, "automationtrack")
    end = (clock.end_tick * TPQ // midi.PPQ) or tmap[-1][0] + tpb
    ap = ET.SubElement(tr, "automationpattern", {"pos": "0", "len": str(max(end, tmap[-1][0] + 1)),
                                                 "name": "Tempo", "prog": "0", "tens": "1", "mute": "0"})
    for k, bpm in tmap:
        ET.SubElement(ap, "time", {"pos": str(k), "value": str(bpm)})
    ET.SubElement(ap, "object", {"id": str(TEMPO_ID)})


def _finish(root, song, notes_html: str) -> str:
    pn = ET.SubElement(song, "projectnotes", {"x": "20", "y": "20", "width": "560", "height": "440",
                                              "visible": "1", "maximized": "0", "minimized": "0"})
    pn.text = notes_html
    ET.indent(root, space=" ")
    return '<?xml version="1.0"?>\n<!DOCTYPE lmms-project>\n' + ET.tostring(root, encoding="unicode") + "\n"


def build_gm(track: dict, out: Path, reference: bool = True) -> str:
    """The General MIDI project: Melody / Bass / Chords / Drums through the Sf2 Player. What `build`
    writes when the lab found no instruments, and the BEFORE side of lmms_instruments.compare."""
    out = Path(out)
    clock = midi.Clock(track)
    root, song, tc, tpb, tmap, base_bpm = _head(track, clock)
    ref = reference_audio(out) if reference else None
    if ref is not None:
        _sample_track(tc, "Original (reference)", ref, track, clock, tmap)
    for part, notes in part_notes(track).items():
        if notes:
            tc.append(_instrument_track(part, notes, track, clock, tpb))
    if len(tmap) > 1:
        _tempo_track(tc, clock, tmap, tpb)
    return _finish(root, song, _project_notes(track, clock, tmap, tpb, ref if reference else Path("."), base_bpm))


def _clips(rows: list[tuple], sections: list[dict], clock: midi.Clock, tpb: int) -> list[ET.Element]:
    """One <pattern> per section from lmms_instruments.rows: (tick, length, key, vol, song seconds).
    Step notes (length < 0) make it a Beat pattern (type 0), anything else a melody pattern."""
    secs = sorted(sections, key=lambda s: s["start"]) or [{"start": 0.0, "label": "whole song", "pattern": "A"}]
    starts = [s["start"] for s in secs]
    buckets: list[list[tuple]] = [[] for _ in secs]
    for row in rows:
        i = 0
        for j, st in enumerate(starts):
            if row[4] >= st:
                i = j
        buckets[i].append(row)
    out = []
    for s, rs in zip(secs, buckets):
        if not rs:
            continue
        pos = min(lmms_tick(clock, s["start"]), rs[0][0]) // tpb * tpb
        steps = all(r_[1] < 0 for r_ in rs)
        # steps = the meter's steps per bar (16 in 4/4, 8 in 2/4). Pattern::beatPatternLength: with any
        # other number a Beat pattern is cut to steps * bar / steps-per-bar ticks and the notes past
        # that never play (a 2/4 song written with 16 lost every drum hit after bar 2)
        el = ET.Element("pattern", {"pos": str(pos), "name": _section_name(s), "type": "0" if steps else "1",
                                    "muted": "0", "steps": str(max(1, tpb // 12))})
        for a, ln, key, vol, _ in rs:
            ET.SubElement(el, "note", {"pos": str(a - pos), "len": str(ln), "key": str(key), "vol": str(vol), "pan": "0"})
        out.append(el)
    return out


def _sound_notes(track: dict, clock: midi.Clock, tmap, tpb: int, ref, base_bpm: int, tracks: list[dict], stems: list[str]) -> str:
    from html import escape
    rh = track.get("rhythm") or {}
    how = {t["sound"]["how"] for t in tracks}
    lines = [
        "<b>What this is</b>: a remake of the song you can play with. Every sound that PLAYS was made by rea-audio "
        "(a synth it rebuilt from the song, or audio that synth rendered): nothing playing is cut from the song. Every part is a guess the analysis made.",
        "Original (reference) is the song itself and starts MUTED. Click its green light to hear it, or solo it to compare with the remake.",
    ]
    if "sample" in how:
        lines.append("(cut from the song, reference) = MUTED tracks, one under each rebuilt instrument: the hit that was cut out "
                     "of the song, on the same notes. Solo the rebuild, then solo its reference, to hear how close it is.")
    if how & {"synth", "rebuilt", "rebuilt-v1"}:
        lines.append("(rebuilt synth) = a TripleOscillator set to the measured sound: open the track to see the wave, "
                     "the detune, the filter and the envelope, and turn any of them.")
    spectral = any(t.get("spectral") for t in tracks)
    if spectral:
        lines.append("Spectral rebuild = newly synthesized SoundFont. Repeated notes set the relative "
                     "strength of overtones. Drum hits set a pitch sweep or a changing noise spectrum. "
                     "The comparison and fit details are in index.html and comparison.json beside this file.")
    if any(t["sound"]["how"] == "rebuilt-sampler" and not t.get("spectral") for t in tracks):
        lines.append("(rebuilt synth, recorded key by key) = the rebuilt synth rendered key by key into a SoundFont "
                     "(remake/instruments/<name>/rebuilt/) and played by the Sf2 Player: it holds what three oscillators "
                     "cannot do. No audio from the song is in it; its knobs are in rebuilt/params.json.")
    if how & {"rebuilt-hit", "synth-hit"}:
        lines.append("(rebuilt) = a drum hit rendered by the rebuilt drum synth, played by the Audio File Processor as "
                     "step notes (each one plays the whole hit). No audio from the song is in it.")
    if "synth-sample" in how:
        lines.append("(rebuilt synth, as a sample) = the rebuilt patch rendered to one long note (remake/lmms/) and played "
                     "by the Audio File Processor: no audio from the song is in it. Its knobs are in remake/instruments/<name>/patch.json.")
    if any(t["sound"]["how"] == "rebuilt-kit" and not t.get("spectral") for t in tracks):
        lines.append("(rebuilt, round robins) = the drum synth's one-shots in one SoundFont (remake/lmms/<name>-kit-*.sf2) "
                     "played by the Sf2 Player: every hit takes the next round robin (the keys take turns) and the "
                     "velocity picks the soft, middle or hard layer. No audio from the song is in it.")
    if "rebuilt-riser" in how:
        lines.append("(rebuilt noise sweep) = white noise from a TripleOscillator through LMMS's own filter; the "
                     "automation tracks under it move the cutoff and the level along the curves measured in the song.")
    if any(t.get("sketch") for t in tracks):
        lines.append("Chord sketch = the chords the analysis read, MUTED: no instrument of the song plays chords and no "
                     "piano or guitar part confirms them, so they never play over the song's own parts.")
    lines.append("Mixer (F9) has a channel for each rebuilt track. They feed the remake bus limiter. "
                 "The muted references go straight to the master.")
    if any(t["ducks"] for t in tracks):
        lines.append("Pump tracks are automation: each one moves a track's volume the same way on every beat, with the "
                     "curve measured in the song (a sidechain duck, or whatever else makes that part breathe with the "
                     "beat). Mute a Pump track to hear the part without it.")
    for t in tracks:
        if t.get("octaves"):
            k = t["octaves"]
            lines.append(f"The melody's notes were moved {abs(k)} octave{'s' if abs(k) > 1 else ''} {'down' if k < 0 else 'up'}: "
                         "that is where the instrument that plays it was measured in the song.")
    if any(t["muted"] and not t.get("reference") for t in tracks):
        lines.append("Other muted instrument tracks are alternatives (the lead on its own notes next to the Melody; "
                     "'the ear's pick' next to a sound you graded): unmute to try them.")
    if stems:
        lines.append("'... only (from the song)' tracks are the separated parts of the original, muted: solo one to compare it with its remake.")
    lines += [
        "Double-click a block to open its notes in the Piano Roll. Each block is one song section; the letter in "
        "brackets says which sections sound alike (same letter = same music).",
        f"Tempo: the song measures {rh.get('bpm')} BPM; LMMS only takes whole numbers, so this project uses "
        f"{base_bpm}" + (" with a tempo track that follows the song bar by bar." if len(tmap) > 1 else "."),
        f"Bar 1 is the {'audio before the first downbeat' if clock.first_bar_index else 'first bar'}; "
        f"the song's bar 1 is LMMS bar {clock.first_bar_index + 1}.",
        "",
        "<b>Tracks</b>",
    ]
    for t in tracks:
        lines.append(f"{t['name']}: {len(t['notes'])} notes" + (", muted" if t["muted"] else ""))
    if not spectral:
        lines += ["", "LISTENING-GUIDE.md beside this project says what to solo against what."]
    lines += ["", "<b>Sections</b>"]
    for s in track.get("sections") or []:
        bar = lmms_tick(clock, s["start"]) // tpb + 1
        m, sec = divmod(int(round(s["start"])), 60)
        lines.append(f"{_section_name(s)}: bar {bar} ({m}:{sec:02d} in the song)")
    if ref is None:
        lines += ["", "No reference audio was found, so the Original track is missing."]
    body = "".join(f"<p>{ln if ln.startswith('<b>') else escape(ln)}</p>" if ln else "<p></p>" for ln in lines)
    return f"<html><body>{body}</body></html>"


def stem_files(track: dict, out: Path) -> list[tuple[str, Path]]:
    """The separated stems that actually play, as kept in the remake kit (remake/kit/stem-<name>.wav)."""
    st = track.get("stems") or {}
    pres, files = st.get("presence") or {}, st.get("files") or {}
    got = []
    for name in ("drums", "bass", "other", "vocals", "piano", "guitar"):
        pr = pres.get(name) or {}
        if not (pr.get("share_db", 0) > -30 and pr.get("bars_on", 1) >= 0.03):
            continue
        # the kit's padded copy when the kit was written, else the stem itself (placed at the song's start)
        for p in (Path(out) / "remake" / "kit" / f"stem-{name}.wav", Path(out) / files.get(name, "-")):
            if p.is_file():
                got.append((name, p))
                break
    return got


FX_BUS = 1                     # mixer channel every rebuilt track sends to: the remake bus, with the limiter
AUTO_ID = 1900500              # first id of the models a sound's own automation drives (a riser's sweep)
SPLIT_ID = 1901000             # track volumes of the 2nd.. tracks of a part split per octave (li.octave_split) that a pump drives
REF_CHANNEL_VOL = 0.8          # the muted reference tracks keep the level they had under the old mastervol 80


def _effect(name: str, controls: ET.Element, key: ET.Element | None = None) -> ET.Element:
    e = ET.Element("effect", {"name": name, "on": "1", "wet": "1", "gate": "0", "autoquit": "1",
                              "autoquit_numerator": "4", "autoquit_denominator": "4", "syncmode": "0"})
    e.append(controls)
    e.append(key if key is not None else ET.Element("key"))
    return e


def limiter_effect(gain_db: float, limit_db: float = li.LIMIT_DB, release_s: float = 0.06) -> ET.Element:
    """SWH's Fast Lookahead Limiter (LADSPA, shipped with LMMS 1.2.2): input gain, ceiling, release.
    LadspaControls::loadSettings reads <port<proc><port index> data/>; the plugin's ports 0-2 are the
    input gain (dB, -20..20), the limit (dB, -20..0) and the release time (s, 0.01..2)."""
    c = ET.Element("ladspacontrols", {"ports": "4"})
    ET.SubElement(c, "port00", {"data": li._f(max(-20.0, min(20.0, gain_db)), 3)})
    ET.SubElement(c, "port01", {"data": li._f(max(-20.0, min(0.0, limit_db)), 3)})
    ET.SubElement(c, "port02", {"data": li._f(max(0.01, min(2.0, release_s)), 3)})
    key = ET.Element("key")
    ET.SubElement(key, "attribute", {"name": "file", "value": li.LIMITER[0]})
    ET.SubElement(key, "attribute", {"name": "plugin", "value": li.LIMITER[1]})
    return _effect("ladspaeffect", c, key)


def width_effect(w: float) -> ET.Element:
    """Stereo Matrix set to scale the sides by w and keep the middle: L' = aL + bR, R' = bL + aR with
    a = (1 + w) / 2, b = (1 - w) / 2 (StereoMatrixControls: l-l, l-r, r-l, r-r, -1..1, so 0 <= w <= 1:
    measured in LMMS 1.2.2, w = 0.5 puts the sides 6.0 dB down and leaves the middle exactly as it was)."""
    w = min(1.0, max(0.0, float(w)))
    a, b = (1.0 + w) / 2.0, (1.0 - w) / 2.0
    return _effect("stereomatrix", ET.Element("stereomatrixcontrols", {"l-l": li._f(a), "l-r": li._f(b), "r-l": li._f(b),
                                                                        "r-r": li._f(a)}))


def _fx_mixer(song: ET.Element, channels: list[dict]) -> None:
    """<fxmixer> (FxMixer::saveSettings): channel 0 is the master; every other channel sends to
    `send` at amount 1. A channel's volume multiplies what it sends (FxChannel::doProcessing)."""
    fx = ET.SubElement(song, "fxmixer")
    for c in channels:
        ch = ET.SubElement(fx, "fxchannel", {"num": str(c["num"]), "muted": "0", "volume": li._f(c.get("volume", 1.0), 6),
                                             "name": c["name"]})
        effs = c.get("effects") or []
        chain = ET.SubElement(ch, "fxchain", {"numofeffects": str(len(effs)), "enabled": "1" if effs else "0"})
        for e in effs:
            chain.append(e)
        if c["num"] != 0:
            ET.SubElement(ch, "send", {"channel": str(c.get("send", 0)), "amount": "1"})


def _automation_track(tc, name: str, muted: bool, model_id, segments) -> None:
    """`model_id`: one id, or a list (AutomationPattern drives every <object> it lists: the tracks of a
    part played on one cycle per octave share its pump)."""
    tr = ET.SubElement(tc, "track", {"type": "5", "name": name, "muted": "1" if muted else "0", "solo": "0"})
    ET.SubElement(tr, "automationtrack")
    for a, b, pts in segments:
        ap = ET.SubElement(tr, "automationpattern", {"pos": str(a), "len": str(b - a + 1), "name": name.split(":")[0],
                                                     "prog": "1", "tens": "1", "mute": "0"})
        for k, v in pts:
            ET.SubElement(ap, "time", {"pos": str(k - a), "value": str(v)})
        for m in (model_id if isinstance(model_id, (list, tuple)) else [model_id]):
            ET.SubElement(ap, "object", {"id": str(m)})


def _model_element(it: ET.Element, param: str, model_id: int) -> float:
    """Turn the attribute `param` of the instrument track (vol) or of its <eldata> (fcut) into the
    child element <param value id/> an automation pattern can drive (AutomatableModel::loadSettings
    reads either form). Returns the value it had."""
    host = it if param == "vol" else it.find("eldata")
    old = host.find(param)
    if old is not None:
        old.set("id", str(model_id))
        return float(old.get("value"))
    v = float(host.attrib.pop(param, "100" if param == "vol" else "14000"))
    ET.SubElement(host, param, {"value": li._f(v, 2), "id": str(model_id), "scale_type": "linear"})
    if param == "fcut":
        host.set("fwet", "1")
    return v


def build(track: dict, out: Path, tracks: list[dict] | None = None, reference: bool = True,
          patch_root: Path | None = None, sounds: dict | None = None, master: bool = True,
          levels: dict | None = None) -> str:
    """The project XML. `tracks` = a ready plan (lmms_instruments.plan / audition_plan); else the plan
    is made here from the cached audition (work/lmms_sounds.json), the staged levels
    (work/lmms_levels.json) or the defaults. `reference`: the muted original + stem tracks.
    `master`: the limiter on the remake bus (off for the per-track renders, which measure each
    track as it leaves its own channel). No lab instruments -> the General MIDI layout.

    Gain staging: every rebuilt track plays into its own mixer channel (its fader = the track's
    `trim`, set by lmms_instruments.stage so the track peaks at or under HEADROOM_DB alone; a Stereo
    Matrix there when its width was measured), every channel sends to the remake bus, and the bus's
    limiter brings the sum to the original's loudness without a clipped sample. The muted reference
    tracks go to the master directly (they are the song: they need no limiter)."""
    out = Path(out)
    if tracks is None:
        if sounds is None:
            sounds = li.cached_sounds(track, out, patch_root)
        tracks = li.plan(track, out, sounds, patch_root, levels=levels)
    if not tracks:
        return build_gm(track, out, reference)
    if levels is None:
        levels = li.levels_of(out)
    clock = midi.Clock(track)
    root, song, tc, tpb, tmap, base_bpm = _head(track, clock, 100)
    ref = reference_audio(out) if reference else None
    if ref is not None:
        _sample_track(tc, "Original (reference)", ref, track, clock, tmap)
    bus = (levels or {}).get("bus") or {}
    channels = [{"num": 0, "name": "Master"},
                {"num": FX_BUS, "name": "Remake bus (limiter)", "send": 0,
                 "effects": [limiter_effect(float(bus.get("gain_db", 0.0)), float(bus.get("limit_db", li.LIMIT_DB)),
                                            float(bus.get("release_s", 0.06)))] if master else []}]
    ref_ch = None
    autos, sweeps = [], []
    for i, t in enumerate(tracks):
        # one LMMS track, or (li.octave_split) one per octave of keys on that octave's own cycle: same
        # mixer channel, same gain, one pump driving all of them
        split = li.octave_split(t["sound"], t["notes"])
        vol_ids, ch = [], None
        for g, (snd, ns, label) in enumerate(split):
            vol_id = (DUCK_ID + i if g == 0 else SPLIT_ID + 10 * i + g) if t["ducks"] else None
            it, vol, post = li.instrument_track_staged(snd, t["gain"], vol_id)
            if ch is not None:
                pass
            elif t.get("reference"):
                if ref_ch is None:
                    ref_ch = len(channels)
                    channels.append({"num": ref_ch, "name": "References (cut from the song)", "volume": REF_CHANNEL_VOL, "send": 0})
                ch = ref_ch
            else:
                ch = len(channels)
                w = t.get("width")
                channels.append({"num": ch, "name": t["name"][:60], "send": FX_BUS,
                                 "volume": float(t.get("trim", li.DEFAULT_TRIM)) * post,
                                 "effects": [width_effect(float(w))] if w is not None and abs(float(w) - 1.0) > 1e-3 else []})
            it.set("fxch", str(ch))
            tr = ET.SubElement(tc, "track", {"type": "0", "name": t["name"] if label is None else f"{t['name']} {label}",
                                             "muted": "1" if t["muted"] else "0", "solo": "0"})
            tr.append(it)
            for clip in _clips(li.rows(ns, snd, clock, t.get("law", "level"), t.get("shift_s", 0.0)),
                               track.get("sections") or [], clock, tpb):
                tr.append(clip)
            if vol_id is not None:
                vol_ids.append(vol_id)
            if g == 0:
                for j, (param, label_, segs) in enumerate(li.sound_automation(snd, clock, vol)):
                    mid = AUTO_ID + 10 * i + j
                    _model_element(it, param, mid)
                    sweeps.append((t, label_, mid, segs))
        if vol_ids:
            autos.append((t, vol_ids[0] if len(vol_ids) == 1 else vol_ids, vol))
    for t, vol_id, vol in autos:
        depth = max((d.get("depth_db") or 0) for d in t["ducks"])
        _automation_track(tc, f"Pump: {t['name'].split(' (')[0]} dips {round(depth)} dB on every beat", t["muted"], vol_id,
                          li.duck_points(t["ducks"], clock, vol))
    for t, label, mid, segs in sweeps:
        _automation_track(tc, f"{t['name'].split(' (')[0]}: {label}", t["muted"], mid, segs)
    stems = stem_files(track, out) if reference else []
    for name, p in stems:
        _sample_track(tc, f"{name.title()} only (from the song)", p, track, clock, tmap)
    if len(tmap) > 1:
        _tempo_track(tc, clock, tmap, tpb)
    _fx_mixer(song, channels)
    return _finish(root, song, _sound_notes(track, clock, tmap, tpb, ref if reference else Path("."), base_bpm, tracks,
                                            [n for n, _ in stems]))


def write(track: dict, out: Path, patch_root: Path | None = None, sounds: dict | None = None) -> str:
    """out/<slug>.mmp. With REA_AUDIO_LMMS_AUDITION=1 and lmms.exe on this machine, the sounds are
    auditioned first when the cached audition is missing or of other patches (minutes of rendering);
    otherwise the cache (work/lmms_sounds.json) or the defaults are used. Helper audio under
    remake/lmms/ that the new project no longer plays is removed."""
    import os
    out = Path(out)
    if sounds is None and os.environ.get("REA_AUDIO_LMMS_AUDITION") == "1" and li.lmms_exe() is not None \
            and li.lab_of(out) and not li.cache_is_fresh(track, out, patch_root):
        try:
            sounds = li.audition(track, out, patch_root, log=lambda *_: None)
        except Exception as e:  # the project is still written, with the cache or the defaults
            track.setdefault("analysis", {})["lmms_audition_error"] = f"{type(e).__name__}: {e}"
    p = out / f"{out.name}.mmp"
    if sounds is None:
        sounds = li.cached_sounds(track, out, patch_root)
    levels = li.levels_of(out)
    tracks = li.plan(track, out, sounds, patch_root, levels=levels)
    xml = build(track, out, tracks=tracks, patch_root=patch_root, sounds=sounds, levels=levels)
    write_text(p, xml)
    d = li.lmms_dir(out)
    if d.is_dir():
        for f in list(d.glob("*.wav")) + list(d.glob("*.sf2")):
            if f.absolute().as_posix() not in xml:
                f.unlink()
    if tracks:
        try:
            write_text(out / "LISTENING-GUIDE.md", guide(track, out, tracks, sounds or {}))
        except Exception as e:  # the guide never costs a project
            track.setdefault("analysis", {})["lmms_guide_error"] = f"{type(e).__name__}: {e}"
    return str(p.relative_to(out)).replace("\\", "/")


def guide(track: dict, out: Path, tracks: list[dict], sounds: dict, numbers: dict | None = None) -> str:
    """LISTENING-GUIDE.md: one page for a listener (not a musician): the project's absolute path, what
    plays (every playing sound is made by rea-audio: a LIVE synth with turnable knobs, or audio our
    own synth rendered), which track to solo against which MUTED reference, what changed since the
    project heard before and why, what the numbers predict (the ear AND the numbers that do not use
    the ear: level-curve r, onset F, log-mel to the clean target, octave agreement, clipping, loudness),
    what is still weak, and the exact grade-page command with full paths.
    `numbers` = work/lmms_measure.json: {before: {tracks, mix}, after: {tracks, mix}, notes: {changes:
    [..], predict: [..], weak: [..], set_file: path}}; "notes" are a person's / an agent's lines for this
    song, printed as written. Without numbers the page still says what plays and how to compare."""
    import sys as _sys
    from ..util import read_json
    out = Path(out).absolute()
    numbers = numbers or read_json(out / "work" / "lmms_measure.json") or {}
    before, after = numbers.get("before") or {}, numbers.get("after") or {}
    notes = numbers.get("notes") or {}
    bt, at = before.get("tracks") or {}, after.get("tracks") or {}
    bm, am = before.get("mix") or {}, after.get("mix") or {}
    title = (track.get("source") or {}).get("title") or out.name
    made = {"rebuilt": ("live synth", "LMMS TripleOscillator set from the fit to many of the song's notes; every knob turns"),
            "rebuilt-v1": ("live synth", "LMMS TripleOscillator set from the PREVIOUS fit (kept so the new fit has to beat it)"),
            "synth": ("live synth", "LMMS TripleOscillator set from the patch fitted to one cut hit; every knob turns"),
            "rebuilt-sampler": ("rendered by rea-audio", "our fitted synth recorded on every key into a SoundFont (Sf2 Player)"),
            "rebuilt-hit": ("rendered by rea-audio", "one hit from the drum synth fitted to up to 32 of the song's hits (Audio File Processor)"),
            "synth-hit": ("rendered by rea-audio", "one hit from the drum patch fitted to one cut hit (Audio File Processor)"),
            "synth-sample": ("rendered by rea-audio", "one long note of a patch played as a sample (the kind you called really bad)"),
            "rebuilt-kit": ("rendered by rea-audio", "the drum fit's hits in a SoundFont: 3 alternating versions of each hit and soft / middle / hard layers, so no two hits in a row are identical"),
            "rebuilt-riser": ("live synth", "white noise through LMMS's filter; the filter and the level follow curves fitted to the song's riser"),
            "gm": ("stand-in", "a General MIDI stand-in")}
    py = Path(_sys.executable).absolute().as_posix() if "rea-audio" in Path(_sys.executable).as_posix() else \
        (out.parent.parent / ".venv" / "Scripts" / "python.exe").as_posix()
    repo = out.parent.parent.as_posix()

    def num(x, fmt="{:.0f}"):
        return "-" if x is None else fmt.format(x)

    def ear_pair(b: dict, a: dict) -> str:
        was = (b or {}).get("score")
        return f"{'not playing' if was is None else num(was)} -> {num((a or {}).get('score'))}"

    def ind(a: dict) -> str:
        i = (a or {}).get("independent") or {}
        bits = []
        # level curve and onsets over the whole song where the part plays (measure()), else the ear's own
        r = (a or {}).get("env_r", i.get("envelope_r"))
        if r is not None:
            bits.append(f"level r {r:.2f}")
        f = (a or {}).get("onset_f", i.get("onset_f"))
        if f is not None:
            bits.append(f"onsets {f:.2f}")
        if i.get("logmel_to_clean_db") is not None:
            bits.append(f"{i['logmel_to_clean_db']:.1f} dB from clean")
        if i.get("octave_agreement") is not None:
            bits.append(f"octave {i['octave_agreement'] * 100:.0f}%")
        return ", ".join(bits) or "-"

    def sure(a: dict) -> str:
        c = (a or {}).get("confidence")
        return "-" if c is None else ("high" if c >= 0.6 else "medium" if c >= 0.4 else "LOW")

    def still(a: dict, n: int = 2) -> str:
        w = [x.split(";")[0] for x in ((a or {}).get("words") or [])[:n]]
        return "; ".join(w) or "-"

    refs = {t["key"].split("~")[0]: t["name"] for t in tracks if t.get("reference")}
    playing = [t for t in tracks if not t.get("reference") and not t["muted"]]
    alts = [t for t in tracks if not t.get("reference") and t["muted"]]
    grade_cmd = f"{py} -m rea_audio.grade {out.as_posix()}" + (f" --set {Path(notes['set_file']).as_posix()}" if notes.get("set_file") else "")
    L = [f"# Listening guide: {title}", "",
         "Open this file in LMMS (File > Open):", "", f"`{(out / (out.name + '.mmp')).as_posix()}`", "",
         "## In one minute", "",
         f"- **{len(playing)} tracks play, and every one is a sound rea-audio made**: a live synth (open the track and "
         "every knob turns) or audio our own synth rendered. Nothing that plays is cut from the song.",
         "- **The song itself is there, muted, to compare with**: `Original (reference)` at the top, a `... only (from the "
         "song)` track per separated part at the bottom, and under each rebuilt track the hit cut from the song, "
         "`... (cut from the song, reference)`.",
         "- **How to compare**: click **Solo** on a playing track and listen, then solo the track named in the "
         "\"then solo\" column below. Switch back and forth on the same bar.", ""]
    # what changed
    L += ["## What changed since the last version, and why", ""]
    auto = []
    if bm or am:
        if bm.get("clipped_samples") is not None and am.get("clipped_samples") is not None:
            auto.append(f"**No more clipping.** The last version's mix had {bm['clipped_samples']:,} clipped samples "
                        f"({(bm.get('clipped_windows') or 0) * 100:.0f}% of the song's 50 ms moments had one); this one has "
                        f"{am['clipped_samples']:,}. Every track now plays into its own mixer channel set so it peaks at "
                        "-6 dBFS or lower on its own, and the `Remake bus (limiter)` channel brings the sum up to the "
                        "song's loudness without a clipped sample.")
        if am.get("lufs") is not None:
            auto.append(f"**Loudness**: the remake is {am['lufs']:.1f} LUFS against the song's {num(am.get('master_lufs'), '{:.1f}')} "
                        f"(the last version: {num(bm.get('lufs'), '{:.1f}')}). The limiter stops where pushing harder "
                        "only squashes the sound.")
    L += [f"- {x}" for x in (notes.get("changes") or []) + auto] + [""]
    # start with these
    graded = li.human_grades(out.name)
    first = []
    for t in playing:
        g = graded.get(t["key"]) or {}
        if g.get(t["sound"]["how"], 0) >= 4:
            first.append((0, t, f"you graded it {g[t['sound']['how']]:g} of 5: the yardstick to judge the rest by"))
    sc = lambda t: (at.get(t["key"]) or {}).get("score") or -1
    gain = lambda t: sc(t) - ((bt.get(t["key"]) or {}).get("score") or 0)
    first += [(1, t, "it changed the most since the last version") for t in sorted(playing, key=gain, reverse=True)[:3]
              if sc(t) >= 0 and t not in [x[1] for x in first]]
    if first:
        L += ["## Start with these", ""]
        for i, (_, t, why) in enumerate(sorted(first, key=lambda x: x[0])[:4], 1):
            key = t["key"]
            against = refs.get(key) or f"{t['stem'].title()} only (from the song)"
            L.append(f"{i}. Solo `{t['name']}`: {why} (ear {ear_pair(bt.get(key), at.get(key))}). Then solo `{against}`.")
        L.append("")
    # every track
    L += ["## Every track that plays", "",
          "| Solo this | then solo | what it is | ear: last version -> now | numbers without the ear (now) | how sure | what is still off |",
          "|---|---|---|---|---|---|---|"]
    for t in playing + alts:
        key = t["key"].split("~")[0]
        how = t["sound"]["how"]
        kind, how_made = made.get(how, ("", how))
        a = at.get(t["key"]) or {}
        against = f"`{t['stem'].title()} only (from the song)`" if key in ("melody", "chords") or key not in refs else f"`{refs[key]}`"
        extra = []
        if t.get("muted_by"):
            extra.append("MUTED by the fit check: " + t["muted_by"])
        elif t.get("sketch"):
            extra.append("MUTED: a sketch of the chords the analysis read; no instrument of the song plays chords")
        elif t["muted"]:
            extra.append("MUTED: an alternative, unmute it to try")
        if t["ducks"]:
            extra.append(f"its volume pumps {round(max((d.get('depth_db') or 0) for d in t['ducks']))} dB on every beat, as measured in the song")
        if t.get("frozen") and not t["muted"]:
            extra.append("kept exactly as you graded it")
        if li.octave_split(t["sound"], t["notes"])[0][2]:
            extra.append("split into one track per octave so the high notes keep their brightness")
        L.append(f"| `{t['name']}` | {against} | {kind}: {how_made}{'. ' + '. '.join(e[0].upper() + e[1:] for e in extra) if extra else ''} "
                 f"| {ear_pair(bt.get(key), a) if not t['muted'] else '-'} | {ind(a) if a else '-'} | {sure(a)} | {still(a)} |")
    pumps = [t for t in playing if t["ducks"]]
    if pumps:
        L += ["", "**The pump.** A `Pump: ...` automation track moves a part's volume on every beat with the curve measured in "
              "the song (the recipe that made the Pumping bass): "
              + ", ".join(f"`{t['name'].split(' (')[0]}` {round(max((d.get('depth_db') or 0) for d in t['ducks']))} dB" for t in pumps)
              + ". Mute a Pump track to hear the part without it."]
    none = [t["name"] for t in tracks if t.get("reference") and not any(
        x["key"].split("~")[0] == t["key"].split("~")[0] and not x.get("reference") for x in tracks)]
    if none:
        L += ["", "**Not rebuilt** (only the muted reference exists): " + ", ".join(f"`{n}`" for n in none) + "."]
    # predictions
    L += ["", "## What the numbers predict", "",
          "- **The ear** (0-100) is rea-audio's guess at how close a track sounds, trained on your grades. Under 30 is a "
          "sketch, 45 and up is the right family, 65 is where your Pumping bass sits. It rests on very few grades, so treat "
          "a few points as noise.",
          "- **Numbers without the ear** check it: *level r* (does the track get louder and quieter where the song does; "
          "1.0 = exactly), *onsets* (share of note starts that land where the song's do), *dB from clean* (how far its hits "
          "sound from the cleanest copy of that instrument; lower is closer), *octave* (share of notes in the same octave as "
          "the song). *How sure* is LOW when these disagree with the ear: then trust your ears over the score."]
    if am:
        L.append(f"- **Whole mix against the song**: ear {num(bm.get('ear'))} -> {num(am.get('ear'))}, level r "
                 f"{num(bm.get('env_r'), '{:.2f}')} -> {num(am.get('env_r'), '{:.2f}')}, onsets {num(bm.get('onset_f'), '{:.2f}')} -> "
                 f"{num(am.get('onset_f'), '{:.2f}')}, spectrum distance {num(bm.get('mel_db'), '{:.1f}')} -> {num(am.get('mel_db'), '{:.1f}')} dB.")
    L += [f"- {x}" for x in notes.get("predict") or []]
    # weak
    def weak_line(t):
        a = at.get(t["key"]) or {}
        if sure(a) == "LOW" and a.get("confidence_words"):
            return f"`{t['name']}`: the ear says {num(a.get('score'))} but the other numbers disagree ({a['confidence_words']}): trust your ears here"
        return f"`{t['name']}`: ear {num(a.get('score'))} ({still(a, 1)})"
    weak = [weak_line(t) for t in playing if ((at.get(t["key"]) or {}).get("score") or 100) < 35 or sure(at.get(t["key"])) == "LOW"]
    L += ["", "## Still weak", ""] + [f"- {x}" for x in (notes.get("weak") or []) + weak] + [""]
    # grade
    L += ["## Grade it (a few minutes; it teaches the ear your taste)", "",
          "Paste this into a terminal (PowerShell or Git Bash):", "", "```", grade_cmd, "```", "",
          "It prints a web address (http://127.0.0.1:...): open it in your browser. Each row plays a few seconds of the "
          "original, then two or more sounds, blind. Give each 1-5. A sound you grade 4 or 5 keeps playing; one you grade 1 or 2 is dropped the next "
          "time the sounds are picked. Press Ctrl-C in the terminal (or close it) when you are done.", "",
          f"Other DAWs (FL Studio, Ableton, any sampler): `{(out / 'remake' / 'kit' / 'rebuilt').as_posix()}` holds every "
          f"rebuilt instrument as WAVs + .sfz (+ .sf2 for the pitched ones); `{(out / 'remake' / 'kit' / 'README.txt').as_posix()}` "
          "says how to load them.", ""]
    return "\n".join(L)
