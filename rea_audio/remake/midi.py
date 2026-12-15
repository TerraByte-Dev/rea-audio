"""Tempo-mapped MIDI that lines up with the original audio in any DAW.

The clock, in order of preference:
- CONSTANT tempo when one tempo fits every downbeat within 35 ms (a click-track production: most pop
  and all electronic music). One tempo event; the DAW grid is clean and does not wobble with the
  beat tracker's bar-to-bar noise.
- otherwise one tempo event per bar, so the grid follows a live performance that really drifts. A tempo
  that measurably moves one way (rhythm.tempo_trend, or bars that follow the playing) always gets the
  per-bar map, even when a constant grid would fit within 35 ms.
Audio before the song's first downbeat is handled with an OFFSET, never with an odd tempo: the
project starts with k whole lead-in bars at the song's tempo and the audio is placed at
`shift` seconds, so the song's first downbeat lands exactly on DAW bar k+1. MIDI tick 0 is DAW time 0.
`shift`, `lead_bars` and `mode` are written to remake/midi/meta.json; the .RPP places the audio there.

Files (out/remake/midi/): full.mid (every part, Type 1) and one Type-0 file per part.

Where the notes come from: melody and chords as before. DRUMS and BASS come from the loop-aware
patterns (rea_audio/patterns.py, track["patterns"]) when they exist: every hit sits on the song's own
step grid (written by bar + step, so it is exactly on the DAW's 16th lines, not a rounded time),
drums on GM keys (kick 36, snare 38, clap 39, hat 42, open hat 46, tom 45, perc 37...), a pumped bass
as HELD notes plus a CC11 (expression) curve that ducks it on every beat. Without patterns the old
sketch transcription is used. Next to them: instruments.mid (one track per instrument the lab found,
named by role: Kick, Snare, Hat, Pumping bass, Lead...) and instruments/<id>.mid (one file each), so
a DAW user can drop each MIDI clip under the matching sample or synth patch.
"""

from __future__ import annotations

from pathlib import Path

import mido

from ..util import r

PPQ = 480
QUALITY_IVS = {
    "maj": [0, 4, 7], "min": [0, 3, 7], "dim": [0, 3, 6], "aug": [0, 4, 8], "sus2": [0, 2, 7], "sus4": [0, 5, 7],
    "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11], "min7": [0, 3, 7, 10], "minmaj7": [0, 3, 7, 11],
    "dim7": [0, 3, 6, 9], "hdim7": [0, 3, 6, 10], "maj6": [0, 4, 7, 9], "min6": [0, 3, 7, 9],
    "9": [0, 4, 7, 10, 14], "maj9": [0, 4, 7, 11, 14], "min9": [0, 3, 7, 10, 14], "aug7": [0, 4, 8, 10],
    "sus4(b7)": [0, 5, 7, 10], "7sus4": [0, 5, 7, 10], "sus2(b7)": [0, 2, 7, 10],
}
PARTS = {  # name: (channel, GM program, track name)
    "melody": (0, 80, "Melody (lead sketch)"),
    "bass": (1, 33, "Bass"),
    "chords": (2, 0, "Chords"),
    "drums": (9, 0, "Drums (sketch)"),
    "drone": (3, 0, "Drone (held low note~)"),
}
PATTERN_NAMES = {"bass": "Bass (patterns)", "drums": "Drums (patterns)"}   # track names when the part is pattern-built
ROLE_PROGRAM = {  # lab role -> GM program for the per-instrument tracks (a stand-in sound, never the real one)
    "sub bass": 39, "bass": 38, "reverse bass": 38, "kick-bass": 38, "lead": 81, "screech": 84, "pluck": 45, "stab": 62,
    "pad": 89, "guitar": 27, "piano/keys": 0, "vocal": 54, "riser-FX": 119, "FX": 98, "impact": 47,
}
DUCK_POINTS = 8          # CC11 points per beat for a pumped bass


class Clock:
    """Audio seconds -> MIDI ticks / DAW seconds. segs are (audio t0, audio t1, tick0, ticks, beats);
    the first segments may start before 0 (lead-in bars before the audio begins)."""

    MAX_DEV = 0.035  # seconds a fitted constant grid may miss a tracked downbeat by

    def __init__(self, track: dict):
        import numpy as np
        rh = track.get("rhythm") or {}
        self.bpb = int(rh.get("beats_per_bar") or 4)
        bars = track.get("bars") or []
        self.segs: list[tuple[float, float, int, int, int]] = []
        self.pickup_beats = 0
        self.mode, self.shift, self.lead_bars, self.fit_dev = "none", 0.0, 0, None
        self.bar_ticks: dict[int, tuple[int, int]] = {}
        if not bars:
            self.end_tick, self.first_bar_index = 0, 0
            return
        d = np.array([b["t0"] for b in bars] + [bars[-1]["t1"]], dtype=float)
        n = np.arange(len(d))
        L, anchor = (np.polyfit(n, d, 1) if len(d) >= 3 else (d[1] - d[0], d[0]))
        dev = float(np.max(np.abs(d[:-1] - (anchor + L * n[:-1])))) if len(d) >= 3 else 0.0
        self.fit_dev = dev
        self.moving = moving(track)
        if len(bars) >= 4 and dev <= self.MAX_DEV and L > 0 and not self.moving:
            self.mode = "constant"
            grid = anchor + L * n                      # fitted downbeats
        else:
            self.mode = "per-bar"
            grid = d.copy()
            L = float(np.median(np.diff(d)))
            # a last bar cut short by the end of the sound (track.audible) keeps the bar before's tempo, never
            # a doubled one: its line runs on past the audio, which ends inside it
            if len(grid) >= 3 and grid[-1] - grid[-2] < 0.75 * (grid[-2] - grid[-3]):
                grid[-1] = grid[-2] + (grid[-2] - grid[-3])
        first = float(grid[0])
        k = int(np.ceil(first / L - 1e-6)) if first > 0.01 else 0
        self.lead_bars = k
        self.shift = float(k * L - first) if k else float(-first if first < 0 else 0.0)
        tick = 0
        for j in range(k, 0, -1):                       # lead-in bars before the first downbeat
            a = first - j * L
            self.segs.append((a, a + L, tick, self.bpb * PPQ, self.bpb))
            tick += self.bpb * PPQ
        for i in range(len(bars)):
            # per bar, a bar the tracker heard with 3 or 5 beats keeps that count (a 3/4 or 5/4 bar at the tempo
            # around it): written as bpb beats it would read as a slowdown or a speed-up that is not in the playing
            nb = int(bars[i].get("beats") or self.bpb) if self.mode == "per-bar" else self.bpb
            nb = nb if 2 <= nb <= 7 else self.bpb
            self.segs.append((float(grid[i]), float(grid[i + 1]), tick, nb * PPQ, nb))
            tick += nb * PPQ
        self.end_tick = tick
        self.first_bar_index = k                        # DAW bar number of song bar 1, minus 1
        # song bar number -> (first tick, ticks): where a pattern step (bar + step) goes, exactly
        self.bar_ticks = {int(b.get("n", i + 1)): (self.segs[k + i][2], self.segs[k + i][3]) for i, b in enumerate(bars)}

    def tick(self, t: float) -> int:
        segs = self.segs
        if not segs:
            return int(round(t * 2 * PPQ))
        if t <= segs[0][0]:
            t0, t1, k0, n, _ = segs[0]
        elif t >= segs[-1][1]:
            t0, t1, k0, n, _ = segs[-1]
        else:
            lo, hi = 0, len(segs) - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if segs[mid][0] <= t:
                    lo = mid
                else:
                    hi = mid - 1
            t0, t1, k0, n, _ = segs[lo]
        return int(max(0, round(k0 + (t - t0) / max(t1 - t0, 1e-6) * n)))

    def daw_time(self, t: float) -> float:
        """Where audio time t sits on the DAW timeline (the audio item starts at `shift`)."""
        return t + self.shift

    def tempo_points(self) -> list[dict]:
        """[{t (DAW seconds), tick, bpm, num, den}]: one point per tempo or meter CHANGE (a constant
        song gets exactly one). The RPP writer uses this same list."""
        out = []
        for t0, t1, k0, n, beats in self.segs:
            spb = (t1 - t0) / max(beats, 1)
            bpm = r(60.0 / spb, 4) if spb > 0 else 120.0
            if out and abs(out[-1]["bpm"] - bpm) < 1e-3 and out[-1]["num"] == beats:
                continue
            out.append({"t": r(self.daw_time(t0), 6), "tick": k0, "bpm": bpm, "num": beats, "den": 4})
        return out


def moving(track: dict) -> bool:
    """The tempo measurably changes: a trend (speeds up / slows down) or a bar grid that follows the playing."""
    rh = track.get("rhythm") or {}
    return bool((rh.get("tempo_trend") or {}).get("trend")) or str(rh.get("grid") or "").startswith("follows")


def _key_sig(track: dict) -> str | None:
    k = track["harmony"]["key"]
    name = k["tonic"] + ("m" if k["mode"] == "minor" else "")
    try:
        mido.MetaMessage("key_signature", key=name)
        return name
    except Exception:
        return None


def free_time(track: dict) -> bool:
    """A song in free time: its bars are 2-second windows on a nominal 120 BPM clock (rhythm.free_time).
    A sound effect or a speech also has no pulse, but its one bar spans the clip: not this case."""
    return track.get("kind", "song") == "song" and (track.get("rhythm") or {}).get("pulse") == "free"


def conductor(track: dict, clock: Clock) -> list[tuple[int, mido.Message]]:
    ev: list[tuple[int, mido.Message]] = [(0, mido.MetaMessage("track_name", name="Tempo map + sections"))]
    last_sig = None
    for p in clock.tempo_points():
        ev.append((p["tick"], mido.MetaMessage("set_tempo", tempo=int(round(60_000_000 / p["bpm"])))))
        if (p["num"], p["den"]) != last_sig:
            ev.append((p["tick"], mido.MetaMessage("time_signature", numerator=p["num"], denominator=p["den"])))
            last_sig = (p["num"], p["den"])
    ks = _key_sig(track)
    if ks:
        ev.append((0, mido.MetaMessage("key_signature", key=ks)))
    if free_time(track):
        ev.append((0, mido.MetaMessage("marker", text="FREE TIME: 120 BPM here is a ruler (1 bar = 2 s), not the tempo")))
    tt = (track.get("rhythm") or {}).get("tempo_trend") or {}
    if tt.get("trend") and tt.get("words"):
        # rhythm.tempo_map_check: a bar more than 10% off the beats' own tempo curve is named here, so the map is never
        # sold as following the playing where it does not
        off = ((track.get("rhythm") or {}).get("tempo_map_check") or {}).get("bars_off") or []
        txt = f"Tempo map follows the playing: {tt['words']}" + (
            f"; check by ear: bar(s) {', '.join(str(b['bar']) for b in off[:6])} sit over 10% off the beats' own tempo"
            if off else "")
        ev.append((0, mido.MetaMessage("text", text=txt.encode("ascii", "replace").decode("ascii"))))
    for s in track["sections"]:
        lab = (s.get("label") or "section").title()
        ev.append((clock.tick(s["start"]), mido.MetaMessage("marker", text=f"{lab} [{s.get('pattern', '?')}]")))
    return ev


def note_ticks(n: dict, clock: Clock) -> tuple[int, int]:
    """(on tick, off tick). A pattern note carries bar + step (+ `sub` steps per beat when not 16ths,
    `len` in steps) and goes exactly on that grid line; any other note goes by its time."""
    bt = clock.bar_ticks.get(n.get("bar")) if n.get("step") is not None else None
    if bt is None:
        a = clock.tick(n["start"])
        return a, max(a + 10, clock.tick(n["end"]))
    per = PPQ / (n.get("sub") or 4)
    a = int(round(bt[0] + n["step"] * per))
    return a, a + max(10, int(round((n.get("len") or 1) * per)))


def _notes_events(notes: list[dict], clock: Clock, ch: int) -> list[tuple[int, mido.Message]]:
    ev = []
    for n in notes:
        a, b = note_ticks(n, clock)
        v = int(max(1, min(127, n.get("vel", 90))))
        ev.append((a, mido.Message("note_on", channel=ch, note=int(n["pitch"]), velocity=v)))
        ev.append((b, mido.Message("note_off", channel=ch, note=int(n["pitch"]), velocity=0)))
    return ev


def chord_voicing(root_pc: int, quality: str, low: int = 52) -> list[int]:
    """Close position from the first root at or above `low` (E3): playable, mid-register."""
    ivs = QUALITY_IVS.get(quality) or QUALITY_IVS.get(quality.split("(")[0]) or \
        QUALITY_IVS["min" if quality.startswith("min") else "maj"]
    root = low + (root_pc - low) % 12
    return [root + i for i in ivs]


DRONE_FIFTH_MIN = 0.10   # the fifth joins the held note when it holds this much of the low register on its own


def drone_notes(track: dict) -> dict[str, list[int]] | None:
    """{section id: [MIDI notes held]} for music over a drone (harmony.drone): the drone note from E2 up, plus its
    fifth when the fifth itself holds the low register (fiddle-stepp: Db + Ab, 19%). Only the sections the drone
    reader marked (s["drone"]); the rest rest. None when there is no drone."""
    dr = (track.get("harmony") or {}).get("drone") or {}
    if not dr.get("is_drone"):
        return None
    fifth = (dr.get("fifth_share") or 0) >= DRONE_FIFTH_MIN
    got = {}
    for s in track.get("sections") or []:
        sd = s.get("drone") or {}
        if sd.get("pc") is None:
            continue
        b = 40 + (int(sd["pc"]) - 40) % 12
        got[s["id"]] = [b, b + 7] if fifth and sd["pc"] == dr.get("pc") else [b]
    return got or None


def drone_part(track: dict) -> list[dict]:
    """The drone as a MIDI part: each drone section's note(s) held from its start to its end. Only when there are no
    chords (the drone gate emptied them): the low part of a piece that does not move between chords."""
    dn = drone_notes(track) if not (track.get("harmony") or {}).get("chords") else None
    if not dn:
        return []
    return [{"pitch": p, "start": s["start"], "end": s["end"], "vel": 64}
            for s in track.get("sections") or [] for p in dn.get(s.get("id"), [])]


def chord_notes(track: dict) -> list[dict]:
    out = []
    for c in track["harmony"]["chords"]:
        for p in chord_voicing(c["root_pc"], c["quality"]):
            out.append({"pitch": p, "start": c["t0"], "end": c["t1"], "vel": 72})
    return out


def _track(name: str, events: list[tuple[int, mido.Message]], program: int | None = None, ch: int = 0) -> mido.MidiTrack:
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("track_name", name=name, time=0))
    if program is not None and ch != 9:
        tr.append(mido.Message("program_change", channel=ch, program=program, time=0))
    # note_off before note_on at the same tick, so repeated notes retrigger cleanly
    order = lambda m: 0 if m.type == "note_off" else 1 if not m.is_meta else -1
    last = 0
    for tick, msg in sorted(events, key=lambda e: (e[0], order(e[1]))):
        tr.append(msg.copy(time=max(0, tick - last)))
        last = max(last, tick)
    tr.append(mido.MetaMessage("end_of_track", time=0))
    return tr


def part_notes(track: dict) -> dict[str, list[dict]]:
    """Notes per part. Drums and bass are the loop-aware patterns' realised notes when the track has
    them (track["patterns"]), else the sketch transcription. Other writers (LMMS, RPP) can call this
    to get the same notes the MIDI files hold; `note_ticks` places them."""
    from .. import patterns as pt
    notes = track.get("_notes") or {}
    pats = track.get("patterns") or {}
    return {"melody": notes.get("melody", []), "bass": pt.bass_notes(pats) or notes.get("bass", []),
            "chords": chord_notes(track), "drums": pt.drum_notes(pats) or notes.get("drums", []),
            "drone": drone_part(track)}


def pattern_built(track: dict) -> dict[str, bool]:
    """Which of drums / bass come from patterns (the rest is the sketch)."""
    from .. import patterns as pt
    pats = track.get("patterns") or {}
    return {"drums": bool(pt.drum_notes(pats)), "bass": bool(pt.bass_notes(pats))}


def duck_events(ducks: list[dict], clock: Clock, ch: int) -> list[tuple[int, mido.Message]]:
    """CC11 (expression) that ducks a held bass on every beat, from the measured level-over-the-beat
    profile (dB under the beat's peak). 40 dB = the full controller range, the usual synth law."""
    ev = []
    for d in ducks or []:
        prof = d.get("profile_db") or []
        if len(prof) < 2:
            continue
        a, b = clock.tick(d["start"]), clock.tick(d["end"])
        a = int(round(a / PPQ)) * PPQ                      # sections start on a beat line
        last = None
        for beat in range(a, b, PPQ):
            for j in range(DUCK_POINTS):
                db = prof[int(j * len(prof) / DUCK_POINTS)]
                v = int(max(1, min(127, round(127 * 10 ** (min(0.0, db) / 40.0)))))
                if v != last:
                    ev.append((beat + j * PPQ // DUCK_POINTS, mido.Message("control_change", channel=ch, control=11, value=v)))
                    last = v
        ev.append((b, mido.Message("control_change", channel=ch, control=11, value=127)))
    return ev


def instrument_parts(track: dict) -> list[dict]:
    """One part per lab instrument that has a pattern: {id, name, role, kind, channel, program, notes, ducks}.
    Drums share channel 10 (GM keys); every pitched instrument gets its own channel while they last."""
    pats = track.get("patterns") or {}
    free = [c for c in range(16) if c != 9]
    out = []
    for k, p in pats.items():
        ns = p.get("realised_notes") or []
        if not ns:
            continue
        drum = p.get("kind") == "drum"
        ch = 9 if drum else free[len([o for o in out if o["channel"] != 9]) % len(free)]
        out.append({"id": k, "name": p.get("name") or k, "role": p.get("role"), "kind": p.get("kind"), "channel": ch,
                    "program": None if drum else ROLE_PROGRAM.get(p.get("role") or "", 80), "notes": ns,
                    "ducks": p.get("ducks") or []})
    return out


def _electronic(track: dict) -> bool:
    from .. import audiomd
    return audiomd.electronic(track)


def part_events(track: dict, clock: Clock) -> dict[str, list]:
    out = {}
    pats = track.get("patterns") or {}
    for name, ns in part_notes(track).items():
        ch, prog, _ = PARTS[name]
        ev = _notes_events(ns, clock, ch)
        if name == "chords":
            ev += [(clock.tick(c["t0"]), mido.MetaMessage("text", text=c["label"])) for c in track["harmony"]["chords"]]
        if name == "bass" and ev and pattern_built(track)["bass"]:
            for p in pats.values():
                if p.get("stem") == "bass" and p.get("ducks"):
                    ev += duck_events(p["ducks"], clock, ch)
        out[name] = ev
    return out


def _save(mf: mido.MidiFile, p: Path) -> None:
    import os
    tmp = p.with_name(p.name + ".tmp")
    mf.save(str(tmp))
    os.replace(tmp, p)


def write_all(track: dict, out: Path) -> dict:
    d = out / "remake" / "midi"
    d.mkdir(parents=True, exist_ok=True)
    clock = Clock(track)
    cond = conductor(track, clock)
    parts = part_events(track, clock)
    files = {}
    full = mido.MidiFile(type=1, ticks_per_beat=PPQ)
    full.tracks.append(_track("Tempo map + sections", cond[1:]))
    built = pattern_built(track)
    for name, ev in parts.items():
        if not ev:
            continue
        ch, prog, tname = PARTS[name]
        if built.get(name):
            tname = PATTERN_NAMES[name]
        if name == "melody" and not _electronic(track):
            # a square-wave lead (GM 80) frames a fiddle or a voice as a synth: off electronic music the melody sketch
            # plays on a neutral piano, like the chords and the Keys file
            prog, tname = 0, "Melody (sketch, piano stand-in)"
        full.tracks.append(_track(tname, ev, prog, ch))
        # per-part files are Type 0 (one track: tempo map + notes) so a DAW that drops a file onto
        # one track (REAPER item sources) gets the notes, not just the conductor track
        one = mido.MidiFile(type=0, ticks_per_beat=PPQ)
        one.tracks.append(_track(tname, cond[1:] + ev, prog, ch))
        p = d / f"{name}.mid"
        _save(one, p)
        files[name] = str(p.relative_to(out)).replace("\\", "/")
    p = d / "full.mid"
    _save(full, p)
    files["full"] = str(p.relative_to(out)).replace("\\", "/")
    # one track per lab instrument (its own file each, and instruments.mid with all of them)
    insts = instrument_parts(track)
    if insts:
        (d / "instruments").mkdir(exist_ok=True)
        allm = mido.MidiFile(type=1, ticks_per_beat=PPQ)
        allm.tracks.append(_track("Tempo map + sections", cond[1:]))
        files["instruments"] = {}
        for ip in insts:
            ev = _notes_events(ip["notes"], clock, ip["channel"]) + duck_events(ip["ducks"], clock, ip["channel"])
            allm.tracks.append(_track(ip["name"], ev, ip["program"], ip["channel"]))
            one = mido.MidiFile(type=0, ticks_per_beat=PPQ)
            one.tracks.append(_track(ip["name"], cond[1:] + ev, ip["program"], ip["channel"]))
            p = d / "instruments" / f"{ip['id']}.mid"
            _save(one, p)
            files["instruments"][ip["id"]] = str(p.relative_to(out)).replace("\\", "/")
        p = d / "instruments.mid"
        _save(allm, p)
        files["instruments_full"] = str(p.relative_to(out)).replace("\\", "/")
    # every .mid this folder holds is this run's: a part that has no notes now (chords under a drone, an
    # instrument the lab dropped) must not keep last run's file, which AUDIO.md, the kit and listen/ would publish
    keep = {files[k] for k in PARTS if k in files} | {files["full"], files.get("instruments_full")} \
        | set((files.get("instruments") or {}).values())
    gone = [str(p.relative_to(out)).replace("\\", "/") for p in sorted(d.rglob("*.mid"))
            if str(p.relative_to(out)).replace("\\", "/") not in keep]
    for rel in gone:
        (out / rel).unlink(missing_ok=True)
    if not insts and (d / "instruments").is_dir() and not any((d / "instruments").iterdir()):
        (d / "instruments").rmdir()
    files["removed_stale"] = gone
    files["pattern_built"] = built
    files["pickup_beats"] = clock.pickup_beats
    files["song_bar1_is_daw_bar"] = clock.first_bar_index + 1
    files["audio_offset_s"] = round(clock.shift, 6)
    files["tempo_mode"] = clock.mode
    # free time (rhythm.free_time): the grid is a ruler of 2-second windows, not the music's tempo.
    # The files say so, so nothing downstream prints "120 BPM" as a finding
    free = free_time(track)
    files["free_time"] = free
    from ..util import write_json
    write_json(d / "meta.json", {"pickup_beats": clock.pickup_beats, "song_bar1_is_daw_bar": clock.first_bar_index + 1,
                                 "audio_offset_s": round(clock.shift, 6), "lead_bars": clock.lead_bars,
                                 "tempo_mode": clock.mode, "free_time": free,
                                 "tempo_is": "a ruler (120 BPM, 1 bar = 2 s), not the music's tempo: notes are placed by the clock"
                                 if free else "the tracked tempo map",
                                 "grid_fit_max_dev_ms": round((clock.fit_dev or 0) * 1000, 1),
                                 "grid_fit_is": "how far ONE constant tempo would miss a tracked downbeat (why the map is "
                                                "per bar when it is large); not an error of the map written here",
                                 "ppq": PPQ, "tempo_points": len(clock.tempo_points()), "pattern_built": built,
                                 "instrument_tracks": [{"id": i["id"], "name": i["name"], "channel": i["channel"] + 1,
                                                        "gm_program": i["program"], "notes": len(i["notes"]),
                                                        "duck_cc11": bool(i["ducks"])} for i in insts]})
    return files
