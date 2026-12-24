"""A two-hand piano part to practise in Keys: out/remake/keys/<slug>-piano.mid.

Ported from PianoReel's lead-sheet arranger (PianoReel/pianoreel/leadsheet.py, `arrange`), keeping only
the logic that works from melody + chords + sections. That arranger also used an AMT-APC piano cover
(inversions from the cover's lowest note, one cover note under long tune notes); there is no cover
here, so those two steps are gone and the bass is the chord's own (bass_pc, so slash chords keep
their bass).
- Right hand: the sung line is the tune. The instrumental lead plays only where the voice rests for
  2 beats or more. Each phrase (split at rests of a beat or more) sits in one octave around Bb4 (70),
  moved as a whole so its shape survives. A phrase near enough to Bb4 in its neighbour's octave stays
  there: two phrases a step apart must not land an octave apart (a jump the song never made), while
  a phrase detected an octave off is still brought back. With REA_AUDIO_KEYBOARD (49, 61, 76 or 88
  keys) a phrase that runs off the keyboard moves whole by octaves; no single note is folded.
- Left hand: a pattern per section label, bass from E2 up, on half-bars:
  - intro/verse/outro: root + 5th, held;
  - pre-chorus/interlude: root + 5th on each half-bar;
  - chorus: an octave root, then a 5th + octave on each beat, the root held underneath.
  A section with no label (novelty boundaries, no SheetSage2) takes its pattern from its measured
  loudness instead. Left-hand notes that would rub the tune (m2/M7/m9, or sit within 3 semitones
  under it) are dropped or let go early, as leadsheet.py does.

Practice-friendly timing. The song is quantised to its own 16th grid (midi.Clock, one segment per
bar, so the grid follows the real downbeats), then written at ONE constant tempo: Keys reads a
single tempo and a single time signature, and a practice metronome should not wander.
- Tempo = round(bpm). Above 160 BPM the part is written at HALF TIME (one written beat = two beats of
  the song, tempo round(bpm / 2)). Crazy Rainbow is 190 BPM: written at 190 the tune is quarters and
  halves flying past at 1.3 s a bar and the click is frantic; at 95 it reads like ordinary pop sheet
  music (eighths and sixteenths, a bar per two song bars, a calm click), and it is the same tempo
  PianoReel's arranger landed on for this song (its 8th-note grid rule), which a human tutorial
  matched. The grid is then the song's 8th notes, written as 16ths - the same thing leadsheet.py's
  grid16 does when beats are closer than 0.45 s. Nothing about what is played changes, only how it
  is counted.
- Bar lines sit on the song's downbeats: the audio before bar 1 becomes a lead-in bar of rest (Keys
  has no pickup bars), and at half time the bar pairing is chosen so most sections start on a
  written bar line.

Everything in this file is an arrangement built from inferred data (detected melody, detected
chords, labelled sections): a playable sketch of the song, not a transcription of what was played.
"""

from __future__ import annotations

import os
from pathlib import Path

import mido

from .midi import PPQ, QUALITY_IVS, Clock, _key_sig, _track

BEAT = 4                                  # grid steps per written quarter note (a 16th grid)
STEP = PPQ // BEAT                        # ticks per grid step
CLASH = (1, 11, 13)                       # m2, M7, m9 under the tune
ENERGY = {"intro": "low", "verse": "low", "outro": "low", "pre-chorus": "mid", "interlude": "mid", "chorus": "high"}
HALF_TIME_ABOVE = 160                     # BPM
RH_VEL, LH_VEL = 96, 70
CENTER = 70                               # Bb4: where the tune sits
NEAR = 9                                  # semitones from CENTER a phrase may sit to keep its neighbour's octave
KEYBOARDS = {"49": (36, 84), "61": (36, 96), "76": (28, 103), "88": (21, 108)}   # lowest, highest MIDI note


def keyboard() -> tuple[int, int]:
    """(lowest, highest) MIDI note of the player's keyboard: REA_AUDIO_KEYBOARD, else a full 88."""
    return KEYBOARDS.get(os.environ.get("REA_AUDIO_KEYBOARD", "88").strip(), KEYBOARDS["88"])


def _chord(root_pc: int, quality: str, bass_pc: int | None) -> tuple[int, set[int], int]:
    """(bass pc, chord pcs, 5th interval) from a Harte quality, as leadsheet._chord does."""
    q = quality or "maj"
    dim = q.startswith(("dim", "hdim"))
    third = 3 if q.startswith("min") or dim else 5 if q.startswith("sus4") else 2 if q.startswith("sus2") else 4
    fifth = 6 if dim else 8 if q.startswith("aug") else 7
    pcs = {(root_pc + i) % 12 for i in QUALITY_IVS.get(q, ())} or {root_pc, (root_pc + third) % 12, (root_pc + fifth) % 12}
    if "7" in q and q not in QUALITY_IVS:  # e.g. sus4(b7)
        pcs.add((root_pc + (9 if q == "dim7" else 11 if q.startswith(("maj7", "minmaj7")) else 10)) % 12)
    return (root_pc if bass_pc is None else bass_pc) % 12, pcs, fifth


def _energy(sec: dict) -> str:
    lab = sec.get("label")
    if lab:
        return ENERGY.get(lab, "low")
    e = sec.get("energy")  # no label: fall back to measured loudness (0..1 within the song)
    return "low" if e is None else "high" if e >= 0.9 else "mid" if e >= 0.75 else "low"


class Grid:
    """Seconds -> written 16th steps at a constant tempo, through midi.Clock's per-bar map."""

    def __init__(self, track: dict):
        rh = track["rhythm"]
        self.clock = Clock(track)
        self.bpb = self.clock.bpb
        bpm = float(rh.get("bpm") or 120.0)
        self.half = bpm > HALF_TIME_ABOVE
        self.scale = 2 if self.half else 1                    # song beats per written beat
        self.bpm = int(round(bpm / self.scale))
        song_bar = self.bpb * PPQ
        first = self.clock.segs[self.clock.first_bar_index][2] if track["bars"] else 0
        pad = (-first) % (song_bar * self.scale)              # song bar 1 lands on a written bar line
        if self.half:                                         # pair song bars so sections start on bar lines
            odd = sum(1 for s in track["sections"] if (int(s.get("bar0") or 1) - 1) % 2 == 0)
            if len(track["sections"]) - odd > odd:
                pad += song_bar
        self.pad = pad
        self.song_bar1 = (first + pad) // (song_bar * self.scale) + 1   # written bar number of song bar 1
        self.bar_steps = self.bpb * BEAT
        self.n = self.step(float(track["source"].get("duration") or track["bars"][-1]["t1"])) + 1

    def step(self, t: float) -> int:
        return int(round((self.clock.tick(t) + self.pad) / (PPQ * self.scale / BEAT)))

    def halfbars(self) -> list[int]:
        """Each written bar line, plus a mid-bar point in bars of 12+ steps (leadsheet.halfbars)."""
        out = []
        for a in range(0, self.n, self.bar_steps):
            out.append(a)
            if self.bar_steps >= 3 * BEAT:
                out.append(a + self.bar_steps // 2)
        return [h for h in out if h < self.n]


def _snapped(notes: list[dict], g: Grid) -> list[tuple[int, int, int]]:
    out: dict[int, tuple[int, int]] = {}
    for n in notes:
        s = g.step(n["start"])
        e = max(g.step(n["end"]), s + 1)
        if s not in out or n["pitch"] > out[s][0]:
            out[s] = (int(n["pitch"]), e)
    xs = sorted((s, p, e) for s, (p, e) in out.items())
    return [(s, p, min(e, xs[k + 1][0]) if k + 1 < len(xs) else e) for k, (s, p, e) in enumerate(xs)]


def melody(track: dict, g: Grid, *, center=True) -> list[tuple[int, int, int]]:
    """Right hand: (step, pitch, end step). Vocal first; the instrumental lead fills rests of 2+ beats."""
    notes = track.get("_notes", {}).get("melody", [])
    voc = _snapped([n for n in notes if n.get("part") == "vocal"], g)
    ins = _snapped([n for n in notes if n.get("part") != "vocal"], g)
    if not voc:                                               # an instrumental: its lead line is the tune
        voc, ins = ins, []
    if not voc:
        return []
    gaps = [(0, voc[0][0])] + [(a[2], b[0]) for a, b in zip(voc, voc[1:])] + [(voc[-1][2], g.n)]
    gaps = [(a, b) for a, b in gaps if b - a >= 2 * BEAT]
    out = sorted(voc + [x for x in ins if any(a <= x[0] and x[2] <= b for a, b in gaps)])
    out = [(s, p, min(e, out[k + 1][0]) if k + 1 < len(out) else e) for k, (s, p, e) in enumerate(out)]
    if not center:
        return out
    phrases, cur = [], [out[0]]                               # one octave per phrase (split at rests >= a beat)
    for a, b in zip(out, out[1:]):
        if b[0] - a[2] >= BEAT:
            phrases.append(cur)
            cur = []
        cur.append(b)
    phrases.append(cur)
    lo, hi = keyboard()
    mel, prev = [], None
    for ph in phrases:
        ps = sorted(p for _, p, _ in ph)
        med = (ps[(len(ps) - 1) // 2] + ps[len(ps) // 2]) / 2
        k = 12 * round((CENTER - med) / 12)
        if prev is not None:                                  # stay beside the last phrase when that is near enough
            near = [x for x in (k - 12, k, k + 12) if abs(med + x - CENTER) <= NEAR]
            if near:
                k = min(near, key=lambda x: abs(med + x - prev))
        while ps[-1] + k > hi and ps[0] + k - 12 >= lo:     # off the keyboard: the whole phrase moves
            k -= 12
        while ps[0] + k < lo and ps[-1] + k + 12 <= hi:
            k += 12
        mel += [(s, p + k, e) for s, p, e in ph]
        prev = med + k
    return mel


def left_hand(track: dict, g: Grid, mel: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Left hand: (step, pitch, end step), leadsheet.arrange's pattern loop without the cover."""
    mel_at: list[int | None] = [None] * (g.n + 1)
    for s, p, e in mel:
        for i in range(max(s, 0), min(e, g.n)):
            mel_at[i] = p
    ch: list = [None] * (g.n + 1)
    for c in track["harmony"]["chords"]:
        if c.get("root_pc") is None:
            continue
        v = _chord(int(c["root_pc"]), c.get("quality") or "maj", c.get("bass_pc"))
        for i in range(max(g.step(c["t0"]), 0), min(g.step(c["t1"]), g.n)):
            ch[i] = v
    secs = [(g.step(s["start"]), g.step(s["end"]), _energy(s)) for s in track["sections"]]
    halfbars = g.halfbars()

    lh = []                                                   # [start, pitch, end, is_bass]
    last_strike, last_bass = -99, None
    for k, h0 in enumerate(halfbars):
        h1 = halfbars[k + 1] if k + 1 < len(halfbars) else g.n - 1
        en = next((e for a, b, e in secs if a <= h0 < b), "low")
        for off in range(0, h1 - h0, BEAT):
            i = h0 + off
            if ch[i] is None:
                continue
            bass_pc, pcs, fifth = ch[i]
            if not (bass_pc != last_bass or en == "high" or (off == 0 and (en == "mid" or i - last_strike >= g.bar_steps))):
                continue
            b = 40 + (bass_pc - 40) % 12                      # E2..D#3
            safe_fifth = fifth == 7 and (bass_pc + 7) % 12 in pcs
            if en == "high" and off == 0:
                notes = [b, b + 12]
            elif en == "high":
                notes = [b + 7, b + 12] if safe_fifth else [b + 12]
            else:
                notes = [b, b + fifth] if safe_fifth else [b, b + 12]
            m = mel_at[i]
            for p in notes:
                if m is not None and (p >= m - 3 or (m - p) % 12 in (1, 11)):
                    continue
                lh.append([i, p, i + BEAT, p == b])
            last_strike, last_bass = i, bass_pc
    end = g.n - 1
    starts = sorted({x[0] for x in lh})                       # hold to the next strike, at most a bar;
    bstarts = sorted({x[0] for x in lh if x[3]})              # the bass holds to the next bass note
    nxt = dict(zip(starts, starts[1:] + [end]))
    bnxt = dict(zip(bstarts, bstarts[1:] + [end]))
    for x in lh:
        x[2] = max(x[0] + 1, min(bnxt[x[0]] if x[3] else nxt[x[0]], x[0] + g.bar_steps))
        for i in range(x[0] + 1, x[2]):                       # let go before a tune note it would rub
            if mel_at[i] is not None and (mel_at[i] - x[1]) in CLASH:
                x[2] = i
                break
    return [(s, p, e) for s, p, e, _ in lh]


def drone_notes(track: dict) -> dict[str, list[int]] | None:
    """{section id: [MIDI notes held]} over a drone: midi.drone_notes (one rule for the MIDI drone part and Keys)."""
    from .midi import drone_notes as _dn
    return _dn(track)


def drone_hand(track: dict, g: Grid, drone: dict[str, list[int]]) -> list[tuple[int, int, int]]:
    """Left hand over a drone: the drone note(s) struck on every written bar line of a drone section and held to the
    next (a piano cannot sustain one note for a minute, a drone can). No chords: there are none to play."""
    lh = []
    for s in track.get("sections") or []:
        notes = drone.get(s.get("id"))
        if not notes:
            continue
        a, b = max(0, g.step(s["start"])), min(g.step(s["end"]), g.n)
        lines = [x for x in range(0, g.n, g.bar_steps) if a <= x < b]
        starts = [a] + [x for x in lines if x > a]
        for k, s0 in enumerate(starts):
            e = starts[k + 1] if k + 1 < len(starts) else b
            if e > s0:
                lh += [(s0, p, e) for p in notes]
    return lh


def _events(notes: list[tuple[int, int, int]], ch: int, vel: int) -> list[tuple[int, mido.Message]]:
    ev = []
    for s, p, e in notes:
        ev.append((s * STEP, mido.Message("note_on", channel=ch, note=p, velocity=vel)))
        ev.append((e * STEP, mido.Message("note_off", channel=ch, note=p, velocity=0)))
    return ev


def _title(track: dict, slug: str) -> str:
    t = (track.get("source") or {}).get("title")
    t = t if t and t.lower() not in ("source", "audio", "track") else slug.replace("-", " ").replace("_", " ").title()
    return t.encode("ascii", "replace").decode("ascii")


def write(track: dict, out: Path) -> dict | None:
    out = Path(out)
    slug = out.name
    p = out / "remake" / "keys" / f"{slug}-piano.mid"
    g = Grid(track)
    rh = melody(track, g)
    drone = drone_notes(track)
    lh = drone_hand(track, g, drone) if drone and not track["harmony"].get("chords") else left_hand(track, g, rh)
    if not rh and not lh:
        p.unlink(missing_ok=True)   # last run's piano part is not this breakdown's
        return None

    cond = mido.MidiTrack()
    cond.append(mido.MetaMessage("track_name", name=f"{_title(track, slug)} - two-hand piano", time=0))
    cond.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(g.bpm), time=0))
    cond.append(mido.MetaMessage("time_signature", numerator=g.bpb, denominator=4, time=0))
    ks = _key_sig(track)
    if ks:
        cond.append(mido.MetaMessage("key_signature", key=ks, time=0))
    over_drone = bool(drone and not track["harmony"].get("chords"))
    note = ("rea-audio arrangement, not a transcription: right hand = detected melody, left hand = "
            + ("the drone held under it (no chords: the music does not move between chords). " if over_drone else
               "built from detected chords. "))
    if g.half:
        note += f"Written at half time: one written beat = two beats of the song ({track['rhythm']['bpm']:.0f} BPM)."
    tt = (track.get("rhythm") or {}).get("tempo_trend") or {}
    if tt.get("trend") and tt.get("words"):
        note += (f" The song {tt['words']}; this file keeps one tempo ({g.bpm} BPM), so it drifts against the recording. "
                 "remake/midi/full.mid follows the playing.").encode("ascii", "replace").decode("ascii")
    cond.append(mido.MetaMessage("text", text=note, time=0))
    cond.append(mido.MetaMessage("end_of_track", time=0))

    mf = mido.MidiFile(type=1, ticks_per_beat=PPQ)
    mf.tracks.append(cond)
    mf.tracks.append(_track("Right Hand", _events(rh, 0, RH_VEL), 0, 0))
    mf.tracks.append(_track("Left Hand", _events(lh, 1, LH_VEL), 0, 1))

    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    mf.save(str(tmp))
    os.replace(tmp, p)
    return {"file": str(p.relative_to(out)).replace("\\", "/"), "bpm": g.bpm, "half_time": g.half,
            "time_signature": f"{g.bpb}/4", "key": ks, "right_hand_notes": len(rh), "left_hand_notes": len(lh),
            "song_bar1_is_written_bar": g.song_bar1, "left_hand": "drone" if over_drone else "chords",
            "plain": (("Two-hand piano arrangement for Keys: the detected tune over the drone, held in the left hand "
                       "(a sketch, not a note-for-note transcription)." if over_drone else
                       "Two-hand piano arrangement for Keys, built from the detected tune and chords (a sketch, "
                       "not a note-for-note transcription).")
                      + (f" Written at half speed ({g.bpm} BPM): each written beat is two beats of the song."
                         if g.half else "")
                      + (f" One steady tempo ({g.bpm} BPM) although the song {tt['words']}: it drifts against the "
                         "recording; the MIDI in remake/midi follows the playing." if tt.get("trend") and tt.get("words") else ""))}
