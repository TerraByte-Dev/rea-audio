"""Turn a single MIDI line or an analyzed recording into two editable piano takes."""

from __future__ import annotations

import math
from pathlib import Path
import re
import subprocess
import tempfile

import mido

from . import config
from .util import publish_folder, read_json, write_json

Q = 480
BAR = 4 * Q
NAMES = "C C# D Eb E F F# G Ab A Bb B".split()
TONES = {
    "": (0, 4, 7),
    "m": (0, 3, 7),
    "dim": (0, 3, 6),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "m7": (0, 3, 7, 10),
    "sus4": (0, 5, 7),
}


def chord(symbol):
    symbol = symbol.split("/")[0]
    match = re.fullmatch(r"([A-G])([#b]?)(m7|maj7|m|7|dim|sus4)?", symbol)
    if not match:
        raise ValueError(
            f"Unknown chord {symbol!r}. Try C, F#m, Bbmaj7, G7, Dm7, Bdim or Asus4."
        )
    name, accidental, quality = match.groups()
    root = (NAMES.index(name) + {"#": 1, "b": -1, "": 0}[accidental]) % 12
    return tuple((root + step) % 12 for step in TONES[quality or ""])


def backing_chords(notes):
    """Read sustained triads from pitched accompaniment at half-bar resolution."""
    windows = {}
    for s, p, e, _ in notes:
        for j in range(s // (2 * Q), min(1024, (e - 1) // (2 * Q) + 1)):
            start = j * 2 * Q
            weights = windows.setdefault(start, {})
            weights[p] = weights.get(p, 0) + min(e, start + 2 * Q) - max(s, start)
    evidence = {}
    for t, weights in windows.items():
        stable = [p for p, duration in weights.items() if duration >= Q]
        if len(set(p % 12 for p in stable)) < 3:
            continue
        pcs = {p % 12 for p in stable}
        bass = min(stable) % 12
        candidates = [n + q for n in NAMES for q in TONES if set(chord(n + q)) == pcs]
        if not candidates:
            continue
        name = min(candidates, key=lambda n: chord(n)[0] != bass)
        if chord(name)[0] != bass:
            name += "/" + NAMES[bass]
        evidence[t] = (t + 2 * Q, name)
    return evidence


def midi_line(src, track, backing=False):
    try:
        mid = mido.MidiFile(src)
    except (EOFError, IndexError, KeyError) as exc:
        raise ValueError("Incomplete MIDI file.") from exc
    if mid.type == 2 or mid.ticks_per_beat <= 0:
        raise ValueError("Use beat-based type 0 or type 1 MIDI.")
    tempos = set()
    lines = {}
    for idx, part in enumerate(mid.tracks):
        active = {}
        pos = 0
        notes = []
        for msg in part:
            pos += msg.time
            tick = round(pos * Q / mid.ticks_per_beat)
            if msg.type == "set_tempo":
                tempos.add(msg.tempo)
            if msg.type == "time_signature" and (msg.numerator, msg.denominator) != (
                4,
                4,
            ):
                raise ValueError("This arranger currently uses 4/4.")
            if (
                msg.type not in ("note_on", "note_off")
                or msg.channel == 9
                or (not backing and track not in (None, idx))
            ):
                continue
            key = msg.channel, msg.note
            if msg.type == "note_on" and msg.velocity:
                if key in active:
                    raise ValueError("Release repeated notes before retriggering them.")
                active[key] = tick, msg.velocity
            elif key in active:
                start, v = active.pop(key)
                notes.append((start, msg.note, max(start + 1, tick), v))
        if active:
            raise ValueError("MIDI has unclosed notes.")
        if notes:
            lines[idx] = sorted(notes)
    if len(tempos) > 1 or 0 in tempos:
        raise ValueError("Export a constant-tempo MIDI melody.")
    if backing and (track not in lines or len(lines) < 2):
        raise ValueError("Use --backing with --track and at least two pitched tracks.")
    if not backing and len(lines) != 1:
        raise ValueError(
            f"Select one pitched MIDI track with --track. Found {list(lines)} (zero-based)."
        )
    notes = lines.pop(track if track is not None else next(iter(lines)))
    if any(a[2] > b[0] for a, b in zip(notes, notes[1:])):
        raise ValueError(
            "Use a monophonic melody. Remove chords and overlapping note tails."
        )
    return (
        notes,
        next(iter(tempos), 500000),
        backing_chords(n for part in lines.values() for n in part),
    )


def analysis_line(src):
    from .remake.keys import Grid, BEAT, melody

    doc = read_json(src / "track.json")
    if (
        not isinstance(doc, dict)
        or not doc.get("bars")
        or not doc.get("_notes", {}).get("melody")
    ):
        raise ValueError(
            "Expected a music breakdown folder with bars and melody notes."
        )
    grid = Grid(doc)
    if grid.bpb != 4:
        raise ValueError("This arranger currently uses 4/4.")
    unit = Q // BEAT
    line = [(s * unit, p, e * unit, 82) for s, p, e in melody(doc, grid, center=False)]
    # Keep analysis changes at their grid positions, including inversions.
    evidence = {}
    for c in doc["harmony"]["chords"]:
        if c.get("root_pc") is None:
            continue
        quality = c.get("quality") or "maj"
        suffix = (
            "m"
            if quality.startswith("min")
            else "dim"
            if quality.startswith("dim")
            else ""
        )
        name = NAMES[int(c["root_pc"]) % 12] + suffix
        a, b = grid.step(c["t0"]) * unit, grid.step(c["t1"]) * unit
        if c.get("bass_pc") is not None and c["bass_pc"] != c["root_pc"]:
            name += "/" + NAMES[int(c["bass_pc"]) % 12]
        if b > a:
            evidence[max(0, a)] = (b, name)
    return line, mido.bpm2tempo(grid.bpm), evidence


def fit(notes, low, high, breaks=()):
    """Choose one shift per breath. Penalize leaps created at joins."""
    if not notes or not 0 <= low < high <= 127:
        raise ValueError("Supply melody notes and a valid MIDI range.")
    groups = [[notes[0]]]
    for a, b in zip(notes, notes[1:]):
        if (
            b[0] - a[2] >= Q / 2
            or abs(a[1] - b[1]) >= 7
            or any(a[0] < cut <= b[0] for cut in breaks)
        ):
            groups.append([])
        groups[-1].append(b)
    costs, parents = {0: 0}, []
    for i, group in enumerate(groups):
        pitches = [n[1] for n in group]
        row, prev = {}, {}
        for k in range(-120, 121, 12):
            if min(pitches) + k < low or max(pitches) + k > high:
                continue
            center = min(71, (low + high) / 2)
            local = 0.32 * abs(sum(pitches) / len(pitches) + k - center) + 0.58 * abs(k)

            def cost(s):
                if not i:
                    return local
                source = pitches[0] - groups[i - 1][-1][1]
                jump = abs(source + k - s)
                # Preserve small steps across breaths even if the neighboring
                # phrase is cheaper to play one octave away.
                broken_step = 48 if abs(source) < 7 and k != s else 0
                return (
                    costs[s]
                    + local
                    + 0.62 * abs(k - s)
                    + 0.8 * max(0, jump - 7)
                    + broken_step
                )

            prev[k] = min(costs, key=cost)
            row[k] = cost(prev[k])
        if not row:
            raise ValueError(
                f"Phrase {i + 1} at beat {group[0][0] / Q:g} cannot fit. "
                "Widen --range or add a --breaks position in beats from zero."
            )
        costs = row
        parents.append(prev)
    shift = min(costs, key=costs.get)
    shifts = []
    for row in reversed(parents):
        shifts.append(shift)
        shift = row[shift]
    line, report = [], []
    for group, k in zip(groups, reversed(shifts)):
        first = group[0][0]
        span = group[-1][2] - first
        report.append(
            dict(
                beat=first / Q,
                notes=len(group),
                semitones=k,
                entry_interval=group[0][1] + k - line[-1][1] if line else None,
                source_interval=group[0][1] - notes[len(line) - 1][1] if line else None,
            )
        )
        for s, p, e, v in group:
            arc = math.sin(math.pi * (s - first) / span)
            touch = (
                72
                + 0.55 * (v - 75)
                + 12 * arc
                + 3 * (s % BAR == 0)
                - 6 * (e - s < Q / 3)
            )
            line.append((s, p + k, e, min(118, max(24, round(touch)))))
    return line, report


def harmony(line, count, evidence, symbols):
    """One plausible progression. Allow written chords and holes in the chart."""
    if symbols and len(symbols) != count:
        raise ValueError(
            f"Expected {count} space-separated chords, one per bar. Use ? for automatic."
        )
    weights = [[0.0] * 12 for _ in range(count)]
    for s, p, e, _ in line:
        for bar in range(s // BAR, (e - 1) // BAR + 1):
            length = min(e, (bar + 1) * BAR) - max(s, bar * BAR)
            weights[bar][p % 12] += length / Q + 0.36 * (s % (2 * Q) == 0)
    totals = [sum(col) for col in zip(*weights)]
    scale = (0, 2, 4, 5, 7, 9, 11)

    def score(root):
        return (
            sum(totals[(root + i) % 12] for i in scale)
            + 0.17 * totals[root]
            + 0.12 * totals[(root + 9) % 12]
        )

    tonic = max(range(12), key=score)
    options = [
        NAMES[(tonic + i) % 12] + q
        for i, q in zip(scale, ("", "m", "m", "", "", "m", "dim"))
    ]
    states, parents, origins = {None: 0}, [], []
    for bar, row in enumerate(weights):
        written = symbols[bar] if symbols else "?"
        fixed = written.split(",")[0] if written != "?" else evidence.get(bar)
        origins.append(
            "written" if written != "?" else "analysis" if fixed else "suggested"
        )
        costs, prev = {}, {}
        for name in [fixed] if fixed else options:
            pcs = chord(name)
            fit_cost = (
                -sum(row[n] for n in pcs)
                - 0.12 * row[pcs[0]]
                + 0.45 * name.endswith("dim")
            )

            def cost(old):
                if old is None:
                    return fit_cost
                motion = (pcs[0] - chord(old)[0]) % 12
                return (
                    states[old]
                    + fit_cost
                    + (
                        0.35
                        if name == old and sum(row)
                        else -0.22
                        if motion == 5
                        else 0
                    )
                )

            prev[name] = min(states, key=cost)
            costs[name] = cost(prev[name])
        states = costs
        parents.append(prev)
    name = min(states, key=states.get)
    names = []
    for row in reversed(parents):
        names.append(name)
        name = row[name]
    return list(reversed(names)), origins


def changes(line, count, evidence, symbols):
    # Anchor automatic harmony to the chord sounding at each bar line.
    anchors = {}
    by_bar = [[] for _ in range(count)]
    for start, (end, symbol) in sorted(evidence.items()):
        for i in range(start // BAR, min(count, (end - 1) // BAR + 1)):
            anchors.setdefault(i, symbol)
            by_bar[i].append((max(start, i * BAR), symbol))
    names, origins = harmony(line, count, anchors, symbols)
    result = []
    for i, (name, origin) in enumerate(zip(names, origins)):
        if origin == "written":
            group = symbols[i].split(",")
            if len(group) not in (1, 2, 4):
                raise ValueError("Use one, two or four chords per bar.")
            points = [(i * BAR + j * BAR // len(group), n) for j, n in enumerate(group)]
        else:
            points = by_bar[i] or [(i * BAR, name)]
        for tick, symbol in points:
            if (
                result
                and result[-1][1] == symbol
                and origin == "analysis"
                and result[-1][2] == origin
            ):
                continue
            result.append((tick, symbol, origin))
    return result


def voicing(name, low, ceiling, last):
    pcs = chord(name)
    parts = name.split("/")
    if len(parts) > 2 or len(parts) == 2 and not re.fullmatch("[A-G][b#]?", parts[1]):
        raise ValueError(f"Invalid bass note in {name}.")
    bass = pcs[0] if len(parts) == 1 else chord(parts[1])[0]
    choices = [p for p in range(low, ceiling + 1) if p % 12 == bass]
    if not choices:
        raise ValueError(
            f"No room below the melody for {name}. Widen --range or move the melody up."
        )
    base = min(choices, key=lambda p: abs(p - 45) + 0.85 * abs(p - last))
    # Compact grip, avoiding close thirds in the bottom register.
    upper = [
        p
        for p in range(base + 1, min(ceiling, base + 10) + 1)
        if p % 12 in pcs
        and p - base >= (5 if base <= 43 else 3)
        and (bass == pcs[0] or p - base <= 7)
    ]
    if len(pcs) > 3 and upper:
        upper = [p for p in upper if p % 12 != pcs[2]] or upper
    return [base] + upper[:2]


def accompany(line, progression, end, low):
    held, moving, chart = [], [], []
    last, first = 45, 0
    for j, (s, name, origin) in enumerate(progression):
        e = progression[j + 1][0] if j + 1 < len(progression) else end
        while first < len(line) and line[first][2] <= s:
            first += 1
        active = []
        for k in range(first, len(line)):
            if line[k][0] >= e:
                break
            active.append(line[k])
        ceiling = min(
            max(60, low + 15), min((n[1] for n in active), default=low + 28) - 4
        )
        grip = voicing(name, low, ceiling, last)
        last = grip[0]
        under_hold = bool(active and active[0][0] < s)
        velocity = 76 if under_hold else 66
        chart.append(
            dict(beat=s / Q, chord=name, source=origin, grip=grip, velocity=velocity)
        )
        for n in grip:
            held.append((s, n, e, velocity))
        # Answer the tune between attacks. Leave the final chord ringing.
        if len(grip) == 1 or e - s <= Q or j == len(progression) - 1:
            moving.extend((s, n, e, velocity - 7) for n in grip)
            continue
        moving.append((s, grip[0], e, velocity - 6))
        slots = list(range(s + Q // 2, e - Q // 4, Q // 2))
        attacks = [t for t, *_ in active]

        def rank(t):
            distance = min((abs(t - x) for x in attacks), default=Q)
            return min(distance, Q / 2) - 0.18 * (t - s)

        answer = max(slots, key=rank)
        for i, n in enumerate(grip[1:]):
            moving.append(
                (answer + 16 * i, n, min(e, answer + Q), velocity - 14 + i * 3)
            )
        if e - s >= 3 * Q and answer <= e - 2 * Q:
            fill = max((x for x in slots if x >= answer + Q), key=rank)
            if all(abs(fill - x) >= Q / 4 for x in attacks):
                moving.append((fill, grip[-1], min(e, fill + Q // 2), velocity - 17))
    return held, moving, chart


def save(path, tempo, end, hands):
    midi = mido.MidiFile(ticks_per_beat=Q)
    clock = midi.add_track("Pulse")
    clock.append(mido.MetaMessage("set_tempo", tempo=tempo))
    clock.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
    for ch, notes in enumerate(hands):
        tr = midi.add_track(("Melody", "Left hand")[ch])
        tr.append(mido.Message("program_change", channel=ch, program=0))
        events = []
        for s, p, e, v in notes:
            events.extend([(s, v, p), (e, 0, p)])
        prev = 0
        for t, v, p in sorted(events):
            tr.append(
                mido.Message(
                    "note_on" if v else "note_off",
                    channel=ch,
                    note=p,
                    velocity=v,
                    time=t - prev,
                )
            )
            prev = t
        tr.append(mido.MetaMessage("end_of_track", time=end - prev))
    midi.save(path)


def audition(folder):
    import numpy as np
    import soundfile as sf
    import pyloudnorm as pyln

    meter = pyln.Meter(44100)
    levels = {}
    if not config.SOUNDFONT.is_file() or not config.FLUIDSYNTH.is_file():
        raise ValueError("Set REA_AUDIO_SF2 and REA_AUDIO_FLUIDSYNTH or omit --listen.")
    for name in ("Melody", "Held", "Answer"):
        wav = folder / (name + ".wav")
        subprocess.run(
            [
                config.FLUIDSYNTH,
                "-ni",
                "-q",
                "-F",
                wav,
                "-T",
                "wav",
                "-O",
                "float",
                "-r",
                "44100",
                config.SOUNDFONT,
                folder / (name + ".mid"),
            ],
            check=True,
        )
        samples, rate = sf.read(wav)
        loud = meter.integrated_loudness(samples)
        if not np.isfinite(loud):
            raise ValueError("Silent render. Check the piano bank.")
        samples *= min(10 ** ((-21 - loud) / 20), 0.91 / abs(samples).max())
        sf.write(wav, samples, rate, subtype="PCM_24")
        levels[name] = round(float(meter.integrated_loudness(samples)), 2)
    return levels


def write(args):
    from .remake.keys import keyboard

    src = args.src
    low, high = args.bounds or keyboard()
    if not 0 <= low < high <= 127 or high - low < 24:
        raise ValueError("Set --range to MIDI bounds at least two octaves apart.")
    if src.is_dir():
        if args.track is not None or args.backing:
            raise ValueError("--track selects a MIDI track only.")
        notes, tempo, evidence = analysis_line(src)
    else:
        notes, tempo, evidence = midi_line(src, args.track, args.backing)
    if not notes or notes[0][0] < 0 or notes[-1][2] > BAR * 512:
        raise ValueError(
            "Provide a nonempty melody of at most 512 bars starting at or after zero."
        )
    count = (notes[-1][2] + BAR - 1) // BAR
    if args.listen and count * 4 * tempo > 600_000_000:
        raise ValueError("Use MIDI only for arrangements over ten minutes.")
    if any(not 0 < b <= notes[-1][0] / Q for b in args.breaks):
        raise ValueError("Breaks must be within the melody in beats from zero.")
    line, phrases = fit(
        notes, max(low + 15, min(57, high - 12)), high, [b * Q for b in args.breaks]
    )
    progression = changes(line, count, evidence, args.chords)
    held, moving, chart = accompany(line, progression, count * BAR, low)
    if args.backing:
        for change in chart:
            if change["source"] == "analysis":
                change["source"] = "MIDI backing"
    changed = [
        ph["beat"] for ph in phrases if ph["source_interval"] != ph["entry_interval"]
    ]
    broken = [
        ph["beat"]
        for ph in phrases[1:]
        if abs(ph["source_interval"]) < 7
        and ph["entry_interval"] != ph["source_interval"]
    ]
    report = dict(
        changed_steps=broken,
        review_joins=changed,
        schema="rea-audio/arrange/1",
        bpm=round(mido.tempo2bpm(tempo), 3),
        bounds=[low, high],
        bars=count,
        melody_notes=len(line),
        phrases=phrases,
        changes=chart,
        source="estimated melody" if src.is_dir() else "MIDI",
        left_notes={"Held": len(held), "Answer": len(moving)},
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as d:
        folder = Path(d) / "piano"
        folder.mkdir()
        for name, hands in (
            ("Melody", [line]),
            ("Held", [line, held]),
            ("Answer", [line, moving]),
        ):
            save(folder / (name + ".mid"), tempo, count * BAR, hands)
        if args.listen:
            report["lufs"] = audition(folder)
        write_json(folder / "Arrangement.json", report)
        publish_folder(folder, args.out)
    return dict(
        folder=str(args.out),
        bars=count,
        notes=len(line),
        report="Arrangement.json",
        takes=["Held.mid", "Answer.mid"],
        review_joins=len(changed),
        changed_steps=len(broken),
        listening=bool(args.listen),
    )
