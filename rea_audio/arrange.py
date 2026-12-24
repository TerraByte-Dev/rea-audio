"""Turn a single MIDI line or an analyzed recording into two editable piano takes."""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
from bisect import bisect_right
from pathlib import Path

import mido

from . import config
from .arrange_input import AmbiguousMelody, Q, Timeline, read_midi
from .remake.midi import QUALITY_IVS
from .util import publish_folder, read_json, write_json

NAMES = "C C# D Eb E F F# G Ab A Bb B".split()
TONES = {
    **QUALITY_IVS,
    "": (0, 4, 7),
    "m": (0, 3, 7),
    "m7": (0, 3, 7, 10),
    "6": (0, 4, 7, 9),
    "m6": (0, 3, 7, 9),
    "m7b5": (0, 3, 6, 10),
    "m9": (0, 3, 7, 10, 14),
    "add9": (0, 4, 7, 14),
    "5": (0, 7),
    "mMaj7": (0, 3, 7, 11),
    "madd9": (0, 3, 7, 14),
}
ALIASES = {
    "M7": "maj7",
    "Δ7": "maj7",
    "ø7": "m7b5",
    "°7": "dim7",
    "°": "dim",
    "+": "aug",
    "sus": "sus4",
    "-": "m",
    "-7": "m7",
    "M": "maj",
}


def chord(symbol):
    symbol = symbol.replace("♭", "b").replace("♯", "#")
    match = re.fullmatch(r"([A-G])([#b]?)([^/]*)(?:/[A-G][#b]?)?", symbol)
    if not match:
        raise ValueError(f"Invalid chord or bass in {symbol!r}. Try C/E.")
    name, accidental, quality = match.groups()
    quality = ALIASES.get(quality, quality)
    if quality not in TONES:
        raise ValueError(f"Unknown chord {symbol!r}. Try C, F#m, Bbmaj7, G7 or Dm7/G.")
    root = (NAMES.index(name) + {"#": 1, "b": -1, "": 0}[accidental]) % 12
    return tuple((root + step) % 12 for step in TONES[quality])


def backing_chords(notes, boundaries):
    """Estimate harmony on windows that never cross a measure boundary."""
    windows = {}
    edges = []
    for a, b in zip(boundaries, boundaries[1:]):
        edges.append(a)
        if b - a >= 3 * Q:
            edges.append((a + b) // 2)
    edges.append(boundaries[-1])
    for s, p, e, _ in notes:
        j = bisect_right(edges, s) - 1
        while j + 1 < len(edges) and edges[j] < e:
            start, stop = edges[j : j + 2]
            weights = windows.setdefault((start, stop), {})
            weights[p] = weights.get(p, 0) + min(e, stop) - max(s, start)
            j += 1
    evidence = {}
    for (t, stop), weights in windows.items():
        stable = [p for p, duration in weights.items() if duration >= min(Q, stop - t)]
        if len(set(p % 12 for p in stable)) < 3:
            continue
        pcs = {p % 12 for p in stable}
        bass = min(stable) % 12
        candidates = [
            n + q
            for n in NAMES
            for q in (
                "",
                "m",
                "7",
                "m7",
                "maj7",
                "dim",
                "sus4",
                "sus2",
                "aug",
                "dim7",
                "m7b5",
                "6",
                "m6",
            )
            if set(chord(n + q)) == pcs
        ]
        if not candidates:
            continue
        name = min(candidates, key=lambda n: chord(n)[0] != bass)
        if chord(name)[0] != bass:
            name += "/" + NAMES[bass]
        evidence[t] = (stop, name)
    return evidence


def midi_line(src, track, backing=False, top=False):
    notes, clock, other = read_midi(src, track, backing, top)
    return notes, clock, backing_chords(other, clock.boundaries)


def analysis_line(src):
    from .remake.keys import BEAT, Grid, melody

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
    unit = Q // BEAT
    clock = Timeline()
    previous_meter = previous_tempo = None
    mixed = any(x[-1] != grid.bpb for x in grid.clock.segs)
    for start, stop, _, _, beats in grid.clock.segs:
        tick = max(0, grid.step(start) * unit)
        tempo = round((stop - start) * 1e6 * grid.scale / beats)
        if not 0 < tempo <= 0xFFFFFF:
            raise ValueError(f"Invalid analysis tempo near {start:g}s.")
        # At half speed, pairs of regular bars share one written measure.
        # A varying beat count needs its own half-length measure.
        meter = (beats, 4 * grid.scale if grid.half and mixed else 4)
        if meter != previous_meter:
            clock.meters[tick] = meter
        if tempo != previous_tempo:
            clock.tempos[tick] = tempo
        previous_meter, previous_tempo = meter, tempo
    line = [(s * unit, p, e * unit, 82) for s, p, e in melody(doc, grid, center=False)]
    # Keep analysis changes at their grid positions, including inversions.
    evidence = {}
    for c in doc["harmony"]["chords"]:
        if c.get("root_pc") is None:
            continue
        quality = c.get("quality") or "maj"
        suffix = {"maj": "", "min": "m", "min7": "m7"}.get(quality, quality)
        if suffix not in TONES:
            clock.diagnostics.setdefault("unsupported_qualities", []).append(quality)
            continue
        name = NAMES[int(c["root_pc"]) % 12] + suffix
        a, b = grid.step(c["t0"]) * unit, grid.step(c["t1"]) * unit
        if c.get("bass_pc") is not None and c["bass_pc"] != c["root_pc"]:
            name += "/" + NAMES[int(c["bass_pc"]) % 12]
        if b > a:
            evidence[max(0, a)] = (b, name)
    clock.measure(line[-1][2] if line else 0)
    return line, clock, evidence


def fit(notes, low, high, breaks=(), boundaries=None, forced=None):
    """Choose one shift per breath. Penalize leaps created at joins."""
    if not notes or not 0 <= low < high <= 127:
        raise ValueError("Supply melody notes and a valid MIDI range.")
    groups = [[notes[0]]]
    floor = ceiling = notes[0][1]
    for a, b in zip(notes, notes[1:]):
        if (
            b[0] - a[2] >= Q / 2
            or abs(a[1] - b[1]) >= 7
            or any(a[0] < cut <= b[0] for cut in breaks)
        ):
            groups.append([])
            floor = ceiling = b[1]
        floor = min(floor, b[1])
        ceiling = max(ceiling, b[1])
        if forced is not None and math.ceil((low - floor) / 12) > math.floor(
            (high - ceiling) / 12
        ):
            forced.append(b[0] / Q)
            groups.append([])
            floor = ceiling = b[1]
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
                + 3 * (s in boundaries if boundaries is not None else s % (4 * Q) == 0)
                - 6 * (e - s < Q / 3)
            )
            line.append((s, p + k, e, min(118, max(24, round(touch)))))
    return line, report


def harmony(line, count, evidence, symbols, bars):
    """One plausible progression. Allow written chords and holes in the chart."""
    if symbols and len(symbols) != count:
        raise ValueError(
            f"Expected {count} space-separated chords, one per bar. Use ? for automatic."
        )
    weights = [[0.0] * 12 for _ in range(count)]
    for s, p, e, _ in line:
        for bar in range(bisect_right(bars, s) - 1, bisect_right(bars, e - 1)):
            length = min(e, bars[bar + 1]) - max(s, bars[bar])
            weights[bar][p % 12] += length / Q + 0.36 * (
                s in (bars[bar], (bars[bar] + bars[bar + 1]) // 2)
            )
    totals = [sum(col) for col in zip(*weights)]
    scales = [
        ((0, 2, 4, 5, 7, 9, 11), ("", "m", "m", "", "", "m", "dim")),
        ((0, 2, 3, 5, 7, 8, 10), ("m", "dim", "", "m", "m", "", "")),
        ((0, 2, 3, 5, 7, 8, 11), ("m", "dim", "aug", "m", "", "", "dim")),
        ((0, 2, 3, 5, 7, 9, 10), ("m", "m", "", "", "m", "dim", "")),
        ((0, 2, 4, 5, 7, 9, 10), ("", "m", "dim", "", "m", "m", "")),
    ]

    def score(option):
        root, (scale, _) = option
        return (
            sum(totals[(root + i) % 12] for i in scale)
            + 0.17 * totals[root]
            + 0.25 * (line[-1][1] % 12 == root)
        )

    tonic, (scale, qualities) = max(
        ((root, mode) for mode in scales for root in range(12)), key=score
    )
    options = [NAMES[(tonic + i) % 12] + q for i, q in zip(scale, qualities)]
    # Admit borrowed harmony only with chromatic evidence.
    for offset, quality in [(4, "7"), (5, "m"), (10, ""), (3, ""), (8, ""), (7, "7")]:
        candidate = NAMES[(tonic + offset) % 12] + quality
        if any(totals[p] and (p - tonic) % 12 not in scale for p in chord(candidate)):
            if candidate not in options:
                options.append(candidate)
    states, parents, origins = {None: 0}, [], []
    for bar, row in enumerate(weights):
        written = symbols[bar] if symbols else "?"
        fixed = written.split(",")[0] if written != "?" else evidence.get(bar)
        if written != "?":
            for item in written.split(","):
                chord(item)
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


def changes(line, count, evidence, symbols, bars=None):
    if bars is None:
        bars = [i * 4 * Q for i in range(count + 1)]
    # Anchor automatic harmony to the chord sounding at each bar line.
    anchors = {}
    by_bar = [[] for _ in range(count)]
    for start, (end, symbol) in sorted(evidence.items()):
        for i in range(
            max(0, bisect_right(bars, start) - 1),
            min(count, bisect_right(bars, end - 1)),
        ):
            anchors.setdefault(i, symbol)
            by_bar[i].append((max(start, bars[i]), symbol))
    names, origins = harmony(line, count, anchors, symbols, bars)
    result = []
    for i, (name, origin) in enumerate(zip(names, origins)):
        if origin == "written":
            group = symbols[i].split(",")
            if len(group) not in (1, 2, 3, 4, 6):
                raise ValueError("Use one, two, three, four or six chords per bar.")
            points = [
                (bars[i] + j * (bars[i + 1] - bars[i]) // len(group), n)
                for j, n in enumerate(group)
            ]
        else:
            points = by_bar[i] or [(bars[i], name)]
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
    parts = name.replace("♭", "b").replace("♯", "#").split("/")
    if len(parts) > 2 or len(parts) == 2 and not re.fullmatch("[A-G][b#]?", parts[1]):
        raise ValueError(f"Invalid bass note in {name}.")
    bass = pcs[0] if len(parts) == 1 else chord(parts[1])[0]
    choices = [p for p in range(low, ceiling + 1) if p % 12 == bass]
    if not choices:
        raise ValueError(
            f"No room below the melody for {name}. Widen --range or move the melody up."
        )
    # When space allows, move down an octave rather than lose a defining tone.
    required = (
        set(pcs[:2] + pcs[3:4])
        if len(pcs) > 3
        else set(pcs)
        if bass != pcs[0]
        else {pcs[0]}
    )

    def placement(base):
        available = {bass} | {
            p % 12
            for p in range(base + (5 if base <= 43 else 3), min(ceiling, base + 11) + 1)
        }
        return (len(required - available), abs(base - 45) + 0.85 * abs(base - last))

    base = min(choices, key=placement)
    # Compact grip, avoiding close thirds in the bottom register.
    upper = [
        p
        for p in range(base + 1, min(ceiling, base + 11) + 1)
        if p % 12 in pcs and p - base >= (5 if base <= 43 else 3)
    ]
    # Preserve roots on inversions and favor the quality over the fifth.
    priority = [pcs[0], *pcs[3:4], pcs[1], *pcs[4:], *pcs[2:3]]
    upper.sort(key=lambda p: priority.index(p % 12))
    return [base] + sorted(upper[:2])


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
            dict(
                beat=s / Q,
                chord=name,
                source=origin,
                grip=grip,
                velocity=velocity,
                omitted_pcs=sorted(set(chord(name)) - {p % 12 for p in grip}),
            )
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


def save(path, timeline, end, hands):
    midi = mido.MidiFile(ticks_per_beat=Q)
    clock = midi.add_track("Pulse")
    prev = 0
    for t, msg in timeline.events():
        clock.append(msg.copy(time=t - prev))
        prev = t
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


def check_listen():
    missing = []
    if not config.FLUIDSYNTH.is_file():
        missing.append(
            f"REA_AUDIO_FLUIDSYNTH must point to the FluidSynth executable ({config.FLUIDSYNTH})"
        )
    if not config.SOUNDFONT.is_file():
        missing.append(
            f"REA_AUDIO_SF2 must point to a GM SoundFont ({config.SOUNDFONT})"
        )
    if missing:
        raise ValueError(". ".join(missing) + ". Omit --listen for MIDI only.")
    try:
        probe = subprocess.run(
            [config.FLUIDSYNTH, "--version"], capture_output=True, timeout=10
        )
        if (
            probe.returncode
            or b"fluidsynth" not in (probe.stdout + probe.stderr).lower()
        ):
            raise ValueError(
                "REA_AUDIO_FLUIDSYNTH did not identify itself as FluidSynth."
            )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"Cannot launch REA_AUDIO_FLUIDSYNTH: {exc}") from exc


def audition(folder, names=("Melody", "Held", "Answer")):
    import numpy as np
    import pyloudnorm as pyln
    import soundfile as sf

    meter = pyln.Meter(44100)
    levels = {}
    for name in names:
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


def source_only(args, reason=None):
    """Preserve the full performance, including controllers, tempo and track roles."""
    if (
        args.src.is_dir()
        or args.track is not None
        or any((args.top_line, args.backing, args.chords, args.breaks, args.bounds))
    ):
        raise ValueError(
            "--style source takes an unmodified MIDI file. Remove melody and chart options."
        )
    try:
        mid = mido.MidiFile(args.src)
    except (EOFError, IndexError, KeyError, OSError) as exc:
        raise ValueError(f"Cannot read MIDI: {exc}") from exc
    if mid.type == 2 or mid.ticks_per_beat <= 0:
        raise ValueError("Use beat-based type 0 or type 1 MIDI.")
    tracks = []
    timing = []
    for i, part in enumerate(mid.tracks):
        pos = 0
        pitches = []
        for msg in part:
            pos += msg.time
            if msg.type == "note_on" and msg.velocity:
                pitches.append(msg.note)
            elif msg.type in ("time_signature", "set_tempo"):
                if getattr(msg, "tempo", 1) <= 0 or getattr(msg, "numerator", 1) <= 0:
                    raise ValueError(f"Invalid {msg.type} on track {i} at tick {pos}.")
                timing.append(dict(beat=pos / mid.ticks_per_beat, **msg.dict()))
        if pitches:
            tracks.append(
                dict(track=i, attacks=len(pitches), low=min(pitches), high=max(pitches))
            )
    if not tracks:
        raise ValueError("No note attacks in MIDI.")
    if args.listen and mid.length > 600:
        raise ValueError("Use MIDI only for performances over ten minutes.")
    report = dict(
        schema="rea-audio/arrange/1",
        style="source",
        selection_reason=reason or "requested",
        source="unchanged MIDI",
        tracks=tracks,
        timing=sorted(timing, key=lambda e: e["beat"]),
        duration_s=mid.length,
        changes=[],
        takes=["Source.mid"],
        listening=bool(args.listen),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as d:
        folder = Path(d) / "source"
        folder.mkdir()
        (folder / "Source.mid").write_bytes(args.src.read_bytes())
        if args.listen:
            report["lufs"] = audition(folder, ["Source"])
        write_json(folder / "Arrangement.json", report)
        publish_folder(folder, args.out)
    return dict(folder=str(args.out), report="Arrangement.json", **report)


def write(args):
    from .remake.keys import keyboard

    src = args.src
    low, high = args.bounds or keyboard()
    if not 0 <= low < high <= 127 or high - low < 24:
        raise ValueError("Set --range to MIDI bounds at least two octaves apart.")
    if args.listen:
        check_listen()
    if args.style == "source":
        return source_only(args)
    if src.is_dir():
        if args.track is not None or args.backing or args.top_line:
            raise ValueError("--track selects a MIDI track only.")
        notes, clock, evidence = analysis_line(src)
    else:
        try:
            notes, clock, evidence = midi_line(
                src, args.track, args.backing, args.top_line
            )
        except AmbiguousMelody as error:
            if (
                args.style != "auto"
                or args.track is not None
                or any(
                    (args.top_line, args.backing, args.chords, args.breaks, args.bounds)
                )
            ):
                raise
            return source_only(args, str(error))
    style = "both" if args.style == "auto" else args.style
    if not notes or notes[0][0] < 0:
        raise ValueError(
            "Provide a nonempty melody of at most 512 bars starting at or after zero."
        )
    bars = clock.boundaries
    count = len(bars) - 1
    if args.listen and clock.seconds() > 600:
        raise ValueError("Use MIDI only for arrangements over ten minutes.")
    if any(not 0 < b <= notes[-1][0] / Q for b in args.breaks):
        raise ValueError("Breaks must be within the melody in beats from zero.")
    line, phrases = fit(
        notes,
        max(low + 15, min(57, high - 12)),
        high,
        [b * Q for b in args.breaks],
        set(bars),
        clock.diagnostics.setdefault("range_breaks", []) if args.top_line else None,
    )
    progression = changes(line, count, evidence, args.chords, bars)
    held, moving, chart = accompany(line, progression, bars[-1], low)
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
        bpm=round(mido.tempo2bpm(clock.tempos[0]), 3),
        timing=[dict(beat=t / Q, **msg.dict()) for t, msg in clock.events()],
        style=style,
        input_diagnostics=clock.diagnostics,
        duration_s=clock.seconds(),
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
        names = []
        for name, hands in (
            ("Melody", [line]),
            ("Held", [line, held]),
            ("Answer", [line, moving]),
        ):
            if name != "Melody" and style not in ("both", name.lower()):
                continue
            names.append(name)
            save(folder / (name + ".mid"), clock, bars[-1], hands)
        report["takes"] = [n + ".mid" for n in names[1:]]
        report["left_notes"] = {n: report["left_notes"][n] for n in names[1:]}
        if args.listen:
            report["lufs"] = audition(folder, names)
        write_json(folder / "Arrangement.json", report)
        publish_folder(folder, args.out)
    return dict(
        folder=str(args.out),
        bars=count,
        notes=len(line),
        report="Arrangement.json",
        takes=report["takes"],
        review_joins=len(changed),
        changed_steps=len(broken),
        listening=bool(args.listen),
    )
