"""MIDI timing, input diagnostics and explicit melody reduction."""

from bisect import bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass, field

import mido

Q = 480


class AmbiguousMelody(ValueError):
    """Selecting one voice would discard source material."""


@dataclass
class Timeline:
    tempos: dict = field(default_factory=lambda: {0: 500000})
    meters: dict = field(default_factory=lambda: {0: (4, 4)})
    boundaries: list = field(default_factory=lambda: [0])
    diagnostics: dict = field(default_factory=dict)

    def measure(self, end):
        changes = sorted(self.meters)
        bars = [0]
        while bars[-1] < end:
            if len(bars) > 512:
                raise ValueError("Melody exceeds 512 bars.")
            start = bars[-1]
            j = bisect_right(changes, start)
            n, d = self.meters[changes[j - 1]]
            if n <= 0 or d <= 0 or n * 4 * Q % d:
                raise ValueError(f"Unsupported meter {n}/{d} at beat {start / Q:g}.")
            stop = start + n * 4 * Q // d
            bars.append(min(stop, changes[j]) if j < len(changes) else stop)
        self.boundaries = bars

    def seconds(self):
        end = self.boundaries[-1]
        ticks = sorted(t for t in self.tempos if t < end)
        return sum(
            (b - a) * self.tempos[a] for a, b in zip(ticks, ticks[1:] + [end])
        ) / (Q * 1e6)

    def events(self):
        end = self.boundaries[-1]
        for t in sorted(self.tempos.keys() | self.meters.keys()):
            if t >= end:
                break
            if t in self.tempos:
                yield t, mido.MetaMessage("set_tempo", tempo=self.tempos[t])
            if t in self.meters:
                n, d = self.meters[t]
                yield t, mido.MetaMessage("time_signature", numerator=n, denominator=d)


def reduce_top(notes):
    """Keep the highest fresh attack at each onset. Never invent a release attack."""
    result = []
    for a, p, e, v in notes:
        if result and result[-1][0] == a:
            result.pop()
        if result and result[-1][2] > a:
            s, pitch, _, velocity = result[-1]
            result[-1] = (s, pitch, a, velocity)
        result.append((a, p, e, v))
    return result


def read_midi(src, track, backing, top=False):
    try:
        mid = mido.MidiFile(src)
    except (EOFError, IndexError, KeyError, OSError) as exc:
        raise ValueError(f"Cannot read MIDI {src.name}: {exc}") from exc
    if mid.type == 2 or mid.ticks_per_beat <= 0:
        raise ValueError("Use beat-based type 0 or type 1 MIDI.")
    clock = Timeline()
    lines = {}
    retriggers = 0
    for idx, part in enumerate(mid.tracks):
        active = defaultdict(deque)
        pos = 0
        notes = []
        for msg in part:
            pos += msg.time
            tick = round(pos * Q / mid.ticks_per_beat)
            if msg.type == "set_tempo":
                if msg.tempo <= 0:
                    raise ValueError(
                        f"Invalid tempo at beat {tick / Q:g} on track {idx}."
                    )
                clock.tempos[tick] = msg.tempo
            if msg.type == "time_signature":
                clock.meters[tick] = (msg.numerator, msg.denominator)
            if msg.type not in ("note_on", "note_off") or msg.channel == 9:
                continue
            if not backing and track not in (None, idx):
                continue
            key = msg.channel, msg.note
            pending = active[key]
            if msg.type == "note_on" and msg.velocity:
                if pending:
                    retriggers += 1
                    # FIFO offs may arrive after the next attack.
                    start, velocity = pending[-1]
                    if start < tick:
                        notes.append((start, msg.note, tick, velocity))
                    pending[-1] = None
                pending.append((tick, msg.velocity))
            elif pending:
                old = pending.popleft()
                if old:
                    start, velocity = old
                    notes.append((start, msg.note, max(start + 1, tick), velocity))
        if any(any(queue) for queue in active.values()):
            raise ValueError(
                f"Track {idx} has unclosed notes. Repair missing note-offs."
            )
        if notes:
            lines[idx] = sorted(notes)
    if not lines:
        raise ValueError(
            "No pitched notes in selection. Check --track (zero-based) and channel 10."
        )
    if backing and (track not in lines or len(lines) < 2):
        raise ValueError("Use --backing with --track and at least two pitched tracks.")
    if track is None and len(lines) > 1 and not top:
        raise AmbiguousMelody(
            f"Select one pitched MIDI track with --track. Found {list(lines)} (zero-based). Or use --top-line."
        )
    if track is None:
        track = max(
            lines, key=lambda i: sum(p for _, p, _, _ in lines[i]) / len(lines[i])
        )
    notes = lines.pop(track)
    overlaps = sum(a[2] > b[0] for a, b in zip(notes, notes[1:]))
    if overlaps and not top:
        raise AmbiguousMelody(
            f"Track {track} has {overlaps} overlaps. Choose a monophonic melody or use --top-line."
        )
    original = len(notes)
    if top:
        notes = reduce_top(notes)
    clock.measure(notes[-1][2])
    clock.diagnostics.update(
        track=track,
        overlaps=overlaps,
        retriggers=retriggers,
        dropped_attacks=original - len(notes),
        top_line=top,
    )
    return notes, clock, [n for part in lines.values() for n in part] if backing else []
