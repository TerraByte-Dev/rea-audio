"""Original 49-key study from the Keys arranger guide, credited in arranging.md."""

from pathlib import Path
import sys

import mido


def example(path):
    song = mido.MidiFile(ticks_per_beat=480)
    pulse = song.add_track("Conductor")
    pulse.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(90)))

    def part(name, ch, notes):
        tr = song.add_track(name)
        events = []
        for beat, n, length in notes:
            events.extend(
                [(int(480 * beat), 92, n), (int(480 * (beat + length)), 0, n)]
            )
        last = 0
        for pos, v, n in sorted(events):
            tr.append(
                mido.Message(
                    "note_on" if v else "note_off",
                    channel=ch,
                    note=n,
                    velocity=v,
                    time=pos - last,
                )
            )
            last = pos

    part(
        "Tune",
        0,
        [
            (0, 76, 1),
            (1, 79, 1),
            (2, 81, 1),
            (3, 84, 1),
            (4, 86, 2),
            (6, 84, 1),
            (7, 83, 0.5),
            (8, 81, 1),
            (9, 79, 1),
            (10, 76, 1),
            (11, 79, 1),
            (12, 84, 4),
        ],
    )
    chords = [
        (0, 36, [48, 52, 55], 4),
        (4, 35, [47, 50, 55], 4),
        (8, 33, [45, 48, 52], 4),
        (12, 29, [41, 45, 48], 2),
        (14, 31, [43, 47, 50], 2),
    ]
    part(
        "Bass", 1, [(s + i / 2, b, 0.5) for s, b, _, d in chords for i in range(2 * d)]
    )
    part("Pads", 2, [(s, n, d) for s, _, ns, d in chords for n in ns])
    part("Beat", 9, [(t, 36, 0.2) for t in range(16)])
    with path.open("xb") as dest:
        song.save(file=dest)


if __name__ == "__main__":
    example(Path(sys.argv[1]))
