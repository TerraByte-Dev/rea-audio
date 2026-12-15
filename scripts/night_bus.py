"""Write an original four-bar null test and a noisy keyboard take. No downloads."""
from pathlib import Path
import sys

import mido
import numpy as np
import soundfile as sf

if __package__:
    from .pocket_break import write
else:
    from pocket_break import write

SR = 48000


def make(root):
    root.mkdir(parents=True, exist_ok=False)
    write(root / "break.wav")
    drum, rate = sf.read(root / "break.wav")
    assert rate == SR
    keys = np.zeros((8 * SR, 2))
    bass, top = np.zeros_like(keys), np.zeros_like(keys)

    def play(track, beat, note, beats, level, pan=0, tone=1):
        pos = round(beat * SR / 2)
        t = np.arange(round((beats / 2 + .28) * SR)) / SR
        phase = 2 * np.pi * 440 * 2**((note - 69) / 12) * t
        env = (1 - np.exp(-390*t)) * np.exp(-1.25*t - 28*np.maximum(0, t-beats/2))
        bell = np.sin(phase + tone*np.sin(phase*2.003)*np.exp(-7*t))
        body = .35*np.sin(phase*1.003) + .14*np.sin(phase*2)
        voice = (bell + body) * level * env
        np.add.at(track, (pos + np.arange(len(t))) % len(track),
                  voice[:, None] * [1-pan, 1+pan])

    chords = [[53, 57, 60, 64, 67], [52, 56, 62, 65, 72],
              [48, 55, 59, 64, 69], [50, 53, 60, 64, 69]]
    for i, chord in enumerate(chords):
        for j, n in enumerate(chord):
            play(keys, 4*i + j*.016, n, 2.18, .072, (j-2)*.21)
            play(keys, 4*i+2.79+j*.008, n, .46, .048, (j-2)*.21)
        n = [41, 40, 33, 38][i]
        for b, step, dur in [(0, 0, 1.34), (1.54, 12, .42), (2.76, 0, .7), (3.53, 7, .35)]:
            play(bass, 4*i+b, n+step, dur, .174, tone=.32)

    melody = [(.53, 76, .6), (1.27, 79, .23), (1.55, 81, 1.1),
                         (3.28, 76, .38), (3.78, 74, .65), (4.55, 72, .7),
                         (5.55, 71, .65), (6.29, 68, .9), (7.56, 71, .34),
                         (8.04, 72, 1.2), (9.55, 76, .62), (10.29, 79, .42),
                         (10.8, 83, .9), (12, 81, 1.4), (13.56, 76, .42),
                         (14.02, 74, .6), (14.78, 72, .42), (15.55, 69, .33)]
    midi = mido.MidiFile(ticks_per_beat=480)
    track = midi.add_track("Night Bus - written lead")
    track.append(mido.MetaMessage("set_tempo", tempo=500000))
    track.append(mido.Message("program_change", program=4))
    events = []
    for beat, n, dur in melody:
        events.extend([(round(beat*480), n, 92), (round((beat+dur)*480), n, 0)])
        play(top, beat, n, dur, .122, -.12, .49)
    last = 0
    for tick, n, velocity in sorted(events):
        track.append(mido.Message("note_on" if velocity else "note_off",
                                  note=n, velocity=velocity, time=tick-last))
        last = tick
    track.append(mido.MetaMessage("end_of_track", time=16*480-last))
    midi.save(root / "Lead.mid")
    top += .28*np.roll(top[:, ::-1], 18000, axis=0)
    bed = .44*np.tile(drum, (2, 1)) + keys + bass
    hum = sum(a*np.sin(2*np.pi*f*np.arange(len(keys))/SR)
              for f, a in [(60,.066), (120,.039), (180,.029), (240,.021)])
    for name, samples in [("bed", bed), ("mix", bed+top), ("keys", keys),
                          ("noisy", keys+hum[:, None])]:
        samples = samples * .72
        assert abs(samples).max() < 1
        sf.write(root / (name+".wav"), samples, SR, subtype="PCM_24")


if __name__ == "__main__":
    make(Path(sys.argv[1]))
