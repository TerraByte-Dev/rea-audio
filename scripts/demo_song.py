"""Generate 'Switchback', a self-contained 16-bar listening test. No downloads or samples."""
from pathlib import Path
import argparse

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt


def write(path: Path, bpm=130.4):
    sr, beat = 44100, 60 / bpm
    rng = np.random.default_rng(12)
    mix = np.zeros((round(64 * beat * sr), 2))

    def play(pos, wave, pan=0):
        i = round(pos * beat * sr)
        buf = mix[i:i+len(wave)]
        buf += wave[:len(buf), None] * np.array([1-pan, 1+pan])

    def time(length):
        return np.arange(round(length * sr)) / sr

    def tone(pos, key, beats, gain, detune=0, pan=0):
        t = time(beat * beats)
        phase = 2 * np.pi * 440 * 2 ** ((key-69 + detune/100)/12) * t
        y = sum(np.sin(i * phase) / i**0.88 for i in range(1, 15))
        env = np.minimum(t/.004, 1) * np.minimum((t[-1]-t)/.038, 1)
        play(pos, y * gain * env * (0.6 + 0.4*np.exp(-t*17)), pan)

    t = time(.33)
    kick = np.sin(2*np.pi*(50*t + 4*(1-np.exp(-t/.024)))) * np.exp(-11*t)
    snare = (.42*np.sin(2*np.pi*187*t) + .4*rng.normal(size=len(t))) * np.exp(-16*t)
    hat = sosfilt(butter(3, 6100, fs=sr, btype="highpass", output="sos"), rng.normal(size=len(t)))
    hook = [[72, 75, 79, 75, 74, 72], [68, 72, 75, 79, 77, 75],
            [70, 74, 77, 74, 72, 70], [67, 70, 74, 79, 77, 74]]
    for bar in range(16):
        for b in range(4):
            pos = 4*bar + b
            if bar not in (8, 9):
                play(pos, kick * .87)
                if b % 2:
                    play(pos, snare * .58)
                play(pos + .5, hat * np.exp(-27*t) * .135, .21)
            tone(pos+.5, [36, 32, 34, 31][bar % 4], .43, .31)
        if bar >= 4:
            for key, start, length in zip(hook[bar%4], (0, .75, 1, 2, 2.5, 3), (.65, .24, .9, .4, .4, .84)):
                for cents, pan in ((0, 0), (-11, -.7), (11, .7)):
                    tone(4*bar+start, key, length, .109, cents, pan)
    mix = .95 * np.tanh(1.65*mix)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, mix, sr)
    print(f"{path} · {bpm} BPM · {len(mix)/sr:.3f} s · 16 bars · hook at {16*beat:.3f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("eval/switchback.wav"))
    write(parser.parse_args().path)
