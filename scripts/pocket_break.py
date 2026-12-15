"""Make the original Pocket Break test recording without a sample library."""
from pathlib import Path
import sys

import numpy as np
from scipy.signal import butter, sosfilt
import soundfile as sf


def write(path):
    sr = 48000
    rng = np.random.default_rng(172)
    stereo = np.zeros((sr * 4, 2))
    t = np.arange(round(.47*sr)) / sr
    noise = rng.normal(size=len(t))
    bright = sosfilt(butter(2, 7200, fs=sr, btype="high", output="sos"), noise)
    sn = sosfilt(butter(2, [800, 7700], fs=sr, btype="bandpass", output="sos"), noise)
    sub = np.sin(2*np.pi*(49*t + 4.25*(1-np.exp(-t*39))))*np.exp(-10*t)
    kick = np.tanh(1.7*sub + .28*noise*np.exp(-490*t))
    clap = sum((t>=s)*np.exp(-np.maximum(0,t-s)*d) for s,d in [(0,290),(.008,250),(.018,28)])
    snare = np.tanh(1.05*np.sin(2*np.pi*(174*t+.3*(1-np.exp(-70*t))))*np.exp(-23*t) + .62*sn*clap)
    hat = bright * np.exp(-56*t)
    wood = sum(np.sin(2*np.pi*f*t)*np.exp(-d*t) for f,d in [(660,35),(1035,46),(1520,98)])
    for times, wave, level, pan in (
        ([0, 6, 10, 13, 16, 22, 24, 30], kick, .88, 0),
        ([4, 12, 20, 28], snare, .72, .03),
        ([2, 3, 7, 9, 11, 14, 18, 19, 23, 26, 29, 31], hat, .38, -.25),
        ([8, 15, 21, 27], wood, .38, .28),
    ):
        for step in times:
            start = step * 6000 + (485 if step%2 else 0)
            buf = stereo[start:start+len(wave)]
            gain = level*(.69 if step in (3,13,19,29) else 1)
            buf += (wave[:len(buf)] * gain / max(abs(wave)))[:,None] * np.array([1-pan,1+pan])
    stereo[-500:] *= np.linspace(1,0,500)[:,None]
    sf.write(path, stereo, sr, subtype="PCM_24")


if __name__ == "__main__":
    write(Path(sys.argv[1]))
