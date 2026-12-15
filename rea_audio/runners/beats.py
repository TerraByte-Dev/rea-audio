"""Beat and downbeat times with Beat This! (CPJKU, MIT code + weights). Run by file path in an
interpreter that has torch + beat_this (REA_AUDIO_TORCH_PY):

    python -X utf8 beats.py IN.wav OUT.json

The audio goes in as a numpy array (soundfile), so no torchaudio/FFmpeg DLLs are touched.
Pattern from PianoReel/pianoreel/beat_runner.py.
"""

import json
import sys

import soundfile as sf
import torch
from beat_this.inference import Audio2Beats


def main():
    wav, out = sys.argv[1], sys.argv[2]
    y, sr = sf.read(wav, dtype="float32")
    if y.ndim == 2:
        y = y.mean(axis=1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    beats, downbeats = Audio2Beats(checkpoint_path="final0", device=dev, dbn=False)(y, sr)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"beats": [float(b) for b in beats], "downbeats": [float(b) for b in downbeats],
                   "model": "beat_this final0", "device": dev}, f)


if __name__ == "__main__":
    main()
