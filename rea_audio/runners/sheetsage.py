"""SheetSage2 (m-a-p, CC BY-NC 4.0) lead sheet of one WAV. Run by file path in PianoReel's
.venv-sheetsage (REA_AUDIO_SHEETSAGE_PY), which pins torch 2.8 + transformers 4.45:

    python -X utf8 sheetsage.py IN.wav OUT_DIR [--offline]

Writes chord.lab, key.lab, structure.lab, beat.lab, downbeat.lab, melody.mid (Vocal + Ins tracks)
and more into OUT_DIR. Pinned revision; --offline means a run never fetches anything.
Pattern from PianoReel/pianoreel/sheetsage_runner.py.
"""

import os
import sys

REPO, REV = "m-a-p/SheetSage2", "b83c3d79a6d98bcffaf8f9ed112c90aa887887bc"


def main():
    wav, out = sys.argv[1], sys.argv[2]
    if "--offline" in sys.argv:
        os.environ["HF_HUB_OFFLINE"] = "1"
    import soundfile as sf
    import torch
    from transformers import AutoModel
    y, sr = sf.read(wav, dtype="float32")
    y = y.mean(axis=1) if y.ndim == 2 else y
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(REPO, revision=REV, trust_remote_code=True).eval().to(dev)
    with torch.inference_mode():
        model.transcribe(y, sampling_rate=sr, output_dir=out)


if __name__ == "__main__":
    main()
