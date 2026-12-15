"""Speaker embeddings per stretch of voice, by SpeechBrain's ECAPA-TDNN trained on VoxCeleb
(speechbrain/spkrec-ecapa-voxceleb; code and weights Apache-2.0). Optional: run by file path in
rea-audio's OWN torch env (config.TORCH_PY) after

    uv pip install --python <home>/envs/torch/Scripts/python.exe speechbrain==1.1.2

    python -X utf8 speakers.py IN.wav SPANS.json OUT.json --cache DIR [--device cpu] [--threads 3]

SPANS.json is [[t0, t1], ...] in seconds (the measured phrases). OUT.json gets one 192-number
embedding per span ({"emb": [[...], ...]}, null for a span under 0.3 s), always written:
{"ok": false, "error": ...} on failure so the caller records the miss. CPU by default (a few
seconds for a 5-minute speech); `--device cuda` needs the caller to hold the GPU lock. Weights go
under --cache (REA_AUDIO_MODELS/speechbrain), never ~/.cache.

An embedding says how alike two stretches of voice are. It never names anyone, and the caller only
ever reports "a different voice~" with times.
"""

import argparse
import json
import os
import sys
import time

MODEL = "speechbrain/spkrec-ecapa-voxceleb"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("spans")
    ap.add_argument("out")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    t0 = time.monotonic()
    res: dict = {"ok": False, "model": f"ecapa-tdnn ({MODEL})", "device": a.device}
    try:
        import numpy as np
        import soundfile as sf
        import torch
        torch.set_num_threads(max(1, a.threads))
        from scipy.signal import resample_poly
        from speechbrain.inference.speaker import EncoderClassifier
        from speechbrain.utils.fetching import LocalStrategy
        os.makedirs(a.cache, exist_ok=True)
        enc = EncoderClassifier.from_hparams(
            source=MODEL, savedir=os.path.join(a.cache, "spkrec-ecapa-voxceleb"), run_opts={"device": a.device},
            local_strategy=LocalStrategy.COPY)   # Windows: no symlinks; the hub cache is REA_AUDIO_MODELS/hf (the env's .pth)
        y, sr = sf.read(a.wav, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != 16000:
            from math import gcd
            g = gcd(int(sr), 16000)
            y = resample_poly(y, 16000 // g, int(sr) // g).astype("float32")
        with open(a.spans, encoding="utf-8") as f:
            spans = json.load(f)
        emb = []
        with torch.no_grad():
            for t_0, t_1 in spans:
                seg = y[int(t_0 * 16000):int(t_1 * 16000)]
                if len(seg) < int(0.3 * 16000):
                    emb.append(None)
                    continue
                x = torch.from_numpy(np.ascontiguousarray(seg))[None].to(a.device)
                e = enc.encode_batch(x).squeeze().float().cpu().numpy()
                emb.append([round(float(v), 5) for v in e])
        res.update(ok=True, dim=len(next((e for e in emb if e), [])), n=len(emb), emb=emb)
    except Exception as e:  # recorded, never fatal: the pitch-and-timbre path still runs without it
        res["error"] = f"{type(e).__name__}: {e}"[:400]
    res["seconds"] = round(time.monotonic() - t0, 1)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(tmp, a.out)
    print(json.dumps({k: res.get(k) for k in ("ok", "n", "seconds", "error")}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
