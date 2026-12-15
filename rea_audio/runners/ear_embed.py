"""A learned audio embedding for rea_audio.ear: LAION CLAP (HTSAT audio tower) through transformers.
Optional. Run by file path in rea-audio's OWN torch env (config.TORCH_PY) after

    uv pip install --python <home>/envs/torch/Scripts/python.exe transformers==5.27.1

    python -X utf8 ear_embed.py JOB.json OUT.npz --cache DIR [--model laion/clap-htsat-unfused]
                                                 [--device cpu] [--threads 2]

JOB.json   {"items": [{"id": "x", "wav": "path.wav", "windows": [[t0, t1], ...]}]}
           windows are seconds in that file; without them the file is cut into 10 s pieces.
OUT.npz    one array per id, shape (windows, 512), rows L2-normalised (cosine = dot product).
OUT.npz.json  {"ok": true, "model": ..., "seconds": ...} or {"ok": false, "error": ...}: always written.

Licences: the transformers code is Apache-2.0; the checkpoint laion/clap-htsat-unfused is published by
LAION as Apache-2.0 (model card) and was trained on AudioSet / LAION-Audio-630k / Freesound audio.
The weights go under --cache (REA_AUDIO_MODELS/hf), never the default ~/.cache. CPU by default: one
10 s window takes about half a second on two threads; `--device cuda` needs the caller to hold the
GPU lock.

What it is for: ear.compare() can add "embed" (cosine between the candidate's and the reference's
windows) as one more aspect. Whether that aspect gets any weight is decided by calibration against
graded listening, not here: an embedding of a dirty stem also embeds its bleed.
"""

import argparse
import json
import os
import sys
import time

WIN = 10.0
SR = 48000


def _load(path: str):
    import numpy as np
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return np.ascontiguousarray(y.mean(axis=1)), sr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("out")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", default="laion/clap-htsat-unfused")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    t0 = time.monotonic()
    res: dict = {"ok": False, "model": a.model, "device": a.device}
    try:
        import numpy as np
        import torch
        import torchaudio.functional as AF
        from transformers import ClapFeatureExtractor, ClapModel
        torch.set_num_threads(max(1, a.threads))
        os.makedirs(a.cache, exist_ok=True)
        job = json.load(open(a.job, encoding="utf-8"))
        fe = ClapFeatureExtractor.from_pretrained(a.model, cache_dir=a.cache)
        model = ClapModel.from_pretrained(a.model, cache_dir=a.cache).eval().to(a.device)
        out: dict = {}
        for it in job["items"]:
            y, sr = _load(it["wav"])
            if sr != SR:
                y = AF.resample(torch.from_numpy(y), sr, SR).numpy()
            dur = len(y) / SR
            wins = it.get("windows") or [[t, min(dur, t + WIN)] for t in np.arange(0.0, max(dur, 0.01), WIN)]
            clips = []
            for w0, w1 in wins:
                c = y[int(max(0.0, w0) * SR): int(min(dur, w1) * SR)]
                clips.append(c if len(c) >= SR // 10 else np.zeros(SR // 10, np.float32))
            rows = []
            for i in range(0, len(clips), 8):
                x = fe(clips[i:i + 8], sampling_rate=SR, return_tensors="pt")
                with torch.no_grad():
                    e = model.get_audio_features(**{k: v.to(a.device) for k, v in x.items()})
                e = e.pooler_output if hasattr(e, "pooler_output") else e
                rows.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy())
            out[str(it["id"])] = np.concatenate(rows, axis=0)
        tmp = a.out + ".tmp.npz"
        np.savez(tmp, **out)
        os.replace(tmp, a.out)
        res.update(ok=True, items=len(out), dim=int(next(iter(out.values())).shape[1]) if out else 0)
    except Exception as e:  # recorded, never fatal: the ear works without this aspect
        res["error"] = f"{type(e).__name__}: {e}"[:400]
    res["seconds"] = round(time.monotonic() - t0, 1)
    tmp = a.out + ".json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f)
    os.replace(tmp, a.out + ".json")
    print(json.dumps({k: v for k, v in res.items()}), file=sys.stderr)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
