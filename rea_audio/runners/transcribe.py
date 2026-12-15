"""Words with timings, by faster-whisper (MIT; CTranslate2 Whisper weights, MIT). Optional: run by
file path in rea-audio's OWN torch env (config.TORCH_PY) after

    uv pip install --python <home>/envs/torch/Scripts/python.exe faster-whisper==1.2.1

    python -X utf8 transcribe.py IN.wav OUT.json --cache DIR [--model small] [--device cpu]
                                                 [--threads 4] [--language en]

CPU int8 by default (about 2.5x realtime for `small` on 4 threads); `--device cuda` uses float16
and needs the caller to hold the GPU lock. CTranslate2 4.x is built against CUDA 12 cuBLAS, which a
CUDA 13 torch does not ship: `uv pip install nvidia-cublas-cu12` into the same env, and this runner
puts its bin/ folder on the DLL path. When CUDA fails (no DLL, no GPU, out of memory) the runner
transcribes on the CPU instead and records why in `cuda_error`; `device` is the one that was used.
The weights go under --cache (REA_AUDIO_MODELS/whisper), never the default ~/.cache. OUT.json
always gets written: {"ok": false, "error": ...} on failure, so the caller records the miss
instead of retrying on every finalize.

The transcript is a reading (~), not a measurement: Whisper invents fluent text over noise and
applause. Every word carries its probability so the caller can mark the weak ones.
"""

import argparse
import glob
import json
import os
import sys
import time


def _cuda_dll_dirs() -> None:
    """Windows: the nvidia-*-cu12 wheels keep their DLLs in site-packages/nvidia/<lib>/bin, which is not on the
    DLL search path. Add every such folder (a no-op elsewhere)."""
    if os.name != "nt":
        return
    for sp in sys.path:
        for d in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
            try:
                os.add_dll_directory(d)
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            except OSError:
                pass


def _run(a, device: str) -> dict:
    from faster_whisper import WhisperModel
    import faster_whisper
    ct = "float16" if device == "cuda" else "int8"
    model = WhisperModel(a.model, device=device, compute_type=ct, cpu_threads=a.threads, num_workers=1,
                         download_root=a.cache)
    # no carry-over between windows: one hallucinated line must not seed the next
    segs, info = model.transcribe(a.wav, language=a.language, word_timestamps=True, beam_size=5,
                                  condition_on_previous_text=False, vad_filter=True,
                                  vad_parameters={"min_silence_duration_ms": 500})
    segments, words = [], []
    for s in segs:   # the generator does the decoding: a CUDA failure can surface here, not at load
        segments.append({"t0": round(s.start, 3), "t1": round(s.end, 3), "text": s.text.strip(),
                         "avg_logprob": round(s.avg_logprob, 3), "no_speech_prob": round(s.no_speech_prob, 3)})
        for w in s.words or []:
            words.append({"t0": round(w.start, 3), "t1": round(w.end, 3), "w": w.word.strip(),
                          "p": round(w.probability, 3)})
    return dict(ok=True, device=device, compute_type=ct, version=faster_whisper.__version__, language=info.language,
                language_probability=round(info.language_probability, 3), duration=round(info.duration, 3),
                segments=segments, words=words)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("out")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--model", default="small")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--language", default=None)
    a = ap.parse_args()
    t0 = time.monotonic()
    res: dict = {"ok": False, "model": f"faster-whisper {a.model}", "device": a.device}
    os.makedirs(a.cache, exist_ok=True)
    if a.device == "cuda":
        _cuda_dll_dirs()
        try:
            res.update(_run(a, "cuda"))
        except Exception as e:  # CUDA is a speed-up, never a requirement: fall back to the CPU
            res["cuda_error"] = f"{type(e).__name__}: {e}"[:300]
            res["cuda_seconds"] = round(time.monotonic() - t0, 1)
    if not res.get("ok"):
        try:
            res.update(_run(a, "cpu"))
        except Exception as e:  # recorded, never fatal: the rest of the speech breakdown does not need words
            res["error"] = f"{type(e).__name__}: {e}"[:400]
    res["seconds"] = round(time.monotonic() - t0, 1)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False)
    os.replace(tmp, a.out)
    print(json.dumps({k: res.get(k) for k in ("ok", "device", "language", "seconds", "cuda_error", "error")}), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
