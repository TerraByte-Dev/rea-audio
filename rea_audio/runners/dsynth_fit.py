"""The torch side of rea_audio.dsynth (pitched): fit a differentiable synth to an instrument, render
notes with a fitted patch. Run by file path in rea-audio's torch env (config.TORCH_PY):

    python -X utf8 dsynth_fit.py fit JOB.json                 # job written by dsynth.pitched.build_job
    python -X utf8 dsynth_fit.py products JOB.json            # rewrite width / renders / multisample from params.json
    python -X utf8 dsynth_fit.py render PARAMS.json NOTES.json OUT.wav [--seconds S] [--mono] [--sr 48000]

fit writes into the job's dest folder: params.json, params_alt.json, notes.json, note.wav, cycle.wav,
cycles/ (one band-limited cycle per octave of keys), demo_song.wav, multisample/ + multisample.sfz,
fit.json ({ok, seconds, loss_db, made: {cycle, cycles, ...}}). A job may carry "solo" (the master's
alone spans) and "stacks" (stacked per-pitch targets): see dsynth.pitched.build_job.
Two CPU threads; the GPU is taken through the machine-wide lock file (dsp.gpu_lock), one job at a time.
REA_AUDIO_DSYNTH_DEVICE=cpu forces the CPU (no lock taken).
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"


def log(msg: str) -> None:
    print(msg, flush=True)


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 2
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import torch
    torch.set_num_threads(2)
    from rea_audio.dsynth import dsp, pitched
    want = os.environ.get("REA_AUDIO_DSYNTH_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    cmd = args[0]
    if cmd == "fit":
        job = json.loads(Path(args[1]).read_text(encoding="utf-8"))
        job["cfg"]["device"] = job["cfg"].get("device") or want
        dest = Path(job["dest"])
        t0 = time.monotonic()

        def work():
            res = pitched.fit_job(job, log)
            made = pitched.write_products(res, job, log)
            return res, made
        if job["cfg"]["device"] == "cuda":
            with dsp.gpu_lock(log=log):
                res, made = work()
                torch.cuda.empty_cache()
        else:
            res, made = work()
        facts = {"ok": True, "pid": os.getpid(), "seconds": round(time.monotonic() - t0, 1), "fit_seconds": round(res["seconds"], 1),
                 "loss_db": res["params"]["fit"]["loss_db"], "device": job["cfg"]["device"], "made": made,
                 "words": res["params"]["words"]}
        pitched._write_json(dest / "fit.json", facts)
        log(json.dumps(facts))
        return 0
    if cmd == "products":
        job = json.loads(Path(args[1]).read_text(encoding="utf-8"))
        job["cfg"]["device"] = job["cfg"].get("device") or want
        t0 = time.monotonic()
        if job["cfg"]["device"] == "cuda":
            with dsp.gpu_lock(log=log):
                made = pitched.products_job(job, log)
        else:
            made = pitched.products_job(job, log)
        dest = Path(job["dest"])
        facts = json.loads((dest / "fit.json").read_text(encoding="utf-8")) if (dest / "fit.json").exists() else {"ok": True}
        facts.update(made=made, products_seconds=round(time.monotonic() - t0, 1), pid=os.getpid())
        pitched._write_json(dest / "fit.json", facts)
        log(json.dumps({"ok": True, "made": made}))
        return 0
    if cmd == "render":
        rest = args[1:]
        secs, mono, sr = None, False, pitched.SR_OUT
        if "--seconds" in rest:
            i = rest.index("--seconds")
            secs = float(rest[i + 1])
            del rest[i:i + 2]
        if "--sr" in rest:
            i = rest.index("--sr")
            sr = int(rest[i + 1])
            del rest[i:i + 2]
        if "--mono" in rest:
            rest.remove("--mono")
            mono = True
        params = json.loads(Path(rest[0]).read_text(encoding="utf-8"))
        nj = json.loads(Path(rest[1]).read_text(encoding="utf-8"))
        notes = nj["notes"] if isinstance(nj, dict) else nj
        beats = nj.get("beats") if isinstance(nj, dict) else None
        dev = dsp.setup(2, want)

        def go():
            return pitched.render(params, notes, sr, not mono, secs, beats, dev)
        if str(dev) == "cuda":
            with dsp.gpu_lock(log=log):
                y = go()
        else:
            y = go()
        pitched._write_wav(Path(rest[2]), y, sr)
        log(json.dumps({"ok": True, "wav": rest[2], "seconds": round(len(y) / sr, 2)}))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
