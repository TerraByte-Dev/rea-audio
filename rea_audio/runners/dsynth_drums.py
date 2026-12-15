"""Fit the differentiable drum synth (rea_audio/dsynth/drums.py) to the hits of one instrument.
Run by file path in rea-audio's torch env (CUDA when there is one), one job per process:

    python -X utf8 dsynth_drums.py JOB.json [JOB2.json ...]

JOB.json: {source (wav), role (kick|snare|hat|perc|foley), hits [{t, end, db}] ([] = find the
onsets here), others [t, ...] (other instruments' onsets on the same stem), clean (optional clean
target wav: it joins the fit as one more hit carrying 3x the weight of all cut hits together (w_clean; 0 =
leave it out); when the hits replay one recording their phase-coherent mean joins too, at 2x, or
1x beside a clean target), out (folder), steps,
pop, sample_ms}. Writes into `out`: params.json (real units + layers / round robins), fit.json
(loss, per-hit onset + gain, what was measured), target_stack.wav / target_best.wav (44.1 kHz).

drums.py is loaded by file path: this interpreter has torch but not the rea_audio package's own
dependencies, and drums.py needs only numpy (+ torch, here).
"""

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import soundfile as sf
import torch

torch.set_num_threads(2)

_p = Path(__file__).resolve().parents[1] / "dsynth" / "drums.py"
_spec = importlib.util.spec_from_file_location("rea_dsynth_drums", _p)
D = importlib.util.module_from_spec(_spec)
sys.modules["rea_dsynth_drums"] = D
_spec.loader.exec_module(D)

LENGTH = {"kick": (0.12, 0.70), "snare": (0.10, 0.50), "hat": (0.05, 0.40), "perc": (0.08, 0.60), "foley": (0.08, 0.50)}


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _write_wav(path: Path, y: np.ndarray, sr: int) -> None:
    tmp = path.with_name(path.stem + ".tmp.wav")
    sf.write(str(tmp), np.clip(y / (np.max(np.abs(y)) or 1.0) * 0.89, -1, 1), sr, subtype="PCM_24")
    os.replace(tmp, path)


def main() -> int:
    bad = 0
    for jf in sys.argv[1:]:                               # one process, one GPU-lock hold, several fits
        try:
            one(json.loads(Path(jf).read_text(encoding="utf-8")))
        except Exception as exc:                          # noqa: BLE001 - the other jobs still run
            import traceback
            traceback.print_exc()
            _write_json(Path(jf).parent / "error.json", {"error": f"{type(exc).__name__}: {exc}"})
            bad += 1
    return 1 if bad == len(sys.argv) - 1 else 0


def one(job: dict) -> None:
    out = Path(job["out"])
    out.mkdir(parents=True, exist_ok=True)
    role = job["role"]
    srcs = job["source"] if isinstance(job["source"], list) else [job["source"]]
    y2, sr = sf.read(srcs[0], dtype="float64", always_2d=True)
    for extra_src in srcs[1:]:                           # a kick whose tail the separator put in another stem
        z, _ = sf.read(extra_src, dtype="float64", always_2d=True)
        m = min(len(y2), len(z))
        y2 = y2[:m] + z[:m]
    y = y2.mean(axis=1)
    hits = job.get("hits") or []
    detected = False
    if not hits:
        hits = [{"t": t, "db": 0.0} for t in D.detect_onsets(y, sr)]
        detected = True
    if len(hits) < 1:
        raise ValueError("no hits")
    # how long one hit is: the 75th percentile of the gaps to the next onset, inside the role's limits
    ts = np.array(sorted(h["t"] for h in hits))
    every = np.sort(np.concatenate([ts, np.array(job.get("others") or [], dtype=float)]))
    gaps = np.array([(every[np.searchsorted(every, t + 0.02)] - t) if np.searchsorted(every, t + 0.02) < len(every) else 9.0 for t in ts])
    lo, hi = LENGTH[role]
    want = max(float(np.percentile(gaps, 75)), (job.get("sample_ms") or 0) / 1e3 * 1.2)
    length = float(np.clip(want, lo, hi))
    picks = D.pick_hits(hits, job.get("others") or [], length)
    # the hit's loudness in the song, before scaling (for the velocity layers)
    al = D.cut_and_align(y, sr, picks, length)
    raw_db = []
    for o in al["picks"]:
        a = int(o["t"] * sr)
        raw_db.append(10 * np.log10(np.mean(y[a:a + int(0.12 * sr)] ** 2) + 1e-12))
    raw_db = np.array(raw_db)
    order = np.argsort(-al["corr"] - 0.2 * (al["valid"] >= np.median(al["valid"])) - 1.0 * al["group"])[:int(job.get("max_hits", 32))]
    order = np.sort(order)
    fit_hits, fit_valid, fit_floors = al["hits"][order], al["valid"][order], al["pre"][order]
    weight = np.ones(len(order))
    extra = []
    n = al["hits"].shape[1]
    if al["same"]:                                        # one recording replayed: its coherent mean is cleaner than any hit
        sc = 1.0 / (np.sqrt(np.mean(al["stack"][:int(0.12 * sr)] ** 2)) + 1e-9)
        extra.append(("stack", al["stack"] * sc, int(np.median(al["valid"][al["group"]])), 2.0 * len(order), al["stack_pre"] * sc))
    if job.get("clean") and Path(job["clean"]).exists():
        c, csr = sf.read(job["clean"], dtype="float64", always_2d=True)
        c = c.mean(axis=1)
        if csr != sr:
            idx = np.arange(int(len(c) * sr / csr)) * csr / sr
            c = np.interp(idx, np.arange(len(c)), c)
        e = D._smooth(np.abs(c), int(0.001 * sr))
        pk = int(np.argmax(e[:int(0.08 * sr) or None]))
        on = pk
        while on > 0 and e[on - 1] > 0.12 * e[pk]:
            on -= 1
        a = max(0, on - int(D.PRE_S * sr))
        seg = c[a:a + n]
        valid_c = len(seg)
        seg = np.pad(seg, (0, n - len(seg)))
        seg = seg / (np.sqrt(np.mean(seg[:int(0.12 * sr)] ** 2)) + 1e-9)
        if float(job.get("w_clean", 3.0)) > 0:
            extra = [(nm, s_, v_, float(job.get("w_stack_beside_clean", 1.0)) * len(order), fl) for nm, s_, v_, _, fl in extra]
            extra.append(("clean", seg, valid_c, float(job.get("w_clean", 3.0)) * len(order), np.zeros(al["pre"].shape[1])))
    for _, seg, v, w, fl in extra:
        fit_floors = np.concatenate([fit_floors, fl[None]])
        fit_hits = np.concatenate([fit_hits, seg[None]])
        fit_valid = np.concatenate([fit_valid, [max(v, int(0.02 * sr))]])
        weight = np.concatenate([weight, [w]])

    cfg, start, measured = D.measured_start(al, sr, role)
    print(f"{job.get('slug')}/{job.get('id')}: {len(order)} hits (+{[e[0] for e in extra]}), {length * 1e3:.0f} ms, "
          f"median corr {np.median(al['corr']):.2f}, cfg {cfg}", flush=True)
    res = D.fit(fit_hits, fit_valid, weight, sr, cfg, start, steps=int(job.get("steps", 700)), pop=int(job.get("pop", 10)),
                seed=int(job.get("seed", 0)), log=lambda s: print(s, flush=True), pre_roll=fit_floors,
                focus=float(job.get("focus") or (1.0 if any(e[0] == "clean" for e in extra) else 2.0)))
    doc = D.to_doc(cfg, res["params"], n / sr * 1e3)
    model = D.render(doc, sr, n=n - int(D.PRE_S * sr))
    model = np.concatenate([np.zeros(int(D.PRE_S * sr)), model])
    var = D.measure_variation(al, model, sr, raw_db)
    layers, rr = D.layers_from(var)
    if y2.shape[1] == 2:                                 # how wide each band is: left-right correlation over the hits
        ratios = []
        for o in al["picks"]:
            a = int(o["t"] * sr)
            m = int(min(o["valid_s"], 0.15) * sr)
            if m < int(0.03 * sr):
                continue
            mid = D.band_levels(y[a:a + m], sr, m)
            side = D.band_levels((y2[a:a + m, 0] - y2[a:a + m, 1]) / 2, sr, m)
            ratios.append(10 ** ((side - mid) / 10))
        if len(ratios) >= 3:
            r = np.percentile(np.array(ratios), 25, axis=0)          # bleed only widens: the lower quarter
            doc["stereo"] = {"band_corr": [round(float(v), 3) for v in np.clip((1 - r) / (1 + r), 0, 1)],
                             "measured_on": f"{len(ratios)} hits, 25th percentile of side / mid power per band"}
    doc.update(layers=layers, round_robins=rr, variation_measured=var, describe=D.describe(doc),
               fitted={"slug": job.get("slug"), "id": job.get("id"), "source": job["source"], "sr": sr,
                       "hits": int(len(order)), "replay_group": int(al["group"].sum()), "pool": int(len(al["picks"])),
                       "pitched_kick": job.get("pitched_kick"), "extra_targets": [e[0] for e in extra], "loss_db": round(res["loss_db"], 3),
                       "quantile": 0.4, "steps": int(job.get("steps", 700)), "pop": int(job.get("pop", 10))})
    doc["length_ms"] = round((n - int(D.PRE_S * sr)) / sr * 1e3, 2)
    _write_json(out / "params.json", doc)
    _write_json(out / "fit.json", {
        "loss_db": res["loss_db"], "pop_losses": res["pop_losses"], "history": res["history"], "device": res["device"],
        "seconds": res["seconds"], "length_ms": length * 1e3, "onsets_detected_here": detected, "measured_start": measured,
        "hits": [{"t": al["picks"][i]["t"], "onset_shift_ms": round(al["shift_ms"][i], 3), "corr": round(float(al["corr"][i]), 3),
                  "valid_ms": round(float(al["valid"][i]) / sr * 1e3, 1), "song_db": round(float(raw_db[i]), 2),
                  "fit_gain_db": round(float(res["hit_gain_db"][list(order).index(i)]), 2) if i in order else None,
                  "clean": al["picks"][i]["clean"]} for i in range(len(al["picks"]))],
        "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else 0})
    _write_wav(out / "target_stack.wav", al["stack"], sr)
    _write_wav(out / "target_best.wav", al["hits"][int(np.argmax(al["corr"]))], sr)
    print(f"loss {res['loss_db']:.3f} dB in {res['seconds']} s on {res['device']}", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    sys.exit(main())
