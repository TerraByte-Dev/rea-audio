"""Score every instrument's rebuilt patch against its extracted sample, on every breakdown.

    python scripts/eval_recreation.py                      # score what is on disk (out/*/remake/instruments)
    python scripts/eval_recreation.py --refit              # re-run the recreation with the current code
    python scripts/eval_recreation.py --refit --save before.json
    python scripts/eval_recreation.py --compare before.json after.json
    python scripts/eval_recreation.py --search             # the fitter's search methods at equal renders

It never writes into out/: --refit reads each sample.wav + the cached work/instruments.json (role,
pitch) and writes the new recreated.wav / patch.json / wavetable.wav / multisample under
D:/cache/tmp/rea-audio-eval/<slug>/<id>/ (override with --scratch), so before and after can be
listened to side by side.

The metrics here are independent of the fitter's own objective (rea_audio.synth.distance), so a fit
cannot look better just because its objective changed. Both sounds are compared from their own attack
(2 ms before it), over the length of the shorter one:

  mel_db    mean |dB| error of a 64-band log-mel spectrogram over time (6 ms hop, both level-matched,
            floored 60 dB under the peak; frames where both are silent are ignored). 0 = identical,
            ~3 = close, 6+ = a different sound of the same family.
  mel_fg    the same, counting only what stands above the sample's own background: the spectrum of
            what sounded just before its attack (stem bleed, the previous note's tail) + 3 dB. The
            fitter ignores that background on purpose (see synth.distance), so mel_db still charges
            a rebuild for not copying the bleed and mel_fg does not. Equal to mel_db when the sample
            has under 8 ms before its attack.
  env_db    mean |dB| error between the two loudness envelopes (5 ms steps, each around its own mean,
            floored 50 dB under the peak): the shape of the hit. 0 = identical, 2 = close.
  env_r     correlation (0-1) of those envelopes (meaningless on a flat, sustained sound: read env_db).
  cen_oct   spectral centroid error in octaves (+ = rebuild is brighter).
  flat_db   spectral flatness error in dB (+ = rebuild is noisier, - = more tonal).
  pitch_ct  pitch error in cents. Pitched instruments: between the harmonic series nearest the
            instrument's note (+-1 semitone) in each sound; kicks: between their strongest low peaks.
  attack_db mel_db over the first 30 ms only: how well the transient is copied.
  match     the fitter's own score as stored in patch.json / instruments.json (0-1).
  score     one number, 0-100: 100 * exp(-mel_fg / 8) * exp(-env_db / 16), minus 10 per 50 cents of
            pitch error (capped at 30). Only for ranking before / after.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SLUGS = ["the-sun-will-rise", "dragonborn", "crazy-rainbow", "thumper-triangle", "gravel-footsteps"]
SCRATCH = Path("D:/cache/tmp/rea-audio-eval")
SR = 44100


# ------------------------------------------------------------------------------------------ metrics

def _load(p: Path) -> np.ndarray:
    import soundfile as sf
    y, sr = sf.read(str(p), dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y.astype(np.float64)


_FB = {}


def _mel(y: np.ndarray, n_fft: int = 1024, hop: int = 256, n_mels: int = 64) -> np.ndarray:
    import librosa
    if n_mels not in _FB:
        _FB[n_mels] = librosa.filters.mel(sr=SR, n_fft=n_fft, n_mels=n_mels, fmin=30.0, fmax=SR / 2)
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    yp = np.pad(y, (n_fft // 2, n_fft // 2))
    fr = np.lib.stride_tricks.sliding_window_view(yp, n_fft)[::hop]
    P = np.abs(np.fft.rfft(fr * np.hanning(n_fft), axis=1)) ** 2
    return 10 * np.log10(P @ _FB[n_mels].T + 1e-12)


def _env_db(y: np.ndarray, hop_s: float = 0.005) -> np.ndarray:
    h = int(hop_s * SR)
    n = len(y) // h
    if n < 2:
        return np.zeros(2)
    return 10 * np.log10(np.mean(y[: n * h].reshape(n, h) ** 2, axis=1) + 1e-10)


def _spec_stats(y: np.ndarray) -> tuple[float, float]:
    """(centroid Hz, flatness dB) of the whole sound's average power spectrum, 30 Hz - 16 kHz."""
    n_fft = 4096
    if len(y) < n_fft:
        y = np.pad(y, (0, n_fft - len(y)))
    fr = np.lib.stride_tricks.sliding_window_view(y, n_fft)[:: n_fft // 4]
    P = (np.abs(np.fft.rfft(fr * np.hanning(n_fft), axis=1)) ** 2).mean(axis=0)
    f = np.fft.rfftfreq(n_fft, 1 / SR)
    k = (f >= 30) & (f <= 16000)
    P, f = P[k] + 1e-18, f[k]
    cen = float((f * P).sum() / P.sum())
    flat = float(10 * np.log10(np.exp(np.mean(np.log(P))) / np.mean(P)))
    return cen, flat


def _spec(y: np.ndarray, skip_s: float) -> tuple[np.ndarray, np.ndarray]:
    seg = y[int(skip_s * SR):] if len(y) > int((skip_s + 0.05) * SR) else y
    m = 1 << 17
    return np.fft.rfftfreq(m, 1 / SR), np.abs(np.fft.rfft(seg * np.hanning(len(seg)), m)) ** 2


def _comb_f0(y: np.ndarray, f0: float) -> float | None:
    """The harmonic series nearest `f0` (+-1 semitone): the pitch whose first ten harmonics hold the
    most energy. Octave questions are left alone on purpose (a sub-octave shows up in mel_db)."""
    f, S = _spec(y, 0.015)
    if S.max() <= 0:
        return None
    cand = f0 * 2 ** np.linspace(-1 / 12, 1 / 12, 201)
    h = np.arange(1, 11)
    best, bf = -1.0, None
    for c in cand:
        hz = h * c
        e = float(np.interp(hz[hz < SR * 0.45], f, S).sum())
        if e > best:
            best, bf = e, float(c)
    return bf


def _low_peak(y: np.ndarray) -> float | None:
    """A kick's note: the strongest peak 25-200 Hz of everything after its first 40 ms."""
    f, S = _spec(y, 0.04)
    k = np.where((f >= 25) & (f <= 200))[0]
    if not len(k) or S[k].max() <= 0:
        return None
    i = int(k[np.argmax(S[k])])
    a, b0, c = np.log(S[i - 1] + 1e-30), np.log(S[i] + 1e-30), np.log(S[i + 1] + 1e-30)
    d = a - 2 * b0 + c
    return float((i + (0.5 * (a - c) / d if d else 0.0)) * f[1])


def _split(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(what came before the attack, the sound from 2 ms before its attack) by rea_audio.synth.onset:
    a sample cut from a busy stem carries up to ~70 ms of pre-roll, a rebuilt patch none, and the two
    must be compared hit against hit."""
    from rea_audio import synth
    a = max(0, synth.onset(y, SR) - int(0.002 * SR))
    return y[:a], y[a:]


def _from_attack(y: np.ndarray) -> np.ndarray:
    return _split(y)[1]


def metrics(sample: np.ndarray, rec: np.ndarray, f0: float | None = None, kick: bool = False) -> dict:
    pre, sample = _split(sample)
    rec = _from_attack(rec)
    n = min(len(sample), len(rec))
    a, b = sample[:n].copy(), rec[:n].copy()
    ga = (np.sqrt(np.mean(a ** 2)) or 1)
    a /= ga
    b /= (np.sqrt(np.mean(b ** 2)) or 1)
    A, B = _mel(a), _mel(b)
    top = max(A.max(), B.max())
    A, B = np.maximum(A, top - 60), np.maximum(B, top - 60)
    live = (A > top - 59).any(axis=1) | (B > top - 59).any(axis=1)
    w = np.maximum(A, B) - (top - 60) + 3.0          # louder bins count more; silent-in-both ~ nothing
    w = w * live[:, None]
    mel = float((w * np.abs(A - B)).sum() / (w.sum() or 1))
    mel_fg = mel
    if len(pre) >= int(0.008 * SR):                  # foreground only: under the sample's own background = not the hit
        seg = pre[-1024:] / ga
        win = np.hanning(len(seg))
        P = np.abs(np.fft.rfft(seg * win, 1024)) ** 2 * (np.sum(np.hanning(1024) ** 2) / (np.sum(win ** 2) or 1))
        bg = np.minimum(10 * np.log10(P @ _FB[64].T + 1e-12) + 3.0, top - 12.0)
        Af, Bf = np.maximum(A, bg), np.maximum(B, bg)
        wf = w * ((A > bg) | (B > bg))
        mel_fg = float((wf * np.abs(Af - Bf)).sum() / (wf.sum() or 1))
    k = max(1, int(0.03 * SR / 256))
    att = float((w[:k] * np.abs(A[:k] - B[:k])).sum() / (w[:k].sum() or 1))
    ea, eb = _env_db(a), _env_db(b)
    floor = max(ea.max(), eb.max()) - 50
    ea, eb = np.maximum(ea, floor), np.maximum(eb, floor)
    env_r = float(np.corrcoef(ea, eb)[0, 1]) if ea.std() > 1e-6 and eb.std() > 1e-6 else 0.0
    env_db = float(np.mean(np.abs((ea - ea.mean()) - (eb - eb.mean()))))
    ca, fa = _spec_stats(a)
    cb, fb = _spec_stats(b)
    out = {"mel_db": round(mel, 2), "mel_fg": round(mel_fg, 2), "attack_db": round(att, 2), "env_db": round(env_db, 2), "env_r": round(max(env_r, 0.0), 3),
           "cen_oct": round(math.log2(cb / ca), 2), "flat_db": round(fb - fa, 1), "pitch_ct": None}
    if f0:
        pa, pb = (_low_peak(a), _low_peak(b)) if kick else (_comb_f0(a, f0), _comb_f0(b, f0))
        if pa and pb:
            out["pitch_ct"] = round(1200 * math.log2(pb / pa), 0)
    pen = min(30.0, abs(out["pitch_ct"] or 0.0) / 50 * 10)
    out["score"] = round(max(0.0, 100 * math.exp(-mel_fg / 8) * math.exp(-env_db / 16) - pen), 1)
    return out


# ------------------------------------------------------------------------------------------ runs

def _instruments(slug: str) -> tuple[Path, list[dict]]:
    out = ROOT / "out" / slug
    p = out / "work" / "instruments.json"
    if not p.is_file():
        return out, []
    return out, json.loads(p.read_text(encoding="utf-8")).get("instruments", [])


def run(slugs: list[str], refit: bool, scratch: Path, only: str | None = None) -> list[dict]:
    from rea_audio import instruments as lab
    rows = []
    for slug in slugs:
        out, insts = _instruments(slug)
        for i in insts:
            if only and only not in i["id"] and only not in i["role"]:
                continue
            sp = out / i["sample"]["sample"]
            if not sp.is_file():
                continue
            sample = _load(sp)
            rc = i.get("recreation") or {}
            f0 = (i.get("pitch") or {}).get("hz")
            row = {"slug": slug, "id": i["id"], "role": i["role"], "label": i["label"], "len_ms": round(len(sample) / SR * 1000)}
            if refit:
                if rc.get("skipped") and not rc.get("patch") and i["role"] in ("vocal", "vocal chop"):
                    continue
                t0 = time.process_time()
                d = scratch / slug / i["id"]
                got = lab.rebuild_one(i, sample.astype(np.float32), SR, d)
                row["cpu_s"] = round(time.process_time() - t0, 1)
                if not got.get("patch"):
                    row["skipped"] = got.get("skipped", "no patch")
                    rows.append(row)
                    continue
                rec = _load(d / "recreated.wav")
                row.update(match=got.get("match"), type=got["patch"]["type"], evals=got.get("evals"),
                           hybrid=bool(got.get("hybrid")), wave=got["patch"].get("wave_name"),
                           match_synth=got.get("match_synth"), files=str(d))
                syn = d / "recreated_synth.wav"
                if got.get("hybrid") and syn.is_file():
                    row["synth_only"] = metrics(sample, _load(syn), f0, kick=got["patch"]["type"] == "kick")
            else:
                rp = out / (i["sample"].get("recreated") or "missing")
                if not rp.is_file():
                    continue
                rec = _load(rp)
                pt = rc.get("patch") or {}
                row.update(match=rc.get("match"), type=pt.get("type"), evals=rc.get("evals"),
                           hybrid=bool(rc.get("hybrid")), wave=pt.get("wave_name"))
            row.update(metrics(sample, rec, f0, kick=row.get("type") == "kick"))
            rows.append(row)
    return rows


def search_bench(slugs: list[str], only: str | None = None, methods=("es", "cma", "restarts")) -> str:
    """Every instrument fitted once per search method with the same number of renders (the fitter's own
    distance, dB: lower is closer; synth only, no hybrid). Answers 'which search should fit() use'."""
    from rea_audio import instruments as lab
    from rea_audio import synth
    orig = synth.fit
    L = [f"{'track':18s} {'instrument':22s} " + " ".join(f"{m:>9s}" for m in methods)]
    tot = {m: [] for m in methods}
    try:
        for slug in slugs:
            out, insts = _instruments(slug)
            for i in insts:
                typ = lab.synth_type(i["role"], i["label"])
                sp = out / i["sample"]["sample"]
                if typ in (None, "riser") or not sp.is_file() or (only and only not in i["id"] and only not in i["role"]):
                    continue
                y = _load(sp).astype(np.float32)
                row = []
                for m in methods:
                    synth.fit = lambda *a, _m=m, **k: orig(*a, **{**k, "method": _m})
                    res = lab.recreate(y, SR, typ, f0=(i.get("pitch") or {}).get("hz"), hybrid=False)
                    row.append(res.get("distance_db"))
                if any(d is None for d in row):
                    continue
                for m, d in zip(methods, row):
                    tot[m].append(d)
                L.append(f"{slug[:18]:18s} {i['id'][:22]:22s} " + " ".join(f"{d:9.2f}" for d in row))
    finally:
        synth.fit = orig
    n = len(next(iter(tot.values())))
    if n:
        L.append("-" * len(L[0]))
        L.append(f"{'MEAN distance_db':18s} {n:<22d} " + " ".join(f"{np.mean(tot[m]):9.3f}" for m in methods))
        best = [min(methods, key=lambda m: tot[m][k]) for k in range(n)]
        L.append(f"{'closest on':18s} {'':22s} " + " ".join(f"{best.count(m):9d}" for m in methods))
    return "\n".join(L)


COLS = ("score", "mel_db", "mel_fg", "attack_db", "env_db", "env_r", "cen_oct", "flat_db", "pitch_ct", "match")


def _fmt(v, k=None):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:+.2f}" if k in ("cen_oct",) else f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"
    return str(v)


def table(rows: list[dict]) -> str:
    L = [f"{'track':18s} {'instrument':22s} {'model':16s} " + " ".join(f"{c:>9s}" for c in COLS) + "  cpu_s"]
    cur = None
    for r in rows:
        if r["slug"] != cur:
            cur = r["slug"]
            L.append("-" * len(L[0]))
        if r.get("skipped"):
            L.append(f"{r['slug'][:18]:18s} {r['id'][:22]:22s} skipped: {r['skipped'][:70]}")
            continue
        model = (r.get("type") or "?") + ("/" + r["wave"] if r.get("wave") else "") + ("+hyb" if r.get("hybrid") else "")
        L.append(f"{r['slug'][:18]:18s} {r['id'][:22]:22s} {model[:16]:16s} "
                 + " ".join(f"{_fmt(r.get(c), c):>9s}" for c in COLS) + f"  {_fmt(r.get('cpu_s'))}")
    done = [r for r in rows if "score" in r]
    if done:
        L.append("-" * len(L[0]))
        L.append(f"{'MEAN':18s} {len(done):<22d} {'':16s} "
                 + " ".join(f"{_fmt(float(np.mean([abs(r[c]) if c in ('cen_oct', 'flat_db', 'pitch_ct') else r[c] for r in done if r.get(c) is not None] or [0])), None):>9s}"
                            for c in COLS)
                 + f"  {sum(r.get('cpu_s') or 0 for r in rows):.0f}")
        L.append("(MEAN of cen_oct / flat_db / pitch_ct is the mean absolute error)")
    return "\n".join(L)


def compare(a: list[dict], b: list[dict]) -> str:
    ka = {(r["slug"], r["id"]): r for r in a if "score" in r}
    L = [f"{'track':18s} {'instrument':22s} {'model before -> after':34s} {'score':>13s} {'mel_db':>13s} {'mel_fg':>13s} {'attack_db':>13s} "
         f"{'env_db':>13s} {'pitch_ct':>11s}"]
    ds, dm = [], []
    cur = None
    for r in b:
        o = ka.get((r["slug"], r["id"]))
        if "score" not in r:
            continue
        if r["slug"] != cur:
            cur = r["slug"]
            L.append("-" * len(L[0]))
        mb = (r.get("type") or "?") + ("/" + r["wave"] if r.get("wave") else "") + ("+hyb" if r.get("hybrid") else "")
        if not o:
            L.append(f"{r['slug'][:18]:18s} {r['id'][:22]:22s} {('(none) -> ' + mb)[:34]:34s} {'- -> ' + _fmt(r['score']):>13s} "
                     f"{'- -> ' + _fmt(r['mel_db']):>13s}")
            continue
        ma = (o.get("type") or "?") + ("/" + o["wave"] if o.get("wave") else "")
        pair = lambda k: f"{_fmt(o.get(k))} -> {_fmt(r.get(k))}"  # noqa: E731
        L.append(f"{r['slug'][:18]:18s} {r['id'][:22]:22s} {(ma + ' -> ' + mb)[:34]:34s} {pair('score'):>13s} {pair('mel_db'):>13s} {pair('mel_fg'):>13s} "
                 f"{pair('attack_db'):>13s} {pair('env_db'):>13s} {pair('pitch_ct'):>11s}")
        ds.append((o["score"], r["score"]))
        dm.append((o["mel_db"], r["mel_db"]))
    if ds:
        L.append("-" * len(L[0]))
        fg = [(ka[(r["slug"], r["id"])].get("mel_fg"), r.get("mel_fg")) for r in b if "score" in r and (r["slug"], r["id"]) in ka]
        fg = [(x, y) for x, y in fg if x is not None and y is not None]
        L.append(f"MEAN over {len(ds)} instruments: score {np.mean([x for x, _ in ds]):.1f} -> {np.mean([y for _, y in ds]):.1f}; "
                 f"mel_db {np.mean([x for x, _ in dm]):.2f} -> {np.mean([y for _, y in dm]):.2f}; "
                 + (f"mel_fg {np.mean([x for x, _ in fg]):.2f} -> {np.mean([y for _, y in fg]):.2f}; " if fg else "") +
                 f"better on {sum(y > x for x, y in ds)}/{len(ds)}")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("slugs", nargs="*", default=SLUGS)
    ap.add_argument("--refit", action="store_true", help="re-run the recreation with the current code (into --scratch)")
    ap.add_argument("--scratch", default=str(SCRATCH))
    ap.add_argument("--only", help="substring of an instrument id / role")
    ap.add_argument("--save", help="write the rows as JSON")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    ap.add_argument("--search", action="store_true", help="compare the fitter's search methods at equal renders")
    a = ap.parse_args()
    if a.search:
        print(search_bench(a.slugs, a.only))
        return 0
    if a.compare:
        x, y = (json.loads(Path(p).read_text(encoding="utf-8")) for p in a.compare)
        print(compare(x, y))
        return 0
    rows = run(a.slugs, a.refit, Path(a.scratch), a.only)
    print(table(rows))
    if a.save:
        from rea_audio.util import write_json
        write_json(Path(a.save), rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
