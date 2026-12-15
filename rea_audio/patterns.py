"""Loop-aware patterns: what each instrument PLAYS, as a producer would program it.

The instrument lab (instruments.py) says which sounds exist and when each one hit (`hit_list`).
A sketch transcriber turns hits into notes one by one, so every detector miss, double trigger and
late onset lands in the MIDI. Electronic music (and most band music) is not written that way: a
part is a short loop, repeated, with a fill now and then. This module rebuilds that loop from the
evidence, so the remake MIDI is a clean step pattern and not a noisy list of onsets.

Per instrument:
0. HITS    the lab gives every stretch of a stem to ONE instrument, so when a kick, a snare and a
           hat land together two of them lose the hit. For the drum stem the hits are therefore
           re-read with the kit itself: each drum's own sample (the lab cut it out) becomes a
           spectral template, the stem's spectrogram is explained as a sum of those templates
           (NMF, templates fixed, a few free components for whatever is not a kit piece), and each
           template's activation is peak-picked at a level calibrated on the lab's own hits of that
           drum. That gives up to three readings of a drum: the lab's list, the template reading
           (kept only when it finds most of the lab's hits again, sits on the grid and did not
           grow several-fold) and the band-onset sketch of that voice. Each is REPLAYED - the
           drum's sample laid at every hit - and the reading whose replay follows the stem's band
           envelopes best wins (`hits_by`: "lab" | "templates" | "band onsets", `replay_r`).
1. GRID    every hit is moved onto the bar grid (16th steps; 16th-triplets or 32nds when the hits
           say so; 8th steps for a held, ducked bass). The lab reports a hit where its level starts to rise, some ms before the grid
           line, so the instrument's own constant offset is measured (circular mean) and removed
           first. `grid_error_ms` is the median distance that is left; `offset_ms` what was removed.
2. PUMP    a bass that holds a note while the level is ducked on every beat reaches the lab as one
           hit per swell. Where the lab measured that pump, same-pitch hits that touch are merged
           back into one held note and the duck is described beside it (`duck`): hold the note,
           duck N dB on the beat. Other instruments are never merged (repeated 8ths are real).
3. LOOP    per section, the loop length (1, 2, 4 or 8 bars) is the shortest bar lag at which the
           step pattern repeats (bar-lag autocorrelation of the step matrix, Jaccard overlap).
4. VOTE    the consensus pattern: a step is on when it is on in at least half the repeats that
           play at all (silent bars do not vote: a part may enter halfway through a section).
           Velocity = the median measured level of that step (accents survive), length = median.
           Pitched parts vote on pitch too; the pitch loop may be longer than the rhythm loop
           (one bar of rhythm, four bars of chord roots).
5. REALISE the notes to play (`realised_notes`). The consensus is the DESCRIPTION of the part
           (`steps`, `grid`); the realisation stays close to what was measured, because replaying
           the kit showed that overwriting bars with the loop loses real hits (REALISE = "gentle"):
           every measured hit stays, on its step; a step the loop plays in at least 75% of the
           repeats is filled in where a bar that otherwise follows the loop lacks it (`src`:
           "loop"); a pitch that at least three repeats outvote 60:40 is corrected (`src`: "vote").
           A bar that really differs (a fill, a break) is kept as measured and listed under
           `variations`. A part with no stable loop (a melody, a vocal) is kept as measured, on
           the grid: mode "through". REALISE = "strict" replaces every loop-like bar with the
           consensus itself (a cleaner piano roll, measurably further from the stem).

Steps 1-5 use numbers already on disk (work/instruments.json + the bar grid) and take well under a
second. Audio is opened for step 0 (the drum stem + the kit samples, a few seconds) and to re-read
a pitch (pYIN over the hit) when a pitched hit carries none. `build` without audio skips both.

track["patterns"][instrument id] = {
  role, label, name, kind ("drum" | "pitched" | "unpitched"), stem, gm_key?, hits,
  grid_error_ms, offset_ms, steps_per_beat, strength, loop_bars (most common),
  sections: {sec_id: {loop_bars, rhythm_bars, steps_per_bar, mode, strength, autocorr, repeats,
                      grid: ["x---x---x---x---", ...], steps: [{bar, step, on, vel, pitch?, len?, share}],
                      variations: [{bar, sim, add, drop}], duck?}},
  realised_notes: [{start, end, pitch, vel, bar, step, len, sub?, src}],   # audio seconds, on the grid;
        # src: "hit" measured | "loop" filled in from the loop | "vote" pitch corrected | "fill" measured, in a
        # bar that departs from the loop | "pickup" before bar 1
  ducks?: [{sec, start, end, depth_db, dip_at, peak_at, profile_db}]}
`strength` (agreement %) = mean overlap between the consensus and each bar as measured (1.0 = every
repeat is identical). It is a statement about the lab's hits, never about the song's "true" notes.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np

from .util import r, read_json, write_json

VERSION = 1
DEBUG = False
REALISE = "gentle"               # "gentle" | "strict" (see step 5)
FILL_SHARE = 0.75                # gentle: a missing step is filled when this share of the repeats play it
LOOPS = (1, 2, 4, 8)
SUBS = (4, 6, 8)                 # steps per beat: 16ths, 16th-triplets, 32nds
LOOP_OK = {"drum": 0.5, "unpitched": 0.5, "pitched": 0.5}   # consensus strength needed to tile a loop
DRUM_GM = {"kick": 36, "snare-clap": 38, "snare": 38, "clap": 39, "hat": 42, "open hat": 46, "ride-crash": 49,
           "tom": 45, "perc": 37, "impact": 49, "sfx-thump": 36, "sfx-click": 37, "sfx-noise": 39}
PERC_SPARE = (37, 39, 56, 75, 76, 77, 54, 70)        # further unpitched drum-stem instruments
SKETCH_VOICE = {"kick": "kick", "snare-clap": "snare", "hat": "hat"}   # lab role -> voice of the band-onset sketch (notes.drums)
PUMP_ROLES = ("reverse bass", "pumping bass")
FREE_ROLES = ("vocal", "riser-FX", "FX", "impact", "pad")   # never tiled: phrases and one-offs
MAJOR, MINOR = (0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10)


# ---------------------------------------------------------------- grid

class Grid:
    """The bar grid as the breakdown measured it. A position is (bar index 0-based, step)."""

    def __init__(self, bars: list[dict]):
        self.t0 = np.array([b["t0"] for b in bars], float)
        self.t1 = np.array([b["t1"] for b in bars], float)
        self.beats = np.array([int(b.get("beats") or 4) for b in bars], int)
        self.n = len(bars)
        self.nums = [int(b.get("n", i + 1)) for i, b in enumerate(bars)]

    def steps(self, bar: int, sub: int) -> int:
        return int(self.beats[bar]) * sub

    def step_s(self, bar: int, sub: int) -> float:
        return float(self.t1[bar] - self.t0[bar]) / self.steps(bar, sub)

    def locate(self, t: float, sub: int) -> tuple[int, float]:
        """(bar index, fractional step). Times before bar 1 / after the last bar extrapolate that bar."""
        b = int(np.clip(np.searchsorted(self.t0, t, side="right") - 1, 0, self.n - 1))
        return b, (t - self.t0[b]) / self.step_s(b, sub)

    def snap(self, t: float, sub: int) -> tuple[int, int, float]:
        """(bar, step, error seconds) of the nearest grid step; a hit rounding up to the bar line
        belongs to the next bar. Hits before bar 1 keep a negative step."""
        b, f = self.locate(t, sub)
        s = int(round(f))
        err = (f - s) * self.step_s(b, sub)
        while s >= self.steps(b, sub) and b + 1 < self.n:
            s -= self.steps(b, sub)
            b += 1
        return b, s, err

    def time(self, bar: int, step: float, sub: int) -> float:
        while step >= self.steps(bar, sub) and bar + 1 < self.n:
            step -= self.steps(bar, sub)
            bar += 1
        return float(self.t0[bar] + step * self.step_s(bar, sub))


def phase_fit(times, grid: Grid, sub: int) -> tuple[float, float, float]:
    """(offset seconds, concentration 0..1, median |residual| ms) of hit times against the `sub`
    grid. The offset is the circular mean of the hits' position inside a step: a detector that
    always fires 20 ms early has offset -0.020 and a concentration near 1."""
    if not len(times):
        return 0.0, 0.0, 0.0
    fr, st = [], []
    for t in times:
        b, f = grid.locate(float(t), sub)
        fr.append(f - round(f))
        st.append(grid.step_s(b, sub))
    fr, st = np.array(fr), float(np.median(st))
    z = np.exp(2j * np.pi * fr).mean()
    conc = float(abs(z))
    off = float(np.angle(z) / (2 * np.pi)) if conc >= 0.3 else 0.0
    res = (fr - off + 0.5) % 1.0 - 0.5
    return off * st, conc, float(np.median(np.abs(res)) * st * 1000)


def choose_sub(times, grid: Grid) -> tuple[int, dict]:
    """Steps per beat. 16ths unless the hits fit a finer grid clearly better: on the 16th grid,
    hits that sit on triplets or 32nds spread around the step (low concentration)."""
    conc = {s: phase_fit(times, grid, s)[1] for s in SUBS}
    best = 4
    if len(times) >= 8 and conc[4] < 0.55:
        alt = max((6, 8), key=lambda s: conc[s])
        if conc[alt] >= conc[4] + 0.25:
            best = alt
    return best, {str(k): r(v, 2) for k, v in conc.items()}


def local_offsets(times, grid: Grid, sub: int, spans: list[tuple[float, float]], min_hits: int = 12) -> np.ndarray:
    """The offset to remove from each hit (seconds). One offset per instrument, except where a
    span (a section) has enough hits that agree on their own: a bar grid fitted in stretches can
    sit a few ms early in one stretch and late in the next, and every instrument shows it."""
    ts = np.asarray(times, float)
    out = np.full(len(ts), phase_fit(ts, grid, sub)[0])
    for a, b in spans:
        m = (ts >= a) & (ts < b)
        if m.sum() >= min_hits:
            off, conc, _ = phase_fit(ts[m], grid, sub)
            if conc >= 0.6:
                out[m] = off
    return out


# ---------------------------------------------------------------- pitch

def hz_midi(f: float | None) -> float | None:
    return 69 + 12 * math.log2(f / 440.0) if f and f > 0 else None


def scale_pcs(key: dict | None) -> set[int] | None:
    if not key or not key.get("confidence"):
        return None
    ivs = MINOR if key.get("mode") == "minor" else MAJOR
    return {(int(key.get("tonic_pc", 0)) + i) % 12 for i in ivs}


def tuning(midis) -> float:
    """How far the instrument sits from concert pitch, in semitones (-0.5..0.5): circular mean of
    the fractional parts, 0 when they do not agree."""
    m = np.array([x for x in midis if x is not None], float)
    if len(m) < 4:
        return 0.0
    z = np.exp(2j * np.pi * (m - np.round(m))).mean()
    return float(np.angle(z) / (2 * np.pi)) if abs(z) >= 0.5 else 0.0


def snap_pitch(m: float | None, scale: set[int] | None, tune: float = 0.0) -> int | None:
    """Nearest semitone; a reading within 15 cents of the middle between two notes goes to the one
    that is in the key (when exactly one is)."""
    if m is None or not math.isfinite(m):
        return None
    m = m - tune
    n = int(round(m))
    d = m - n
    if scale is not None and abs(d) >= 0.35:
        o = n + (1 if d > 0 else -1)
        if n % 12 not in scale and o % 12 in scale:
            return o
    return n


def pyin_pitch(y: np.ndarray, sr: int, t0: float, t1: float, lo: float = 28.0, hi: float = 2000.0) -> float | None:
    """Median pYIN f0 (Hz) of the voiced frames in [t0, t1], or None."""
    import librosa
    a, b = max(0, int(t0 * sr)), min(len(y), int(max(t1, t0 + 0.12) * sr))
    seg = y[a:b]
    if len(seg) < 2048:
        seg = np.pad(seg, (0, 2048 - len(seg)))
    try:
        f0, vo, _ = librosa.pyin(seg.astype(np.float32), fmin=lo, fmax=hi, sr=sr, frame_length=2048, hop_length=256)
    except Exception:
        return None
    f = f0[np.isfinite(f0) & vo] if f0 is not None else np.array([])
    return float(np.median(f)) if len(f) else None


# ---------------------------------------------------------------- drum hits from the kit's own samples

T_SR, T_FFT, T_HOP, T_MELS = 22050, 1024, 256, 64


def _mel(y: np.ndarray, sr: int) -> np.ndarray:
    import librosa
    if sr != T_SR:
        y = librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=T_SR)
    return librosa.feature.melspectrogram(y=np.asarray(y, np.float32), sr=T_SR, n_fft=T_FFT, hop_length=T_HOP,
                                          n_mels=T_MELS, fmin=30.0, power=1.0) + 1e-7


def template_of(sample: np.ndarray, sr: int, ms: float = 90.0) -> np.ndarray | None:
    """One spectral shape per drum: the mean mel spectrum of its first `ms` from the attack."""
    if sample is None or len(sample) < 256:
        return None
    y = np.concatenate([np.zeros(T_FFT // 2, np.float32), np.asarray(sample, np.float32), np.zeros(T_FFT, np.float32)])
    M = _mel(y, sr)
    e = M.sum(axis=0)
    a = int(np.argmax(e >= 0.25 * e.max()))
    w = M[:, a:a + max(2, int(ms / 1000 * T_SR / T_HOP))].mean(axis=1)
    return w / w.sum() if w.sum() > 0 else None


def activations(V: np.ndarray, W: np.ndarray, free: int = 3, iters: int = 60, seed: int = 0) -> np.ndarray:
    """KL-divergence NMF with the first W columns fixed (the kit) and `free` learned columns (the
    rest of the stem). Returns the activations of the fixed columns, (n templates, n frames)."""
    rng = np.random.default_rng(seed)
    k = W.shape[1]
    Wf = rng.random((V.shape[0], free)) + 0.1
    Wf /= Wf.sum(axis=0)
    Wa = np.concatenate([W, Wf], axis=1)
    H = rng.random((k + free, V.shape[1])) * V.sum(axis=0, keepdims=True) / (k + free) + 1e-9
    for _ in range(iters):
        R = V / (Wa @ H + 1e-9)
        H *= (Wa.T @ R) / (Wa.sum(axis=0)[:, None] + 1e-9)
        R = V / (Wa @ H + 1e-9)
        Wf = Wa[:, k:] * (R @ H[k:].T) / (H[k:].sum(axis=1)[None, :] + 1e-9)
        Wa[:, k:] = Wf / (Wf.sum(axis=0, keepdims=True) + 1e-9)
    return H[:k]


def on_grid_score(times: np.ndarray, grid: "Grid", spans: list | None = None) -> tuple[float, int, float]:
    """(hits on the grid minus hits off it, steps per beat, median |residual| ms), best of 16ths and
    16th-triplets. A real drum hit sits on a step; a false trigger lands anywhere, and "anywhere"
    is off the grid more often than on it, so false triggers pull the score down."""
    best = (-1e9, 4, 0.0)
    for sub in (4, 6):
        res = phase_fit(times, grid, sub)[2]
        offs = local_offsets(times, grid, sub, spans or [])
        on = 0
        for t, off in zip(times, offs):
            b, f = grid.locate(float(t) - off, sub)
            on += abs(f - round(f)) <= 0.2
        sc = 2.0 * on - len(times)
        if sc > best[0] + (0 if sub == 4 else 0.1 * len(times)):
            best = (sc, sub, res)
    return best


def template_hits(y: np.ndarray, sr: int, templates: dict[str, np.ndarray], lab_times: dict[str, list[float]],
                  grid: "Grid | None" = None, spans: list | None = None, min_gap_s: float = 0.055) -> dict[str, dict]:
    """{instrument id: {hits: [{t, end, db}], recall, threshold}}: every kit piece's hits on the
    stem, simultaneous ones included. The level a peak must reach is set per drum: a ladder of
    levels around the lab's own hits of that drum is tried and the one with the most hits on the
    bar grid net of hits off it wins (0.3 x the lab hits' level when there is no grid).
    `recall` = the share of the lab's own hits of that drum found again (within 50 ms): the
    caller's reason to trust or drop the reading."""
    from scipy.signal import find_peaks
    ids = [k for k, w in templates.items() if w is not None]
    if not ids or y is None or len(y) < T_FFT:
        return {}
    V = _mel(y, sr)
    H = activations(V, np.stack([templates[k] for k in ids], axis=1))
    out = {}
    fps = T_SR / T_HOP
    for row, k in zip(H, ids):
        a = np.maximum(row - np.concatenate([[0.0], row[:-1]]), 0.0)      # the rise: an onset, not a held level
        lab = np.asarray(lab_times.get(k) or [], float)
        at = []
        for t in lab:
            f = int(round(t * fps))
            seg = a[max(0, f - 2):f + 7]
            if len(seg):
                at.append(float(seg.max()))
        ref = float(np.median(at)) if len(at) >= 4 else float(np.percentile(a, 99.5))
        if ref <= 0:
            continue
        thr, fit = 0.3 * ref, None
        if grid is not None and grid.n:
            best = None
            for m in np.geomspace(0.15, 1.2, 10):
                pk, _ = find_peaks(a, height=m * ref, distance=max(1, int(round(min_gap_s * fps))))
                if len(pk) < 4:
                    continue
                sc = on_grid_score(pk / fps, grid, spans)
                if best is None or sc[0] > best[0][0]:
                    best = (sc, m * ref)
            if best is not None:
                thr, fit = best[1], best[0]
        pk, _ = find_peaks(a, height=thr, distance=max(1, int(round(min_gap_s * fps))))
        ts = pk / fps
        rec = float(np.mean([np.any(np.abs(ts - t - 0.03) <= 0.05) for t in lab])) if len(lab) and len(ts) else 0.0
        out[k] = {"hits": [{"t": r(float(t), 4), "end": r(float(t) + 0.1, 4), "db": r(20 * math.log10(max(a[i], 1e-9) / ref), 1)}
                           for t, i in zip(ts, pk)], "recall": r(rec, 2), "threshold_x_lab_level": r(thr / ref, 2), "lab_hits": int(len(lab)),
                  "on_grid_net": r(fit[0] / max(len(ts), 1), 2) if fit else None}
    return out


# ---------------------------------------------------------------- cells and consensus

def _jac(a: set, b: set) -> float | None:
    u = len(a | b)
    return len(a & b) / u if u else None


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def autocorr(sets: list[set], lags=LOOPS) -> dict[int, float]:
    """Bar-lag autocorrelation of the step matrix: mean overlap of bar b with bar b+lag (bars where
    the part is silent on both sides do not count). Only lags with two full repeats are scored."""
    out = {}
    for L in lags:
        if 2 * L > len(sets):
            continue
        v = _mean(_jac(sets[i], sets[i + L]) for i in range(len(sets) - L))
        if v is not None:
            out[L] = v
    return out


def pick_loop(ac: dict[int, float], tol: float = 0.05, floor: float = 0.3) -> int | None:
    """The shortest lag within `tol` of the best one (a 4-bar lag always scores as well as the real
    2-bar loop; the shortest is the loop). None when nothing repeats."""
    if not ac or max(ac.values()) < floor:
        return None
    best = max(ac.values())
    return min(L for L, v in ac.items() if v >= best - tol)


def active_bars(counts: list[int], L: int) -> list[bool]:
    """A bar votes when it plays at least a third of what its loop position usually plays."""
    act = []
    for i, c in enumerate(counts):
        peers = [counts[j] for j in range(i % L, len(counts), L) if counts[j] > 0]
        act.append(c >= max(1, 0.34 * float(np.median(peers))) if peers else False)
    return act


def consensus(sets: list[set], L: int, act: list[bool]) -> tuple[list[set], list[dict]]:
    """Per loop bar, the steps on in at least half of the bars that vote there (both of them when
    only two vote), and for each such step how many voted for it."""
    cons, share = [], []
    for p in range(L):
        voters = [i for i in range(p, len(sets), L) if act[i]]
        cnt = Counter(s for i in voters for s in sets[i])
        need = 2 if len(voters) == 2 else max(1, math.ceil(len(voters) / 2))
        on = {s for s, c in cnt.items() if c >= need}
        cons.append(on)
        share.append({s: cnt[s] / len(voters) for s in on})
    return cons, share


def _vote(vals: list, prefer_low: bool = True):
    """Most common value; ties go to the lower one (a bass octave error reads high, not low)."""
    if not vals:
        return None
    c = Counter(vals)
    top = max(c.values())
    cand = sorted(v for v, k in c.items() if k == top)
    return cand[0] if prefer_low else cand[-1]


def section_pattern(bars: list[dict[int, dict]], kind: str, steps_per_bar: list[int], free: bool = False,
                    realise: str | None = None) -> dict:
    """bars: per bar of the section {step: {vel, pitch?, len}} as measured. Returns the pattern
    (loop length, consensus steps, strength) and `real`: per bar the cells to play."""
    n = len(bars)
    sets = [set(b) for b in bars]
    counts = [len(s) for s in sets]
    pitched = kind == "pitched"
    out = {"loop_bars": n, "rhythm_bars": n, "mode": "through", "strength": None, "autocorr": {}, "repeats": 1,
           "variations": [], "steps": [], "grid": [], "real": [dict(b) for b in bars]}
    if not any(counts):
        out["mode"] = "silent"
        return out
    ac = autocorr(sets)
    out["autocorr"] = {str(k): r(v, 2) for k, v in ac.items()}
    L = None if free else pick_loop(ac)
    if L is None or len(set(steps_per_bar)) > 1:
        out["grid"] = [_grid_row(sets[i], steps_per_bar[i]) for i in range(min(n, 8))]
        out["steps"] = [_step(i, s, bars[i][s], None, pitched) for i in range(min(n, 8)) for s in sorted(bars[i])]
        return out
    act = active_bars(counts, L)
    cons, share = consensus(sets, L, act)
    sims = [_jac(sets[i], cons[i % L]) if act[i] else None for i in range(n)]
    strength = _mean(sims)
    out.update(rhythm_bars=L, loop_bars=L, strength=r(strength, 3) if strength is not None else None,
               repeats=int(sum(act) // L) if L else 1)

    def med(p, s, key, default):
        v = [bars[i][s][key] for i in range(p, n, L) if act[i] and s in bars[i] and bars[i][s].get(key) is not None]
        return float(np.median(v)) if v else default

    # pitch loop: the rhythm may repeat every bar while the notes follow a longer chord loop
    LP, pvote = L, {}
    if pitched:
        psets = [{(s, c.get("pitch")) for s, c in b.items()} for b in bars]
        pac = {k: v for k, v in autocorr(psets).items() if k % L == 0}
        LP = pick_loop(pac, floor=0.25) or 0
        out["autocorr_pitch"] = {str(k): r(v, 2) for k, v in pac.items()}
        if LP:
            for p in range(LP):
                for s in cons[p % L]:
                    v = [bars[i][s]["pitch"] for i in range(p, n, LP) if s in bars[i] and bars[i][s].get("pitch") is not None]
                    if v:
                        pvote[(p, s)] = (_vote(v), Counter(v).most_common(1)[0][1] / len(v), len(v))
        out["loop_bars"] = LP or L

    if strength is None or strength < LOOP_OK[kind]:
        out["grid"] = [_grid_row(cons[p], steps_per_bar[0]) for p in range(L)]
        out["steps"] = [_step(p, s, {"vel": med(p, s, "vel", 90), "len": med(p, s, "len", 1)}, share[p][s], False)
                        for p in range(L) for s in sorted(cons[p])]
        return out            # a loop was heard but the bars agree too little to rewrite them

    out["mode"] = "loop"
    real = []
    for i in range(n):
        p, raw = i % L, bars[i]
        if not act[i] or (sims[i] is not None and sims[i] < 0.5):
            real.append(dict(raw))            # a break, a fill, or a bar that is simply different
            if sets[i] != cons[p] and (act[i] or sets[i]):
                out["variations"].append({"bar": i, "sim": r(sims[i], 2) if sims[i] is not None else None, "kind": "fill" if act[i] else "break",
                                          "add": sorted(sets[i] - cons[p]), "drop": sorted(cons[p] - sets[i])})
            continue
        cells = {}
        last_pitch = None
        gentle = (realise or REALISE) == "gentle"
        if gentle:
            cells = {s: dict(c) for s, c in raw.items()}       # what was measured stays
            for s in cells:                                    # ... except a pitch the other repeats outvote
                v = pvote.get((i % LP, s)) if pitched and LP else None
                if v and v[2] >= 3 and v[1] >= 0.6 and cells[s].get("pitch") != v[0]:
                    cells[s].update(pitch=v[0], src="vote")
        for s in sorted(cons[p]):
            if gentle and (s in raw or share[p][s] < FILL_SHARE):
                continue
            c = {"vel": int(round(med(p, s, "vel", 90))), "len": max(1, int(round(med(p, s, "len", 1))))}
            if pitched:
                own = raw.get(s, {}).get("pitch")
                v = pvote.get((i % LP, s)) if LP else None
                if v and (own is None or (v[1] >= 0.6 and v[2] >= 3)):
                    c["pitch"] = v[0]
                elif own is not None:
                    c["pitch"] = own
                else:
                    near = [raw[k]["pitch"] for k in sorted(raw, key=lambda k: abs(k - s)) if raw[k].get("pitch") is not None]
                    c["pitch"] = near[0] if near else last_pitch
                if c["pitch"] is None:
                    continue
                last_pitch = c["pitch"]
            if s not in raw:
                c["src"] = "loop"             # filled in from the loop: the lab had no hit here
            cells[s] = c
        real.append(cells)
        if sets[i] != cons[p]:
            out["variations"].append({"bar": i, "sim": r(sims[i], 2), "kind": "noise",
                                      "add": sorted(sets[i] - cons[p]), "drop": sorted(cons[p] - sets[i])})
    out["real"] = real
    show = out["loop_bars"]
    out["grid"] = [_grid_row(cons[p % L], steps_per_bar[0]) for p in range(show)]
    for p in range(show):
        for s in sorted(cons[p % L]):
            c = {"vel": med(p % L, s, "vel", 90), "len": med(p % L, s, "len", 1)}
            if pitched and (p, s) in pvote:
                c["pitch"] = pvote[(p, s)][0]
            elif pitched:
                v = [bars[i][s]["pitch"] for i in range(p % L, n, L) if s in bars[i] and bars[i][s].get("pitch") is not None]
                c["pitch"] = _vote(v)
            out["steps"].append(_step(p, s, c, share[p % L][s], pitched))
    return out


def _grid_row(on: set, steps: int) -> str:
    return "".join("x" if s in on else "-" for s in range(steps))


def _step(bar: int, step: int, c: dict, share: float | None, pitched: bool) -> dict:
    d = {"bar": bar + 1, "step": int(step), "on": True, "vel": int(round(c.get("vel", 90))),
         "len": max(1, int(round(c.get("len", 1))))}
    if pitched and c.get("pitch") is not None:
        d["pitch"] = int(c["pitch"])
    if share is not None:
        d["share"] = r(share, 2)
    return d


# ---------------------------------------------------------------- one instrument

def kind_of(inst: dict) -> str:
    role = inst.get("role") or ""
    if inst.get("stem") == "drums" or role in DRUM_GM or role == "pitched kick tail":
        return "drum"
    if inst.get("pitch") and role not in ("riser-FX", "FX", "impact"):
        return "pitched"
    return "unpitched"


def part_name(inst: dict, pumped: bool = False) -> str:
    role = inst.get("role") or "sound"
    if role in PUMP_ROLES:
        return "Pumping bass" if pumped else "Reverse bass"
    nice = {"snare-clap": "Snare", "ride-crash": "Ride / crash", "riser-FX": "Riser", "piano/keys": "Keys",
            "pitched kick tail": "Kick tail", "FX": "FX", "kick-bass": "Kick-bass (808)"}
    if role == "snare-clap" and "clap" in (inst.get("label") or "") and "snare" not in (inst.get("label") or ""):
        return "Clap"
    return nice.get(role) or role[:1].upper() + role[1:]


def velocities(dbs) -> np.ndarray:
    """Hit level (dB) -> MIDI velocity. The loudest tenth of the hits sits at 112 and 40 dB of
    level is the whole velocity range (the usual MIDI law), so a 6 dB accent stays a 6 dB accent."""
    d = np.array([x if x is not None else np.nan for x in dbs], float)
    if not np.isfinite(d).any():
        return np.full(len(d), 100, int)
    ref = np.nanpercentile(d, 90)
    v = 112.0 * 10 ** ((np.nan_to_num(d, nan=ref) - ref) / 40.0)
    return np.clip(np.round(v), 24, 127).astype(int)


def merge_pumped(hits: list[dict], max_gap: float) -> tuple[list[dict], int]:
    """Same-pitch hits that touch (gap <= max_gap) become one held note; the loudest level is kept."""
    out, merged = [], 0
    for h in hits:
        p = out[-1] if out else None
        if p and p.get("pitch") is not None and p["pitch"] == h.get("pitch") and h["t"] - p["end"] <= max_gap:
            p["end"] = max(p["end"], h["end"])
            p["db"] = max(p["db"], h["db"])
            p["swells"] = p.get("swells", 1) + 1
            merged += 1
        else:
            out.append(dict(h))
    return out, merged


def instrument_pattern(inst: dict, track: dict, grid: Grid, low_end: dict | None = None, stem_audio=None,
                       gm_key: int | None = None) -> dict:
    """The pattern of one lab instrument. `low_end`: {section id: the lab's pump row}. `stem_audio`:
    optional callable (stem name) -> (mono float array, sample rate), used to re-read missing pitches."""
    kind = kind_of(inst)
    role = inst.get("role") or ""
    hits = sorted((dict(h) for h in (inst.get("hit_list") or [])), key=lambda h: h["t"])
    for h in hits:
        h.setdefault("end", h["t"] + 0.1)
        h.setdefault("db", 0.0)
    secs = [s for s in (track.get("sections") or []) if s.get("bar0") and s.get("bar1")]
    res = {"role": role, "label": inst.get("label"), "name": part_name(inst), "kind": kind, "stem": inst.get("stem"),
           "hits": len(hits), "grid_error_ms": None, "offset_ms": 0.0, "steps_per_beat": 4, "strength": None,
           "loop_bars": None, "sections": {}, "realised_notes": []}
    if kind == "drum":
        res["gm_key"] = int(gm_key or DRUM_GM.get(role) or 37)
    if not hits or not grid.n:
        return res

    # pitch per hit (pitched parts): lab f0, else pYIN over the hit; then the key-aware semitone
    if kind == "pitched":
        scale = scale_pcs((track.get("harmony") or {}).get("key"))
        audio = None
        for h in hits:
            if h.get("f0") is None and stem_audio is not None and not track.get("analysis", {}).get("quick"):
                try:
                    audio = audio or stem_audio(inst.get("stem"))
                    h["f0"] = pyin_pitch(audio[0], audio[1], h["t"], h["end"]) if audio else None
                    h["f0_by"] = "pyin"
                except Exception:
                    stem_audio = None
        ms = [hz_midi(h.get("f0")) for h in hits]
        tune = tuning(ms)
        res["tuning_cents"] = r(tune * 100, 0)
        for h, m in zip(hits, ms):
            h["pitch"] = snap_pitch(m, scale, tune)
        hits = [h for h in hits if h["pitch"] is not None and 0 <= h["pitch"] <= 127]
        if not hits:
            return res

    # the pump: held notes that arrive chopped at every duck
    low_end = low_end or {}
    ducked = {}
    if kind == "pitched" and (role in PUMP_ROLES or "pump" in (inst.get("label") or "")):
        step = float(np.median(grid.t1 - grid.t0)) / (4 * float(np.median(grid.beats)))
        keep, n_merged = [], 0
        for s in secs:
            row = low_end.get(s["id"]) or {}
            mine = [h for h in hits if s["start"] - 1e-6 <= h["t"] < s["end"] - 1e-6]
            if mine and row.get("pump_db", 0) >= 6:
                mine, k = merge_pumped(mine, 0.6 * step)
                n_merged += k
                if k:
                    ducked[s["id"]] = {"every": "beat", "depth_db": row["pump_db"], "dip_at": row.get("dip_at"),
                                       "peak_at": row.get("peak_at"), "profile_db": row.get("profile_db"), "merged_swells": k,
                                       "how": (f"hold the notes and duck the level {row['pump_db']:.0f} dB on every beat "
                                               f"(sidechain to a four-on-the-floor trigger, or a volume shaper); it is back "
                                               f"at full level {row.get('peak_at', 0) * 100:.0f}% of the way to the next beat")}
            keep += mine
        in_sec = {id(h) for h in keep}
        hits = sorted(keep + [h for h in hits if id(h) not in in_sec and not any(
            s["start"] - 1e-6 <= h["t"] < s["end"] - 1e-6 for s in secs)], key=lambda h: h["t"])
        if n_merged:
            res["name"] = part_name(inst, pumped=True)
            res["merged_swells"] = n_merged

    times = np.array([h["t"] for h in hits])
    sub, conc = choose_sub(times, grid)
    if res.get("merged_swells"):
        # a held, ducked bass changes note with the chords and its swell is heard well after the beat
        # (the duck has to let go first): 8th-note steps keep that late onset on the right step
        sub = 2
    off = phase_fit(times, grid, sub)[0]
    offs = local_offsets(times, grid, sub, [(s["start"], s["end"]) for s in secs])
    errs = [abs(grid.snap(t - o, sub)[2]) for t, o in zip(times, offs)]
    res.update(steps_per_beat=sub, offset_ms=r(off * 1000, 1), grid_error_ms=r(float(np.median(errs)) * 1000, 1), grid_fit=conc)
    if len(offs) and float(np.ptp(offs)) > 0.004:
        res["offset_ms_range"] = [r(float(offs.min()) * 1000, 1), r(float(offs.max()) * 1000, 1)]
    vels = velocities([h["db"] for h in hits])

    # hits -> cells per bar (two hits on one step: the louder one stays)
    cells: list[dict[int, dict]] = [dict() for _ in range(grid.n)]
    pickup, collisions = [], 0
    for h, v, o in zip(hits, vels, offs):
        b, s, _ = grid.snap(h["t"] - o, sub)
        if s < 0:
            pickup.append((h, int(v)))
            continue
        ln = max(1, int(round((h["end"] - h["t"]) / grid.step_s(b, sub)))) if kind != "drum" else 1
        c = {"vel": int(v), "len": ln}
        if kind == "pitched":
            c["pitch"] = h["pitch"]
        if s in cells[b]:
            collisions += 1
            if cells[b][s]["vel"] >= c["vel"]:
                continue
        cells[b][s] = c
    res["same_step_hits"] = collisions

    notes, strengths, loops = [], [], []
    free = role in FREE_ROLES
    covered = set()
    for s in secs:
        b0, b1 = max(0, s["bar0"] - 1), min(grid.n, s["bar1"])
        if b1 <= b0:
            continue
        covered.update(range(b0, b1))
        spb = [grid.steps(b, sub) for b in range(b0, b1)]
        pat = section_pattern(cells[b0:b1], kind, spb, free=free)
        real = pat.pop("real")
        if pat["mode"] == "silent":
            continue
        for v in pat["variations"]:
            v["bar"] = grid.nums[b0 + v["bar"]]
        pat["steps_per_bar"] = spb[0]
        if s["id"] in ducked:
            pat["duck"] = ducked[s["id"]]
        n_sec = sum(len(c) for c in real)
        if pat["strength"] is not None and pat["mode"] == "loop":
            strengths.append((pat["strength"], n_sec))
            loops.append(pat["loop_bars"])
        res["sections"][s["id"]] = pat
        odd = {v["bar"] for v in pat["variations"] if v["kind"] != "noise"}      # fills and breaks
        for i, bar_cells in enumerate(real):
            for st, c in bar_cells.items():
                notes.append((b0 + i, st, c, c.get("src") or ("fill" if grid.nums[b0 + i] in odd else "hit")))
    for b in range(grid.n):                         # bars no section claims: as measured
        if b not in covered:
            notes += [(b, st, c, "hit") for st, c in cells[b].items()]
    notes.sort(key=lambda x: (x[0], x[1]))

    # realise: grid times; a pitched part is one voice, so a note ends where the next begins
    out = []
    for h, v in pickup:
        out.append({"start": r(max(0.0, h["t"]), 4), "end": r(h["end"], 4), "pitch": int(h.get("pitch") or res.get("gm_key") or 60),
                    "vel": v, "src": "pickup"})
    for j, (b, st, c, src) in enumerate(notes):
        t0 = grid.time(b, st, sub)
        ln = c.get("len", 1)
        if kind != "drum" and j + 1 < len(notes):
            nb, ns = notes[j + 1][0], notes[j + 1][1]
            gap = sum(grid.steps(k, sub) for k in range(b, nb)) + ns - st
            ln = max(1, min(ln, gap))
        t1 = grid.time(b, st + ln, sub) if kind != "drum" else t0 + min(grid.step_s(b, sub), 0.12)
        n = {"start": r(t0, 4), "end": r(max(t1, t0 + 0.02), 4),
             "pitch": int(c["pitch"]) if kind == "pitched" else int(res.get("gm_key") or 60),
             "vel": int(c["vel"]), "bar": grid.nums[b], "step": int(st), "len": int(ln), "src": src}
        if sub != 4:
            n["sub"] = sub
        out.append(n)
    res["realised_notes"] = out
    if strengths:
        res["strength"] = r(float(np.average([a for a, _ in strengths], weights=[max(1, w) for _, w in strengths])), 3)
        res["loop_bars"] = Counter(loops).most_common(1)[0][0]
    if ducked:
        res["ducks"] = [{"sec": s["id"], "start": s["start"], "end": s["end"],
                         **{k: ducked[s["id"]][k] for k in ("depth_db", "dip_at", "peak_at", "profile_db")}}
                        for s in secs if s["id"] in ducked]
    return res


# ---------------------------------------------------------------- the whole track

E_HOP, E_BANDS = 220, ((30.0, 150.0), (150.0, 2500.0), (5000.0, 11000.0))      # low / mid / high


def band_env(y: np.ndarray, sr: int) -> np.ndarray:
    """(3 bands, frames) amplitude envelopes at ~10 ms, lightly smoothed."""
    import librosa
    from scipy.ndimage import uniform_filter1d
    if sr != T_SR:
        y = librosa.resample(np.asarray(y, np.float32), orig_sr=sr, target_sr=T_SR)
    S = np.abs(librosa.stft(np.asarray(y, np.float32), n_fft=T_FFT, hop_length=E_HOP)) ** 2
    f = librosa.fft_frequencies(sr=T_SR, n_fft=T_FFT)
    return np.stack([uniform_filter1d(np.sqrt(S[(f >= lo) & (f < hi)].sum(axis=0)), 5) for lo, hi in E_BANDS])


def replay(hits: list[dict], env_sample: np.ndarray, n: int) -> np.ndarray:
    """What the stem's band envelopes would be if only this drum played these hits: its sample's
    envelope laid at every hit, scaled by the hit's level (the median hit plays the sample as cut)."""
    fps = T_SR / E_HOP
    imp = np.zeros(n)
    if hits:
        v = velocities([h.get("db") for h in hits]).astype(float)
        amp = np.clip((v / max(float(np.median(v)), 1.0)) ** 2, 0.1, 3.0)
        for h, a in zip(hits, amp):
            k = int(round(h["t"] * fps))
            if 0 <= k < n:
                imp[k] += a
    return np.stack([np.convolve(imp, e)[:n] for e in env_sample])


def replay_r(E: np.ndarray, base: np.ndarray, pred: np.ndarray, w: np.ndarray) -> tuple[float, int]:
    """(score, shift ms): correlation of the stem's envelope with `base + pred`, per band, weighted
    by where the drum's energy is (`w`), at the best constant shift (a reading has its own latency)."""
    best = (-2.0, 0)
    for sh in range(-6, 4):
        P_ = np.roll(pred, sh, axis=1)
        sc = 0.0
        for b in range(len(E)):
            x = base[b] + P_[b]
            if w[b] > 0 and x.std() > 0 and E[b].std() > 0:
                sc += w[b] * float(np.corrcoef(E[b], x)[0, 1])
        if sc > best[0]:
            best = (sc, int(round(sh * 1000 * E_HOP / T_SR)))
    return best


def pick_drum_hits(insts: list[dict], track: dict, grid: Grid, spans: list, stem_audio=None, sample_audio=None) -> dict[str, dict]:
    """Step 0. Per drum-stem instrument, the hit list to build the pattern from and who read it:
    {id: {hits, by, replay_r?, readings?}}. With audio: every reading (lab / templates / band
    onsets) is replayed with the drum's own sample and the one that follows the stem best is kept,
    kick and snare first so a hat is judged on what they leave unexplained. Without audio: the lab's
    list, or the band-onset sketch (kick, snare) when it is clearly the more rhythmic of the two."""
    drums = [i for i in insts if i.get("stem") == "drums" and i.get("hit_list")]
    sketch = (track.get("_notes") or {}).get("drums") or []
    out = {}

    def sketch_hits(inst):
        v = SKETCH_VOICE.get(inst.get("role") or "")
        return [{"t": n["start"], "end": n["end"], "db": 40 * math.log10(max(n.get("vel", 90), 1) / 127)}
                for n in sketch if v and n.get("voice") == v]

    au = stem_audio("drums") if stem_audio is not None and drums else None
    samples = {i["id"]: sample_audio(i) for i in drums} if au and sample_audio is not None else {}
    samples = {k: v for k, v in samples.items() if v is not None and len(v[0]) >= 256}
    if not au or not samples:
        for i in drums:
            sk = sketch_hits(i) if i.get("role") in ("kick", "snare-clap") else []
            if len(sk) >= 8:
                a = on_grid_score(np.array([h["t"] for h in sk]), grid, spans)[0]
                b = on_grid_score(np.array([h["t"] for h in i["hit_list"]]), grid, spans)[0]
                if a >= 0.6 * len(sk) and a > 1.2 * max(b, 0) + 8:
                    out[i["id"]] = {"hits": sk, "by": "band onsets"}
        return out

    E = band_env(au[0], au[1])
    n = E.shape[1]
    tpl = template_hits(au[0], au[1], {k: template_of(*v) for k, v in samples.items()},
                        {i["id"]: [h["t"] for h in i["hit_list"]] for i in drums}, grid, spans)
    base = np.zeros_like(E)
    order = sorted(drums, key=lambda i: ({"kick": 0, "snare-clap": 1}.get(i.get("role"), 2), -len(i["hit_list"])))
    taken: list[float] = []                       # hits already given to an earlier drum (kick, snare)
    for i in order:
        if i["id"] not in samples:
            continue
        sm, sr = samples[i["id"]]
        es = band_env(np.concatenate([sm, np.zeros(T_FFT, np.float32)]), sr)[:, :int(0.6 * T_SR / E_HOP)]
        w = es.sum(axis=1)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(E)) / len(E)
        cands = {"lab": i["hit_list"]}
        t = tpl.get(i["id"])
        if t and t["lab_hits"] >= 4 and t["recall"] >= 0.5 and (t.get("on_grid_net") or 0) >= 0.5 \
                and len(t["hits"]) <= 2.5 * t["lab_hits"] + 8:
            cands["templates"] = t["hits"]
        sk = sketch_hits(i)
        if len(sk) >= 8:
            if i.get("role") not in ("kick", "snare-clap") and taken:
                tk = np.array(sorted(taken))      # a hat on top of a snare is the snare's own top end
                j = np.clip(np.searchsorted(tk, [h["t"] for h in sk]), 1, len(tk) - 1)
                d = np.minimum(np.abs(tk[j] - [h["t"] for h in sk]), np.abs(tk[j - 1] - [h["t"] for h in sk]))
                rest = [h for h, dd in zip(sk, d) if dd > 0.045]
                if len(rest) >= 8:
                    cands["band onsets, kick/snare hits left out"] = rest
            cands["band onsets"] = sk
        scored = {}
        for name, hits in cands.items():
            pr = replay(hits, es, n)
            sc, sh = replay_r(E, base, pr, w)
            scored[name] = (sc, sh, pr)
        by = max(scored, key=lambda k: scored[k][0] + (0.01 if k == "lab" else 0.0))
        sc, sh, pr = scored[by]
        base = base + np.roll(pr, int(round(sh / 1000 * T_SR / E_HOP)), axis=1)
        out[i["id"]] = {"hits": cands[by], "by": by, "replay_r": r(sc, 3),
                        "readings": {k: {"hits": len(cands[k]), "replay_r": r(v[0], 3)} for k, v in scored.items()}}
        if by == "templates":
            out[i["id"]].update(lab_hits_found_again=t["recall"], on_grid_net=t.get("on_grid_net"))
        if i.get("role") in ("kick", "snare-clap"):
            taken += [h["t"] + sh / 1000 for h in cands[by]]
        if DEBUG:
            print("   pick", i["id"], by, out[i["id"]]["readings"], "tpl", {k: v for k, v in (t or {}).items() if k != "hits"})
    return out


def build(track: dict, lab: dict, stem_audio=None, sample_audio=None) -> dict:
    """{instrument id: pattern} for every lab instrument with hits. Nothing is written. `stem_audio`:
    callable (stem name) -> (mono array, sample rate) or None; `sample_audio`: callable (lab
    instrument) -> (mono array, sample rate) or None. Without them only the lab's numbers are used."""
    bars = track.get("bars") or []
    insts = (lab or {}).get("instruments") or []
    if not bars or not insts or track.get("kind") == "sfx" or not (track.get("rhythm") or {}).get("bpm"):
        return {}
    grid = Grid(bars)
    le = (lab.get("low_end") or [])
    le = le.get("sections", []) if isinstance(le, dict) else le
    low_end = {row["id"]: row for row in le if isinstance(row, dict) and row.get("id")}
    used, out = set(), {}
    spans = [(s["start"], s["end"]) for s in track.get("sections") or []]
    try:
        picked = pick_drum_hits(insts, track, grid, spans, stem_audio, sample_audio)
    except Exception as e:  # the lab's own hit lists still stand
        picked = {}
        if DEBUG:
            raise
    for inst in insts:
        key = None
        pk = picked.get(inst.get("id"))
        if pk:
            inst = {**inst, "hit_list": pk["hits"]}
        if kind_of(inst) == "drum":
            key = DRUM_GM.get(inst.get("role") or "")
            if inst.get("role") == "pitched kick tail":
                key = 35                              # GM "acoustic bass drum": the kick's second, lower layer
            if key is None or key in used:
                key = next((k for k in PERC_SPARE if k not in used), 37)
            used.add(key)
        try:
            out[inst["id"]] = instrument_pattern(inst, track, grid, low_end, stem_audio, key)
            out[inst["id"]]["hits_by"] = pk["by"] if pk else "lab"
            if pk:
                out[inst["id"]].update({k: v for k, v in pk.items() if k not in ("hits", "by")})
        except Exception as e:  # one odd instrument never loses the rest
            out[inst["id"]] = {"role": inst.get("role"), "label": inst.get("label"), "name": part_name(inst), "kind": kind_of(inst),
                               "error": f"{type(e).__name__}: {e}", "sections": {}, "realised_notes": []}
    names = Counter()
    for p in out.values():                            # two screeches -> "Screech", "Screech 2"
        names[p["name"]] += 1
        if names[p["name"]] > 1:
            p["name"] = f"{p['name']} {names[p['name']]}"
    return out


def drum_notes(patterns: dict) -> list[dict]:
    """One GM drum part from every drum pattern (the kick's tail in the bass stem is left out: it
    is the same hit as the kick, a second layer of it)."""
    out = []
    for p in (patterns or {}).values():
        if p.get("kind") == "drum" and p.get("role") != "pitched kick tail":
            out += [{**n, "voice": p.get("role")} for n in p.get("realised_notes") or []]
    return sorted(out, key=lambda n: (n["start"], n["pitch"]))


def bass_notes(patterns: dict) -> list[dict]:
    """One bass part: every pitched instrument the lab cut from the bass stem."""
    out = []
    for p in (patterns or {}).values():
        if p.get("kind") == "pitched" and p.get("stem") == "bass":
            out += list(p.get("realised_notes") or [])
    return sorted(out, key=lambda n: (n["start"], n["pitch"]))


def summary(patterns: dict) -> list[dict]:
    """One row per instrument, for a report or a log line."""
    rows = []
    for k, p in (patterns or {}).items():
        rows.append({"id": k, "name": p.get("name"), "kind": p.get("kind"), "hits": p.get("hits"),
                     "notes": len(p.get("realised_notes") or []), "grid_error_ms": p.get("grid_error_ms"),
                     "hits_by": p.get("hits_by"), "offset_ms": p.get("offset_ms"), "loop_bars": p.get("loop_bars"), "strength": p.get("strength"),
                     "steps_per_beat": p.get("steps_per_beat"),
                     "loop_sections": sum(1 for s in (p.get("sections") or {}).values() if s.get("mode") == "loop"),
                     "sections": len(p.get("sections") or {}), "pumped": bool(p.get("ducks"))})
    return rows


def _signature(track: dict, lab: dict) -> str:
    import hashlib
    h = hashlib.sha256()
    key = (track.get("harmony") or {}).get("key") or {}
    h.update(repr((VERSION, lab.get("version"), [(i.get("id"), i.get("role"), len(i.get("hit_list") or []),
                                                  (i.get("hit_list") or [{}])[0].get("t")) for i in lab.get("instruments") or []],
                   [(b["t0"], b["t1"], b.get("beats")) for b in track.get("bars") or []],
                   [(s.get("id"), s.get("bar0"), s.get("bar1")) for s in track.get("sections") or []],
                   key.get("tonic_pc"), key.get("mode"), bool(key.get("confidence")))).encode())
    return h.hexdigest()[:16]


def attach(track: dict, out: Path) -> None:
    """Pipeline hook: build (or reuse work/patterns.json) and set track["patterns"]. Never raises."""
    try:
        work = Path(out) / "work"
        lab = read_json(work / "instruments.json")
        if not lab or not lab.get("instruments"):
            track["patterns"] = {}
            return
        sig = _signature(track, lab)
        cache = read_json(work / "patterns.json")
        if cache and cache.get("signature") == sig:
            track["patterns"] = cache["patterns"]
            return

        def stem_audio(name):
            from .util import decode
            p = work / "stems" / f"{name}.wav"
            return (decode(p, 22050, mono=True), 22050) if p.exists() else None

        def sample_audio(inst):
            from .util import decode
            rel = ((inst.get("sample") or {}).get("sample"))
            p = Path(out) / rel if rel else None
            return (decode(p, T_SR, mono=True), T_SR) if p and p.exists() else None

        pats = build(track, lab, stem_audio, sample_audio)
        write_json(work / "patterns.json", {"version": VERSION, "signature": sig, "summary": summary(pats), "patterns": pats},
                   compact=True)
        track["patterns"] = pats
    except Exception as e:  # a pattern layer never breaks a breakdown: the sketch MIDI still works
        track["patterns"] = {}
        track.setdefault("analysis", {})["patterns_error"] = f"{type(e).__name__}: {e}"
