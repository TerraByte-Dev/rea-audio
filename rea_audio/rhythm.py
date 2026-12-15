"""The time grid: beats, downbeats, bars, a per-bar tempo map, meter, pickup, swing, groove.

Readers: Beat This! (primary, measured beat times) and SheetSage2's beat.lab (second reader).
BPM is never taken from one autocorrelation peak (rea-video's frame-quantised BPM is off by up to
2.4%); it comes from regressing tracked beat times, bar by bar.

Half/double time is a real ambiguity, not an error: on Crazy Rainbow Beat This! hears ~95 BPM and
SheetSage2 ~190. We keep Beat This! and record the other reading as an alternative.

FREE TIME (free_time, below): music the router found no steady pulse in (rubato, a cappella, chant,
a loose field recording). There is no grid to measure, so none is written: bpm and meter are null,
beats and downbeats are empty, and `bars` holds 2-second WINDOWS that only exist so the per-bar
machinery (levels, chroma, sections) has something to step along.

HONEST TEMPO (tempo_curve): the drift figure and the speeds-up / slows-down words come from the
tracked beats THEMSELVES (each beat's local tempo from a straight line through its 17 neighbours),
before any grid is fitted. A grid is a repair for the DAW; it must never be the evidence that the
playing was steady (fiddle-stepp went 112 -> 132 BPM and was reported "drift 0.0%" off its own
constant grid). When the tempo moves one way by more than 5%, the bars follow the smoothed beats, so
the MIDI tempo map follows the player.

FEEL (swing_and_groove): measured against a refined grid (the same local fits, shifted onto the onset
detector's own timing), never against the tracker's 20 ms frames: the tracker-vs-onset offset alone
read as "light swing 57%, hits 22.7 ms off" on two click-track songs.

SILENCE (audible_span): leading / trailing stretches where no sample rises over -60 dBFS are not
music. finalize trims them before tempo, bars and sections, and reports them as one line.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .util import r


SILENCE_DB = -60.0    # a 50 ms frame whose PEAK sample stays under this is silent (fade tails and reverb stay in)
SILENCE_MIN_S = 1.0   # leading / trailing silence shorter than this is a normal start or end, not trimmed
DIGITAL_DB = -90.0    # silence whose peak stays under this is digital (an edit / padding), not a quiet room


def mmss(t: float) -> str:
    m, s = divmod(int(round(float(t))), 60)
    return f"{m}:{s:02d}"


def audible_span(y: np.ndarray, sr: int, floor_db: float = SILENCE_DB, min_s: float = SILENCE_MIN_S) -> dict:
    """Where the sound is. Leading and trailing stretches of min_s or more in which no sample rises over
    floor_db dBFS (50 ms frames, peak) are silence: an upload's padding (fiddle-stepp: 31 s appended) or a
    restorer's digital lead-in (old-bessie: 4 s). Returns
      {start, end, file_s, audible_s, lead_silence_s, tail_silence_s, lead_kind, tail_kind, trimmed, line}
    start / end bound the audible part (0 / file_s when there is nothing to trim); *_kind is "digital
    silence" (peak under DIGITAL_DB) or "near silence (under -60 dBFS)"; line is the one sentence for a
    reader: "audio 0:00-1:49, then 31 s of silence"."""
    y = np.asarray(y, dtype=np.float64)
    if y.ndim == 2:
        y = np.abs(y).max(axis=1) if y.shape[1] <= 8 else np.abs(y).max(axis=0)   # peak of any channel
    dur = len(y) / sr if sr else 0.0
    hop = max(1, int(0.05 * sr))
    n = len(y) // hop
    base = {"start": 0.0, "end": r(dur, 3), "file_s": r(dur, 3), "audible_s": r(dur, 3), "lead_silence_s": 0.0,
            "tail_silence_s": 0.0, "lead_kind": None, "tail_kind": None, "trimmed": False,
            "floor_db": floor_db, "line": f"audio {mmss(0)}-{mmss(dur)}"}
    if n < 2:
        return base
    pk = np.abs(y[:n * hop]).reshape(n, hop).max(axis=1)
    db = 20 * np.log10(np.maximum(pk, 1e-12))
    on = np.flatnonzero(db > floor_db)
    if not len(on):
        return {**base, "audible_s": 0.0, "line": f"no sound over {floor_db:.0f} dBFS anywhere ({dur:.0f} s of silence)"}
    a, b = on[0] * hop / sr, min(dur, (on[-1] + 1) * hop / sr)
    lead = a if a >= min_s else 0.0
    tail = dur - b if dur - b >= min_s else 0.0

    def kind(seg: np.ndarray) -> str:
        # digital when most of it is (a fade's last whisper at the edge does not make padding a room)
        m = len(seg) // hop
        if m < 1:
            return f"near silence (under {floor_db:.0f} dBFS)"
        fdb = 20 * np.log10(np.maximum(np.abs(seg[:m * hop]).reshape(m, hop).max(axis=1), 1e-12))
        return "digital silence" if float(np.mean(fdb < DIGITAL_DB)) >= 0.8 else f"near silence (under {floor_db:.0f} dBFS)"

    start, end = (a if lead else 0.0), (b if tail else dur)
    lk = kind(y[:int(a * sr)]) if lead else None
    tk = kind(y[int(b * sr):]) if tail else None
    short = lambda k: "silence" if k == "digital silence" else "near silence"
    line = (f"{lead:.0f} s of {short(lk)}, then " if lead else "") + f"audio {mmss(start)}-{mmss(end)}" + \
        (f", then {tail:.0f} s of {short(tk)}" if tail else "")
    return {"start": r(start, 3), "end": r(end, 3), "file_s": r(dur, 3), "audible_s": r(end - start, 3),
            "lead_silence_s": r(lead, 2), "tail_silence_s": r(tail, 2), "lead_kind": lk, "tail_kind": tk,
            "trimmed": bool(lead or tail), "floor_db": floor_db, "line": line}


def read_lab_times(path: Path) -> list[float]:
    if not path.exists():
        return []
    return [float(l.split()[0]) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def regularize(times: np.ndarray, period: float, tol: float = 0.22) -> tuple[np.ndarray, int]:
    """Hold a tracker to one metrical level. Beat trackers switch levels inside a song (Crazy Rainbow:
    Beat This! tracks the intro at 2 beats per 1.26 s bar and the verses at 4 beats per 2.52 s).
    Gaps that are k x period get k-1 evenly spaced points; points closer than period/2 are dropped.
    Returns (times, number of points added or removed)."""
    t = np.sort(np.asarray(times, dtype=float))
    if len(t) < 3 or period <= 0:
        return t, 0
    out = [t[0]]
    changed = 0
    for x in t[1:]:
        gap = x - out[-1]
        if gap < (1 - tol) * period * 0.6:
            changed += 1
            continue
        k = int(round(gap / period))
        if k >= 2 and abs(gap / k - period) < tol * period:
            out += list(out[-1] + np.arange(1, k) * gap / k)
            changed += k - 1
        out.append(x)
    return np.array(out), changed


def bars_from(beats: np.ndarray, downbeats: np.ndarray, duration: float) -> tuple[list[dict], int]:
    """Bars [t0, t1) between downbeats; the last bar is closed with the median bar length. Returns
    (bars, pickup_beats)."""
    db = np.asarray(downbeats, dtype=float)
    if len(db) < 2:   # no downbeats: group beats in fours
        db = beats[::4]
    med = float(np.median(np.diff(db))) if len(db) > 1 else 2.0
    edges = list(db) + [min(duration, db[-1] + med)]
    bars = []
    for i, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
        if b - a < 0.25 * med:
            continue
        nb = int(np.sum((beats >= a - 0.02) & (beats < b - 0.02)))
        bars.append({"n": len(bars) + 1, "t0": r(a), "t1": r(b), "beats": nb})
    pickup = int(np.sum(beats < db[0] - 0.02))
    return bars, pickup


def fit_grid(downbeats: np.ndarray, bpm: float, bpb: int, tol: float = 0.035) -> dict | None:
    """One tempo + one phase for the whole song, refined by least squares on the downbeats it
    explains. Returns {bar_len, phase, share, max_ms} or None. A click-track song (most pop, all
    electronic music) fits with >= 85% of tracked downbeats within 35 ms; the bars then come from
    this grid instead of from the tracker, whose bar-to-bar noise would make a DAW grid wobble."""
    if len(downbeats) < 8 or not bpm:
        return None
    d = np.asarray(downbeats, dtype=float)
    # search tempos within +-1% (a 0.1% BPM error drifts 0.3 s over 5 minutes, enough to defeat a
    # single phase lock), keep the tempo + phase that put the most downbeats within tolerance
    best = None
    for b in np.linspace(bpm * 0.99, bpm * 1.01, 161):
        Bc = bpb * 60.0 / b
        ang = 2 * np.pi * (d % Bc) / Bc
        ph = (np.angle(np.mean(np.exp(1j * ang))) % (2 * np.pi)) / (2 * np.pi) * Bc
        res = np.abs(d - (ph + np.round((d - ph) / Bc) * Bc))
        sc = float(np.mean(res < tol))
        if best is None or sc > best[0]:
            best = (sc, Bc, ph)
    _, B, phase = best
    for _ in range(3):
        j = np.round((d - phase) / B)
        res = d - (phase + j * B)
        ok = np.abs(res) < 2 * tol
        if ok.sum() < 8:
            return None
        B, phase = np.polyfit(j[ok], d[ok], 1)
    j = np.round((d - phase) / B)
    res = np.abs(d - (phase + j * B))
    share = float(np.mean(res < tol))
    return {"bar_len": float(B), "phase": float(phase), "share": share,
            "median_ms": float(np.median(res) * 1000), "bpm": float(60.0 * bpb / B)}


def grid_bars(fit: dict, beats: np.ndarray, duration: float, bpb: int) -> list[dict]:
    B, ph = fit["bar_len"], fit["phase"]
    # the first WHOLE bar inside the audio is bar 1; anything before it is a pickup (the MIDI clock
    # turns it into lead-in bars with an audio offset, never a clipped bar)
    j = int(np.ceil(-ph / B - 1e-9))
    # A least-squares downbeat can precede a tracked opening transient by a few ms.
    # Keep bar one in that case, without shifting any subsequent grid points.
    if beats is not None and len(beats) and beats[0] <= 0.02 and -0.02 <= ph + (j - 1) * B < 0:
        j -= 1
    bars = []
    while ph + j * B < duration - 0.25 * B:
        a = ph + j * B
        bars.append({"n": len(bars) + 1, "t0": r(max(0., a), 6), "t1": r(min(a + B, duration), 6), "beats": bpb})
        j += 1
    return bars


def piecewise_grid(bars: list[dict], bpb: int, tol: float = 0.035, min_bars: int = 8) -> tuple[list[dict], int]:
    """When one tempo does not fit the whole file (a video with a story interlude, a beatless
    breakdown, a tracker that misreads one passage at 4/3 speed):
    1. find steady stretches: runs of bars whose downbeats sit on a straight line within `tol`;
    2. the dominant tempo is the duration-weighted median of the stretches' bar lengths;
    3. keep stretches at that tempo (within 0.5%) or long enough to be a real tempo change (a quarter
       of the song); short off-tempo stretches are tracker misreads and are dropped;
    4. fill every gap and both edges with evenly spaced bars at the neighbouring kept tempo.
    Notes are placed by seconds, so a filled gap never misplaces a note; there the bar lines are the
    surrounding tempo's, not something the tracker heard. Returns (bars, number of kept stretches)."""
    t = [b["t0"] for b in bars] + [bars[-1]["t1"]]
    n = len(bars)
    found, i = [], 0
    while i < n:
        j, best = i + 1, None
        while j <= n:
            k = np.arange(i, j + 1)
            y = np.array(t[i:j + 1])
            if len(k) >= 3:
                sl, ic = np.polyfit(k, y, 1)
                if np.max(np.abs(y - (ic + sl * k))) > tol:
                    break
                best = (j, sl, ic)
            j += 1
        if best and best[0] - i >= min_bars:
            end, sl, ic = best
            found.append({"i": i, "end": end, "L": float(sl), "t0": float(ic + sl * i), "t1": float(ic + sl * end)})
            i = end
        else:
            i += 1
    if not found:
        return bars, 0
    w = np.array([f["end"] - f["i"] for f in found], float)
    Ls = np.array([f["L"] for f in found])
    order = np.argsort(Ls)
    cum = np.cumsum(w[order])
    Lstar = float(Ls[order][np.searchsorted(cum, cum[-1] / 2)])
    kept = [f for f in found if abs(f["L"] - Lstar) / Lstar < 0.005 or (f["end"] - f["i"]) >= 0.25 * n]

    def even(a: float, b: float, L: float) -> list[dict]:
        k = max(1, int(round((b - a) / L)))
        st = (b - a) / k
        return [{"t0": r(a + st * q, 6), "t1": r(a + st * (q + 1), 6), "beats": bpb} for q in range(k)]

    out = even(t[0], kept[0]["t0"], kept[0]["L"]) if kept[0]["t0"] - t[0] > 0.25 * kept[0]["L"] else []
    for q, f in enumerate(kept):
        nb = f["end"] - f["i"]
        out += [{"t0": r(f["t0"] + f["L"] * m, 6), "t1": r(f["t0"] + f["L"] * (m + 1), 6), "beats": bpb} for m in range(nb)]
        if q + 1 < len(kept):
            g = kept[q + 1]
            if g["t0"] - f["t1"] > 0.25 * f["L"]:
                same = abs(g["L"] - f["L"]) / f["L"] < 0.005
                out += even(f["t1"], g["t0"], f["L"] if same else (f["L"] + g["L"]) / 2)
    if t[-1] - kept[-1]["t1"] > 0.25 * kept[-1]["L"]:
        out += even(kept[-1]["t1"], t[-1], kept[-1]["L"])
    for m, b in enumerate(out):
        b["n"] = m + 1
        if m + 1 < len(out):
            b["t1"] = out[m + 1]["t0"]
    if out:
        out[0]["t0"] = r(max(0.0, out[0]["t0"]), 6)
    return out, len(kept)


def tempo_map(bars: list[dict], beats_per_bar: int, beats: np.ndarray | None = None) -> list[dict]:
    """One tempo per bar. With `beats` (bars taken from the tracker's own downbeats) a bar's tempo is the median
    of its beat-to-beat intervals (the next downbeat included), never its length over the meter: a bar the
    tracker heard with 3 or 5 beats is a crooked bar, not a slower or faster one. Without beats (a fitted,
    filled or smoothed grid, whose bars hold beats_per_bar evenly spaced beats) it is the bar length."""
    out = []
    bt = np.asarray(beats, dtype=float) if beats is not None else None
    for i, b in enumerate(bars):
        d = b["t1"] - b["t0"]
        nb = b["beats"] if b["beats"] in (beats_per_bar, beats_per_bar - 1, beats_per_bar + 1) else beats_per_bar
        bpm = r(60 * nb / d, 2) if d > 0 else None
        if bt is not None and len(bt) > 2:
            inb = bt[(bt >= b["t0"] - 0.02) & (bt <= b["t1"] + 0.02)]
            if len(inb) >= 3:
                bpm = r(60 / float(np.median(np.diff(inb))), 2)
        # a shorter last bar is cut by the end of the audio, not played faster: it keeps the bar before's tempo
        if i == len(bars) - 1 and i > 0 and out[-1]["bpm"] and d < 0.98 * (bars[i - 1]["t1"] - bars[i - 1]["t0"]):
            bpm = out[-1]["bpm"]
        out.append({"bar": b["n"], "t": b["t0"], "bpm": bpm})
    return out


MAP_DEV = 0.10         # a bar whose tempo is this far off the smoothed tempo curve is reported by map_check


def map_check(tm: list[dict], bars: list[dict], curve: dict, dev: float = MAP_DEV) -> dict:
    """The per-bar tempo map against the tempo the beats themselves show (tempo_curve's 4-s points, level
    episodes left out, interpolated at each bar's middle). The first and last bar are not checked (a pickup or
    the last chord). {max_dev_pct, bars_off: [{bar, bpm, curve_bpm}], ok, against}: ok False means the map
    says the music speeds up or slows down somewhere the beats say it did not."""
    eps = curve.get("level_episodes") or []
    pts = [p for p in curve.get("points") or [] if not any(e["start"] <= p[0] < e["end"] for e in eps)]
    out = {"max_dev_pct": None, "bars_off": [], "ok": True,
           "against": "the tempo curve of the tracked beats (4-s medians, tracker level episodes left out)"}
    if len(pts) < 2 or len(tm) < 3:
        return out
    px, pv = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    worst = 0.0
    for x, b in list(zip(tm, bars))[1:-1]:
        if not x.get("bpm"):
            continue
        c = float(np.interp(0.5 * (b["t0"] + b["t1"]), px, pv))
        d = x["bpm"] / c - 1
        worst = max(worst, abs(d))
        if abs(d) > dev:
            out["bars_off"].append({"bar": b["n"], "bpm": x["bpm"], "curve_bpm": r(c, 1)})
    out.update(max_dev_pct=r(100 * worst, 1), ok=not out["bars_off"], bars_off=out["bars_off"][:40])
    return out


def regress_bpm(beats: np.ndarray) -> float:
    """BPM from tracked beat times: a line fitted through each steady run of beats (every gap
    within 6% of the median), averaged by run length. Gaps across dropouts and level switches are
    never counted, which a single whole-song fit gets wrong (it read Dragonborn as 156.7, not 150)."""
    if len(beats) < 3:
        return 120.0
    ibi = np.diff(beats)
    med = float(np.median(ibi))
    ok = np.abs(ibi - med) < 0.06 * med
    runs, cur = [], []
    for i, good in enumerate(ok):
        if good:
            cur.append(i)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    runs = [r_ for r_ in runs if len(r_) >= 8]
    if not runs:
        return float(60 / med)
    num = den = 0.0
    for r_ in runs:
        t = beats[r_[0]: r_[-1] + 2]
        slope = np.polyfit(np.arange(len(t)), t, 1)[0]
        num += len(r_) * slope
        den += len(r_)
    return float(60 / (num / den))


REFINE_HALF = 8        # a beat's local fit uses itself and 8 neighbours on each side (17 beats)
TREND_MIN = 0.05       # a one-way tempo change this large (start vs end) is reported in words and followed by the bars
TREND_RHO = 0.7        # ... when the local tempo rises (or falls) this consistently (rank correlation with time)
STEADY_RANGE = 0.02    # p10-p90 range of the smoothed tempo under 2% of its median = steady
SLIGHT_RANGE = 0.05
JUMP = 0.08            # local tempo moving more than this between two 4-s points = the tracker changed level
LEVEL_TOL = 0.06       # a short stretch more than this off the main level, next to a level episode, is part of it
LEVEL_RATIOS = (2.0, 0.5, 4 / 3, 0.75, 1.5, 2 / 3, 3.0, 1 / 3)   # metrical levels a tracker jumps between


def refine_beats(beats: np.ndarray, half: int = REFINE_HALF) -> tuple[np.ndarray, np.ndarray]:
    """(times, periods): every beat replaced by a straight-line fit (beat index -> time) through its 2*half+1
    neighbours, with points 3 MADs off the line dropped and the line refitted. The fit undoes the tracker's
    frame quantisation (Beat This! reports beats on a 20 ms grid) and gives each beat its local period.
    Near either end a full window cannot be centred, and a line extrapolated to the edge misplaces the first
    beats of a tune that speeds up (fiddle-stepp: bar 1 at 0.68 s against a tracked first beat at 0.58 s), so an
    edge beat's TIME comes from the largest window centred on it (itself alone for the first and last beat);
    its period still comes from the full window."""
    b = np.asarray(beats, dtype=float)
    n = len(b)
    if n < 4:
        p = float(np.median(np.diff(b))) if n > 1 else float("nan")
        return b.copy(), np.full(n, p)
    w = min(n, 2 * half + 1)

    def line(lo: int, hi: int, i: int) -> tuple[float, float]:
        k = np.arange(lo, hi)
        y = b[lo:hi]
        sl, ic = np.polyfit(k, y, 1)
        res = y - (ic + sl * k)
        ok = np.abs(res) <= max(3 * 1.4826 * float(np.median(np.abs(res))), 0.012)
        if 4 <= ok.sum() < len(ok):
            sl, ic = np.polyfit(k[ok], y[ok], 1)
        return ic + sl * i, sl

    t, per = np.empty(n), np.empty(n)
    for i in range(n):
        lo = min(max(0, i - half), n - w)
        t[i], per[i] = line(lo, lo + w, i)
        h = min(half, i, n - 1 - i)
        if i - lo != half or lo + w - 1 - i != half:   # an edge beat: its time from a centred window
            t[i] = line(i - h, i + h + 1, i)[0] if h >= 2 else b[i]
    return t, per


def _rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return 0.0
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    c = np.corrcoef(rx, ry)[0, 1]
    return float(c) if np.isfinite(c) else 0.0


def tempo_curve(beats: np.ndarray, half: int = REFINE_HALF) -> dict:
    """The tempo as the player played it, from tracked beats (level switches already repaired by
    regularize, no grid fitted). Each beat's local BPM comes from refine_beats; the figures are
      start_bpm / end_bpm   median local BPM over the first / last tenth of the beats (8 at least)
      range_pct             (p90 - p10) / median of the local BPM, in percent: how far the tempo moves
      rho                   rank correlation of local BPM with time (+1 = only ever speeds up)
      trend                 "speeds up" / "slows down" when |end/start - 1| >= TREND_MIN and |rho| >= TREND_RHO
                            in the same direction; else None
      points                [[t, bpm], ...] every ~4 s (median local BPM in the window), for a curve
      words                 "speeds up from ~112 to ~132 BPM over 1:48" (only with a trend)"""
    sm, per = refine_beats(beats, half)
    ok = np.isfinite(per) & (per > 0)
    if ok.sum() < 8:
        return {"start_bpm": None, "end_bpm": None, "range_pct": None, "rho": None, "trend": None, "points": [],
                "words": None, "beats": int(len(beats)), "level_episodes": [], "basis": "too few tracked beats"}
    t_all, bpm_all = sm[ok], 60.0 / per[ok]
    # 4-second points, then LEVEL EPISODES: where the local tempo jumps by more than JUMP between two points
    # the tracker has moved to another metrical level (x2, x4/3: thumper-triangle 80 -> 160, dragonborn
    # 150 -> 200), which a player's tempo never does in 4 s. Stretches away from the main level are left
    # out of every figure below and listed, so a click-track song is not called "variable"
    pts, edges = [], []
    for a in np.arange(t_all[0], t_all[-1], 4.0):
        m = (t_all >= a) & (t_all < a + 4.0)
        if m.sum() >= 2:
            pts.append([float(np.mean(t_all[m])), float(np.median(bpm_all[m]))])
            edges.append((a, a + 4.0))
    keep = np.ones(len(t_all), bool)
    episodes = []
    if len(pts) >= 3:
        v = np.array([p[1] for p in pts])
        cut = np.flatnonzero(np.abs(np.diff(np.log(v))) > np.log(1 + JUMP)) + 1
        segs = np.split(np.arange(len(v)), cut)
        main = max(segs, key=len)
        ref = float(np.median(v[main]))
        lr = [float(np.log(np.median(v[sg]) / ref)) for sg in segs]
        # a level episode sits at a metrical ratio of the main level; a short stretch (2 points or fewer)
        # next to one, on the same side of the main level, is the window that straddles the switch
        out = [any(abs(x - np.log(q)) < np.log(1.07) for q in LEVEL_RATIOS) for x in lr]
        changed = True
        while changed:
            changed = False
            for i, sg in enumerate(segs):
                if out[i] or len(sg) > 2 or abs(lr[i]) <= np.log(1 + LEVEL_TOL):
                    continue
                if any(0 <= j < len(segs) and out[j] and np.sign(lr[j]) == np.sign(lr[i]) for j in (i - 1, i + 1)):
                    out[i] = changed = True
        for i, sg in enumerate(segs):
            if out[i]:
                a, b = edges[sg[0]][0], edges[sg[-1]][1]
                keep &= ~((t_all >= a) & (t_all < b))
                episodes.append({"start": r(a, 2), "end": r(b, 2), "bpm": r(float(np.median(v[sg])), 1),
                                 "ratio": r(float(np.exp(lr[i])), 2)})
        if keep.sum() < 8:
            keep[:], episodes = True, []
    t, bpm = t_all[keep], bpm_all[keep]
    k = max(8, len(bpm) // 10)
    start, end = float(np.median(bpm[:k])), float(np.median(bpm[-k:]))
    lo, hi = np.percentile(bpm, [10, 90])
    med = float(np.median(bpm))
    rho = _rank_corr(t, bpm)
    change = end / start - 1
    trend = None
    if abs(change) >= TREND_MIN and abs(rho) >= TREND_RHO and np.sign(rho) == np.sign(change):
        trend = "speeds up" if change > 0 else "slows down"
    words = settle = None
    if trend:
        # where most of the change is done: the first 4-s point after which 95% of the points stay within
        # 2.5% of the end tempo (one tracker blip does not undo it)
        kp = [p for p, e in zip(pts, edges) if not any(x["start"] <= e[0] < x["end"] for x in episodes)] or pts
        settle = next((p[0] for i, p in enumerate(kp)
                       if np.mean([abs(q[1] / end - 1) <= 0.025 for q in kp[i:]]) >= 0.95), None)
        if settle is not None and settle - t[0] < 0.4 * (t[-1] - t[0]):
            words = (f"{trend} from ~{start:.0f} to ~{end:.0f} BPM, most of it in the first {mmss(settle)}, "
                     f"then holds within 2.5%")
        else:
            settle = None
            words = f"{trend} from ~{start:.0f} to ~{end:.0f} BPM over {mmss(t[-1] - t[0])}"
    return {"start_bpm": r(start, 1), "end_bpm": r(end, 1), "change_pct": r(100 * change, 1),
            "range_pct": r(100 * (hi - lo) / med, 1), "rho": r(rho, 2), "trend": trend, "settles_at": r(settle, 1) if settle else None,
            "points": [[r(a, 2), r(b, 1)] for a, b in pts], "words": words, "beats": int(len(beats)),
            "level_episodes": episodes,
            "basis": f"local tempo of each tracked beat (straight line through {2 * half + 1} beats), before any grid is fitted"
                     + ("; stretches where the tracker followed another metrical level are left out" if episodes else "")}


REPAIR_TOL = 0.12      # a beat-to-beat interval this far off its neighbours' median is not a beat of the main level
REPAIR_FIT = 0.08      # a short run of such intervals is respaced only when its span is this close to a whole number of beats
REPAIR_RUN = 4         # ... and holds at most this many intervals (an extra or missed beat, not a passage)


def _good_period(ibi: np.ndarray, bad: np.ndarray, lo: int, hi: int, reach: int = 8) -> float | None:
    """Median of the good intervals within `reach` intervals before index lo and after index hi."""
    idx = [i for i in range(max(0, lo - reach), lo) if not bad[i]] + \
          [i for i in range(hi + 1, min(len(ibi), hi + 1 + reach)) if not bad[i]]
    return float(np.median(ibi[idx])) if len(idx) >= 3 else None


def repair_beats(beats: np.ndarray, episodes: list[dict] | None = None) -> tuple[np.ndarray, list[dict]]:
    """Beats the per-bar tempo can be built from. The tempo of a bar is its beat-to-beat intervals, so a
    beat the tracker missed or added there would read as a slowdown or a rush that nobody played:
      extra / missed beat  a run of at most REPAIR_RUN intervals that are each more than REPAIR_TOL off the
                           median of the intervals around them, whose span is within REPAIR_FIT of a whole number
                           of those intervals (fiddle-jarrell 2:58.7: 0.22 + 0.24 s = one 0.46 s beat, read as a
                           7% speed-up over four bars), is respaced evenly with that number of beats;
      level episode        a stretch tempo_curve found the tracker counting at another metrical level
                           (fiddle-stepp 0:20.7-0:28.7, counted at 0.8x and 0.74x: 1.24 s holes in a 0.49 s
                           pulse, read as a dip to 98.7 BPM) is respaced evenly between the last and first beat
                           that fit the neighbouring tempo, with the count that tempo gives. Those bar lines
                           are the neighbouring tempo carried across, not something the tracker heard.
    Returns (beats, repairs: [{start, end, beats_before, beats_after, why}])."""
    b = np.asarray(beats, dtype=float)
    if len(b) < 12:
        return b, []
    repairs: list[dict] = []

    def flags(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ibi = np.diff(x)
        ref = np.array([np.median(ibi[max(0, i - 8):i + 9]) for i in range(len(ibi))])
        return ibi, np.abs(ibi / ref - 1) > REPAIR_TOL

    def respace(x: np.ndarray, i0: int, i1: int, k: int, why: str) -> np.ndarray:
        a, z = float(x[i0]), float(x[i1])
        repairs.append({"start": r(a, 2), "end": r(z, 2), "beats_before": int(i1 - i0), "beats_after": int(k), "why": why})
        return np.r_[x[:i0 + 1], a + (z - a) * np.arange(1, k) / k, x[i1:]]

    # level episodes first: they are long, and the short-run test cannot see a whole stretch counted at 0.75x.
    # Touching episodes are one stretch (fiddle-stepp: 0.8x then 0.74x), respaced as one
    spans: list[list] = []
    for ep in sorted(episodes or [], key=lambda e: e["start"]):
        if spans and ep["start"] <= spans[-1][1] + 0.01:
            spans[-1][1] = max(spans[-1][1], ep["end"])
            spans[-1][2].append(str(ep.get("ratio", "?")))
        else:
            spans.append([ep["start"], ep["end"], [str(ep.get("ratio", "?"))]])
    for a0, a1, ratios in spans:
        ibi = np.diff(b)
        # the reference is the pulse OUTSIDE the stretch: inside it the tracker's own (wrong) level is the local median
        out_i = [i for i in range(len(ibi)) if b[i + 1] <= a0][-8:] + [i for i in range(len(ibi)) if b[i] >= a1][:8]
        if len(out_i) < 3:
            continue
        p = float(np.median(ibi[out_i]))
        bad = np.abs(ibi / p - 1) > REPAIR_TOL
        inside = [i for i in range(len(ibi)) if b[i + 1] > a0 and b[i] < a1 and bad[i]]
        if not inside:
            continue
        lo, hi = inside[0], inside[-1]
        while lo > 0 and bad[lo - 1]:
            lo -= 1
        while hi + 1 < len(ibi) and bad[hi + 1]:
            hi += 1
        k = int(round((b[hi + 1] - b[lo]) / p))
        if k >= 1 and k != hi + 1 - lo:
            b = respace(b, lo, hi + 1, k, f"the tracker counted at {' / '.join(ratios)}x the main beat here: respaced at "
                                           f"the tempo on either side ({60 / p:.1f} BPM)")
    # then short runs: an extra or a missed beat
    i = 0
    while True:
        ibi, bad = flags(b)
        if i >= len(ibi):
            break
        if not bad[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(ibi) and bad[j + 1] and j + 1 - i < REPAIR_RUN:
            j += 1
        p = _good_period(ibi, bad, i, j)
        span = float(b[j + 1] - b[i])
        k = int(round(span / p)) if p else 0
        if p and k >= 1 and k != j + 1 - i and abs(span / (k * p) - 1) <= REPAIR_FIT:
            kind = "an extra beat" if k < j + 1 - i else "a missed beat"
            b = respace(b, i, j + 1, k, f"{kind}: {j + 1 - i} intervals over {span:.2f} s where the beats around it "
                                       f"give {k} of {p:.3f} s")
            i += k
        else:
            i = j + 1
    return b, sorted(repairs, key=lambda x: x["start"])


def smooth_bars(sm: np.ndarray, per: np.ndarray, downbeats: np.ndarray, bpb: int, duration: float) -> tuple[list[dict], int]:
    """Bars that follow the player: every bpb refined beats from the downbeat phase the tracker heard most
    often. Used when the tempo changes one way (tempo_curve trend), so the per-bar tempo map (and the MIDI
    built on it) speeds up or slows down with the music instead of drifting off a constant grid.
    Returns (bars, pickup_beats)."""
    n = len(sm)
    if n < bpb + 1:
        return [], 0
    if len(downbeats):
        idx = [int(np.argmin(np.abs(sm - d))) % bpb for d in downbeats]
        phase = int(np.bincount(idx, minlength=bpb).argmax())
    else:
        phase = 0
    bars = []
    j = phase
    while j < n:
        a = float(sm[j])
        b = float(sm[j + bpb]) if j + bpb < n else a + bpb * float(per[min(j, n - 1)])
        if a >= duration - 0.25 * (b - a):
            break
        bars.append({"n": len(bars) + 1, "t0": r(a, 6), "t1": r(min(b, duration), 6), "beats": bpb})
        j += bpb
    return bars, phase


def consistency(beats: np.ndarray, downbeats: np.ndarray) -> tuple[float, int]:
    """(share of bars whose beat count is the most common one, that count). A downbeat reader
    whose bars hold 1, 2, 3 and 4 beats at random is not reading the bar."""
    if len(downbeats) < 4:
        return 0.0, 4
    counts = [int(np.sum((beats >= a - 0.02) & (beats < c - 0.02))) for a, c in zip(downbeats[:-1], downbeats[1:])]
    counts = [c for c in counts if c > 0]
    if not counts:
        return 0.0, 4
    bc = np.bincount(counts)
    return float(bc.max() / len(counts)), int(bc.argmax())


def onset_env(mono22: np.ndarray, sr: int, hop: int = 128):
    import librosa
    env = librosa.onset.onset_strength(y=mono22, sr=sr, hop_length=hop)
    return env, hop / sr


FEEL_HOP = 64           # onset envelope hop at 22.05 kHz: 2.9 ms, peaks interpolated below that
STRAIGHT_MAX = 0.54     # off-beat position under this = straight
NEARLY_MAX = 0.58       # 0.54-0.58 = nearly straight (a borderline band, so 0.557 and 0.562 get the same word)
LIGHT_MAX = 0.62        # 0.58-0.62 = light swing; 0.62 and over = long-short (triplet swing is 0.67)
OFFBEAT_MIN_SHARE = 0.3  # an off-beat position is only a feel when at least this share of beats has an off-beat hit


def onset_peaks(env: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """(times, heights) of the local maxima of an onset envelope, each moved to the vertex of the parabola
    through it and its two neighbours (sub-frame timing)."""
    e = np.asarray(env, dtype=float)
    if len(e) < 3:
        return np.zeros(0), np.zeros(0)
    i = np.flatnonzero((e[1:-1] > e[:-2]) & (e[1:-1] >= e[2:])) + 1
    a, b, c = e[i - 1], e[i], e[i + 1]
    den = a - 2 * b + c
    off = np.where(np.abs(den) > 1e-12, 0.5 * (a - c) / np.where(np.abs(den) > 1e-12, den, 1.0), 0.0)
    return (i + np.clip(off, -0.5, 0.5)) * dt, b


def feel_word(pos: float | None) -> str | None:
    if pos is None:
        return None
    return ("straight" if pos < STRAIGHT_MAX else "nearly straight" if pos < NEARLY_MAX else
            "light swing (slightly long-short)" if pos < LIGHT_MAX else "long-short (swung)")


def swing_and_groove(mono22: np.ndarray, sr: int, beats: np.ndarray) -> dict:
    """Feel, measured against a REFINED grid: the tracked beats refitted (refine_beats), then shifted by the
    median offset between the onset detector's on-beat hits and those beats (`bias_ms`: the two detectors
    time an attack differently; that offset is not the player). Then
      offbeat_position  median position of the strongest hit between 0.40 and 0.72 of each beat (0.50 = straight
                        8ths, 0.67 = triplet swing), measured between the beat's own on-beat hits where both are
                        found (offbeat_between_hits: the share), else against the shifted grid; `feel` puts it in
                        words with a borderline band (feel_word)
      groove_ms         median distance of strong on-beat hits from the refined grid (bias removed)
      sixteenths        mean onset strength at the four 16th positions of a beat, scaled to the strongest
      onsets_per_beat   strong onset peaks per beat (a 16th-note bow or hat grid reads 3-4)
    Measurements of feel only: none says whether a human or a computer played it."""
    beats = np.asarray(beats, dtype=float)
    empty = {"offbeat_position": None, "feel": None, "groove_ms": None, "resolution_ms": None, "n_offbeats": 0,
             "bias_ms": None, "offbeat_share": None, "sixteenths": None, "onsets_per_beat": None,
             "grid": "refined: local fits of the tracked beats, shifted onto the onset detector's timing"}
    if len(beats) < 8:
        return empty
    env, dt = onset_env(mono22, sr, hop=FEEL_HOP)
    pt, ph = onset_peaks(env, dt)
    if not len(pt):
        return empty
    g, per = refine_beats(beats)
    strong = ph >= np.percentile(env, 85)
    st, sh = pt[strong], ph[strong]
    # bias: on-beat hits vs the refined beats
    dev = []
    for x, p in zip(g, per):
        m = np.abs(st - x) < 0.12 * p
        if m.any():
            j = np.argmax(np.where(m, sh, -1))
            dev.append(st[j] - x)
    if len(dev) < 8:
        return {**empty, "resolution_ms": r(dt * 1000, 1)}
    bias = float(np.median(dev))
    g = g + bias
    groove = float(np.median(np.abs(np.asarray(dev) - bias))) * 1000
    pos = []
    prof = np.zeros(4)
    cnt = 0
    framed = 0
    for a, b in zip(g[:-1], g[1:]):
        L = b - a
        m = (st > a + 0.40 * L) & (st < a + 0.72 * L)
        if m.any():
            j = np.argmax(np.where(m, sh, -1))
            # measured between the beat's own on-beat hits when both are there (no tracker lag in it at all:
            # fiddle-stepp and fiddle-jarrell sit at 0.535 / 0.528 raw, yet two bias estimates, 19 and 34 ms, put
            # them in two words); against the shifted grid otherwise
            ha, hb = np.abs(st - a) < 0.12 * L, np.abs(st - b) < 0.12 * L
            if ha.any() and hb.any():
                x0 = st[np.argmax(np.where(ha, sh, -1))]
                x1 = st[np.argmax(np.where(hb, sh, -1))]
                if x1 - x0 > 0.5 * L:
                    pos.append((st[j] - x0) / (x1 - x0))
                    framed += 1
                    m = None
            if m is not None:
                pos.append((st[j] - a) / L)
        for q in range(4):
            c = a + q * L / 4
            w = (pt > c - min(0.015, L / 10)) & (pt < c + min(0.015, L / 10))
            prof[q] += float(ph[w].max()) if w.any() else 0.0
        cnt += 1
    ratio = float(np.median(pos)) if len(pos) >= 8 else None
    share = len(pos) / max(1, cnt)
    if share < OFFBEAT_MIN_SHARE:   # too few beats have an off-beat hit: the median of a few strays is not a feel
        ratio = None
    span = (g[0] - 0.5 * per[0], g[-1] + 0.5 * per[-1])
    n_on = int(np.sum(strong & (pt >= span[0]) & (pt <= span[1])))
    return {"offbeat_position": r(ratio, 3) if ratio is not None else None, "feel": feel_word(ratio),
            "groove_ms": r(groove, 1), "resolution_ms": r(dt * 1000, 1), "n_offbeats": len(pos),
            "bias_ms": r(bias * 1000, 1), "offbeat_share": r(share, 2),
            "offbeat_between_hits": r(framed / max(1, len(pos)), 2),
            "sixteenths": [r(v, 2) for v in (prof / prof.max())] if cnt and prof.max() > 0 else None,
            "onsets_per_beat": r(n_on / max(1, len(beats)), 2), "grid": empty["grid"]}


TIGHT_HOP = 32          # onset envelope hop for grid tightness at 22.05 kHz: 1.45 ms, peaks interpolated


def grid_tightness(drums22: np.ndarray, sr: int, beats: np.ndarray, window: int = 8) -> dict:
    """How exactly the strongest hits sit on a 16th-note grid, with the grid fitted to the HITS themselves:
    in every window of `window` beats (half-overlapping) a straight line (16th index -> time) is fitted
    through the hits (robust: 3 MADs out, refit), and the residuals are pooled. A sequenced or quantised
    track measures about 1-3 ms (dragonborn 0.9, the-sun-will-rise 1.5, thumper-triangle 2.7); a band to a
    click 3-5 ms (anime-gurenge 3.4, anime-unravel 5.0); players without a click far more (fiddle-jarrell
    19). Returns {mad_ms, p75_ms, n, window_beats}."""
    beats = np.asarray(beats, dtype=float)
    out = {"mad_ms": None, "p75_ms": None, "n": 0, "window_beats": window,
           "how": "strongest drum-stem hits vs a 16th grid refitted to those hits every 8 beats"}
    if len(beats) < window + 2 or np.abs(drums22).max() < 1e-6:
        return out
    env, dt = onset_env(drums22, sr, hop=TIGHT_HOP)
    pt, ph = onset_peaks(env, dt)
    st = pt[ph >= np.percentile(env, 98)]
    g, per = refine_beats(beats)
    p0 = float(np.median(per))
    res = []
    for w0 in range(0, len(g) - window, window // 2):
        gg = g[w0:w0 + window + 1]
        sub = (gg[:-1, None] + np.arange(4)[None, :] * np.diff(gg)[:, None] / 4).ravel()
        x = st[(st >= gg[0]) & (st < gg[-1])]
        if len(x) < 8:
            continue
        k = np.abs(sub[None, :] - x[:, None]).argmin(axis=1).astype(float)
        sl, ic = np.polyfit(k, x, 1)
        for _ in range(3):
            rr = x - (ic + sl * k)
            dev = np.abs(rr - np.median(rr))
            ok = dev <= max(3 * 1.4826 * float(np.median(dev)), 0.002)
            if ok.sum() < 6:
                break
            sl, ic = np.polyfit(k[ok], x[ok], 1)
        rr = x - (ic + sl * k)
        res += list(rr[np.abs(rr) < p0 / 8])
    if len(res) < 20:
        return {**out, "n": len(res)}
    a = np.abs(np.asarray(res) - np.median(res)) * 1000
    return {**out, "mad_ms": r(float(np.median(a)), 2), "p75_ms": r(float(np.percentile(a, 75)), 2), "n": len(res)}


GROUP_ACF = 0.2          # 16th-grid autocorrelation a 3-grouping needs at lag 3 (or 6) ...
GROUP_MARGIN = 0.15      # ... over its value at lag 4 (the beat). Not over lag 8: 3+3+2 repeats every half bar, so
#                          lag 8 is high in a real 3+3+2 too (anime-unravel #10: lag 3 0.27, lag 8 0.57)
GROUP_PROFILE = 0.5      # ... and the bar's own accent profile must be loud (this share of its strongest 16th) on
#                          the grouping's 16ths: 3+3+2 = 16ths 0, 3, 6 (and 8, 11, 14); 3 against 2 = 0, 6, 12
BACKBEAT_HELD = 0.75     # a section whose snare band holds 2 and 4 in this share of bars has a backbeat: no grouping claim
BEAT_WIN = 0.6           # one beat of the bar carries the snare-band accent in this share of bars = that beat's pattern
GROUPINGS = ((4 / 3, "dotted 8ths: groups of 3 16ths against the beat (3+3+2~)"), (2 / 3, "dotted quarters (3 against 2)~"),
             (3 / 2, "triplets against the beat~"), (3.0, "8th-note triplets~"))
SIXTEENTH = ["1", "1e", "1&", "1a", "2", "2e", "2&", "2a", "3", "3e", "3&", "3a", "4", "4e", "4&", "4a"]


def _group_profile(p: np.ndarray, lag: int) -> bool:
    """The bar's accent profile (16 values, 0-1) shows the grouping: for 3 (3+3+2) the 16ths 3 and 6 after the
    downbeat (or after beat 3) are both loud and louder than beats 2 and 4; for 6 (3 against 2) 16ths 6 and 12."""
    if p is None or len(p) != 16:
        return False
    if lag == 3:
        halves = [(3, 6), (11, 14)]
        ok = [min(p[a], p[b]) >= GROUP_PROFILE for a, b in halves]
        return bool(any(ok) and float(np.mean([p[3], p[6]] if ok[0] else [p[11], p[14]])) > max(p[4], p[12]))
    return bool(min(p[6], p[12]) >= GROUP_PROFILE and min(p[6], p[12]) > max(p[4], p[8]))


def _sixteenths(p: np.ndarray, idx) -> str:
    return ", ".join(SIXTEENTH[i] for i in idx)


def accents(drums22: np.ndarray, sr: int, beats: np.ndarray, bars: list[dict], secs: list[dict], bpm: float,
            measured_on: str = "drums stem") -> dict:
    """How the accents group, per section (steady songs). Readings of the drums stem (the mix when the stem is
    empty), each a measurement:
      tempogram       the strongest periodicity of the onset envelope between 0.5x and 4x the beat, as a ratio
                      to the beat; a ratio near 4/3 means accents every 3 16ths (dotted 8ths), 3/2 triplets
      acf16           autocorrelation of the onset strength sampled on the 16th grid, lags 1-16: the three
                      strongest lags (acf_3_4_6_8 keeps lags 3, 4, 6 and 8)
      profile16       the median accent of each of the bar's 16 16ths (4/4 bars), scaled to the strongest
      backbeat        bars whose high-band hits (1-5 kHz: snare, clap) are stronger on beats 2 and 4 than on 1
                      and 3, as a share; beat_wins: in how many bars each beat carries the strongest high-band hit
    A grouping (3+3+2, 3 against 2) is claimed only when two readings agree: the 16th autocorrelation at 3 (or 6)
    beating lag 4 by GROUP_MARGIN, and the bar profile loud on the grouping's own 16ths; never where the snare holds
    2 and 4 (BACKBEAT_HELD). The tempogram peak is kept as `tempogram~` and quoted when it agrees. The
    autocorrelation alone is fooled by a 2-and-4 backbeat with an empty beat 1 and 3 (lag 4 goes negative:
    anime-gurenge's sabis read as 3+3+2, though their 16th 2& is empty); lag 8 cannot be the guard, because a real
    3+3+2 repeats every half bar too.
    The verdict is one per pattern letter (sections that are the same music get the same answer).
    Where a song has a backbeat and a section does not, the section's own pattern is named from the beat that
    wins: half-time (beat 3, anime-unravel's sabis), the downbeat only, every beat alike, or else the measured
    accents are listed. "Displaced" is never said: these readings cannot tell a displaced bar from a syncopated
    one. Returns {per_section: [...], words: [...], measured_on}."""
    import librosa
    from scipy.signal import butter, sosfiltfilt
    beats = np.asarray(beats, dtype=float)
    out = {"per_section": [], "words": [], "measured_on": measured_on}
    drums = measured_on == "drums stem"
    if len(beats) < 16 or not bpm:
        return out
    y = np.asarray(drums22, dtype=np.float64)
    hop = 256
    env = librosa.onset.onset_strength(y=y.astype(np.float32), sr=sr, hop_length=hop)
    hi = librosa.onset.onset_strength(y=sosfiltfilt(butter(4, [1000, 5000], "bandpass", fs=sr, output="sos"), y).astype(np.float32),
                                      sr=sr, hop_length=hop)
    ft = np.arange(len(env)) * hop / sr
    tg = librosa.feature.tempogram(onset_envelope=env, sr=sr, hop_length=hop, win_length=384)
    tb = librosa.tempo_frequencies(tg.shape[0], sr=sr, hop_length=hop)
    g, _ = refine_beats(beats)
    sub = (g[:-1, None] + np.arange(4)[None, :] * np.diff(g)[:, None] / 4).ravel()
    tol = 0.25 * float(np.median(np.diff(g))) / 4

    def at(e, t):
        i = np.clip(np.searchsorted(ft, t), 0, len(e) - 1)
        w = max(1, int(tol * sr / hop))
        return np.array([float(e[max(0, k - w):k + w + 1].max()) for k in i])

    s16 = at(env, sub)
    rows: list[dict] = []
    for s in secs:
        m = (ft >= s["start"]) & (ft < s["end"])
        row = {"id": s["id"], "pattern": s.get("pattern"), "tempogram_peak_bpm": None, "ratio": None, "grouping~": None,
               "acf16": [], "acf_3_4_6": None, "acf_3_4_6_8": None, "profile16": None, "backbeat_on_2_4": None,
               "backbeat_flips": None, "beat_wins": None, "snare_pattern~": None}
        rows.append(row)
        if m.sum() < 32:
            continue
        prof = tg[:, m].mean(axis=1)
        ok = (tb >= 0.5 * bpm) & (tb <= 4 * bpm) & np.isfinite(tb)
        if ok.any():
            k = np.flatnonzero(ok)[np.argmax(prof[ok])]
            ratio = float(tb[k] / bpm)
            row["tempogram_peak_bpm"], row["ratio"] = r(float(tb[k]), 1), r(ratio, 2)
            for q, w in GROUPINGS:
                if abs(ratio / q - 1) < 0.04:
                    row["grouping~"] = w
        ms = (sub >= s["start"]) & (sub < s["end"])
        x = s16[ms] - s16[ms].mean()
        if len(x) >= 32 and np.dot(x, x) > 0:
            ac = np.array([np.dot(x[:-L], x[L:]) / np.dot(x, x) for L in range(1, 17)])
            top = np.argsort(-ac)[:3] + 1
            row["acf16"] = [[int(L), r(float(ac[L - 1]), 2)] for L in top]
            row["acf_3_4_6"] = [r(float(ac[2]), 2), r(float(ac[3]), 2), r(float(ac[5]), 2)]
            row["acf_3_4_6_8"] = row["acf_3_4_6"] + [r(float(ac[7]), 2)]
        P, par, wins = [], [], np.zeros(4, int)
        for b in (b for b in bars if s["start"] <= b["t0"] < s["end"] and b.get("beats") == 4):
            bt = g[(g >= b["t0"] - 0.02) & (g < b["t1"] - 0.02)][:4]
            if len(bt) < 4:
                continue
            L = np.r_[np.diff(bt), np.diff(bt)[-1]]
            P.append(at(env, (bt[:, None] + np.arange(4)[None, :] * L[:, None] / 4).ravel()))
            h = at(hi, bt)
            wins[int(np.argmax(h))] += 1
            d = (h[1] + h[3]) - (h[0] + h[2])
            if abs(d) > 0.25 * (h.sum() + 1e-9):
                par.append(1 if d > 0 else -1)
        if len(P) >= 4:
            pm = np.median(np.array(P), axis=0)
            row["profile16"] = [r(float(v), 2) for v in pm / (pm.max() or 1.0)]
        if len(par) >= 4 and drums:
            row["backbeat_on_2_4"] = r(float(np.mean(np.array(par) > 0)), 2)
            row["backbeat_flips"] = int(np.sum(np.diff(par) != 0))
        if wins.sum() >= 4 and drums:
            row["beat_wins"] = [int(v) for v in wins]

    # 1. groupings: the 16th autocorrelation and the bar's own profile agree, never over a held backbeat; then one
    # verdict per pattern letter. The tempogram is reported, not required: a bar-aligned 3+3+2 repeats every half
    # bar, so its strongest periodicity is the half bar, not 4/3 of the beat
    for row in rows:
        a = row["acf_3_4_6_8"] or [0.0, 0.0, 0.0, 0.0]
        lag = 3 if a[0] >= a[2] else 6
        v = max(a[0], a[2])
        p = np.array(row["profile16"]) if row["profile16"] else None
        row["tempogram~"], row["grouping~"] = row["grouping~"], None
        row["_trap"] = bool(a[0] >= GROUP_ACF and a[0] >= a[1] + GROUP_MARGIN)   # what the autocorrelation alone claims
        row["_group"] = bool(v >= GROUP_ACF and v >= a[1] + GROUP_MARGIN and _group_profile(p, lag)
                             and (row["backbeat_on_2_4"] or 0) < BACKBEAT_HELD)
        row["_lag"] = lag
    by_letter: dict = {}
    for row in rows:
        by_letter.setdefault(row["pattern"] or row["id"], []).append(row)
    for rs in by_letter.values():
        judged = [x for x in rs if x["profile16"] is not None]
        verdict = bool(judged) and sum(x["_group"] for x in judged) > len(judged) / 2
        for x in rs:
            a = x["acf_3_4_6_8"] or [0.0, 0.0, 0.0, 0.0]
            p = x["profile16"]
            if verdict and x["_group"]:
                x["grouping~"] = GROUPINGS[0][1] if x["_lag"] == 3 else GROUPINGS[1][1]
                hits = [0, 3, 6, 8, 11, 14] if x["_lag"] == 3 else [0, 6, 12]
                tg = (f"; the strongest pulse runs at {x['ratio']:.2f}x the beat" if x["tempogram~"] and x["ratio"] else "")
                out["words"].append(f"{x['id']}: accents repeat every {x['_lag']} 16ths (autocorrelation {max(a[0], a[2]):.2f} "
                                    f"vs {a[1]:.2f} at the beat) and land on the 16ths {_sixteenths(None, hits)}{tg}: "
                                    f"{x['grouping~']}")
            elif x["_trap"] and (x["backbeat_on_2_4"] or 0) >= BACKBEAT_HELD and p:
                pushes = [i for i in (1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15) if p[i] >= GROUP_PROFILE]
                out["words"].append(f"{x['id']}: the snare holds 2 and 4 in {x['backbeat_on_2_4']:.0%} of bars"
                                    + (f", with 16th pushes on {_sixteenths(None, pushes)}" if pushes else "")
                                    + f": a backbeat, not a 3+3+2 grouping (its 16th {SIXTEENTH[6]} is at {p[6]:.1f} of the "
                                    "strongest)")
    # 2. the snare pattern of sections without a backbeat, in a song that has one (an old-time band's foot stomps
    # have none, so nothing is said there)
    if drums and any((x["backbeat_on_2_4"] or 0) >= BACKBEAT_HELD for x in rows):
        for x in rows:
            bw, bb = x["beat_wins"], x["backbeat_on_2_4"]
            if bw is None or bb is None or bb > 0.6 or x["grouping~"]:   # a named grouping already describes it
                continue
            n = sum(bw)
            p = x["profile16"]
            pat, words = None, None
            if bw[2] / n >= BEAT_WIN and p and p[8] >= max(p[4], p[12]):
                pat = "half-time"
                words = (f"half-time~: the snare-band accent falls on beat 3 in {bw[2]}/{n} bars (on 2 or 4 in "
                         f"{bw[1] + bw[3]})")
                if p and _group_profile(np.array(p), 3):
                    words += f", with accents on the 3+3+2 16ths ({_sixteenths(None, [i for i in (3, 6, 11, 14) if p[i] >= GROUP_PROFILE])})"
            elif p and p[0] >= 0.9 and p[0] >= 2 * max(p[1:]):
                pat = "downbeat only"
                words = f"the accent falls on beat 1 only (every other 16th at most {max(p[1:]):.1f} of it)"
            elif p and min(p[0], p[4], p[8], p[12]) >= 0.5 and min(p[0], p[4], p[8], p[12]) >= 0.7 * max(p) \
                    and max(bw) / n < BEAT_WIN:
                pat = "every beat"
                words = "every beat accented alike (four to the bar~)"
            elif p and sum(v >= 0.4 for v in p) >= 2:
                top = sorted(i for i in np.argsort(-np.array(p))[:4] if p[i] >= 0.4)
                words = (f"no backbeat here (2 and 4 in {bb:.0%} of bars); the strongest 16ths are {_sixteenths(None, top)} "
                         "(counted 1 e & a 2 e & a ...)")
            x["snare_pattern~"] = pat
            if words:
                out["words"].append(f"{x['id']}: {words}")
    for x in rows:
        for k_ in ("_group", "_lag", "_trap"):
            x.pop(k_, None)
    out["per_section"] = rows
    order = {s["id"]: i for i, s in enumerate(secs)}
    out["words"].sort(key=lambda w: order.get(w.split(":", 1)[0], 999))
    return out


def analyse(beat_json: dict, sheetsage_dir: Path | None, mono22: np.ndarray, sr22: int, duration: float) -> dict:
    raw_beats = np.asarray(beat_json["beats"], dtype=float)
    raw_down = np.asarray(beat_json["downbeats"], dtype=float)
    period = float(np.median(np.diff(raw_beats))) if len(raw_beats) > 2 else 0.5
    beats, fixed_b = regularize(raw_beats, period)
    # two downbeat readers: Beat This! and SheetSage2. Keep the one whose bars are consistent.
    snap = lambda d: np.array(sorted({float(beats[np.argmin(np.abs(beats - x))]) for x in d})) if len(beats) else d
    readers = {"beat_this": snap(raw_down)}
    if sheetsage_dir is not None:
        sd = np.asarray(read_lab_times(sheetsage_dir / "downbeat.lab"))
        if len(sd) > 8:
            readers["sheetsage2"] = snap(sd)
    scores = {k: consistency(beats, v) for k, v in readers.items()}
    down_by = max(scores, key=lambda k: (scores[k][0], k == "beat_this"))
    if down_by != "beat_this" and scores[down_by][0] < scores["beat_this"][0] + 0.1:
        down_by = "beat_this"  # only switch reader on a clear margin
    raw_down = readers[down_by]
    bar_len = float(np.median(np.diff(raw_down))) if len(raw_down) > 2 else 4 * period
    downbeats, fixed_d = regularize(raw_down, bar_len)
    # extend bars backwards over music before the first tracked downbeat (intros the tracker
    # missed), so a pickup is only ever a part-bar
    if len(downbeats) and len(beats):
        pre = []
        t = downbeats[0] - bar_len
        while t >= beats[0] - 0.15 * bar_len:
            pre.insert(0, t)
            t -= bar_len
        downbeats = np.r_[pre, downbeats]
    # each downbeat sits on its nearest beat
    if len(beats):
        downbeats = np.array(sorted({float(beats[np.argmin(np.abs(beats - d))]) for d in downbeats}))
    bars, pickup = bars_from(beats, downbeats, duration)
    counts = [b["beats"] for b in bars if b["beats"] > 0]
    bpb = int(np.bincount(counts).argmax()) if counts else 4
    meter = {2: "2/4", 3: "3/4", 4: "4/4", 5: "5/4", 6: "6/8", 7: "7/8"}.get(bpb, f"{bpb}/4")
    irregular = [b["n"] for b in bars if b["beats"] and b["beats"] != bpb]
    # what the tracker heard, before any grid hides it: bars with another beat count
    tracked_odd = [{"t0": b["t0"], "beats": b["beats"]} for b in bars if b["beats"] and b["beats"] != bpb]
    bpm = regress_bpm(beats)
    curve = tempo_curve(beats)   # the evidence for steady / drifting: the beats, BEFORE any grid
    fit = None if curve["trend"] else fit_grid(downbeats, bpm, bpb)
    grid = "tracked"
    # bars follow the player when the tempo moves one way, or wanders (over SLIGHT_RANGE, no tracker level
    # episodes) where no constant grid fits: a constant or piecewise grid there drifts off the music
    wanders = (not curve["level_episodes"] and (curve["range_pct"] or 0) / 100 >= SLIGHT_RANGE
               and not (fit and fit["share"] >= 0.85))
    repairs: list[dict] = []
    if curve["trend"] or wanders:
        # the per-bar tempo IS the beat-to-beat intervals here, so a missed or extra beat would read as a tempo
        # change: repair those first (level episodes respaced at the neighbouring tempo), then smooth
        rb, rep = repair_beats(beats, curve["level_episodes"])
        sm, per = refine_beats(rb)
        sb, ph = smooth_bars(sm, per, downbeats, bpb, duration)
        if sb:
            bars, irregular, pickup, repairs = sb, [], ph, rep
            # one beat list for every file: the bars start on these beats (bar 1 = beat `ph`), the beats.csv rows,
            # the MIDI and the strain / accent readers all count the same beats
            beats = sm
            downbeats = np.array([b["t0"] for b in sb])
            grid = (f"follows the playing ({curve['trend'] or 'the tempo wanders'}: bars every {bpb} smoothed beats)")
    if grid != "tracked":
        pass
    elif fit and fit["share"] >= 0.85:
        bars = grid_bars(fit, beats, duration, bpb)
        bpm, grid = fit["bpm"], "constant"
        irregular = []
        pickup = int(np.sum(beats < bars[0]["t0"] - 0.02)) if bars else pickup
    elif len(bars) >= 16:
        pb, stretches = piecewise_grid(bars, bpb)
        if stretches:
            bars, grid = pb, f"piecewise ({stretches} steady stretches)"
            irregular = [b["n"] for b in bars if b["beats"] and b["beats"] != bpb]
    tm = tempo_map(bars, bpb, beats if grid == "tracked" else None)
    # a constant or piecewise grid is checked by its own fit (share of downbeats within 35 ms); a map built from
    # the beats bar by bar is checked against the curve of those beats
    check = map_check(tm, bars, curve) if (grid == "tracked" or grid.startswith("follows")) else \
        {"skipped": f"{grid} grid: checked by its fit to the tracked downbeats, not bar by bar"}
    # drift and stability come from the tracked beats (tempo_curve), never from the grid: a grid fitted
    # at one tempo always reads 0% drift, whatever the player did
    drift = (curve["range_pct"] or 0.0) / 100
    stability = curve["trend"] or ("steady" if drift < STEADY_RANGE else "slight drift" if drift < SLIGHT_RANGE else "variable")
    alt = None
    if sheetsage_dir is not None:
        sb = np.asarray(read_lab_times(sheetsage_dir / "beat.lab"))
        if len(sb) > 8:
            sbpm = regress_bpm(sb)
            ratio = sbpm / bpm if bpm else 0
            rel = "same" if abs(ratio - 1) < 0.04 else "double" if abs(ratio - 2) < 0.08 else \
                  "half" if abs(ratio - 0.5) < 0.04 else "other"
            alt = {"reader": "sheetsage2", "bpm": r(sbpm, 2), "relation": rel}
    feel = swing_and_groove(mono22, sr22, beats)
    return {
        "beats": [r(b) for b in beats], "downbeats": [r(b) for b in downbeats],
        "bars": bars, "beats_per_bar": bpb, "meter": meter, "pickup_beats": pickup,
        "irregular_bars": irregular[:40],
        "bpm": r(bpm, 2), "tempo_map": tm,
        "tempo_stability": stability,
        "tempo_drift": r(drift, 4),
        "tempo_trend": {k: v for k, v in curve.items() if k != "points"},
        "tempo_curve": curve["points"],
        "tracked_odd_bars": {"n": len(tracked_odd), "bars": tracked_odd[:40],
                             "note": "bars the beat tracker heard with another beat count, before any grid was fitted"},
        "alt_tempo": alt,
        "level_fixes": {"beats": fixed_b, "downbeats": fixed_d},
        "beat_repairs": repairs,
        "tempo_map_check": check,
        "grid": grid,
        "grid_fit": {k: (r(v, 4) if isinstance(v, float) else v) for k, v in (fit or {}).items()} or None,
        "downbeat_reader": {"used": down_by, "consistency": {k: r(v[0], 3) for k, v in scores.items()}},
        "feel": feel,
        "reader": beat_json.get("model", "beat_this"),
    }


# ------------------------------------------------------------------------------------------ free time

FREE_WINDOW_S = 2.0     # one window; with FREE_BPM and 4 beats this makes the MIDI clock read in seconds
FREE_BPM = 120.0        # nominal: 1 beat = 0.5 s, 1 bar = 2 s, 960 ticks = 1 s at PPQ 480
PHRASE_GAP_S = 0.35     # a dip this long (30 dB under the loud level) ends a phrase


def phrases(mono22: np.ndarray, sr: int, duration: float, gap_s: float = PHRASE_GAP_S, floor_db: float = -30.0) -> list[list[float]]:
    """[t0, t1] of each stretch of sound between dips of gap_s or more: where the performer breathes
    or lifts the bow. Measured on the level contour (50 ms frames, dB under the 95th percentile)."""
    hop = int(0.05 * sr)
    n = len(mono22) // hop
    if n < 4:
        return []
    rms = np.sqrt(np.mean(mono22[:n * hop].reshape(n, hop).astype(np.float64) ** 2, axis=1))
    ref = float(np.percentile(rms, 95))
    if ref < 1e-5:
        return []
    on = 20 * np.log10(np.maximum(rms, 1e-9) / ref) > floor_db
    need = max(1, int(round(gap_s / 0.05)))
    out, start, quiet = [], None, 0
    for i, v in enumerate(np.r_[on, np.zeros(need, bool)]):
        if v:
            start, quiet = (i if start is None else start), 0
        elif start is not None:
            quiet += 1
            if quiet >= need:
                a, b = start * 0.05, (i - quiet + 1) * 0.05
                if b - a >= 0.2:
                    out.append([r(a, 2), r(min(b, duration), 2)])
                start, quiet = None, 0
    return out


def free_time(beat_json: dict, mono22: np.ndarray, sr22: int, duration: float, hint: dict | None = None) -> dict:
    """The rhythm block for music without a steady pulse. Same keys as analyse(), so every reader of
    track["rhythm"] still finds them, with these values:

      pulse "free", bpm None, meter None, beats [], downbeats [], tempo_map [], alt_tempo None,
      tempo_stability "free", grid "nominal", pickup_beats 0, irregular_bars [],
      beats_per_bar 4 and bars = 2.000 s windows: NOMINAL, see `nominal`. A window is a ruler mark,
        not a bar: bar numbers must be shown as times ("0:14"), never as "bar 8".
      nominal  {bpm 120, beats_per_bar 4, window_s 2.0}: the clock the MIDI and DAW files run on, so
        that they read in seconds (1 bar = 2 s). It says nothing about the music.
      tracked  what the beat tracker reported and why it is not a grid: {beats, regularity,
        regularity_strict, cover, times}. `times` are isolated pulse points, usable as "the tracker
        heard an accent here", never as a tempo.
      phrases  measured instead of bars: {n, median_s, longest_s, per_minute, list [[t0, t1], ...]}.
      onsets_per_s  note/attack density over the sounding time (librosa onset detector).

    The last window may end after the audio does (every window is exactly 2 s, so the nominal clock
    is one constant tempo)."""
    import librosa
    hint = hint or {}
    n = max(1, int(np.ceil(duration / FREE_WINDOW_S - 1e-6)))
    bars = [{"n": i + 1, "t0": r(i * FREE_WINDOW_S, 3), "t1": r((i + 1) * FREE_WINDOW_S, 3), "beats": 4} for i in range(n)]
    ph = phrases(mono22, sr22, duration)
    lens = [b - a for a, b in ph]
    sounding = float(sum(lens)) or duration
    try:
        on = librosa.onset.onset_detect(y=mono22, sr=sr22, hop_length=256, units="time")
        rate = r(len(on) / max(sounding, 1e-6), 2)
    except Exception:
        rate = None
    raw = [r(float(b)) for b in (beat_json or {}).get("beats") or []]
    return {
        "pulse": "free",
        "beats": [], "downbeats": [], "bars": bars, "beats_per_bar": 4, "meter": None, "pickup_beats": 0,
        "irregular_bars": [], "bpm": None, "tempo_map": [], "tempo_stability": "free", "tempo_drift": None,
        "tempo_trend": None, "tempo_curve": [], "tracked_odd_bars": {"n": 0, "bars": [], "note": "free time: no bars"},
        "alt_tempo": None, "level_fixes": {"beats": 0, "downbeats": 0}, "grid": "nominal", "grid_fit": None,
        "downbeat_reader": {"used": None, "consistency": {}},
        "feel": {"offbeat_position": None, "feel": None, "groove_ms": None, "resolution_ms": None, "n_offbeats": 0,
                 "bias_ms": None, "offbeat_share": None, "sixteenths": None, "onsets_per_beat": None, "grid": None},
        "reader": (beat_json or {}).get("model", "beat_this"),
        "nominal": {"bpm": FREE_BPM, "beats_per_bar": 4, "window_s": FREE_WINDOW_S,
                    "why": "a ruler for MIDI and DAW files (1 bar = 2 s, 1 beat = 0.5 s); not the music's tempo"},
        "tracked": {"beats": len(raw), "regularity": hint.get("regularity"), "regularity_strict": hint.get("regularity_strict"),
                    "cover": hint.get("cover"), "times": raw},
        "phrases": {"n": len(ph), "median_s": r(float(np.median(lens)), 2) if lens else None,
                    "longest_s": r(max(lens), 2) if lens else None,
                    "per_minute": r(len(ph) / max(duration / 60, 1e-6), 1), "list": ph[:400]},
        "onsets_per_s": rate,
        "note": "free time: no steady pulse, so no BPM, meter or bar lines. Times are in seconds; `bars` are "
                "2-second windows and the 120 BPM in the MIDI is a nominal clock",
    }
