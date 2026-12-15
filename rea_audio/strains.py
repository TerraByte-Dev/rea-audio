"""Strains / parts / rounds: the form of tune-based music, read at the BEAT level.

An old-time fiddle tune, a march, a hymn played by a band, a jig: the music is a few PARTS (strains)
that come back in an order, and the whole order (one ROUND, once through the tune) repeats. A fiddler
asks "how many parts, how long, in what order, how many times through", never "where is the chorus".
fiddle-stepp is three strains A B A B A C played twice (A last); fiddle-jarrell is a square AABB
(16-beat strains, ~29 s a round) cycled ~7.7 times with one sung couplet each round. Pop section names
(intro / interlude / verse) on these say something false.

How (all MEASURED except the letters' meaning):
  1. per beat: the pitch classes (CQT chroma, unit vector) and the REGISTER (the share of energy in each
     octave, plus the strongest note's octave) of the pitched stems; vocals and drums are left out so a
     sung couplet or a foot stomp does not split a part. Four beats are stacked (time-delay embedding),
     so similarity compares short melodic phrases, not single beats.
  2. a beat x beat self-similarity matrix; boundaries where a checkerboard novelty peaks (kernel 8 beats).
  3. segments are compared by their best-aligned diagonal (+-2 beats) and clustered into parts (letters
     by first appearance); a segment twice its part's length whose halves match is split in two (A A).
  4. the order of letters gives the round: the shortest letter pattern whose repeats explain the most of
     the order ("A B A B A C" x2 + "A"), and each part's length in beats per occurrence.
  5. a part is "sung" when the vocal stem is on for >= 40% of it (fiddle-jarrell's couplets).

applies: only for a steady pulse, and only when the measured repetition is strong: a round that comes back
(MIN_ROUNDS), or at most 3 parts covering 80% of a mostly instrumental piece. Otherwise the sections from
form.py stay (a pop song, or a band piece whose parts do not separate cleanly).
"""

from __future__ import annotations

import numpy as np

from .util import r

EMBED = 2               # beats stacked per feature (a short phrase)
REG_WEIGHT = 2.0        # register counts double against pitch classes (fiddle strains differ by register first)
KERNEL = 8              # novelty kernel half-width in beats
MIN_SEG = 6             # no part shorter than this many beats
PART_SIM = 0.30         # aligned similarity (centred features) for the same part. fiddle-stepp's known strains:
#                         same part 0.46-0.61, different parts -0.04-0.10
SPLIT_SIM = 0.30        # the two halves of a double-length segment match this well = the part played twice
SUNG_SHARE = 0.4
MIN_ROUNDS = 1.5        # the round must come back at least this many times
SQUARE = (8, 12, 16, 24, 32, 48, 64)   # part lengths in beats a square tune uses
ROUND_MARGIN = 0.10     # a lag peak stands out as THE round when it beats every other long peak by this
PEAK_MIN = 0.15         # a lag peak this far over the median lag similarity is a repetition worth naming
MIN_COVER = 0.6         # the parts that repeat must cover this share of the beats
VOCAL_MAX = 0.5         # or the music is mostly instrumental (the vocal stem on for under this share of beats)


def beat_features(pitched22: np.ndarray, sr: int, beats: np.ndarray) -> np.ndarray:
    """(n_beats, 12 + 7) per-beat features: chroma (unit) and register (energy share in 6 octaves from C2,
    plus the strongest note's octave position 0-1). Zero rows where nothing sounds."""
    import librosa
    beats = np.asarray(beats, dtype=float)
    n = len(beats)
    out = np.zeros((n, 19))
    if n < 2 or np.abs(pitched22).max() < 1e-6:
        return out
    hop = 256
    fmin = librosa.note_to_hz("C2")
    Cq = np.abs(librosa.cqt(pitched22, sr=sr, hop_length=hop, fmin=fmin, n_bins=72, bins_per_octave=12)) ** 2
    ft = np.arange(Cq.shape[1]) * hop / sr
    idx = np.searchsorted(beats, ft, side="right") - 1
    db = 10 * np.log10(Cq.sum(axis=0) + 1e-12)
    act = db > np.percentile(db, 95) - 35
    top = Cq.argmax(axis=0)
    for i in range(n - 1):
        m = (idx == i) & act
        if not m.any():
            continue
        E = Cq[:, m].sum(axis=1)
        ch = E.reshape(6, 12).sum(axis=0)
        octs = E.reshape(6, 12).sum(axis=1)
        out[i, :12] = ch / (np.linalg.norm(ch) + 1e-12)
        out[i, 12:18] = octs / (octs.sum() + 1e-12)
        out[i, 18] = float(np.median(top[m])) / 71.0
    return out


def embed(F: np.ndarray, k: int = EMBED, wreg: float = REG_WEIGHT) -> np.ndarray:
    """Every feature CENTRED and scaled over the sounding beats of this piece (z-score: a drone and a fixed
    register that never change say nothing about which part is playing), register weighted by wreg, k
    consecutive beats stacked, rows normalised. Silent beats stay zero."""
    n = len(F)
    act = np.abs(F).sum(axis=1) > 0
    G = np.zeros_like(F)
    if act.sum() >= 2:
        mu, sd = F[act].mean(axis=0), F[act].std(axis=0) + 1e-6
        G[act] = (F[act] - mu) / sd
    G[:, 12:] *= wreg
    E = np.zeros((n, G.shape[1] * k))
    for j in range(k):   # beat i and the k-1 beats BEFORE it: a new part shows from its own first beat
        E[j:, j * G.shape[1]:(j + 1) * G.shape[1]] = G[: n - j]
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)


def novelty(S: np.ndarray, k: int = KERNEL) -> np.ndarray:
    n = len(S)
    ker = np.kron(np.array([[1, -1], [-1, 1]]), np.ones((k, k)))
    g = np.exp(-0.5 * ((np.arange(-k, k) + 0.5) / (0.5 * k)) ** 2)
    ker = ker * np.outer(g, g)
    nov = np.zeros(n)
    for i in range(k, n - k):
        nov[i] = float((S[i - k:i + k, i - k:i + k] * ker).sum())
    return np.maximum(nov, 0)


def boundaries(nov: np.ndarray, n: int, k: int = KERNEL, min_seg: int = MIN_SEG) -> list[int]:
    """Peaks of the novelty curve over its median + 0.5 MAD-scaled spread, at least min_seg apart (the
    stronger peak wins a clash)."""
    if n < 2 * min_seg:
        return [0, n]
    inner = nov[k:n - k] if n > 2 * k else nov
    thr = float(np.median(inner) + 0.5 * np.std(inner)) if len(inner) else 0.0
    cand = [i for i in range(1, n - 1) if nov[i] > thr and nov[i] >= nov[i - 1] and nov[i] >= nov[i + 1]]
    cand.sort(key=lambda i: -nov[i])
    keep: list[int] = []
    for c in cand:
        if c < min_seg or n - c < min_seg:
            continue
        if all(abs(c - x) >= min_seg for x in keep):
            keep.append(c)
    return [0] + sorted(keep) + [n]


def seg_sim(S: np.ndarray, a: tuple[int, int], b: tuple[int, int], shift: int = 2) -> float:
    """Mean of the self-similarity along the best-aligned diagonal of two segments (offsets +-shift, either
    segment moved, so the result is symmetric)."""
    return max(_diag(S, a, b, shift), _diag(S, b, a, shift))


def _diag(S: np.ndarray, a: tuple[int, int], b: tuple[int, int], shift: int) -> float:
    best = -1.0
    la, lb = a[1] - a[0], b[1] - b[0]
    for sh in range(-shift, shift + 1):
        b0 = b[0] + sh
        m = min(la, lb - max(0, sh) if sh > 0 else lb)
        if b0 < 0 or m < 3 or b0 + m > len(S) or a[0] + m > len(S):
            continue
        v = float(np.mean([S[a[0] + q, b0 + q] for q in range(m)]))
        best = max(best, v)
    return best


def cluster(S: np.ndarray, segs: list[tuple[int, int]], thr: float = PART_SIM) -> list[int]:
    """Part index per segment: each segment joins the most similar earlier part (its first occurrence and
    every member, mean similarity) at thr or more, else starts a new part."""
    lab: list[int] = []
    members: list[list[int]] = []
    for i, s in enumerate(segs):
        best, score = None, thr
        for p, mem in enumerate(members):
            v = float(np.mean([seg_sim(S, s, segs[j]) for j in mem]))
            if v >= score:
                best, score = p, v
        if best is None:
            members.append([i])
            lab.append(len(members) - 1)
        else:
            members[best].append(i)
            lab.append(best)
    return lab


def split_doubles(S: np.ndarray, segs: list[tuple[int, int]], lab: list[int]) -> tuple[list[tuple[int, int]], list[int]]:
    """A segment about twice as long as the shortest occurrence of its part, whose two halves match
    (SPLIT_SIM), is the part played twice in a row (A A): split it."""
    unit = {}
    for (a, b), p in zip(segs, lab):
        unit[p] = min(unit.get(p, 10 ** 9), b - a)
    out_s, out_l = [], []
    for (a, b), p in zip(segs, lab):
        L = b - a
        u = unit[p]
        k = int(round(L / u)) if u else 1
        if k >= 2 and abs(L / k - u) <= 0.2 * u:
            half = [(a + q * L // k, a + (q + 1) * L // k) for q in range(k)]
            if all(seg_sim(S, half[0], h) >= SPLIT_SIM for h in half[1:]):
                out_s += half
                out_l += [p] * k
                continue
        # a part that is always played twice (A A in a square tune) has no novelty between its two
        # passes: a segment of 28 beats or more (two 16-beat passes, give or take a boundary beat) whose
        # halves match is split
        if L >= 28:
            h1, h2 = (a, a + L // 2), (a + L // 2, b)
            if seg_sim(S, h1, h2) >= SPLIT_SIM:
                out_s += [h1, h2]
                out_l += [p, p]
                continue
        out_s.append((a, b))
        out_l.append(p)
    return out_s, out_l


def round_of(letters: list[str]) -> tuple[list[str], float]:
    """The repeating unit of a letter sequence: the period P (2..len/1.5) whose shifted copy matches the
    sequence best (share of positions i with letters[i] == letters[i+P]); ties go to the shorter period.
    Returns (unit, rounds = len / P)."""
    n = len(letters)
    best, score = None, 0.0
    for P in range(2, max(2, int(n / MIN_ROUNDS)) + 1):
        if n - P < 2:
            break
        sc = float(np.mean([letters[i] == letters[i + P] for i in range(n - P)]))
        if sc > score + 1e-9:
            best, score = P, sc
    if best is None or score < 0.75:
        return letters, 1.0
    return letters[:best], n / best


def part_length(v: list[int]) -> tuple[int, str, bool]:
    """(beats, basis, crooked) for one part from its passes' measured lengths. Boundaries jitter by a beat
    (a pickup note can start the next part one beat early: fiddle-stepp read A 14-17 and B 15-18 where an
    integrated tempo curve gives 16 and 16), so:
      - a length most passes agree on (more than half) is the length;
      - otherwise, when the passes centre within 1.5 beats of a square length (SQUARE), that length~;
      - otherwise the median.
    crooked: at least two thirds of the passes agree (within 1 beat) on a length 2 or more beats away from every
    square length, never from a median alone."""
    from collections import Counter
    c = Counter(v)
    top, k = c.most_common(1)[0]
    med = int(np.median(v))
    mean = float(np.mean(v))
    near = min(SQUARE, key=lambda q: abs(q - mean))
    if k > len(v) / 2:
        n, basis = top, f"{k} of {len(v)} passes"
    elif abs(near - mean) <= 1.5 and max(v) - min(v) <= 4:
        n, basis = near, f"passes {min(v)}-{max(v)} centre on {mean:.1f}: {near}~ (boundary jitter)"
    else:
        n, basis = med, f"median of {len(v)} passes"
    odd = [x for x in v if min(abs(x - q) for q in SQUARE) >= 2]
    crooked = bool(len(odd) >= max(2, int(np.ceil(2 * len(v) / 3))) and max(odd) - min(odd) <= 2)
    return n, basis, crooked


def lag_periods(S: np.ndarray, max_lag: int = 170) -> dict:
    """How the music repeats, without cutting it into parts: the mean self-similarity along each diagonal (lag in
    beats). Peaks are the repetition periods. `round` is the long period (24 beats or more) that beats every other
    long peak by ROUND_MARGIN (fiddle-stepp: 104 beats, 0.64, next 0.30); None when several long periods tie
    (fiddle-jarrell: 48, 56 and 64 beats all 0.25-0.27, while 8 and 16 beats stand at 0.41 and 0.33).
    {peaks: [[lag, sim], ...] strongest first, baseline, unit, round, words}."""
    n = len(S)
    ls = np.array([float(np.mean(np.diag(S, L))) for L in range(1, min(n // 2 + 1, max_lag))])
    out = {"peaks": [], "baseline": None, "unit": None, "round": None, "words": None}
    if len(ls) < 8:
        return out
    base = float(np.median(ls[3:]))
    pk = [(L, float(ls[L - 1])) for L in range(4, len(ls) + 1)
          if ls[L - 1] == ls[max(0, L - 4):L + 3].max() and ls[L - 1] >= base + PEAK_MIN]
    pk.sort(key=lambda x: -x[1])
    out.update(peaks=[[L, r(v, 2)] for L, v in pk[:6]], baseline=r(base, 2))
    short = [x for x in pk if x[0] < 24]
    long_ = [x for x in pk if x[0] >= 24]
    if short:
        out["unit"] = short[0][0]
    if long_ and (len(long_) == 1 or long_[0][1] >= long_[1][1] + ROUND_MARGIN):
        out["round"] = long_[0][0]
    rep = ", ".join(f"{L} beats ({v:.2f})" for L, v in sorted(short[:2]))
    if out["round"]:
        out["words"] = f"the music comes back every {out['round']} beats (lag similarity {long_[0][1]:.2f}, baseline {base:.2f})"
    elif short:
        tie = ", ".join(str(L) for L, _ in sorted(long_[:3]))
        out["words"] = (f"the pitched parts repeat every {rep} (lag similarity; baseline {base:.2f})"
                        + (f", but no longer round stands out ({tie} beats score alike)" if long_ else ", and nothing longer repeats"))
    return out


def letter(i: int) -> str:
    return chr(ord("A") + i) if i < 26 else f"Z{i}"


def analyse(beats, pitched22: np.ndarray, sr: int, vocals22: np.ndarray | None = None,
            start: float = 0.0, end: float | None = None) -> dict:
    """The strain reader. beats: the song's beat times (s); pitched22: the pitched stems summed (no vocals,
    no drums), mono at sr. Returns
      {applies, why, parts: {A: {beats_median, beats_each, n, sung}}, order: ["A", "B", ...],
       round: {unit: [...], beats, seconds, rounds}, segments: [{part, start, end, beats, sung}],
       words: "A (16 beats) x2, B (16 beats) x2 ...", vocal_share, cover}"""
    b = np.asarray(beats, dtype=float)
    if end is not None:
        b = b[b < end]
    b = b[b >= start - 1e-6]
    no = {"applies": False, "why": "", "parts": {}, "order": [], "round": None, "segments": [], "words": None}
    if len(b) < 4 * MIN_SEG:
        return {**no, "why": f"only {len(b)} beats: too short to find parts"}
    F = beat_features(pitched22, sr, b)
    E = embed(F)
    S = E @ E.T
    n = len(b)
    bd = boundaries(novelty(S), n)
    segs = list(zip(bd[:-1], bd[1:]))
    lab = cluster(S, segs)
    segs, lab = split_doubles(S, segs, lab)
    # renumber letters by first appearance
    remap: dict[int, int] = {}
    for p in lab:
        remap.setdefault(p, len(remap))
    lab = [remap[p] for p in lab]
    letters = [letter(p) for p in lab]
    period = lag_periods(S)
    # vocals per beat
    vb = np.zeros(n, bool)
    if vocals22 is not None and np.abs(vocals22).max() > 1e-6:
        hop = int(0.05 * sr)
        m = min(len(vocals22), len(pitched22)) // hop
        lv = lambda x: 20 * np.log10(np.sqrt(np.mean(x[: m * hop].reshape(m, hop) ** 2, axis=1) + 1e-12))
        vdb, adb = lv(vocals22), lv(vocals22[: m * hop] + pitched22[: m * hop])
        # on: near the stem's own loud level AND a real part of the sound (a near-empty stem's residue is not a voice)
        on = (vdb > np.percentile(vdb, 99) - 18) & (vdb > adb - 15)
        tt = np.arange(m) * 0.05
        for i in range(n - 1):
            w = (tt >= b[i]) & (tt < b[i + 1])
            vb[i] = bool(w.any() and on[w].mean() >= 0.3)
    seg_out = []
    for (a, z), L in zip(segs, letters):
        t0 = float(b[a])
        t1 = float(b[z]) if z < n else float(b[-1] + np.median(np.diff(b[-8:])))
        sung = bool(vb[a:z].mean() >= SUNG_SHARE) if z > a else False
        seg_out.append({"part": L, "start": r(t0, 3), "end": r(t1, 3), "beats": int(z - a), "sung": sung})
    counts: dict[str, list[int]] = {}
    for sg in seg_out:
        counts.setdefault(sg["part"], []).append(sg["beats"])
    parts = {}
    for k, v in counts.items():
        n_, basis, crk = part_length(v)
        parts[k] = {"beats_median": int(np.median(v)), "beats~": n_, "beats_basis": basis, "crooked~": crk,
                    "beats_each": v, "n": len(v), "sung": sum(1 for sg in seg_out if sg["part"] == k and sg["sung"])}
    unit_letters, rounds = round_of(letters)
    rep = {k for k, v in parts.items() if v["n"] >= 2}
    cover = float(sum(sg["beats"] for sg in seg_out if sg["part"] in rep) / n)
    vshare = float(vb.mean())
    rb = int(np.sum([parts[L]["beats~"] for L in unit_letters])) if unit_letters else 0
    per = float(np.median(np.diff(b)))
    rd = {"unit": unit_letters, "beats": rb, "seconds": r(rb * per, 1), "rounds": r(rounds, 1),
          "lag_beats": period["round"]}
    crooked = sorted(k for k, v in parts.items() if v["crooked~"])
    words = _words(letters, parts, unit_letters, rounds, rb, per)
    ok_rep = len(rep) >= 1 and cover >= MIN_COVER and len(parts) >= 2
    ok_round = rounds >= MIN_ROUNDS
    # a round that comes back is the strong evidence; without one, only a few parts that cover nearly all
    # of a mostly instrumental piece (anthem-mongolia's five weakly separated parts in no repeating order: no)
    applies = bool(ok_rep and len(parts) <= 6 and (ok_round or (vshare < VOCAL_MAX and len(parts) <= 3 and cover >= 0.8)))
    why = (f"{len(parts)} parts, {cover:.0%} of the beats in parts that come back, round {''.join(unit_letters)} "
           f"x{rounds:.1f}, vocal stem on {vshare:.0%} of the beats")
    if not applies and period["words"]:
        # what CAN be said: how the music repeats, measured, without letters (fiddle-jarrell's square tune over a
        # one-chord band texture: its 16-beat units repeat, but do not separate into A and B on the pitched stems)
        why += f"; {period['words']}, so the parts are not lettered"
    return {"applies": applies, "why": why, "parts": parts, "order": letters, "round": rd,
            "segments": seg_out, "words": words, "vocal_share": r(vshare, 2), "cover": r(cover, 2),
            "crooked~": crooked, "period": period,
            "basis": "beat-level self-similarity of pitch classes + register of the pitched stems (vocals and "
                     "drums left out), parts clustered by aligned similarity"}


def _words(letters: list[str], parts: dict, unit: list[str], rounds: float, round_beats: int, per: float) -> str:
    """'3 parts: A (15 beats), B (17), C (23, crooked~); one round = A B A B A C (100 beats, ~48 s), played
    2.2 times' from the measured order."""
    if not letters:
        return ""
    def plen(k):
        v = parts[k]["beats_each"]
        lo, hi = min(v), max(v)
        n = parts[k].get("beats~", parts[k]["beats_median"])
        approx = "~" if "~" in str(parts[k].get("beats_basis") or "") else ""
        return f"{n}{approx} beats" + (f", passes measure {lo}-{hi}" if hi - lo >= 2 else "")
    head = f"{len(parts)} part{'s' if len(parts) != 1 else ''}: " + ", ".join(f"{k} ({plen(k)})" for k in sorted(parts))
    if rounds >= MIN_ROUNDS:
        return (f"{head}; one round = {' '.join(unit)} ({round_beats} beats, ~{round_beats * per:.0f} s), "
                f"played {rounds:.1f} times")
    return f"{head}; order {' '.join(letters)}"


def to_sections(st: dict, bars: list[dict], duration: float, min_gap_bars: int = 2) -> list[dict]:
    """Sections for form.py from a strain reading that applies: one section per part occurrence, its
    boundaries moved to the nearest bar line (the exact beat times stay in st["segments"]), labelled
    "part A" etc. Stretches before the first part / after the last one (a tune-up, applause) longer than
    min_gap_bars bars become their own unnamed sections ("before the tune" / "after the tune"). Sections
    tile [0, duration]."""
    starts = np.array([b["t0"] for b in bars])
    snap = lambda t: int(np.argmin(np.abs(starts - t)))
    segs = st.get("segments") or []
    cuts: list[tuple[int, str | None, dict | None]] = []
    if segs:
        i0 = snap(segs[0]["start"])
        if i0 >= min_gap_bars:
            cuts.append((0, "before the tune", None))
        for sg in segs:
            i = snap(sg["start"])
            if cuts and i <= cuts[-1][0]:
                continue
            cuts.append((i, f"part {sg['part']}", sg))
        j = snap(segs[-1]["end"])
        if len(bars) - j >= min_gap_bars and j > cuts[-1][0]:
            cuts.append((j, "after the tune", None))
    if not cuts or cuts[0][0] != 0:
        cuts.insert(0, (0, cuts[0][1] if cuts else None, cuts[0][2] if cuts else None))
        if len(cuts) > 1 and cuts[1][0] == 0:
            cuts.pop(1)
    out = []
    for k, (i, lab, sg) in enumerate(cuts):
        j = cuts[k + 1][0] if k + 1 < len(cuts) else len(bars)
        if j <= i:
            continue
        sec = {"id": f"sec_{len(out) + 1:02d}", "bar0": bars[i]["n"], "bar1": bars[j - 1]["n"],
               "start": bars[i]["t0"], "end": bars[j - 1]["t1"] if j < len(bars) else r(duration),
               "label": lab, "label_by": "strains: parts found by melodic + register repetition at the beat level",
               "pattern": sg["part"] if sg else None, "pattern_sim": None,
               "pattern_by": "strains (beat-level melody + register)" if sg else None}
        if sg:
            sec["strain"] = {"part": sg["part"], "beats": sg["beats"], "sung": sg["sung"],
                             "start": sg["start"], "end": sg["end"]}
        else:
            sec["label_by"] = "strains: outside the tune's parts"
        out.append(sec)
    if out:
        out[0]["start"] = 0.0
        out[-1]["end"] = r(duration)
    # unnamed edges get a letter of their own after the parts' letters
    used = sorted({s["pattern"] for s in out if s["pattern"]})
    nxt = len(used)
    for s in out:
        if s["pattern"] is None:
            s["pattern"], nxt = letter(nxt), nxt + 1
    return out
