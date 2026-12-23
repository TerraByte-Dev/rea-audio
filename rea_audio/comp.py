"""rea-audio comp: build one take from the best phrase of several.

Give it every take of a part. It aligns them all to one clock (`align`), cuts the part into phrases at the
quiet points every take shares, scores each take in each phrase for defects, and joins the best phrases with
short equal-power crossfades at those quiet points.

What counts against a take in a phrase:

- clipping: samples at or over -0.1 dBFS (in the take as recorded, before any gain);
- clicks: short high-band bursts (the same detector as `dialogue`);
- dropouts: stretches of 60 ms or more where the take is near silent (30 dB under its own typical level) and
  25 dB or more under the other takes while the part is playing;
- disagreement (three takes or more): how far the take's spectrum (40-band log-mel) sits from the median of
  all takes, in dB, over the worst 200 ms of the phrase. A wrong note, a cough, a noise burst, a
  bumped mic or a missed entry all show up here, because the other takes outvote it. With two takes there is no
  majority, so only the first three are judged.

The take with the lowest total wins each phrase. A new take wins only if it beats the previous phrase's take by
a clear margin, so the comp does not hop between near-equal takes. `--pick` overrides any phrase.

    rea-audio comp take1.wav take2.wav take3.wav -o comp
    rea-audio comp take1.wav take2.wav take3.wav --pick 1,3,3,2 -o comp

Writes Comp.wav (on the first take's clock, or --ref's), Aligned-<take>.wav for each take, comp.json (phrases,
every take's scores and the reasons), and COMP.md.

What it cannot judge: performance. Timing feel, emotion, tuning that every take shares, a phrase every take
gets wrong. The scores say which take is clean, not which is best sung. Read COMP.md, listen, and use --pick.
"""

from __future__ import annotations

import tempfile
from itertools import pairwise
from pathlib import Path

import librosa
import numpy as np
from scipy import ndimage

from . import align as al
from .dialogue import find_clicks
from .util import SR, decode_native, publish_folder, resample, save_wav, write_json, write_text

HOP = 512                     # scoring frame: 11.6 ms
GAP_DB, GAP_S = 18.0, 0.12    # a shared quiet point: 18 dB under the part's typical level for 120 ms
MIN_PHRASE_S, MAX_PHRASE_S = 1.5, 10.0
FADE_S = 0.02
WORST_S = 0.2                 # disagreement is judged on the worst 200 ms of a phrase
MARGIN = 1.0                  # a new take must beat the last phrase's take by this much to take over
WEIGHTS = {"clipping": 3.0, "clicks": 2.0, "dropouts": 4.0, "extra": 1.0, "disagreement": 1.0}


def _loud(x: np.ndarray) -> np.ndarray:
    m = x.mean(1) if x.ndim == 2 else x
    r = librosa.feature.rms(y=m.astype(np.float32), frame_length=2 * HOP, hop_length=HOP, center=True)[0]
    return 20 * np.log10(r + 1e-7)


def _logmel(x: np.ndarray) -> np.ndarray:
    m = x.mean(1) if x.ndim == 2 else x
    s = librosa.feature.melspectrogram(y=m.astype(np.float32), sr=SR, n_fft=2048, hop_length=HOP, n_mels=40,
                                       fmax=11000)
    return 10 * np.log10(s + 1e-10)


def phrases(louds: list[np.ndarray], n_samples: int) -> list[tuple[int, int]]:
    """Phrase edges (samples), cut at quiet points every take shares."""
    top = np.max(np.stack(louds), 0)
    active = top > np.percentile(top, 95) - 50
    typical = float(np.median(top[active])) if active.any() else float(np.median(top))
    quiet = ndimage.binary_opening(top < typical - GAP_DB, np.ones(max(1, int(GAP_S * SR / HOP))))
    lab, n = ndimage.label(quiet)
    cuts = [int(np.mean(np.flatnonzero(lab == k))) * HOP for k in range(1, n + 1)]
    edges = [0] + [c for c in cuts if 0 < c < n_samples] + [n_samples]
    # merge phrases that are too short into their neighbour
    merged = [edges[0]]
    for e in edges[1:-1]:
        if (e - merged[-1]) / SR >= MIN_PHRASE_S:
            merged.append(e)
    if (n_samples - merged[-1]) / SR < MIN_PHRASE_S and len(merged) > 1:
        merged.pop()
    merged.append(n_samples)
    # split phrases that are too long at their quietest point
    out = [merged[0]]
    for e in merged[1:]:
        while (e - out[-1]) / SR > MAX_PHRASE_S:
            a, b = out[-1] + int(MIN_PHRASE_S * SR), e - int(MIN_PHRASE_S * SR)
            fa, fb = a // HOP, b // HOP
            k = fa + int(np.argmin(top[fa:fb])) if fb > fa else (a + b) // 2 // HOP
            out.append(k * HOP)
        out.append(e)
    return list(pairwise(out))


def score(takes: list[np.ndarray], raw_clip: list[np.ndarray], edges: list[tuple[int, int]]) -> list[list[dict]]:
    """Per phrase, per take: each defect's measure and its weighted penalty."""
    louds = [_loud(t) for t in takes]
    n = min(len(v) for v in louds)
    louds = [v[:n] for v in louds]
    top = np.max(np.stack(louds), 0)
    active = top > np.percentile(top, 95) - 40
    typical = [float(np.median(v[active])) if active.any() else float(np.median(v)) for v in louds]
    mels = [_logmel(t)[:, :n] for t in takes]
    med = np.median(np.stack(mels), 0) if len(takes) >= 3 else None
    win = max(1, int(WORST_S * SR / HOP))

    def worst(v: np.ndarray) -> float:
        return float(ndimage.uniform_filter1d(v, min(win, len(v)), mode="nearest").max()) if len(v) else 0.0
    out = []
    for lo, hi in edges:
        fa, fb = lo // HOP, max(lo // HOP + 1, min(n, hi // HOP))
        row = []
        for k, t in enumerate(takes):
            seg = t[lo:hi]
            mono = seg.mean(1) if seg.ndim == 2 else seg
            clips = int(np.sum(raw_clip[k][lo:hi]))
            clicks = len(find_clicks(mono, SR)) if len(mono) > SR // 10 else 0
            others = np.median(np.stack([v for j, v in enumerate(louds) if j != k]), 0)
            hole = (louds[k][fa:fb] < others[fa:fb] - 25) & (louds[k][fa:fb] < typical[k] - 30) & active[fa:fb]
            hole = ndimage.binary_opening(hole, np.ones(max(1, int(0.06 * SR / HOP))))
            drop_s = float(hole.sum() * HOP / SR)
            d = {"clipping_samples": clips, "clicks": clicks, "dropout_s": round(drop_s, 3)}
            pen = {"clipping": WEIGHTS["clipping"] * min(5.0, np.log2(1 + clips)),
                   "clicks": WEIGHTS["clicks"] * min(5, clicks),
                   "dropouts": WEIGHTS["dropouts"] * min(5.0, drop_s / 0.05)}
            act = active[fa:fb]
            mk = mels[k][:, fa:fb]
            # extra: energy this take has that no other take has (a cough, a bump, a noise), worst 200 ms
            mo = np.max(np.stack([m[:, fa:fb] for j, m in enumerate(mels) if j != k]), 0)
            extra = np.where(mk > mo.max() - 60, np.maximum(0.0, mk - mo), 0.0).mean(0)
            d["extra_db"] = round(worst(np.where(act, extra, 0.0)), 2)
            if med is not None:
                mm = med[:, fa:fb]
                dev = np.where(np.maximum(mk, mm) > mm.max() - 60, np.abs(mk - mm), 0).mean(0)
                d["disagreement_db"] = round(worst(np.where(act, dev, 0.0)), 2)
            row.append({"measures": d, "penalty": pen})
        for key, name in (("extra_db", "extra"), ("disagreement_db", "disagreement")):
            if key not in row[0]["measures"]:
                continue
            vals = np.array([r["measures"][key] for r in row])   # against the takes' own typical spread
            base = float(np.median(vals))
            for r, v in zip(row, vals):
                r["penalty"][name] = WEIGHTS[name] * max(0.0, v - base)
        for r in row:
            r["penalty"] = {k: round(float(v), 2) for k, v in r["penalty"].items()}
            r["total"] = round(sum(r["penalty"].values()), 2)
        out.append(row)
    return out


def choose(scores: list[list[dict]], pick: list[int] | None = None) -> list[int]:
    chosen = []
    for i, row in enumerate(scores):
        if pick and i < len(pick) and pick[i] > 0:
            chosen.append(pick[i] - 1)
            continue
        totals = np.array([r["total"] for r in row])
        best = int(np.argmin(totals))
        if chosen and totals[chosen[-1]] <= totals[best] + MARGIN:
            best = chosen[-1]
        chosen.append(best)
    return chosen


def render(takes: list[np.ndarray], edges: list[tuple[int, int]], chosen: list[int], sr: int = SR) -> np.ndarray:
    """Chosen phrases joined with equal-power crossfades centred on each cut."""
    n = len(takes[0])
    f = int(FADE_S * sr)
    out = np.zeros_like(takes[0])
    for i, ((lo, hi), k) in enumerate(zip(edges, chosen)):
        w = np.zeros(n)
        a = max(0, lo - f // 2) if i else 0
        b = min(n, hi + f // 2) if i < len(edges) - 1 else n
        w[a:b] = 1.0
        if i:
            r = np.arange(min(f, n - a))
            w[a:a + len(r)] = np.sin(0.5 * np.pi * (r + 0.5) / f)
        if i < len(edges) - 1:
            r = np.arange(min(f, b))
            w[b - len(r):b] = np.cos(0.5 * np.pi * (r + 0.5) / f)
        out += takes[k] * (w[:, None] if out.ndim == 2 else w)
    return out


def _parse_pick(pick: str | None) -> list[int] | None:
    if not pick:
        return None
    try:
        return [int(v) if v.strip() not in ("", "-", "0") else 0 for v in pick.split(",")]
    except ValueError:
        raise ValueError("--pick is a comma list of take numbers per phrase, e.g. 1,3,-,2 (- keeps the score's "
                         "choice)") from None


def write(takes: list[Path], out: Path, *, ref: Path | None = None, pick: str | None = None):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    if len(takes) < 2:
        raise ValueError("Give at least two takes")
    for p in takes + ([ref] if ref else []):
        if not p.is_file():
            raise ValueError(f"Provide a local audio file: {p}")
    order = list(takes)
    if ref is not None:
        order = [ref] + [t for t in takes if t.resolve() != ref.resolve()]
    picks = _parse_pick(pick)
    if picks and any(p > len(order) for p in picks):
        raise ValueError(f"--pick names a take past the last one ({len(order)})")
    names = al._names(order)
    # every take at the reference's own rate; timing and scores are read from 44.1 kHz copies
    x, sr = decode_native(order[0].resolve())
    raw = [x.astype(np.float64)]
    for p in order[1:]:
        t, sr_t = decode_native(p.resolve())
        raw.append(resample(t, sr_t, sr).astype(np.float64))
    x, x_an = raw[0], resample(raw[0], sr, SR)

    def on_analysis_clock(hot: np.ndarray) -> np.ndarray:
        return hot if sr == SR else hot[np.minimum(np.arange(len(x_an)) * sr // SR, len(hot) - 1)]
    aligned, clip_masks, info_takes = [x], [on_analysis_clock(np.abs(x).max(1) >= 0.9886)], []
    info_takes.append({"take": order[0].name, "number": 1, "file": f"Aligned-{names[0]}.wav", "reference": True})
    for k, (p, y) in enumerate(zip(order[1:], raw[1:]), start=2):
        a = al.align(x_an, resample(y, sr, SR))
        w = resample(al.onto(a, y, sr), sr, sr, n=len(x))
        hot = (np.abs(y).max(1) >= 0.9886).astype(float)
        clip_masks.append(np.interp(a["map"] * sr / SR, np.arange(len(hot)), hot) > 0.5)
        if w.shape[1] != x.shape[1]:
            w = np.repeat(w, 2, 1) if x.shape[1] == 2 else w.mean(1, keepdims=True)
        aligned.append(w)
        info_takes.append({"take": p.name, "number": k, "file": f"Aligned-{names[k - 1]}.wav",
                           "offset_s": a["offset_s"], "tempo_ratio": a["tempo_ratio"], "stretched_s": a["stretched_s"]})
    # level-match every take to the reference over the moments both play
    heard = [resample(t, sr, SR, n=len(x_an)) for t in aligned]
    lr = _loud(heard[0])
    for k in range(1, len(aligned)):
        lk = _loud(heard[k])
        m = min(len(lr), len(lk))
        both = (lr[:m] > lr.max() - 40) & (lk[:m] > lk.max() - 40)
        g = float(np.clip(np.median(lr[:m][both] - lk[:m][both]), -12, 12)) if both.sum() > 10 else 0.0
        aligned[k], heard[k] = aligned[k] * 10 ** (g / 20), heard[k] * 10 ** (g / 20)
        info_takes[k]["gain_db"] = round(g, 2)
    edges = phrases([_loud(t) for t in heard], len(x_an))
    scores = score(heard, clip_masks, edges)
    chosen = choose(scores, picks)
    cuts = [min(len(x), round(lo * sr / SR)) for lo, _ in edges] + [len(x)]
    y = render(aligned, list(pairwise(cuts)), chosen, sr)
    peak = float(np.abs(y).max())
    if peak > 0.999:
        y = y * (0.999 / peak)
    ph = []
    for i, ((lo, hi), row, c) in enumerate(zip(edges, scores, chosen)):
        reasons = [_why(r) for r in row]
        ph.append({"phrase": i + 1, "from_s": round(lo / SR, 3), "to_s": round(hi / SR, 3), "take": c + 1,
                   "picked": bool(picks and i < len(picks) and picks[i] > 0),
                   "scores": [{"take": k + 1, "total": r["total"], **r["measures"], "why": w}
                              for k, (r, w) in enumerate(zip(row, reasons))]})
    info = {"format": "audio-comp/1", "rate_hz": sr, "takes": info_takes, "phrases": ph,
            "judged": ["clipping", "clicks", "dropouts", "extra"] + (["disagreement"] if len(order) >= 3 else []),
            "pick": ",".join(str(c + 1) for c in chosen)}
    md = ["# Comp", "", f"{len(order)} takes, {len(edges)} phrases, on {order[0].name}'s clock.", "",
          "| Phrase | Time | Take | " + " | ".join(f"Take {k + 1}" for k in range(len(order))) + " |",
          "|---|---|---|" + "---|" * len(order)]
    for p in ph:
        cells = [f"{s['total']:g}" + (f" ({s['why']})" if s["why"] else "") for s in p["scores"]]
        md.append(f"| {p['phrase']} | {p['from_s']:.2f}-{p['to_s']:.2f} s | **{p['take']}**"
                  f"{' (picked)' if p['picked'] else ''} | " + " | ".join(cells) + " |")
    md += ["", "Lower is cleaner. " + ("Disagreement is each take's distance from the median of all takes."
                                       if len(order) >= 3 else
                                       "With two takes there is no majority, so a wrong note can't be told from "
                                       "the right one: add a third take, or choose by ear with --pick."),
           f"To change a phrase, re-run with --pick {info['pick']} and edit that position.",
           "The scores find clean takes, not the best performance: listen before you commit."]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        save_wav(stage / "Comp.wav", y, sr, like=order[0])
        for t, w in zip(info_takes, aligned):
            save_wav(stage / t["file"], w, sr, like=order[0])
        write_json(stage / "comp.json", info)
        write_text(stage / "COMP.md", "\n".join(md) + "\n")
        publish_folder(stage, out)
    return dict(folder=str(out), **info)


def _why(r: dict) -> str:
    m, p = r["measures"], r["penalty"]
    bits = []
    if m["clipping_samples"]:
        bits.append(f"{m['clipping_samples']} clipped samples")
    if m["clicks"]:
        bits.append(f"{m['clicks']} click{'s' if m['clicks'] > 1 else ''}")
    if m["dropout_s"]:
        bits.append(f"{m['dropout_s'] * 1000:.0f} ms dropout")
    if p.get("extra", 0) >= 2:
        bits.append(f"{p['extra']:.1f} dB of sound no other take has")
    if p.get("disagreement", 0) >= 2:
        bits.append(f"{p['disagreement']:.1f} dB off the other takes")
    return ", ".join(bits)
