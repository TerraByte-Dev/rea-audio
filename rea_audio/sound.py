"""Sound design: how the sounds themselves are built. The layer hardstyle, industrial and Thumper-style
music lives in. Every value here is a MEASURED PROXY of a production choice, not the choice itself:
"tail pitch 49 Hz (G1)" is measured; "the kick was tuned to the key" is an inference from it.

- kick: the typical kick, as the median of the strongest kicks aligned on their onsets, measured from
  drums + bass stems (Demucs often splits a distorted kick across both). Attack, pitch sweep
  (start -> tail Hz), tail note, length to -30 dB, distortion (share of energy above 300 Hz in the
  tail, where a clean sine kick has almost none).
- reverse bass: low-band energy between kicks that swells INTO the next kick instead of decaying
  after the last one (the hardstyle "reverse bass").
- sidechain pump: how far the non-drum music ducks on each beat (beat-folded level of the
  'other'+'piano'+'guitar' stems, max - min, dB).
- synth class: harmonic recipe of the lead layer where it is loud: odd/even harmonic balance and how
  smeared the harmonics are (saw, square, supersaw-like, sine-like). A proxy for the oscillator.
"""

from __future__ import annotations

import numpy as np

from .util import r

NOTE = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def hz_note(f: float) -> str | None:
    if not f or f <= 0:
        return None
    m = 69 + 12 * np.log2(f / 440.0)
    k = int(round(m))
    return f"{NOTE[k % 12]}{k // 12 - 1}"


def _db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-9))


def _lowpass(y, sr, hz):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, hz, btype="low", fs=sr, output="sos"), y)


def _highpass(y, sr, hz):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, hz, btype="high", fs=sr, output="sos"), y)


def typical_kick(y: np.ndarray, sr: int, onsets: list[float], win_s: float = 0.6, n_max: int = 64) -> np.ndarray | None:
    """Median of the strongest kicks, aligned to each one's own low-band peak."""
    L = int(win_s * sr)
    lo = _lowpass(y, sr, 200)
    clips = []
    for t in onsets:
        a = int(t * sr)
        if a < 0 or a + L > len(y):
            continue
        seg = y[a:a + L]
        pk = int(np.argmax(np.abs(lo[a:a + int(0.04 * sr)])))
        b = a + pk
        if b + L > len(y):
            continue
        clips.append((float(np.abs(lo[b])), y[b - int(0.004 * sr): b - int(0.004 * sr) + L]))
    if len(clips) < 4:
        return None
    clips.sort(key=lambda c: -c[0])
    stack = np.array([c[1] for c in clips[:n_max] if len(c[1]) == L])
    return np.median(stack, axis=0) if len(stack) >= 4 else None


def pitch_track(y: np.ndarray, sr: int, fmin=25.0, fmax=400.0, hop_s=0.005, win_s=0.08) -> tuple[np.ndarray, np.ndarray]:
    """Frame-wise dominant low frequency: unbiased autocorrelation (divided by overlap, so short lags
    are not favoured), first peak within 85% of the best, clamped parabolic refinement."""
    hop, win = int(hop_s * sr), int(win_s * sr)
    ts, fs = [], []
    lo = _lowpass(y, sr, fmax * 1.5)
    a, b = int(sr / fmax), min(int(sr / fmin), win // 2)
    for i in range(0, len(lo) - win, hop):
        x = lo[i:i + win]
        ts.append(i / sr + win_s / 2)
        if np.sqrt(np.mean(x ** 2)) < 1e-4:
            fs.append(np.nan)
            continue
        x = x - x.mean()
        ac = np.correlate(x, x, mode="full")[win - 1:] / (win - np.arange(win))
        seg = ac[a:b]
        if len(seg) < 3 or seg.max() <= 0:
            fs.append(np.nan)
            continue
        peaks = [j for j in range(1, len(seg) - 1) if seg[j] > 0 and seg[j] >= seg[j - 1] and seg[j] >= seg[j + 1]]
        if not peaks:
            fs.append(np.nan)
            continue
        best = max(seg[j] for j in peaks)
        j = next(j for j in peaks if seg[j] >= 0.85 * best)
        d = seg[j - 1] - 2 * seg[j] + seg[j + 1]
        off = float(np.clip(0.5 * (seg[j - 1] - seg[j + 1]) / d, -0.5, 0.5)) if d else 0.0
        fs.append(sr / (a + j + off))
    return np.array(ts), np.array(fs)


def kick_anatomy(kick: np.ndarray, sr: int) -> dict:
    env = np.abs(kick)
    from scipy.ndimage import maximum_filter1d
    env = maximum_filter1d(env, int(0.005 * sr))
    pk = int(np.argmax(env[: int(0.03 * sr)]))      # the attack is in the first 30 ms
    peak_db = _db(env.max())
    top = int(np.argmax(env))
    below = np.where(_db(env[top:]) < peak_db - 30)[0]
    pk_len = top
    length = (pk_len + (below[0] if len(below) else len(env) - top)) / sr
    ts, fs = pitch_track(kick, sr)
    good = ~np.isnan(fs)
    ts0, fs0 = pitch_track(kick[: int(0.08 * sr)], sr, fmin=60.0, fmax=500.0, hop_s=0.002, win_s=0.02)
    early = (ts0 < 0.03) & ~np.isnan(fs0)
    start = float(np.nanmedian(fs0[early])) if np.any(early) else None
    tail_mask = (ts > 0.08) & (ts < max(0.1, min(length, 0.45))) & good
    tail = float(np.nanmedian(fs[tail_mask])) if np.any(tail_mask) else None
    # sweep time: until within 10% of the tail pitch
    sweep = None
    if tail and start:
        settled = np.where(good & (ts > 0) & (np.abs(fs - tail) < 0.1 * tail))[0]
        sweep = float(ts[settled[0]]) if len(settled) else None
    # distortion = share of the body's energy above the kick's own 2nd harmonic (a THD-style ratio;
    # a clean sine kick scores ~0, a clipped/driven kick puts its 3rd, 5th, 7th... harmonics there)
    a = int(max(0.04, sweep or 0.0) * sr)
    b = int(max(a / sr + 0.05, min(length, 0.3)) * sr)
    seg = kick[a:b]
    tot = float(np.sum(seg ** 2)) or 1e-12
    cut = max(90.0, 2.0 * (tail or 50.0))
    high = float(np.sum(_highpass(seg, sr, cut) ** 2))
    dist = high / tot
    return {"attack_ms": r(pk / sr * 1000, 1), "length_ms": r(length * 1000, 0),
            "start_hz": r(start, 1) if start else None, "tail_hz": r(tail, 1) if tail else None,
            "tail_note": hz_note(tail) if tail else None, "sweep_ms": r(sweep * 1000, 0) if sweep else None,
            "distortion": r(dist, 3),
            # one word only when the number is clearly high: the ratio is unvalidated across genres
            # (snare/hat bleed in the drum stem lifts it too), so lower values stay a bare number
            "character": "heavily distorted" if dist > 0.15 else None,
            "long_tail": bool(length > 0.25),
            # the typical kick is cut from a fixed window: hitting its end means "at least this long"
            "length_capped": bool(length >= len(kick) / sr - 0.005)}


def reverse_bass(low: np.ndarray, sr: int, kicks: list[float]) -> dict:
    """Between consecutive kicks: does the low band swell into the next kick (reverse) or decay away?"""
    rises = []
    for a, b in zip(kicks[:-1], kicks[1:]):
        if not (0.15 < b - a < 1.2):
            continue
        ia, ib = int(a * sr), int(b * sr)
        seg = np.abs(low[ia + int(0.06 * sr): ib - int(0.01 * sr)])
        if len(seg) < 200:
            continue
        h = len(seg) // 2
        e1, e2 = np.sqrt(np.mean(seg[:h] ** 2)), np.sqrt(np.mean(seg[h:] ** 2))
        rises.append(_db(e2) - _db(e1))
    if len(rises) < 8:
        return {"detected": False, "share": None, "rise_db": None}
    rises = np.array(rises)
    share = float(np.mean(rises > 3))
    return {"detected": bool(share > 0.4), "share": r(share, 2), "rise_db": r(float(np.median(rises)), 1)}


def sidechain(music: np.ndarray, sr: int, beats: list[float]) -> dict:
    """Beat-folded level of the non-drum music: a pump is a dip right after each beat."""
    if len(beats) < 16:
        return {"depth_db": None}
    bins = 16
    acc = np.zeros(bins); cnt = np.zeros(bins)
    for a, b in zip(beats[:-1], beats[1:]):
        ia, ib = int(a * sr), int(b * sr)
        seg = music[ia:ib]
        if len(seg) < bins * 8:
            continue
        parts = np.array_split(seg, bins)
        acc += [np.sqrt(np.mean(p ** 2)) for p in parts]
        cnt += 1
    if cnt.max() == 0:
        return {"depth_db": None}
    prof = _db(acc / np.maximum(cnt, 1))
    depth = float(prof.max() - prof.min())
    dip_at = int(np.argmin(prof))
    return {"depth_db": r(depth, 1), "dip_at_beat_fraction": r(dip_at / bins, 2),
            "pumping": bool(depth > 3 and dip_at <= bins // 4),
            "profile_db": [r(x - prof.max(), 1) for x in prof]}


def synth_class(y: np.ndarray, sr: int, f0_hint: float | None = None) -> dict:
    """Harmonic recipe of a sustained layer: odd vs even harmonics and peak smear.
    saw: all harmonics ~1/n; square: odd only; supersaw: saw-like but smeared (detuned voices);
    sine-like: almost only the fundamental."""
    import librosa
    if np.sqrt(np.mean(y ** 2)) < 1e-4:
        return {"class": None}
    n = 16384
    S = np.abs(librosa.stft(y, n_fft=n, hop_length=n // 2))
    spec = np.median(S, axis=1)
    freqs = np.fft.rfftfreq(n, 1 / sr)
    band = (freqs > 60) & (freqs < 1200)
    f0 = f0_hint or float(freqs[band][np.argmax(spec[band])])
    if f0 <= 0:
        return {"class": None}
    amps, widths = [], []
    for h in range(1, 13):
        f = f0 * h
        if f > sr / 2 * 0.9:
            break
        w = (freqs > f * 0.97) & (freqs < f * 1.03)
        if not w.any():
            break
        seg = spec[w]
        amps.append(float(seg.max()))
        half = seg >= seg.max() / 2
        widths.append(float(half.sum()) / max(1, len(seg)))
    if len(amps) < 4:
        return {"class": None}
    a = np.array(amps) / (amps[0] or 1)
    odd = a[2::2].sum() if len(a) > 2 else 0  # h = 3, 5, ...
    even = a[1::2].sum()                       # h = 2, 4, ...
    rich = float(a[1:].sum())
    smear = float(np.mean(widths[1:6]))
    if rich < 0.3:
        cls = "sine-like"
    elif even < 0.35 * odd:
        cls = "square-like (odd harmonics)"
    elif smear > 0.45:
        cls = "supersaw-like (detuned, smeared)"
    else:
        cls = "saw-like (all harmonics)"
    return {"class": cls, "f0_hz": r(f0, 1), "even_odd_ratio": r(even / (odd or 1e-9), 2),
            "harmonic_richness": r(rich, 2), "smear": r(smear, 2)}


def tail_vs_key(tail_hz: float | None, tonic_pc: int | None) -> str | None:
    """Where the kick's tail note sits in the key: producers tune long kicks to the root."""
    if not tail_hz or tonic_pc is None:
        return None
    pc = int(round(69 + 12 * np.log2(tail_hz / 440.0))) % 12
    iv = (pc - tonic_pc) % 12
    return {0: "root", 7: "fifth", 5: "fourth", 3: "minor third", 4: "major third"}.get(iv, f"{iv} semitones above the root")


def analyse(stems: dict[str, np.ndarray], sr: int, drum_notes: list[dict], beats: list[float],
            sections: list[dict], tonic_pc: int | None = None) -> dict:
    out: dict = {"proxy": True}
    kicks = [n["start"] for n in drum_notes if n.get("voice") == "kick"]
    drums = stems.get("drums")
    both = drums + stems["bass"] if drums is not None and "bass" in stems else drums
    low_src = drums
    if drums is not None and len(kicks) >= 8:
        # Separation sometimes moves a heavy kick's low end into the bass stem (hardstyle). Use the
        # drums stem alone unless it holds under half of the kick's low end; then use drums + bass.
        kd, kb = typical_kick(drums, sr, kicks), typical_kick(both, sr, kicks)
        lowE = lambda k: float(np.sum(_lowpass(k[: int(0.3 * sr)], sr, 120) ** 2)) if k is not None else 0.0
        use_both = kb is not None and lowE(kd) < 0.5 * lowE(kb)
        k = kb if use_both else kd
        low_src = both if use_both else drums
        if k is not None:
            out["kick"] = kick_anatomy(k, sr)
            out["kick"]["tail_in_key"] = tail_vs_key(out["kick"]["tail_hz"], tonic_pc)
            out["kick"].update({"n_kicks": len(kicks),
                                "measured_on": "drums + bass stems (the kick's low end was split off)" if use_both else "drums stem"})
        out["reverse_bass"] = reverse_bass(_lowpass(both, sr, 200), sr, kicks)
        # four-on-the-floor: a kick on (nearly) every beat. When the kick was split across stems,
        # the drum-stem hit list misses it: find kicks again as onsets in the combined low band.
        b = np.array(beats)
        ks = np.sort(np.array(kicks))
        if len(b) > 8 and len(ks):
            j = np.clip(np.searchsorted(ks, b), 1, len(ks) - 1)
            near = np.minimum(np.abs(ks[j] - b), np.abs(ks[j - 1] - b))
            hit = near < 0.05
            if use_both:
                # the drum-stem hit list misses a kick that separation split off; test each beat
                # directly: does the low band (< 150 Hz, drums + bass) jump 6 dB within 40 ms?
                lo = _lowpass(both, sr, 150)
                hop = int(0.005 * sr)
                n = len(lo) // hop
                e = 20 * np.log10(np.sqrt(np.mean(lo[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9)
                def jumps(t):
                    i = int(t / 0.005)
                    if i < 8 or i + 8 >= n:
                        return False
                    return float(e[i - 2:i + 8].max() - e[i - 8:i - 2].mean()) >= 6.0
                hit = hit | np.array([jumps(t) for t in b])
                out["kick_onsets_from"] = "drum hits + low-band jumps on each beat (drums + bass stems)"
            near = np.where(hit, 0.0, 1.0)
            out["kick_on_beat_share"] = r(float(np.mean(hit)), 2)
            # the same, only where the drums actually play: a song-wide 40% can hide a drop that
            # has a kick on 59 of 64 beats (breakdowns without drums pull the average down)
            playing = [s for s in sections if (s.get("stems") or {}).get("drums", {}).get("on")]
            m = np.zeros(len(b), bool)
            for s in playing:
                m |= (b >= s["start"]) & (b < s["end"])
            if m.sum() > 8:
                out["kick_on_beat_share_where_drums_play"] = r(float(np.mean(near[m] < 0.05)), 2)
            loud = [s for s in sections if s.get("label") in ("drop", "chorus") and s.get("energy", 0) >= 0.7]
            m2 = np.zeros(len(b), bool)
            for s in loud:
                m2 |= (b >= s["start"]) & (b < s["end"])
            if m2.sum() > 8:
                out["kick_on_beat_share_in_loud_sections"] = r(float(np.mean(near[m2] < 0.05)), 2)
    music = sum((stems[s] for s in ("other", "piano", "guitar") if s in stems), np.zeros(1))
    if np.ndim(music) and len(music) > sr:
        out["sidechain"] = sidechain(music, sr, beats)
        loud = max(sections, key=lambda s: s.get("stems", {}).get("other", {}).get("db", -99), default=None)
        if loud is not None and "other" in stems:
            seg = stems["other"][int(loud["start"] * sr): int(loud["end"] * sr)]
            out["lead_synth"] = {**synth_class(seg, sr), "section": loud["id"]}
    return out
