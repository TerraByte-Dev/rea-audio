"""Compare two mono recordings of one event. Keep clock errors separate from acoustic delay."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
from scipy import fft, ndimage, signal

from .util import decode_native, publish_folder, resample, save_wav, write_json, write_text


def _db(x):
    return 10 * np.log10(np.maximum(x, 1e-16))


def _level(x, sr):
    hop = sr // 20
    power = (x[:len(x) // hop * hop].reshape(-1, hop) ** 2).mean(axis=1)
    return float(_db(np.percentile(power, 99)))


def _coarse(a, b, sr, limit):
    """Match changes in log energy at 5 ms resolution before searching individual samples."""
    step = round(sr / 200)

    def feature(x):
        x = x[:len(x) // step * step].reshape(-1, step)
        curve = _db((x ** 2).mean(axis=1))
        return curve - ndimage.uniform_filter1d(curve, 81)

    x, y = feature(a), feature(b)
    c = signal.correlate(y, x, method="fft")
    center = len(x) - 1
    radius = min(round(limit * sr / step), min(len(x), len(y)) // 2)
    lag = int(np.argmax(c[center - radius:center + radius + 1])) - radius
    return lag * step


def _lag(a, b, sr):
    """Positive lag means the same sound arrives later in B. Partially whiten the spectrum."""
    n = fft.next_fast_len(2 * len(a))
    p = fft.rfft(b, n) * fft.rfft(a, n).conj()
    mag = abs(p)
    cc = fft.irfft(p / (mag + mag.max() * .00005 + 1e-12) ** .85, n)
    radius = round(sr * .16)
    peaks = abs(np.r_[cc[-radius:], cc[:radius + 1]])
    i = int(peaks.argmax())
    score = float(peaks[i] / (np.mean(peaks ** 2) ** .5 + 1e-12))
    return i - radius, score


def _measure(a, b, sr, offset):
    start = max(0, -offset)
    stop = min(len(a), len(b) - offset)
    width = 2 * sr
    rows = []
    # Non-overlapping windows. Hold out every third window for checking the rate.
    for j in range((stop - start) // width):
        i = start + j * width
        x, y = a[i:i + width], b[i + offset:i + offset + width]
        lag, score = _lag(x, y, sr)
        if score < 8 or min(np.std(x), np.std(y)) < 1e-6:
            continue
        balance = _db(np.mean(x ** 2)) - _db(np.mean(y ** 2))
        rows.append(((i + width / 2) / sr, (lag + offset) / sr, score, balance, j % 3 == 1))
    return np.array(rows).reshape(-1, 5)


def _slope(t, y):
    # Limit the pairwise calculation on long sessions.
    stride = max(1, len(t) // 180)
    t, y = t[::stride], y[::stride]
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    keep = dt >= np.ptp(t) / 4
    return float(np.median((y[j] - y[i])[keep] / dt[keep]))


def _fit(rows, duration, balance_db):
    """Require a repeatable change on held-out windows before adjusting a clock."""
    t, y, _, level, held = rows.T
    train, test = held == 0, held == 1
    out = {"status": "abstain", "matched_windows": len(t), "check_windows": int(test.sum())}
    if len(t) < duration * .10 or train.sum() < 8 or test.sum() < 4 or np.ptp(t[train]) < .5 * duration:
        return dict(out, reason="insufficient matches across the session")

    # Two close microphones see opposite acoustic paths when the speakers trade turns.
    # Estimate within each path, keeping that difference out of the clock model.
    a, b = level - balance_db > 10, level - balance_db < -10
    paths = [train & a, train & b]
    split = all(g.sum() >= 4 for g in paths)
    if split:
        # Peak normalization is biased when one person barely speaks. Calibrate the
        # crossover from turns dominated by each side, without consulting a transcript.
        balance_db = float((np.percentile(level[paths[0]], 75) + np.percentile(level[paths[1]], 25)) / 2)
        a, b = level - balance_db > 10, level - balance_db < -10
        paths = [train & a, train & b]
        if any(g.sum() < 4 for g in paths):
            return dict(out, reason="not enough turns on both microphones")
        groups = [g for g in paths if np.ptp(t[g]) > .4 * duration and g.sum() >= 6]
    else:
        groups = [train]
    slope = float(np.median([_slope(t[g], y[g]) for g in groups])) if groups else 0.
    if not split:
        paths = [train]
    centers = np.array([np.median(y[g] - t[g] * slope) for g in paths])
    baseline = np.array([np.median(y[g]) for g in paths])
    choice = (level < balance_db).astype(int) if split else np.zeros(len(t), dtype=int)
    check = test & (a | b) if split else test
    if check.sum() < 4 or np.ptp(t[check]) < .45 * duration:
        return dict(out, reason="too few independent timing checks")
    pre = abs(y[check] - baseline[choice[check]])
    post = abs(y[check] - centers[choice[check]] - slope * t[check])
    before, after = np.median(pre), np.median(post)
    span = float(np.ptp(t[train]))
    # A constant offset costs less than forcing a rate fit through moving speakers.
    rate = (abs(slope) * span >= .001 and after < .7 * before
            and np.percentile(post, 80) < np.percentile(pre, 80) and after < .003)
    if abs(slope) > .001 or min(before, after) > .006:
        return dict(out, reason="unstable timing or too many competing arrivals")
    if rate:
        # One edit can resemble drift over the full session. Check both halves independently.
        half = t[train].mean()
        for side in (t < half, t >= half):
            segment = [g & side for g in groups if (g & side).sum() >= 5]
            if not segment or np.median([_slope(t[g], y[g]) for g in segment]) * slope <= 0:
                return dict(out, reason="inconsistent drift between halves")
    if not rate:
        centers, slope = baseline, 0.
    offset = float(centers.mean())
    # Retain sub-room offsets on close mics. Their acoustic midpoint need not be zero.
    if (split and abs(offset) < .012) or (not rate and abs(offset) < .001):
        offset = 0.
    path_ms = 1000 * (centers[0] - centers[-1])
    close = bool(split and 1 <= path_ms <= 50)
    return dict(out, status="rate" if rate else "offset" if offset else "steady",
                offset_ms=round(1000 * offset, 4), rate_ppm=round(slope * 1e6, 4),
                accumulated_ms=round(slope * duration * 1000, 3),
                balance_db=round(float(balance_db), 3), two_close_mics=close, path_difference_ms=round(float(path_ms), 3),
                fixed_error_ms=round(float(before * 1000), 4),
                fitted_error_ms=round(float((after if rate else before) * 1000), 4))


def _common(a, b, sr, fit):
    """Map B onto A's grid, retaining only recorded samples in the common interval."""
    ratio = 1 + fit["rate_ppm"] * 1e-6
    offset = round(sr * fit["offset_ms"] / 1000 / ratio)
    warped = resample(b, sr * ratio, sr)
    ai, bi = max(0, -offset), max(0, offset)
    n = min(len(a) - ai, len(warped) - bi)
    return a[ai:ai + n], warped[bi:bi + n], ai, bi


def _attenuate(a, b, sr, levels):
    """Lower only time-frequency regions where the other close mic dominates."""
    n = round(sr * .032 / 4) * 4
    options = dict(fs=sr, nperseg=n, noverlap=3 * n // 4)
    result = np.empty((2, len(a)), dtype=np.float32)
    # Process in bounded blocks with enough context for both the smoother and overlap-add.
    block = n * 256
    scales = 10 ** (-np.array(levels, dtype=np.float32) / 10)
    for start in range(0, len(a), block):
        end = min(len(a), start + block)
        lo, hi = max(0, start - 6 * n), min(len(a), end + 6 * n)
        spec = signal.stft(np.stack((a[lo:hi], b[lo:hi])), **options)[2]
        power = abs(spec) ** 2 * scales[:, None, None]
        local = ndimage.gaussian_filter(power, (0, 1.8, 1.7))
        wide = ndimage.gaussian_filter1d(power.sum(axis=1, keepdims=True), 2)
        # Leave similar levels alone. The floor bounds attenuation and preserves ambience.
        contrast = .70 * _db(local + 1e-9) + .30 * _db(wide + 1e-7)
        # Sound from the other seat arrives a little later and rings in the room.
        recent = ndimage.maximum_filter1d(contrast[::-1], 5, axis=-1, origin=2)
        dominance = np.clip((recent - contrast - 5) / 14, 0, 1)
        active = ndimage.maximum_filter1d(wide[::-1], 5, axis=-1, origin=2)
        audible = np.clip((_db(active) + 46) / 20, 0, 1)
        depth = dominance ** 2 * (3 - 2 * dominance)
        # For a clearly one-sided turn use a smooth broadband floor instead of
        # leaving isolated syllable fragments between the suppressed bands.
        turn = np.clip((_db(active) - _db(wide) - 11) / 9, 0, 1)
        depth = np.maximum(depth, turn ** 2 * (3 - 2 * turn))
        # A speaker's own consonants can trail a loud syllable on the other
        # track. Protect them when both close mics carry comparable direct sound.
        near = ndimage.maximum_filter1d(wide, 5, axis=-1)
        confidence = np.clip((_db(active) - _db(near) - 5) / 12, 0, 1)
        mask = 1 - .94 * ndimage.gaussian_filter(audible * confidence * depth, (0, 1.5, 1.25))
        clean = signal.istft(spec * mask, **options)[1]
        result[:, start:end] = clean[:, start - lo:end - lo]
    return result


def _read(src):
    data, sr = decode_native(src.resolve())
    if data.shape[1] != 1:
        raise ValueError("Supply two mono files. Split a stereo recorder into separate tracks first.")
    if sr < 8000 or len(data) < sr * 24 or not np.isfinite(data).all():
        raise ValueError("Use at least 24 seconds of finite audio at 8 kHz or above per mic.")
    return data[:, 0], sr


def _digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _verify_timing(a, b, sr, fit, rows, first):
    """Remeasure the output waveform, at the held-out times, before writing it."""
    before, after = [], []
    for t, lag, _, level, held in rows:
        i = round(t * sr) - first
        if not held or i < sr or i + sr > len(a):
            continue
        path = 0.
        if fit["two_close_mics"]:
            distance = level - fit["balance_db"]
            if abs(distance) <= 10:
                continue
            path = np.sign(distance) * fit["path_difference_ms"] / 2000
        actual, quality = _lag(a[i - sr:i + sr], b[i - sr:i + sr], sr)
        if quality >= 8:
            before.append(abs(lag - path))
            after.append(abs(actual / sr - path))
    if len(after) < max(3, fit["check_windows"] * .5) or np.median(after) >= np.median(before):
        return None
    return {"windows": len(after), "input_ms": round(float(np.median(before) * 1000), 4),
            "output_ms": round(float(np.median(after) * 1000), 4)}


def _protect_peaks(raw, clean, sr):
    """Bypass the edit around overloaded samples. Do not normalize the whole session."""
    count = 0
    pad = round(.02 * sr)
    for src, y in zip(raw, clean):
        hits = np.flatnonzero((abs(src) >= .999) | (abs(y) > 1) | (abs(src - y) > 1))
        if not len(hits):
            continue
        gaps = np.flatnonzero(np.diff(hits) > 4 * pad)
        for a, b in zip(np.r_[hits[0], hits[gaps + 1]], np.r_[hits[gaps], hits[-1]]):
            start, end = max(0, a - pad), min(len(y), b + pad + 1)
            y[start:end] = src[start:end]
            for edge in (slice(max(0, start - pad), start), slice(end, min(len(y), end + pad))):
                weight = np.linspace(0, 1, len(y[edge]), dtype=np.float32)
                if edge.start == end:
                    weight = weight[::-1]
                y[edge] += weight * (src[edge] - y[edge])
            count += 1
    return count


def _cue(kept, removed, sr):
    """Choose a six-second excerpt containing energy in both outputs, avoiding isolated peaks."""
    n = sr // 10

    def level(x):
        frames = x[:len(x) // n * n].reshape(-1, n)
        power = np.sqrt((frames ** 2).mean(axis=1))
        return np.convolve(np.minimum(power, np.percentile(power, 99)), np.ones(60), mode="valid")

    a, b = level(kept), level(removed)
    return int(np.argmax(np.minimum(a, 4 * b) * b) * n)


def _review(stage, src, tracks, sr, edit):
    """Render only short review excerpts, preserving gain across each A/B pair."""
    clips, sections = [], []
    first = edit["a_trim_samples"]

    def add(label, start, before, after, removed=None):
        name = f"clip{len(clips) + 1}"
        clips.append({"label": label, "start_a_s": round((start + first) / sr, 4)})
        gain = .74 / max(.001, float(abs(before).max()), float(abs(after).max()))
        versions = [("Before", before, gain), ("After", after, gain)]
        if removed is not None:
            boost = min(10., .74 / max(.001, float(abs(removed).max())) / gain)
            versions.append((f"Removed ×{boost:.1f}", removed, gain * boost))
        buttons = []
        for j, (text, data, scale) in enumerate(versions):
            file = f"{name}-{j}.wav"
            save_wav(stage / file, data * scale, sr)
            buttons.append(f'<button data-src="{file}">{text}</button>')
        position = (start + first) // sr
        sections.append(f'<section><h2>{label} <small>{position // 60}:{position % 60:02}</small></h2>'
                        + "".join(buttons) + "</section>")

    if "verification" in edit:
        # Compare the same reference time at both ends, preserving the original channel balance.
        length = min(len(tracks[0]), len(src[1]) - first)
        for label, point in (("Early mix", .1), ("Late mix", .85)):
            start = max(0, min(round(length * point), length - 6 * sr))
            s = slice(start, start + 6 * sr)
            raw = slice(first + start, first + start + 6 * sr)
            if len(src[1][raw]) == 6 * sr:
                add(label, start, (src[0][raw] + src[1][raw]) / 2, (tracks[0][s] + tracks[1][s]) / 2)
    if edit["bleed_reduced"]:
        import soundfile as sf

        for key, kept in zip("AB", tracks):
            removed = sf.read(stage / f"{key}-Removed.wav", dtype="float32")[0]
            start = _cue(kept, removed, sr)
            s = slice(start, start + 6 * sr)
            add(f"Mic {key} · spill", start, kept[s] + removed[s], kept[s], removed[s])
    edit["previews"] = clips
    write_text(stage / "Listen.html", """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>rea-audio / mics</title>
<style>
body{max-width:38rem;margin:8vh auto;background:#141615;color:#eeeae1;font:1rem/1.45 system-ui;padding:0 1rem}
h1{font-size:1.55rem}h2{font-size:1.2rem}small{float:right;font-weight:400;color:#c0c4bb}
audio{width:100%}section{border-top:1px solid #454747;padding:.5rem 0 1.4rem}
button{cursor:pointer;padding:.8rem;margin:0 .35rem .45rem 0;border:0;border-radius:.4rem;font:inherit;
color:inherit;background:#383936}span,button:hover{color:#fcbe68}
button[aria-pressed=true]{background:#fcbe68;color:#171812}p{color:#c8c9c4}
</style><h1>rea-audio <span>/ mics</span></h1>
<p>Six seconds per excerpt. Before and after share one playback gain. Switch within a row to keep your place.</p>
<audio controls></audio>""" + "".join(sections) + """
<script>
const player=document.querySelector('audio'),buttons=document.querySelectorAll('button');
let row;
buttons.forEach(b=>b.onclick=()=>{
  const time=row===b.parentNode&&!player.paused?player.currentTime:0;
  row=b.parentNode; player.src=b.dataset.src; player.currentTime=time; player.play();
  buttons.forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
});
</script></html>""")


def _save_edit(stage, x, y, sr, fit, levels, rows):
    a, b, first, second = _common(x, y, sr, fit)
    if len(a) < sr * 10:
        return {"status": "abstain", "reason": "insufficient common audio"}
    info = {"status": "written", "samples": len(a), "a_trim_samples": first,
            "b_trim_after_resampling": second, "bleed_reduced": fit["two_close_mics"]}
    if fit["status"] in ("rate", "offset"):
        measured = _verify_timing(a, b, sr, fit, rows, first)
        if measured is None:
            return {"status": "abstain", "reason": "output did not pass timing checks"}
        info["verification"] = measured
    if fit["two_close_mics"]:
        center = np.mean(levels)
        delta = fit["balance_db"] / 2
        clean = _attenuate(a, b, sr, [center + delta, center - delta])
        info["bypassed_peak_regions"] = _protect_peaks((a, b), clean, sr)
        removed = np.stack((a, b)) - clean
        if np.max(abs(clean)) > 1 or np.max(abs(removed)) > 1:
            return {"status": "abstain", "reason": "edit exceeds full scale"}
        info["addback_max_abs"] = max(float(np.max(abs(c + r - z)))
                                      for c, r, z in zip(clean, removed, (a, b)))
        for name, data in zip("AB", removed):
            save_wav(stage / f"{name}-Removed.wav", data, sr)
        a, b = clean
    elif fit["status"] == "steady":
        return {"status": "unchanged", "reason": "no supported correction"}
    elif np.max(abs(b)) > 1:
        return {"status": "abstain", "reason": "resampling exceeds full scale"}
    save_wav(stage / "A.wav", a, sr)
    save_wav(stage / "B.wav", b, sr)
    _review(stage, (x, y), (a, b), sr, info)
    return info


def write(ref: Path, other: Path, out: Path, *, repair=False):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    paths = [ref, other]
    for src in paths:
        if not src.is_file():
            raise ValueError(f"Supply a local microphone recording: {src}")
    hashes = [_digest(p) for p in paths]
    a, sr = _read(ref)
    b, rate = _read(other)
    b = resample(b, rate, sr)
    analysis_rate = min(16000, sr)
    x, y = (resample(z, sr, analysis_rate) for z in (a, b))
    levels = [_level(z, analysis_rate) for z in (x, y)]
    seed = _coarse(x, y, analysis_rate, 10)
    rows = _measure(x, y, analysis_rate, seed)
    duration = (min(len(x), len(y) - seed) - max(0, -seed)) / analysis_rate
    fit = _fit(rows, duration, levels[0] - levels[1])
    report = {"schema": "rea-audio/mics/1", "sha256": hashes, "sample_rate": sr,
              "analysis_rate": analysis_rate, "timing": fit, "edit": {"status": "off"}}
    table = ["time_a_s\tb_lag_ms\tpeak_to_rms\ta_minus_b_db\tset"]
    for t, lag, quality, level, held in rows:
        table.append(f"{t:.4f}\t{lag * 1000:.4f}\t{quality:.2f}\t{level:.2f}\t"
                     + ("check" if held else "fit"))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "mics"
        stage.mkdir()
        if repair:
            if fit["status"] == "abstain":
                report["edit"] = {"status": "abstain", "reason": fit["reason"]}
            else:
                report["edit"] = _save_edit(stage, a, b, sr, fit, levels, rows)
        write_text(stage / "windows.tsv", "\n".join(table) + "\n")
        write_json(stage / "mics.json", report)
        publish_folder(stage, out)
    return report
