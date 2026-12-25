"""Locate repeated tones and test a single delayed-copy model on each channel."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np
from scipy import fft, signal

from .util import decode_native, publish_folder, save_wav, write_json, write_text


def _peaks(x, sr):
    """Sub-bin estimates from 80 ms Hann windows, one observation every 10 ms."""
    size, hop = round(.08 * sr), round(.01 * sr)
    if len(x) < size:
        return
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::hop]
    win = signal.windows.hann(size, sym=False).astype(np.float32)
    floor = max(1e-7, float(np.max(np.abs(x))) * 1e-3)
    for a in range(0, len(frames), 128):
        power = abs(fft.rfft(frames[a:a + 128] * win)) ** 2
        total = power.sum(axis=1)
        # Only local peaks carrying a substantial share of the whole window.
        mid = power[:, 1:-1]
        rows, bins = np.nonzero((mid > power[:, :-2]) & (mid >= power[:, 2:]) &
                                (mid > .08 * total[:, None]) & (mid > (floor * size / 4) ** 2))
        bins += 1
        left, center, right = (np.log(power[rows, bins + d] + 1e-30) for d in (-1, 0, 1))
        offset = .5 * (left - right) / np.minimum(left - 2 * center + right, -1e-7)
        hz = (bins + offset) * sr / size
        for i, f, share in zip(rows, hz, power[rows, bins] / total[rows]):
            if f >= 40:
                yield (a + int(i)) * hop / sr + .04, float(f), float(share)


def _tracks(points):
    """Follow stationary peaks across short level dips without following a pitch glide."""
    active = []
    for t, f, strength in points:
        for track in active[:]:
            if t - track[-1][0] > .041:
                active.remove(track)
                yield track
        for track in active:
            if abs(f - track[0][1]) <= max(5, f * .0025):
                break
        else:
            track = []
            active.append(track)
        track.append((t, f, strength))
    yield from active


def tones(x, sr):
    events = []
    for track in _tracks(_peaks(x, sr)):
        if len(track) < 4:
            continue
        times, freq, share = np.array(track).T
        hz = float(np.median(freq))
        if np.std(freq) > max(2, .001 * hz):
            continue
        events.append((hz, float(times[0]), float(times[-1]), float(np.median(share))))
    groups = []
    for item in sorted(events):
        if not groups or item[0] - groups[-1][0][0] > max(6, item[0] * .004):
            groups.append([])
        groups[-1].append(item)
    result = []
    for group in groups:
        # Mild drift can split one beep into adjacent tracks. Count contiguous time once.
        spans = []
        for f, a, b, s in sorted(group, key=lambda e: e[1]):
            # Bridge a brief dip within one analysis window when the pitch agrees.
            gap = a - spans[-1][2] if spans else np.inf
            if gap < .04 or (gap <= .065 and abs(f - spans[-1][0]) < max(2, f * .001)):
                prev, start, end, share = spans.pop()
                weight = (end - start) / (end - start + b - a)
                f = prev * weight + f * (1 - weight)
                s = share * weight + s * (1 - weight)
                a, b = start, max(b, end)
            spans.append((f, a, b, s))
        spans = [e for e in spans if e[2] - e[1] >= .055]
        sustained = [e for e in spans if e[2] - e[1] > .11]
        persistent = sum(b - a + .01 for _, a, b, _ in sustained) >= max(2, .3 * len(x) / sr)
        if persistent:
            spans = sustained
        else:
            spans = [e for e in spans if e[2] - e[1] <= .65 and e[3] >= (.2 if e[2] - e[1] > .11 else .32)]
            if len(spans) == 2 and any(b - a <= .11 for _, a, b, _ in spans):
                continue
            if len(spans) < 2 or spans[-1][1] - spans[0][1] < .75:
                continue
        result.append({"kind": "persistent" if persistent else "bursts",
                       "hz": round(float(np.median([e[0] for e in spans])), 1),
                       "events": [{"start_s": round(a - .005, 3), "end_s": round(b + .005, 3),
                                   "hz": round(f, 1)} for f, a, b, _ in spans]})
    return result


def _correlations(x, sr):
    """Whiten broad spectral shape before comparing fine delay structure across windows."""
    n = 3 * sr
    lo, hi = round(.03 * sr), round(.6 * sr)
    window = signal.windows.tukey(n, alpha=.06).astype(np.float32)
    nfft = fft.next_fast_len(2 * n)
    peak = np.max(abs(x))
    for a in range(0, len(x) - n + 1, n):
        z = x[a:a + n] * window
        if np.std(z) < max(1e-7, peak * .005):
            continue
        p = abs(fft.rfft(z, nfft)) ** 2
        floor = p.max() * 1e-7
        if np.count_nonzero(p > floor) < .08 * len(p):
            continue
        # The short-quefrency envelope retains formants but excludes the lags under test.
        ceps = fft.irfft(np.log(p + floor), nfft)
        cut = round(.012 * sr)
        ceps[cut:-cut + 1] = 0
        white = p / np.exp(fft.rfft(ceps).real)
        ac = fft.irfft(np.minimum(white, 12), nfft)
        yield ac[lo:hi + 1] / ac[0]


def echo(x, sr):
    frames = list(_correlations(x, sr))
    out = {"status": "abstain", "windows": len(frames)}
    if len(frames) < 3:
        return dict(out, reason="need three active broadband 3 s windows")
    med = np.median(frames, axis=0)
    i = int(abs(med).argmax())
    lag = i + round(.03 * sr)
    strength = abs(med[i])
    support = np.mean([row[i] * np.sign(med[i]) > max(.07, strength / 2) for row in frames])
    if strength < .10 or support < .7:
        return dict(out, reason="no consistent fixed delay")
    guard = round(.002 * sr)
    other = np.r_[med[:max(0, i - guard)], med[i + guard + 1:]]
    if np.max(abs(other)) > strength * .48:
        return dict(out, reason="competing delays")
    # For x = s + g * delayed(s), normalized autocorrelation is g / (1 + g**2).
    rho = float(med[i]) / (1 - lag / (2.91 * sr))
    if abs(rho) >= .48:
        return dict(out, reason="ambiguous copy level")
    gain = 2 * rho / (1 + np.sqrt(1 - 4 * rho * rho))
    return {"status": "candidate", "windows": len(frames), "support": round(float(support), 3),
            "delay_samples": lag, "delay_ms": round(1000 * lag / sr, 3), "gain": round(float(gain), 5)}


def invert(x, delay, gain):
    """Solve y[t] = x[t] - gain * y[t-delay] in independent runs of delay samples."""
    y = x.copy()
    for i in range(delay, len(y), delay):
        end = min(i + delay, len(y))
        y[i:end] -= gain * y[i - delay:end - delay]
    return y


def _reduce(x, reports, sr):
    estimates = [c["echo"] for c in reports]
    if any(e["status"] != "candidate" for e in estimates):
        return None, "no supported copy on every channel"
    if len({e["delay_samples"] for e in estimates}) != 1:
        return None, "channel delays disagree"
    if np.mean(abs(x) >= .999, axis=0).max() > .001:
        return None, "too many samples near full scale"
    y = np.empty_like(x)
    for i, e in enumerate(estimates):
        delay = e["delay_samples"]
        y[:, i] = invert(x[:, i], delay, e["gain"])
        # A second strong copy at the same lag or a residual of opposite sign
        # suggests that the one-copy model does not explain the recording.
        rows = list(_correlations(y[:, i], sr))
        if len(rows) < 3 or abs(np.median(rows, axis=0)[delay - round(.03 * sr)]) > .055:
            return None, "failed the residual delay check"
    if np.max(abs(y)) > 1 or np.max(abs(x - y)) > 1:
        return None, "edit would exceed full scale"
    return y, None


def _review(report):
    files = [("Source", "Source.wav")]
    if report["reduction"]["status"] == "written":
        files.extend([("Reduced", "Reduced.wav"), ("Removed", "Removed.wav")])
    players = "".join(f'<label><input type="radio" name="take" value="{p}"'
                      f'{" checked" if i == 0 else ""}> {label}</label>' for i, (label, p) in enumerate(files))
    rows = []
    for channel in report["channels"]:
        e = channel["echo"]
        note = (f'Possible copy at {e["delay_ms"]} ms, gain {e["gain"]:+.3f}'
                if e["status"] == "candidate" else e["reason"])
        rows.append(f'<p>Channel {channel["channel"]} · {note}</p>')
    if report["reduction"]["status"] == "abstain":
        rows.append(f'<p>Edit skipped · {report["reduction"]["reason"]}</p>')
    sections = []
    for channel in report["channels"]:
        for group in sorted(channel["tones"], key=lambda g: g["kind"]):
            events = group["events"]
            label = f'Ch {channel["channel"]} · {group["hz"]:.1f} Hz · {group["kind"]} ({len(events)})'
            buttons = "".join(f'<button data-start="{e["start_s"]}" data-end="{e["end_s"]}">'
                              f'{e["start_s"]:.3f} s &nbsp; {e["hz"]:.1f} Hz</button>' for e in events)
            expanded = " open" if group["kind"] == "bursts" else ""
            sections.append(f"<details{expanded}><summary>{label}</summary>{buttons}</details>")
    return """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>rea-audio / signals</title>
<style>
body{max-width:44rem;margin:auto;padding:0 1rem 4rem;font:1rem/1.5 system-ui;background:#111416;color:#edeae4}
header{position:sticky;top:0;background:#111416;padding:1rem 0;border-bottom:1px solid #535354}
h1{font-size:1.4rem;margin:0 0 .5rem}span{color:#ffc76c}label{margin-right:1em}audio{width:100%;margin-top:1rem}
summary{padding:1em 0;color:#ffc76c;cursor:pointer}
button{display:block;width:100%;text-align:left;color:inherit;background:none;padding:.8rem .25rem;
font:inherit;font-variant-numeric:tabular-nums;border:0;border-bottom:1px solid #333;cursor:pointer}
button:hover,button:focus{background:#31291d;color:#ffc76c}
</style><header><h1>rea-audio <span>/ signals</span></h1>""" + players + """
<audio controls preload="metadata" src="Source.wav"></audio></header>""" + "".join(rows) + """
<p>""" + ("Select a time to hear it in context." if sections else "No qualifying tone groups.") + "</p>" + "".join(sections) + """
<script>
const player=document.querySelector('audio');
let stop=Infinity;
player.ontimeupdate=()=>{if(player.currentTime>=stop){player.pause();stop=Infinity}};
document.querySelectorAll('button').forEach(b=>b.onclick=()=>{
  stop=Number(b.dataset.end)+.8;
  player.currentTime=Math.max(0,Number(b.dataset.start)-1.2);player.play();
});
document.querySelectorAll('input').forEach(r=>r.onchange=()=>{
  const time=player.currentTime, resume=!player.paused;
  player.src=r.value;player.currentTime=time;if(resume)player.play();
});
</script></html>"""


def write(src: Path, out: Path, *, reduce_echo: bool = False) -> dict:
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Output folder already exists: {out}")
    with src.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    x, sr = decode_native(src.resolve())
    if sr < 1000 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected nonempty finite audio at 1 kHz or above")
    channels, markers = [], []
    for i, z in enumerate(x.T, 1):
        groups = tones(z, sr)
        channels.append({"channel": i, "tones": groups, "echo": echo(z, sr)})
        for group in groups:
            for event in group["events"]:
                label = f'Ch {i} · {event["hz"]:.1f} Hz · {group["kind"]}'
                markers.append((event["start_s"], event["end_s"], label))
    markers.sort()
    reduced = None
    reduction = {"status": "off"}
    if reduce_echo:
        reduced, reason = _reduce(x, channels, sr)
        if reduced is None:
            reduction = {"status": "abstain", "reason": reason}
        else:
            removed = x - reduced
            reduction = {"status": "written", "addback_max_abs": float(np.max(abs(reduced + removed - x)))}
    report = {"schema": "rea-audio/signals/1", "sha256": digest, "sample_rate": sr, "samples": len(x),
              "channels": channels, "reduction": reduction}
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "signals"
        stage.mkdir()
        save_wav(stage / "Source.wav", x, sr)
        if reduced is not None:
            save_wav(stage / "Reduced.wav", reduced, sr, like=src)
            save_wav(stage / "Removed.wav", removed, sr, like=src)
        write_json(stage / "signals.json", report)
        write_text(stage / "labels.txt", "".join(f"{a:.3f}\t{b:.3f}\t{s}\n" for a, b, s in markers))
        write_text(stage / "Listen.html", _review(report))
        publish_folder(stage, out)
    return report
