"""Compare two bounces on one sample clock. Keep the actual null separate from listening gain."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf
from scipy import signal

from .util import SR, decode, decode_native, file_rate, publish_folder, resample, save_wav, write_json, write_text

BLOCK = SR // 10


def _dot(a, b):
    return float(np.einsum("ij,ij->", a, b, dtype="float64"))


def _blocks(a, b, block=BLOCK):
    return np.add.reduceat(np.einsum("ij,ij->i", a, b, dtype="float64"),
                           np.arange(0, len(a), block))


def _delay(a, b, sr=SR):
    """Vote across the performance, preserving even fully out-of-phase stereo."""
    n = min(len(a), len(b))
    bound = min(5 * sr, n // 3)
    width = min(2 * sr, n - 2 * bound)
    votes = np.zeros(2 * bound + 1)
    # Use energetic excerpts in up to five regions. Both directions cover long
    # silent leaders and edits concentrated near either edge.
    for x, y in ((a, b), (b, a)):
        idx = np.arange(0, n - width + 1, width)
        if idx[-1] != n - width:
            idx = np.append(idx, n - width)
        for group in np.array_split(idx, min(5, len(idx))):
            i = max(group, key=lambda j: _dot(x[j:j+width], x[j:j+width]))
            piece = x[i:i+width]
            window = np.pad(y[max(0, i-bound):i+width+bound],
                            ((max(0,bound-i),max(0,i+width+bound-len(y))), (0,0)))
            corr = sum(signal.correlate(v, u, 'valid', method='fft')
                       for u, v in zip(piece.T, window.T))
            votes += corr if x is a else corr[::-1]
    if not np.any(votes):
        raise ValueError("No common signal for alignment. Supply --offset-samples if the timing is known.")
    return int(np.argmax(abs(votes))) - bound


def _db(ratio):
    return 10 * math.log10(ratio) if ratio > 0 else None


def compare(a, b, *, offset=None, match=False, sr=SR):
    block = sr // 10
    if min(len(a), len(b)) < block or not all(np.isfinite(x).all() for x in (a,b)):
        raise ValueError("Use finite audio with at least 0.1 second in each input.")
    lag = _delay(a,b,sr) if offset is None else offset
    first, second = max(0, -lag), max(0, lag)
    n = min(len(a)-first, len(b)-second)
    if n < block:
        raise ValueError("The offset leaves less than 0.1 second in common.")
    x, y = a[first:first+n], b[second:second+n]
    aa, bb, ab = _blocks(x,x,block), _blocks(y,y,block), _blocks(x,y,block)
    norm = math.sqrt(float(aa.sum()*bb.sum()))
    corr = float(ab.sum()/norm) if norm else 0.
    if offset is None and abs(corr) < .55:
        raise ValueError("Weak alignment. These files may not share one render. If the background was played, "
                         "rendered or encoded again, try --robust. Otherwise specify --offset-samples.")
    # Median of signed projections prevents one loud edit biasing all the other blocks.
    active = bb > bb.max()*1e-5
    gain = 1.
    if match:
        if abs(corr) < .55 or not active.any():
            raise ValueError("No reliable common signal for level matching.")
        gain = float(np.median(ab[active]/bb[active]))
        if not 1e-4 <= abs(gain) <= 1e4:
            raise ValueError("Unstable level match. Omit --match-level.")
    y = y * np.float32(gain) if gain != 1 else y
    diff = x - y
    time = np.arange(0,n,block)
    size = np.minimum(n-time,block)
    energy = _blocks(diff,diff,block)
    power = energy/(diff.shape[1]*size)
    # Include both clocks. Never treat a trimmed head or missing tail as a change.
    places = []
    for j in np.argsort(-power):
        if not power[j] or len(places)==5:
            break
        tick = int(time[j])
        if all(abs(p['a_sample']-first-tick) >= sr for p in places):
            places.append(dict(a_sample=first+tick, b_sample=second+tick,
                               seconds_a=(first+tick)/sr, seconds_b=(second+tick)/sr,
                               frames=int(size[j]), rms_dbfs=_db(power[j])))
    warnings = []
    if abs(corr)<.9:
        warnings.append("The waveforms differ substantially. Check sync and drift before interpreting the null.")
    if corr<0:
        warnings.append("Opposite polarity detected." + ("" if gain<0 else " Try --match-level."))
    info = dict(format="audio-diff/1", rate_hz=sr, frames=n, offset_samples=lag,
                offset_method="estimated" if offset is None else "specified",
                start_a=first, start_b=second, omitted_end_a=len(a)-first-n,
                omitted_end_b=len(b)-second-n, correlation=corr, gain_b=gain,
                equation="A - gain_b * B", exact_null=bool(not energy.any()),
                relative_db=_db(energy.sum()/aa.sum()) if aa.sum() else None,
                rms_dbfs=_db(energy.sum()/(diff.shape[1]*n)), peak=float(abs(diff).max()),
                changes=places, warnings=warnings)
    return (x,y,diff), info


def _wav(x, scale, sr):
    """The page plays interleaved stereo: a mono clip is written to both sides."""
    x = np.repeat(x.reshape(len(x), -1), 2, 1)[:, :2] if x.ndim == 1 or x.shape[1] == 1 else x
    buf = io.BytesIO()
    sf.write(buf, x*scale, sr, format='WAV', subtype='PCM_16')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def _preview(tracks, info, at, sr=SR):
    first = info['start_a']
    n = info['frames']
    if at is None:
        peak = info['changes'][0]['a_sample']-first if info['changes'] else 0
        start = max(0, min(peak-3*sr, n-10*sr))
    else:
        if not math.isfinite(at) or not first/sr <= at < (first+n)/sr:
            raise ValueError("--at must lie in the overlap on A's clock.")
        start = round(at*sr)-first
    end = min(n, start+10*sr)
    if end-start < sr//10:
        raise ValueError("Choose a preview start at least 0.1 s before the end.")
    clips = [x[start:end] for x in tracks]
    def listen_gain(clip):
        rms = np.sqrt(_dot(clip,clip)/clip.size)
        return min(.10/max(1e-12,rms), .79/max(1e-12,float(abs(clip).max())))
    common = min(1., *(listen_gain(x) for x in clips))
    extra = 1.
    if abs(clips[-1]).max() > 1e-6:
        extra = max(1., min(100., listen_gain(clips[-1])/common))
    info['player'] = dict(start_a=first+start, start_b=info['start_b']+start,
                          frames=end-start, gain=common, difference_boost_db=20*math.log10(extra))
    data = dict(rate=sr, clip=[_wav(x, common*(extra if i==2 else 1), sr) for i,x in enumerate(clips)],
                boost=extra, begin=(first+start)/sr, delay=info['offset_samples'],
                gain=info['gain_b'], null=info['exact_null'], warning=' '.join(info['warnings']))
    html=Path(__file__).with_name('difference.html').read_text(encoding='utf8')
    return html.replace('__AUDIO__',json.dumps(data,allow_nan=False))


def _robust_preview(tracks, info, at, sr=SR):
    """The same player for the robust method: A, B on A's clock and what is only in A."""
    a, bw, only_a = tracks
    n = len(a)
    if at is None:
        peak = int(info['changes'][0]['seconds_a']*sr) if info['changes'] else 0
        start = max(0, min(peak-3*sr, n-10*sr))
    else:
        if not math.isfinite(at) or not 0 <= at < n/sr:
            raise ValueError("--at must lie inside A.")
        start = round(at*sr)
    end = min(n, start+10*sr)
    clips = [x[start:end] for x in (a, bw, only_a)]
    def listen_gain(clip):
        rms = np.sqrt(_dot(clip,clip)/clip.size)
        return min(.10/max(1e-12,rms), .79/max(1e-12,float(abs(clip).max())))
    common = min(1., listen_gain(clips[0]), listen_gain(clips[1]))
    extra = 1.
    if abs(clips[-1]).max() > 1e-6:
        extra = max(1., min(100., listen_gain(clips[-1])/common))
    info['player'] = dict(start_a=start, frames=end-start, gain=common, difference_boost_db=20*math.log10(extra))
    data = dict(rate=sr, clip=[_wav(x, common*(extra if i==2 else 1), sr) for i,x in enumerate(clips)],
                boost=extra, begin=start/sr, delay=info['time_map']['global_offset_samples'], gain=1.0, null=False,
                warning=' '.join(['Robust estimate: B is shown on A\'s clock; A − B plays what is only in A.']+info['warnings']))
    html=Path(__file__).with_name('difference.html').read_text(encoding='utf8')
    return html.replace('__AUDIO__',json.dumps(data,allow_nan=False))


def write_robust(a: Path, b: Path, out: Path, *, offset=None, at=None, strength=1.0):
    """Only in A / only in B when B's background is not a sample-exact copy (robust_diff.py)."""
    from . import robust_diff
    x, y = decode(a.resolve()), decode(b.resolve())
    rate = file_rate(a)                     # an estimate, made at 44.1 kHz and handed back at A's own rate
    (xa, bw, only_a, only_b), info = robust_diff.compare(x, y, offset=offset, strength=strength)
    info.update(format="audio-diff/robust-1", rate_hz=rate, a=a.name, b=b.name, frames=len(xa),
                changes=robust_diff.events(only_a), changes_only_in_b=robust_diff.events(only_b),
                equation="soft mask of A where A exceeds B (time-mapped, EQ- and level-matched, ±17 ms / ±2 bins tolerance)")
    player = _robust_preview((xa, bw, only_a), info, at)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'result'
        stage.mkdir()
        save_wav(stage/'Difference.wav',resample(only_a,SR,rate),rate,like=a)
        save_wav(stage/'OnlyInB.wav',resample(only_b,SR,rate),rate,like=a)
        save_wav(stage/'B-on-A-clock.wav',resample(bw,SR,rate),rate,like=a)
        write_text(stage/'Listen.html',player)
        write_json(stage/'diff.json',info)
        publish_folder(stage,out)
    return dict(folder=str(out), **info)


def write(a: Path, b: Path, out: Path, *, match=False, offset=None, at=None, robust=False, strength=1.0,
          stems=False, stems_a=None, stems_b=None, separator="htdemucs_6s"):
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    for path in (a,b):
        if not path.is_file():
            raise ValueError(f"Provide a local audio file: {path}")
    if stems or stems_a or stems_b:
        if bool(stems_a) != bool(stems_b):
            raise ValueError("Give both --stems-a and --stems-b, or use --stems to separate both files.")
        from . import stem_diff
        return stem_diff.write(a, b, out, stems_a=stems_a, stems_b=stems_b, strength=strength, at=at,
                               separator=separator)
    if robust:
        return write_robust(a, b, out, offset=offset, at=at, strength=strength)
    (x, sr), (y, sr_b) = decode_native(a.resolve()), decode_native(b.resolve())
    ch = max(x.shape[1], y.shape[1])
    x, y = (np.repeat(v, ch//v.shape[1], 1) for v in (x, y))
    # both files at A's own rate: a 48 kHz or 96 kHz null is taken on the samples as delivered
    tracks, info = compare(x, resample(y, sr_b, sr), offset=offset, match=match, sr=sr)
    info.update(a=a.name, b=b.name)
    if sr_b != sr:
        info["warnings"].append(f"B is {sr_b} Hz and A is {sr} Hz: B was converted, so the null cannot be exact.")
    player = _preview(tracks,info,at,sr)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'result'
        stage.mkdir()
        save_wav(stage/'Difference.wav',tracks[-1],sr,like=a if info['start_a'] == 0 else None)
        write_text(stage/'Listen.html',player)
        write_json(stage/'diff.json',info)
        publish_folder(stage,out)
    return dict(folder=str(out), **info)
