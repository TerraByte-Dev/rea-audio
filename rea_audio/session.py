"""rea-audio session: a folder of raw tracks in, a prepped mix session out.

The hour before mixing, done and written down: every track named by what it is, sorted into coloured folders, checked
with `qc`, compared with every other track, placed on the timeline, and given a fader and a pan. Your files are never
changed: the project points at them.

  - what each track is comes from its file name, and from its sound only when the name says nothing ("Audio 17"). A
    guess from the sound is marked as a guess, and is never more than kick, drums or bass
  - microphones on the same source are found by cross-correlation: how far apart they are in time, and whether they
    cancel each other. A track that cancels gets its polarity button pressed; nothing is nudged unless you ask (--align)
  - a rough mix in the folder (or --match rough.wav) is taken apart: the faders and pans that rebuild it are solved
    from the audio and set. Without one the tracks keep the balance they came with, because a session exported at unity
    IS the producer's rough mix. --balance sets a plain starting balance by role instead
  - files stamped with a timecode go where the timecode says
  - every fault gets a marker on the timeline and, in SESSION.md, the command that repairs it

Writes Session.RPP (REAPER), Session.dawproject (Bitwig, Studio One, Cubase), SESSION.md, session.json and Rough.wav,
what the faders add up to.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np

from . import qc
from .util import (
    _riff_chunks,
    decode_native,
    publish_folder,
    resample,
    save_wav,
    write_json,
    write_text,
)

LOW = 11025                                 # rate of the working copies: balance and mic timing live below 5 kHz
SILENT_DB = -70.0                           # a track that never gets louder than this holds nothing
SHARP = 7.0                                 # two mics on one source. 7,092 pairs of unrelated recordings: 5.8 at most
CANCELS = -0.1                              # correlation below which a mic is turned around: 0.5 dB lost, 0.4 gained
HEADROOM = -6.0                             # the faders are trimmed together until the sum peaks here, in dBFS

# role: group, colour, level in LU against a lead vocal for --balance, words in a file name. First match wins, and the
# order matters: "bass drum" is a kick, "backing vocal" is not a lead, "lead gtr" is a guitar.
GROUPS = {"Drums": (214, 94, 60), "Bass": (178, 122, 232), "Guitars": (92, 168, 92), "Keys": (70, 150, 210),
          "Synths": (64, 176, 180), "Strings": (200, 160, 80), "Brass and winds": (220, 180, 60),
          "Vocals": (232, 92, 140), "Backing vocals": (236, 150, 180), "FX": (150, 150, 160),
          "Other": (130, 130, 130), "Reference": (90, 90, 90), "Empty": (70, 70, 70)}
ROLES = [
    ("click", "Reference", 0, r"click|metronome|cue mix|count ?in|smpte|ltc"),
    ("backing vocal", "Backing vocals", -8,
     r"bvs?|bgvs?|bv ?ox|backing|background vo\w*|harm|harms|harmony|harmonies|choir|gang|ad ?libs?|(vox|vocal|voc|vo?x) ?(dbl|double|dub)"),
    ("lead vocal", "Vocals", 0, r"vox|vocals?|voc|vo|lv|ldv|ldvox|lead ?v\w*|singer|rap|verse|dialog(ue)?|speech|voice|narrat\w+"),
    ("kick", "Drums", -3, r"kick|kik|kck|kk|bd|bass ?drum|k ?(in|out|sub)"),
    ("snare", "Drums", -4, r"snare|snr|sn|sd|snt|snb|side ?stick|rim|rimshot"),
    ("hat", "Drums", -14, r"hats?|hh|hi ?hats?|hihats?"),
    ("tom", "Drums", -8, r"toms?|floor|rack ?(tom|[12])|ft|rt"),
    ("overhead", "Drums", -9, r"oh|ohs|over ?heads?|cym|cyms|cymbals?|ride|crash"),
    ("percussion", "Drums", -11, r"perc|percs|percussion|shaker|tamb|tambourine|conga|congas|bongo|bongos|claps?|snaps?|cowbell|cabasa|triangle"),
    ("bass", "Bass", -4, r"bass|bs|sub|808|sub ?bass|b ?gtr"),
    ("guitar", "Guitars", -9, r"guitars?|gtrs?|gt|gtr|egtr|agtr|e ?gtr|a ?gtr|elec|electric|acoustic|ac|strat|tele|les ?paul|banjo|uke|ukulele|mandolin|riff"),
    ("keys", "Keys", -9, r"piano|pno|keys?|rhodes|wurli\w*|organ|hammond|b3|clav\w*|ep|epiano|celesta|harpsichord"),
    ("strings", "Strings", -10, r"strings?|str|violins?|vln|viola|vla|cello|celli|vc|quartet"),
    ("brass", "Brass and winds", -9, r"brass|horns?|trumpets?|tpt|trombones?|tbn|sax|saxes|alto|tenor|bari|flute|clarinet|oboe"),
    ("synth", "Synths", -9, r"synths?|syn|pads?|arps?|plucks?|saw|moog|juno|prophet|stab|stabs|bells?"),
    ("room", "Drums", -13, r"room|rooms|rm|amb|ambience|ambient|crotch|knee"),
    ("drums", "Drums", -2, r"drums?|drm|drms|kit|beat|break|breakbeat|drum ?loop"),
    ("fx", "FX", -14, r"fx|sfx|efx|riser|risers|impact|sweep|noise|atmos|reverse|swell|foley"),
    ("lead", "Synths", -8, r"lead|melody|hook|topline"),
    ("loop", "Drums", -8, r"loops?|top ?loop"),
    ("mix", "Reference", 0, r"mix|mixdown|rough|ref|reference|bounce|master|mstr|2 ?mix|2 ?trk|2 ?track|print|stereo ?out"),
]
WORDS = [(r, re.compile(rf"(?<![a-z])(?:{w})(?![a-z])")) for r, _g, _l, w in ROLES]
GROUP_OF = {r: g for r, g, _l, _w in ROLES} | {"other": "Other", "empty": "Empty"}
LEVEL_OF = {r: lv for r, _g, lv, _w in ROLES} | {"other": -9}
ORDER = {r: i for i, r in enumerate(["kick", "snare", "tom", "hat", "overhead", "room", "drums", "loop", "percussion"])}
CLOSE = [{"kick"}, {"snare"}, {"bass"}, {"guitar"}, {"tom"}]          # two mics on one of these are lined up by --align


# ------------------------------------------------------------------------------------------------ what a track is
def words(stem: str) -> str:
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", stem)                    # KickIn -> Kick In
    s = re.sub(r"[^0-9A-Za-z]+", " ", s).lower()
    return re.sub(r"(?<=[a-z]{3})(?=\d)|(?<=\d)(?=[a-z]{3})", " ", s).strip()     # gtr2 -> gtr 2, 01kick -> 01 kick


def role_from_name(stem: str) -> str | None:
    s = words(stem)
    for role, rx in WORDS:
        if rx.search(s):
            return role
    return None


def side_from_name(stem: str) -> tuple[str, str] | None:
    """("oh", "L") for "OH L", "OH-L", "OH.L", "06 OH_Left": the track number is not part of the name."""
    m = re.fullmatch(r"(.+?)[ _.\-]+(l|r|left|right)", stem.strip(), re.IGNORECASE)
    return (re.sub(r"^\d+ ", "", words(m[1])), m[2][0].upper()) if m else None


def role_from_sound(y: np.ndarray, sr: int = 22050) -> str | None:
    """kick, drums, bass or nothing: the three a machine can tell from the waveform without guessing."""
    import librosa
    half = sr // 2
    n = len(y) // half
    if n < 2:
        return None
    blocks = y[:n * half].reshape(n, half)
    power = (blocks ** 2).mean(1)
    z = blocks[power > power.max() * 1e-3][:80].ravel()
    if len(z) < sr:
        return None
    mag = np.abs(librosa.stft(z, n_fft=2048, hop_length=256))
    s = mag ** 2
    fr = librosa.fft_frequencies(sr=sr, n_fft=2048)
    share = s.sum(1) / s.sum()
    low, lowmid, high = share[fr < 120].sum(), share[(fr >= 120) & (fr < 400)].sum(), share[fr >= 2500].sum()
    harmonic, hits = librosa.decompose.hpss(mag)
    hit = float((hits ** 2).sum() / ((hits ** 2).sum() + (harmonic ** 2).sum()))
    env = 10 * np.log10(s.sum(0) / s.sum(0).max() + 1e-9)
    loud = env > np.percentile(env, 98) - 20
    rise = np.diff(env)[loud[1:]]
    attack = float(np.percentile(rise, 98)) if len(rise) else 0.0
    centre = float((fr * share).sum())
    if low > 0.75 and hit > 0.85 and centre < 120:
        return "kick"
    if low + lowmid > 0.9 and low > 0.5 and hit < 0.45 and centre < 200:
        return "bass"
    if hit > 0.45 and (attack > 4.5 or high > 0.5) and _sung(z, sr) < 0.1:
        return "drums"
    return None


def _sung(z: np.ndarray, sr: int, n: int = 1102, hop: int = 256) -> float:
    """The share of the sound that holds a pitch between 65 and 400 Hz for longer than 120 ms. Consonants look like drum
    hits; vowels do not."""
    k = (len(z) - n) // hop + 1
    f = np.lib.stride_tricks.sliding_window_view(z, n)[::hop][:k]
    f = f - f.mean(1, keepdims=True)
    power = (f ** 2).mean(1)
    win = np.hanning(n)
    ac = np.fft.irfft(np.abs(np.fft.rfft(f * win, 4096)) ** 2)
    own = np.fft.irfft(np.abs(np.fft.rfft(win, 4096)) ** 2)
    lags = slice(sr // 400, sr // 65)
    peak = (ac[:, lags] / (own[lags] / own[0]) / (ac[:, :1] + 1e-20)).max(1)
    live = power > power.max() * 10 ** -2.5
    runs = qc._runs((peak > 0.5) & live, int(0.12 * sr / hop) + 1)
    return float((runs[:, 1] - runs[:, 0]).sum() / max(1, live.sum())) if len(runs) else 0.0


# ------------------------------------------------------------------------------------------------ one track
def _timecode(path: Path) -> int | None:
    b = _riff_chunks(path).get(b"bext")
    return int.from_bytes(b[338:346], "little") or None if b and len(b) >= 346 else None


def _look(job) -> dict:
    """One file: qc, role, timecode, and a small stereo copy on disk for everything that compares tracks."""
    path, tmp = Path(job[0]), Path(job[1])
    rep = qc._one((str(path), str(path)))
    if "error" in rep:
        return {"path": str(path), "qc": rep, "error": rep["error"]}
    try:
        y, sr = decode_native(path)
    except (ValueError, OSError) as e:
        return {"path": str(path), "qc": rep, "error": str(e).splitlines()[0]}
    y = np.nan_to_num(y)
    st = y if y.shape[1] == 2 else np.repeat(y, 2, 1)
    low = resample(st, sr, LOW).astype(np.float32)
    np.save(tmp, low)
    name = role_from_name(path.stem)
    peak = 20 * math.log10(float(np.abs(y).max()) + 1e-12)
    guess = None
    if name is None and peak > SILENT_DB:
        side = int((st[:, 1] ** 2).sum() > (st[:, 0] ** 2).sum())    # one side: an out-of-polarity pair sums to nothing
        guess = role_from_sound(resample(st[:, side], sr, 22050))
    return {"path": str(path), "qc": rep, "rate": sr, "channels": y.shape[1], "samples": len(y), "peak_dbfs": peak,
            "timecode": _timecode(path), "role": name or guess or "other", "role_from": "name" if name else
            "sound" if guess else None, "low": str(tmp) + ".npy" if not str(tmp).endswith(".npy") else str(tmp)}


# ------------------------------------------------------------------------------------------------ mics on one source
def _spectra(y: np.ndarray, n: int = 4096) -> np.ndarray:
    k = len(y) // n
    if not k:
        return np.zeros((0, n // 2 + 1), np.complex64)
    from scipy import fft
    return fft.rfft(y[:k * n].reshape(k, n) * np.hanning(n).astype(np.float32), axis=1).astype(np.complex64)


def _pair(a: np.ndarray, b: np.ndarray, sr: int, n: int = 4096, most_ms: float = 40.0) -> dict | None:
    """Are these two microphones on one source? The delay of b behind a, and what they do to each other.

    PHAT weighting leaves one sharp peak when b is a delayed copy of a, however different the two tones are; two
    instruments playing the same beat have no such peak, only a low hill. The delay itself is then read where the two
    agree most (weighted by coherence), which a bass and its amp need: they share little above 1 kHz."""
    k = min(len(a), len(b))
    a, b = a[:k], b[:k]
    ea, eb = (np.abs(a) ** 2).sum(1), (np.abs(b) ** 2).sum(1)
    live = (ea > ea.max(initial=0) * 1e-5) & (eb > eb.max(initial=0) * 1e-5)
    if live.sum() < 6:
        return None
    a, b = a[live], b[live]
    f = np.fft.rfftfreq(n, 1 / sr)
    use = (f > 60) & (f < 4800)
    cross = np.where(use, (np.conj(a) * b).sum(0), 0)
    phat = cross / (np.abs(cross) + 1e-20 + 1e-3 * np.abs(cross).max())
    up = 8
    r = np.fft.irfft(phat, n * up) * up
    m = int(most_ms / 1000 * sr * up)
    r = np.concatenate([r[-m:], r[:m + 1]])
    at = int(np.argmax(np.abs(r)))
    near = np.abs(np.arange(len(r)) - at) < 0.001 * sr * up
    floor = float(np.sqrt(np.mean(r[~near] ** 2))) + 1e-12
    ma, mb = (np.abs(a) ** 2).sum(0), (np.abs(b) ** 2).sum(0)
    pa, pb = float(ma[use].sum()), float(mb[use].sum())
    agree = np.clip((np.abs(cross) ** 2 / (ma * mb + 1e-30) - 1 / len(a)) / (1 - 1 / len(a)), 0, 1)
    w = np.fft.irfft(agree * cross / (np.abs(cross) + 1e-30), n * up)
    w = np.concatenate([w[-m:], w[:m + 1]]) * near
    lag = (int(np.argmax(np.abs(w))) - m) / (sr * up)
    turn = np.exp(2j * np.pi * f * lag)
    rho = float(cross.real.sum() / math.sqrt(pa * pb + 1e-30))
    lined = float((cross * turn).real.sum() / math.sqrt(pa * pb + 1e-30))
    return {"lag_s": lag, "sharp": abs(float(r[at])) / floor, "peak": float(r[at]), "rho": rho, "rho_aligned": lined}


def relations(tracks: list[dict], lows: list[np.ndarray]) -> list[dict]:
    """Every pair of tracks that hears the same source."""
    ids = [i for i, t in enumerate(tracks) if t["group"] not in ("Reference", "Empty")]

    def mono(i):
        y = lows[i]
        flat = float(((y[:, 0] + y[:, 1]) ** 2).sum()) < 0.2 * float((y ** 2).sum())
        return _spectra(np.asarray(y[:, 0] if flat else y.mean(1)))
    out = []
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        spec = dict(zip(ids, pool.map(mono, ids), strict=True))
        pairs = [(i, j) for k, i in enumerate(ids) for j in ids[k + 1:]]
        for (i, j), r in zip(pairs, pool.map(lambda p: _pair(spec[p[0]], spec[p[1]], LOW), pairs), strict=True):
            if r and ((r["sharp"] > SHARP and abs(r["rho_aligned"]) > 0.08) or abs(r["rho"]) > 0.9995):
                out.append({"a": i, "b": j, "recorded": r["rho"], **r})
    return out


def _twins(a: np.ndarray, b: np.ndarray) -> bool:
    """The same recording twice: one is the other times a number, on both sides, to within -46 dB."""
    k = min(len(a), len(b))
    if abs(len(a) - len(b)) > LOW // 10:
        return False
    a, b = np.asarray(a[:k], np.float64), np.asarray(b[:k], np.float64)
    g = float((a * b).sum() / ((a * a).sum() + 1e-30))
    return float(((b - g * a) ** 2).sum()) < 2.5e-5 * float((b * b).sum())


def _families(n: int, rel: list[dict]) -> list[list[int]]:
    root = list(range(n))

    def top(i):
        while root[i] != i:
            i = root[i]
        return i
    for r in rel:
        root[top(r["a"])] = top(r["b"])
    out: dict[int, list[int]] = {}
    for i in range(n):
        out.setdefault(top(i), []).append(i)
    return [f for f in out.values() if len(f) > 1]


def polarity(tracks: list[dict], rel: list[dict], key: str = "rho") -> dict[int, dict]:
    """Which tracks to turn around so that microphones on one source add up. The overheads stay as they are if there
    are any, else the loudest track of the family; each other one is set against those already decided."""
    flips = {}
    for fam in _families(len(tracks), rel):
        pull = {(r["a"], r["b"]): r[key] for r in rel if r["a"] in fam and r["b"] in fam}
        level = {i: tracks[i]["qc"]["levels"]["rms_dbfs"] for i in fam}
        fam = sorted(fam, key=lambda i: (tracks[i]["role"] != "overhead", -level[i]))
        sign = {fam[0]: 1}
        for i in fam[1:]:
            ties = [(sign[j] * pull.get((i, j), pull.get((j, i), 0.0)), j) for j in sign]
            total = sum(v for v, _ in ties)
            worst, j = min(ties)
            sign[i] = -1 if total < CANCELS else 1
            if sign[i] < 0:
                flips[i] = {"against": j, "correlation": round(worst, 2),
                            "lost_db": round(10 * math.log10(max(1 + worst, 1e-3)), 1),
                            "gained_db": round(10 * math.log10(1 - worst), 1)}
    return flips


# ------------------------------------------------------------------------------------------------ the balance
def _shifted(y: np.ndarray, samples: float, n: int) -> np.ndarray:
    """y starting `samples` later (fractions allowed), cut or padded to n."""
    whole = math.floor(samples)
    frac = samples - whole
    if frac > 1e-3:
        from scipy import fft
        m = fft.next_fast_len(len(y) + 64, real=True)
        f = fft.rfftfreq(m)
        y = fft.irfft(fft.rfft(y, m, axis=0) * np.exp(-2j * np.pi * f * frac)[:, None], m, axis=0)[: len(y)]
    out = np.zeros((n, y.shape[1]), np.float32)
    a, b = max(0, whole), min(n, whole + len(y))
    if b > a:
        out[a:b] = y[a - whole:b - whole]
    return out


def find_offset(total: np.ndarray, ref: np.ndarray, sr: int = LOW) -> tuple[float, float]:
    """How much later (samples) the reference starts than the session, and how sure that is (peak over floor)."""
    from scipy import fft
    a, b = total.mean(1), ref.mean(1)
    n = fft.next_fast_len(len(a) + len(b), real=True)
    x = np.conj(fft.rfft(a, n)) * fft.rfft(b, n)
    f = fft.rfftfreq(n, 1 / sr)
    mag = np.abs(x)
    x = np.where((f > 60) & (f < 4500), x / (mag + 1e-3 * mag.max() + 1e-20), 0)
    r = np.abs(fft.irfft(x, n))
    k = int(np.argmax(r))
    p, q, s = r[k - 1], r[k], r[(k + 1) % n]
    off = 0.5 * (p - s) / (p - 2 * q + s) if p - 2 * q + s < 0 else 0.0
    lag = k + float(np.clip(off, -0.5, 0.5))
    return (lag if lag < n / 2 else lag - n), float(q / (np.sqrt(np.mean(r ** 2)) + 1e-20))


def _tone(model: np.ndarray, ref: np.ndarray, n: int = 1024, taps: int = 65) -> np.ndarray:
    """The EQ on the reference's master, as a short filter: what turns the model into the reference on average."""
    k = min(len(model), len(ref)) // n * 2 - 1
    win = np.hanning(n).astype(np.float32)[:, None]
    at = np.linspace(0, len(model) - n, min(k, 1500)).astype(int)
    sxy, sxx = 0, 0
    for i in at:
        x, y = np.fft.rfft(model[i:i + n] * win, axis=0), np.fft.rfft(ref[i:i + n] * win, axis=0)
        sxy = sxy + (np.conj(x) * y).sum(1)
        sxx = sxx + (np.abs(x) ** 2).sum(1)
    h = np.fft.fftshift(np.fft.irfft(sxy / (sxx + 1e-4 * sxx.max()), n))
    mid = n // 2
    return (h[mid - taps // 2:mid + taps // 2 + 1] * np.hanning(taps + 2)[1:-1]).astype(np.float32)


def solve(lows: list[np.ndarray], ref: np.ndarray, rounds: int = 3) -> tuple[np.ndarray, float]:
    """The gain of every track on each side that rebuilds `ref`: least squares on the waveforms, after a filter that
    keeps the bass from deciding everything. The EQ of the reference's master is found along the way, so that it isn't
    mistaken for a fader. Returns gains (tracks, 2), negative when a track is upside down in the reference, and the
    share of the reference they explain."""
    from scipy.signal import oaconvolve
    n, k = len(lows), min(len(ref), *(len(y) for y in lows))
    pick = np.arange(0, k, LOW * 20)
    if len(pick) > 9:                                                 # three minutes, spread over the song, are plenty
        pick = pick[np.linspace(0, len(pick) - 1, 9).astype(int)]
    rows = [np.concatenate([np.asarray(y[i:min(i + LOW * 20, k)], np.float32) for i in pick]) for y in lows]
    r = np.concatenate([ref[i:min(i + LOW * 20, k)] for i in pick]).astype(np.float32)

    def tilt(y):
        return np.diff(y, axis=0, prepend=y[:1]) + 0.05 * y
    rows, r = [tilt(y) for y in rows], tilt(r)
    gains, share, now = np.zeros((n, 2)), 0.0, rows
    for turn in range(rounds):
        left, power = 0.0, 0.0
        for side in range(2):
            t = np.stack([y[:, side] for y in now]).astype(np.float64)
            gram, rhs, rr = t @ t.T, t @ r[:, side].astype(np.float64), float(np.dot(r[:, side], r[:, side]))
            gram[np.diag_indices(n)] += 1e-6 * np.diag(gram).max(initial=0) + 1e-20
            g = np.linalg.solve(gram, rhs)
            gains[:, side] = g
            left += rr - 2 * float(g @ rhs) + float(g @ gram @ g)
            power += rr
        share = 1 - left / (power + 1e-20)
        if turn == rounds - 1 or share > 0.999:
            break
        model = sum(y * g.astype(np.float32) for y, g in zip(rows, gains, strict=True))
        h = _tone(model, r)
        now = [oaconvolve(y, h[:, None], "same", axes=0) for y in rows]
    return gains, share


# ------------------------------------------------------------------------------------------------ tempo
def tempo(y: np.ndarray, sr: int = LOW) -> float | None:
    """BPM of the whole session, or None when its hits do not keep to one."""
    import librosa
    hop = 64
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, n_fft=512, n_mels=40)
    env = env - env.mean()
    n = len(env)
    fps = sr / hop
    if n < 20 * fps or not env.any():
        return None
    ac = np.fft.irfft(np.abs(np.fft.rfft(env, 2 * n)) ** 2)[:n]
    ac = ac / (ac[0] * (1 - np.arange(n) / n) + 1e-12)

    def comb(bpm):                                       # a tempo holds at 1, 2, 4 and 8 beats, or it is not one
        lag = 60 * fps / bpm * np.array([1, 2, 4, 8])
        return float(np.interp(lag, np.arange(n), ac).mean()) if lag[-1] < n else -1.0
    grid = np.arange(60, 200, 0.05)
    score = np.array([comb(b) for b in grid])
    feel = np.exp(-0.5 * (np.log2(grid / 118) / 0.9) ** 2)            # between 70 and 140, take the likelier one
    k = int(np.argmax(score * feel))
    if score[k] < 0.15:
        return None
    lag = 60 * fps / grid[k]                             # then as fine as 32 beats of it allow
    fine = np.arange(grid[k] * 0.995, grid[k] * 1.005, 0.002)
    far = np.array([np.interp(60 * fps / b * np.array([8, 16, 32]), np.arange(n), ac).mean() for b in fine]
                   if lag * 32 * 1.01 < n else [comb(b) for b in fine])
    bpm = float(fine[int(np.argmax(far))])
    return round(bpm) + 0.0 if abs(bpm - round(bpm)) < 0.06 else round(bpm, 2)


# ------------------------------------------------------------------------------------------------ the project files
def _rpp(s: dict, tracks: list[dict]) -> str:
    """A REAPER project. Clip gain on the items, balance on the faders, 0 dB pan law so a pan reads as a balance."""
    from .remake.rpp import _f, _guid, _q
    bpm = s["tempo_bpm"] or 120.0
    L = ['<REAPER_PROJECT 0.1 "6.0/win64" 0', "  <NOTES 0 2"]
    L += [f"    |{ln}" for ln in ("Prepped by rea-audio session. SESSION.md says what was found and what was done.",
                                  "Markers are the places qc found something.")]
    L += ["  >", "  RIPPLE 0 0", "  AUTOXFADE 129", "  PEAKGAIN 1", "  PANLAW 1", "  PANMODE 3",
          f"  TIMEMODE {'1' if s['tempo_bpm'] else '0'} 5 -1 30 0 0 -1", "  CURSOR 0", f"  SAMPLERATE {s['rate_hz']} 1 0",
          f"  TEMPO {bpm:g} 4 4", "  PLAYRATE 1 0 0.25 4", "  MASTER_NCH 2 2", "  MASTER_VOLUME 1 0 -1 -1 1"]
    L += [f"  MARKER {i} {_f(m['at_s'], 6)} {_q(m['name'])} 0" for i, m in enumerate(s["markers"], 1)]

    def track(key, name, group, bus, items, vol=1.0, pan=0.0, mute=False, flip=False):
        r, g, b = GROUPS[group]
        gid = _guid("session", key)
        L.extend([f"  <TRACK {gid}", f"    NAME {_q(name)}", f"    PEAKCOL {0x1000000 | b << 16 | g << 8 | r}",
                  "    BEAT -1", "    AUTOMODE 0", f"    VOLPAN {vol:.8g} {pan:.6g} -1 -1 1",
                  f"    MUTESOLO {int(mute)} 0 0", f"    IPHASE {int(flip)}", f"    ISBUS {bus}", "    NCHAN 2", "    FX 1",
                  f"    TRACKID {gid}", "    MAINSEND 1 0", *items, "  >"])
    for n, t in enumerate(tracks):
        first = n == 0 or tracks[n - 1]["group"] != t["group"]
        last = n == len(tracks) - 1 or tracks[n + 1]["group"] != t["group"]
        folder = sum(q["group"] == t["group"] for q in tracks) > 1
        if folder and first:
            track("group " + t["group"], t["group"], t["group"], "1 1", [], mute=t["group"] in ("Reference", "Empty"))
        item = ["<ITEM", f"  POSITION {_f(t['at_s'])}", "  SNAPOFFS 0", f"  LENGTH {_f(t['samples'] / t['rate'] - t['skip_s'])}",
                "  LOOP 0", "  ALLTAKES 0", "  FADEIN 1 0 0 1 0 0 0", "  FADEOUT 1 0 0 1 0 0 0", "  MUTE 0 0", "  SEL 0",
                f"  IGUID {_guid('session item', t['path'])}", f"  NAME {_q(t['name'])}",
                f"  VOLPAN {t['clip_gain']:.8g} 0 1 -1", f"  SOFFS {t['skip_s']:g} 0", "  PLAYRATE 1 1 0 -1 0 0.0025", "  CHANMODE 0",
                f"  GUID {_guid('session take', t['path'])}",
                f"  <SOURCE {'FLAC' if t['media'].lower().endswith('.flac') else 'MP3' if t['media'].lower().endswith('.mp3') else 'VORBIS' if t['media'].lower().endswith('.ogg') else 'WAVE'}",
                f"    FILE {_q(t['media'])}", "  >", ">"]
        track(t["path"], t["name"], t["group"], "2 -1" if folder and last else "0 0", ["    " + ln for ln in item],
              t["fader"], t["pan"], t["muted"], t["flipped"])
    return "\n".join([*L, ">"]) + "\n"


def _dawproject(s: dict, tracks: list[dict]) -> str:
    """The same session as a DAWproject 1.0 document. It has no polarity button, so a flipped track says so."""
    a = quoteattr
    ids = iter(range(1, 1 << 30))
    n = lambda: f"id{next(ids)}"
    master = n()
    X = ['<?xml version="1.0" encoding="UTF-8" standalone="yes"?>', '<Project version="1.0">',
         '  <Application name="rea-audio" version="1"/>', "  <Transport>",
         f'    <Tempo unit="bpm" value="{s["tempo_bpm"] or 120.0:.6f}" id="{n()}" name="Tempo"/>',
         f'    <TimeSignature denominator="4" numerator="4" id="{n()}"/>', "  </Transport>", "  <Structure>"]

    def head(name, group, kind, role, ch, vol, pan, mute, to, pad, comment=None):
        r, g, b = GROUPS[group]
        note = f" comment={a(comment)}" if comment else ""
        tid, cid = n(), n()
        X.extend([(f'{pad}<Track contentType="{kind}" loaded="true" id="{tid}" name={a(name)} '
                  f'color="#{r:02x}{g:02x}{b:02x}"{note}>'),
                  f'{pad}  <Channel audioChannels="{ch}"' + (f' destination="{to}"' if to else "")
                  + f' role="{role}" solo="false" id="{cid}">',
                  f'{pad}    <Mute value="{str(mute).lower()}" id="{n()}" name="Mute"/>',
                  f'{pad}    <Pan max="1.000000" min="0.000000" unit="normalized" value="{(pan + 1) / 2:.6f}" id="{n()}" name="Pan"/>',
                  f'{pad}    <Volume max="2.000000" min="0.000000" unit="linear" value="{min(vol, 2.0):.6f}" id="{n()}" name="Volume"/>',
                  f"{pad}  </Channel>"])
        return tid, cid
    lanes, k = [], 0
    while k < len(tracks):
        group = tracks[k]["group"]
        run = [t for t in tracks if t["group"] == group]
        folder, to, pad = len(run) > 1, master, "    "
        if folder:
            _, to = head(group, group, "tracks", "submix", 2, 1.0, 0.0, group in ("Reference", "Empty"), master, pad)
            pad += "  "
        for t in run:
            say = "Flip the polarity of this track" if t["flipped"] else None
            tid, _ = head(t["name"] + (" (flip polarity)" if say else ""), group, "audio", "regular", t["channels"],
                          t["fader"] * t["clip_gain"], t["pan"], t["muted"], to, pad, say)
            X.append(f"{pad}</Track>")
            dur = t["samples"] / t["rate"]
            play = dur - t["skip_s"]
            ext = "" if t["copied"] else ' external="true"'
            lanes += [f'      <Lanes track="{tid}" id="{n()}">', f'        <Clips id="{n()}">',
                      (f'          <Clip time="{t["at_s"]:.9f}" duration="{play:.9f}" contentTimeUnit="seconds" playStart="{t["skip_s"]:.6f}" '
                      f"name={a(t['name'])}>"),
                      f'            <Audio channels="{t["channels"]}" duration="{dur:.9f}" sampleRate="{t["rate"]}" id="{n()}">',
                      f"              <File path={a(t['media'].replace(os.sep, '/'))}{ext}/>", "            </Audio>",
                      "          </Clip>", "        </Clips>", "      </Lanes>"]
        if folder:
            X.append("    </Track>")
        k += len(run)
    X += [f'    <Track contentType="audio" loaded="true" id="{n()}" name="Master">',
          f'      <Channel audioChannels="2" role="master" solo="false" id="{master}">',
          f'        <Volume max="2.000000" min="0.000000" unit="linear" value="1.000000" id="{n()}" name="Volume"/>',
          "      </Channel>", "    </Track>", "  </Structure>", f'  <Arrangement id="{n()}">',
          f'    <Lanes timeUnit="seconds" id="{n()}">', *lanes, "    </Lanes>"]
    if s["markers"]:
        X += [f'    <Markers timeUnit="seconds" id="{n()}">',
              *[f'      <Marker time="{m["at_s"]:.6f}" name={a(m["name"])}/>' for m in s["markers"]], "    </Markers>"]
    return "\n".join([*X, "  </Arrangement>", "  <Scenes/>", "</Project>"]) + "\n"


# ------------------------------------------------------------------------------------------------ the session
def files_in(folder: Path) -> list[Path]:
    return sorted((p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in qc.AUDIO
                   and not any(q.startswith(".") for q in p.relative_to(folder).parts)),
                  key=lambda p: [_natural(q) for q in p.relative_to(folder).with_suffix("").parts])


def _natural(s: str) -> list:
    return [(0, int(w), "") if w.isdigit() else (1, 0, w) for w in re.split(r"(\d+)", s.lower()) if w]


def _speed(tracks: list[dict], rate: int) -> None:
    """A file whose length is only right at another sample rate has the wrong rate in its header."""
    lengths = [t["samples"] / t["rate"] for t in tracks if t["rate"] == rate]
    if len(lengths) < 2:
        return
    usual = float(np.median(lengths))
    if sum(abs(v - usual) < 0.02 for v in lengths) < len(lengths) / 2:
        return
    for t in tracks:
        if t["rate"] != rate and abs(t["samples"] / t["rate"] - usual) > 0.05 and abs(t["samples"] / rate - usual) < 0.02:
            t["notes"].append(f"Its header says {t['rate'] / 1000:g} kHz, but it is only as long as the others at "
                              f"{rate / 1000:g} kHz: it plays at the wrong speed and pitch.")
            t["todo"].append((f"Wrong sample rate in the header: it plays at the wrong speed. Set it to {rate / 1000:g} kHz.",
                              qc._cmd("ffmpeg", "-i", t["path"], "-af", f"asetrate={rate}", "-ar", str(rate), "-c:a",
                                      "pcm_s24le", f"{Path(t['path']).stem}-{rate}.wav"), "fault"))


def prepare(src: Path, *, match: Path | None = None, balance: bool = False, align: bool = False,
            bpm: float | None = None, scratch: Path) -> tuple[dict, list[dict], np.ndarray]:
    """Everything `write` puts on disk: the session, its tracks in order, and the sum of the faders."""
    import multiprocessing
    paths = files_in(src)
    if match is not None:
        match = match.resolve()
        paths = [p for p in paths if p.resolve() != match]
    if not paths:
        raise ValueError(f"No audio files in {src}")
    jobs = [(str(p.resolve()), str(scratch / f"{i}.npy")) for i, p in enumerate([*paths, *([match] if match else [])])]
    with ProcessPoolExecutor(max(1, min(len(jobs), os.cpu_count() or 2, 8)),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        looked = list(pool.map(_look, jobs))
    bad = [t for t in looked if "error" in t]
    if match and looked[-1] in bad:
        raise ValueError(f"Can't read the rough mix: {looked[-1]['error']}")
    tracks = [t for t in looked if "error" not in t]
    if not [t for t in tracks if t["peak_dbfs"] > SILENT_DB]:
        raise ValueError("None of the files could be read, or all of them are silent." if bad else "Every file is silent.")
    lows = [np.load(t["low"], mmap_mode="r") for t in tracks]

    # ---- what each one is
    for t, p in zip(tracks, [Path(t["path"]) for t in tracks], strict=True):
        t.update(name=p.stem, notes=[], todo=[], muted=False, flipped=False, pan=0.0, fader=1.0, clip_gain=1.0, at_s=0.0,
                 nudge_s=0.0, skip_s=0.0)
        if t["role_from"] != "name" and p.parent != src.resolve():           # Drums/Audio 3.wav
            up = role_from_name(p.parent.name)
            if up and up != "mix":
                t["role"], t["role_from"] = up, "folder"
        if t["peak_dbfs"] <= SILENT_DB:
            t["role"], t["muted"] = "empty", True
            t["notes"].append("Nothing on it." if t["peak_dbfs"] <= -200 else
                              f"Nothing on it but noise at {t['peak_dbfs']:.0f} dBFS.")
        t["group"] = GROUP_OF[t["role"]]
        t["muted"] |= t["group"] == "Reference"
    if match:
        tracks[-1].update(role="mix", group="Reference", muted=True, role_from="you")
    live = [i for i, t in enumerate(tracks) if t["group"] not in ("Reference", "Empty")]
    if not live:
        raise ValueError("Every file here looks like a mix, a click or an empty track: nothing to prepare.")

    # ---- the format they share
    rates = [tracks[i]["rate"] for i in live]
    rate = max(set(rates), key=lambda r: (rates.count(r), r))
    for t in tracks:
        if t["rate"] != rate:
            t["notes"].append(f"{t['rate'] / 1000:g} kHz in a {rate / 1000:g} kHz session: the DAW converts it.")
    _speed(tracks, rate)

    # ---- where they sit
    coded = [t for t in tracks if t["timecode"]]
    starts = [t["timecode"] / t["rate"] for t in coded]
    placed = len(coded) > 1 and 0.0005 < max(starts) - min(starts) < 6 * 3600
    if placed:
        for t, s in zip(coded, starts, strict=True):
            t["at_s"] = s - min(starts)
        for t in tracks:
            if not t["timecode"]:
                t["notes"].append("No timecode, unlike the others: it sits at 0:00. Check where it belongs.")
    else:
        longest = max(tracks[i]["samples"] / tracks[i]["rate"] for i in live)
        for i in live:
            d = tracks[i]["samples"] / tracks[i]["rate"]
            if d < 0.5 * longest:
                tracks[i]["notes"].append(f"Only {qc._stamp(d)} long in a {qc._stamp(longest)} session: a loop, or a "
                                          "part that starts later? It sits at 0:00.")
    span = max(t["at_s"] + t["samples"] / t["rate"] for t in tracks)
    n = math.ceil(span * LOW) + 1
    if placed:
        lows = [_shifted(np.asarray(y), t["at_s"] * LOW, n) for y, t in zip(lows, tracks, strict=True)]

    # ---- who hears whom
    rel = relations(tracks, lows)
    same = [r for r in rel if abs(r["rho"]) > 0.9995 and _twins(lows[r["a"]], lows[r["b"]])]
    for r in same:
        a, b = tracks[r["a"]], tracks[r["b"]]
        if not a["muted"] and not b["muted"]:
            b["muted"] = True
            b["notes"].append(f"The same recording as {a['name']}" + ("" if r["rho"] > 0 else ", upside down")
                              + ": muted.")
    rel = [r for r in rel if not tracks[r["a"]]["muted"] and not tracks[r["b"]]["muted"]]
    if align:
        for r in rel:
            a, b = tracks[r["a"]], tracks[r["b"]]
            pair = {a["role"], b["role"]}
            if any(pair == c for c in CLOSE) and 2e-5 < abs(r["lag_s"]) < 0.012 and not (a["nudge_s"] or b["nudge_s"]):
                late, early, by = (b, a, r["lag_s"]) if r["lag_s"] > 0 else (a, b, -r["lag_s"])
                early["nudge_s"] = by
                early["notes"].append(f"Moved {by * 1000:.2f} ms later, onto {late['name']}.")
                r["rho"] = r["rho_aligned"]
    # ---- left and right halves of one thing
    halves: dict[str, dict[str, int]] = {}
    for i in live:
        side = side_from_name(tracks[i]["name"])
        if side and tracks[i]["channels"] == 1:
            halves.setdefault(side[0], {})[side[1]] = i
    for pair in halves.values():
        if set(pair) == {"L", "R"}:
            tracks[pair["L"]]["pan"], tracks[pair["R"]]["pan"] = -1.0, 1.0

    # ---- faders
    use = [i for i in live if not tracks[i]["muted"]]
    fit = None
    refs = [i for i, t in enumerate(tracks) if t["role"] == "mix" and t["peak_dbfs"] > SILENT_DB]
    ref = len(tracks) - 1 if match else refs[0] if len(refs) == 1 else None
    how = "kept"
    gain = np.ones(len(tracks))
    if ref is not None and not balance and len(use) > 1:
        rows = [_shifted(np.asarray(lows[i]), tracks[i]["nudge_s"] * LOW, n) for i in use]
        lag, sure = find_offset(np.sum(rows, 0), np.asarray(lows[ref]))
        target = _shifted(np.asarray(lows[ref]), -lag, n)
        g, share = solve(rows, target)
        fit = {"file": tracks[ref]["name"], "explained_pct": round(100 * max(share, 0.0), 1), "offset_s": round(lag / LOW, 4),
               "used": bool(sure > 20 and share > 0.5)}
        if fit["used"]:
            tracks[ref].update(at_s=max(0.0, -lag / LOW), skip_s=max(0.0, lag / LOW))
            how = "matched"
            for i, (left, right) in zip(use, g, strict=True):
                vol = max(abs(left), abs(right))
                gain[i] = vol
                if vol < 0.01 * np.abs(g).max():
                    tracks[i]["notes"].append(f"Not heard in {tracks[ref]['name']}: its fader is all the way down there.")
                else:
                    tracks[i]["pan"] = float(np.clip(round((abs(right) - abs(left)) / vol, 2), -1, 1))
                if left + right < 0 and vol > 0.05 * np.abs(g).max():
                    tracks[i]["flipped"] = True
                    tracks[i]["notes"].append(f"Polarity flipped, as it is in {tracks[ref]['name']}.")
        else:
            fit["why"] = "these tracks don't add up to it"
    if how != "matched":                                      # a matched rough has its polarities already
        for i, f in polarity(tracks, rel).items():
            tracks[i]["flipped"] = True
            tracks[i]["notes"].append(f"Polarity flipped: against {tracks[f['against']]['name']} it lost "
                                      f"{-f['lost_db']:.1f} dB, now the two gain {f['gained_db']:.1f} dB.")
    if balance:
        how = "by role"
        count = {r: sum(tracks[i]["role"] == r for i in use) for r in {tracks[i]["role"] for i in use}}
        for i in use:
            lu = tracks[i]["qc"]["levels"]["integrated_lufs"]
            if lu is not None:
                gain[i] = 10 ** ((LEVEL_OF[tracks[i]["role"]] - 10 * math.log10(count[tracks[i]["role"]]) - 18 - lu) / 20)

    # ---- the sum, trimmed as one
    for t in tracks:
        t["at_s"] += t["nudge_s"]
    span = max(t["at_s"] + t["samples"] / t["rate"] - t["skip_s"] for t in tracks)
    total = np.zeros((math.ceil(span * rate) + 1, 2), np.float32)
    for i in use:
        t = tracks[i]
        y, sr = decode_native(Path(t["path"]))
        y = resample(np.nan_to_num(y), sr, rate) if sr != rate else np.nan_to_num(y)
        y = y if y.shape[1] == 2 else np.repeat(y, 2, 1)
        at = round(t["at_s"] * rate)
        k = max(0, min(len(y), len(total) - at))
        side = np.array([min(1.0, 1 - t["pan"]), min(1.0, 1 + t["pan"])], np.float32)
        total[at:at + k] += y[:k] * side * np.float32(gain[i] * (-1 if t["flipped"] else 1))
    peak = float(np.abs(total).max()) + 1e-12
    top = float(max(gain[i] for i in use)) if how != "kept" else 1.0
    trim = 10 ** (HEADROOM / 20) / peak
    if how == "kept":
        trim = min(1.0, trim)
    for i in use:                                             # faders say the balance, clip gain carries the level
        tracks[i]["fader"], tracks[i]["clip_gain"] = float(gain[i] / top), float(trim * top)
    total *= np.float32(trim)

    # ---- what is left for a person
    markers = []
    for t in tracks:
        for f in t["qc"]["findings"]:
            if t["role"] == "empty" or f["severity"] == "note" or f.get("kind") == "level":
                continue                                      # a hot peak is a fader's business here
            if t["group"] == "Reference" and f["severity"] != "fault":
                continue
            t["todo"].append((f["what"], f.get("fix"), f["severity"]))
            if t["group"] != "Reference":
                short = f["what"].split(":")[0].split(" at ")[0].rstrip(".")
                markers += [{"at_s": round(t["at_s"] + a, 4), "name": f"{t['name']}: {short}"} for a in f.get("at_s", [])]
    cut = [t for t in tracks if any("tail is cut off" in w for w, _, _ in t["todo"])]
    ends = [round(t["at_s"] + t["samples"] / t["rate"], 1) for t in cut]
    if len(cut) > 2 and max(ends) - min(ends) < 0.2:          # one export range, not many accidents
        for t in cut:
            t["todo"] = [q for q in t["todo"] if "tail is cut off" not in q[0]]
        everyone = f"{len(cut)} tracks stop mid-sound at the same moment: the export range ended before the tails did."
    else:
        everyone = None
    markers = sorted(markers, key=lambda m: m["at_s"])[:200]
    pairs = [{"a": tracks[r["a"]]["name"], "b": tracks[r["b"]]["name"], "b_later_ms": round(1000 * r["lag_s"], 2),
              "correlation": round(r["recorded"], 2), "lined_up": round(r["rho_aligned"], 2)}
             for r in sorted(rel, key=lambda r: r["recorded"] - abs(r["rho_aligned"]))]
    lowsum = np.sum([_shifted(np.asarray(lows[i]), 0, n).mean(1) for i in use], 0) if not bpm else None
    order = list(GROUPS)
    tracks.sort(key=lambda t: (order.index(t["group"]), ORDER.get(t["role"], 50), _natural(t["name"])))
    named = [float(m[1]) for m in (re.search(r"(?<!\d)(\d{2,3}(?:\.\d+)?) ?bpm", p.name, re.IGNORECASE)
                                   for p in [src.resolve(), *paths]) if m]
    found = bpm or (named[0] if named else tempo(lowsum))
    info = {"format": "audio-session/1", "folder": str(src.resolve()), "rate_hz": rate, "seconds": round(span, 3),
            "tempo_bpm": found, "tempo_from": "you" if bpm else "the file names" if named else "the audio" if found else None,
            "balance": how, "rough_mix": fit, "timecode": placed, "trim_db": round(20 * math.log10(trim), 2),
            "sum": {"peak_dbfs": round(20 * math.log10(peak * trim), 1)},
            "unreadable": [{"file": Path(t["path"]).name, "why": t["error"]} for t in bad], "markers": markers, "mics": pairs,
            "together": [everyone] if everyone else []}
    return info, tracks, total


def _dbs(g: float) -> str:
    return "off" if g < 1e-4 else f"{20 * math.log10(g) + 0.0:+.1f}"


def _pan(p: float) -> str:
    return "C" if abs(p) < 0.02 else f"{'L' if p < 0 else 'R'}{abs(p) * 100:.0f}"


def markdown(s: dict, tracks: list[dict]) -> str:
    use = [t for t in tracks if t["group"] not in ("Reference", "Empty")]
    todo = sorted(((t, w, f, v) for t in tracks for w, f, v in t["todo"]), key=lambda q: q[3] != "fault")
    L = ["# Session", "",
         f"{len(use)} tracks, {s['rate_hz'] / 1000:g} kHz, {qc._stamp(s['seconds'])}, "
         + (f"{s['tempo_bpm']:g} BPM (from {s['tempo_from']})" if s["tempo_bpm"] else "no steady tempo found") + ".", ""]
    how = {"kept": "The balance is the one the files came with: every fader is at 0 dB.",
           "matched": f"The faders and pans rebuild {s['rough_mix']['file'] if s['rough_mix'] else ''}: together they explain "
                      f"{s['rough_mix']['explained_pct'] if s['rough_mix'] else 0:g}% of it. The rest is EQ, compression, "
                      "effects or tracks that aren't here.",
           "by role": "The faders are a plain starting balance by role, not a mix."}[s["balance"]]
    L += [how + f" Clip gain is {tracks_gain(use)} dB on every track, so that the sum peaks at "
          f"{s['sum']['peak_dbfs']:g} dBFS. Hear it in Rough.wav.", ""]
    if s["rough_mix"] and not s["rough_mix"]["used"]:
        L += [(f"{s['rough_mix']['file']} was not matched: {s['rough_mix'].get('why', '')} "
              f"(they explain {s['rough_mix']['explained_pct']:g}%)."), ""]
    if todo or s["together"]:
        L += ["## Check before you mix", "", *[f"- {w}" for w in s["together"]]]
        for t, w, f, v in todo:
            L.append(f"- {'FAULT ' if v == 'fault' else ''}**{t['name']}**: {w}" + (f"\n  `{f}`" if f else ""))
        L.append("")
    for u in s["unreadable"]:
        L += [f"- **{u['file']}** could not be read: {u['why']}", ""]
    done = [(t, x) for t in tracks for x in t["notes"]]
    if done:
        L += ["## Done, and worth knowing", "", *[f"- **{t['name']}**: {x}" for t, x in done], ""]
    if s["mics"]:
        L += ["## Microphones on the same source", "",
              ("Correlation is what they do to each other when summed as recorded: +1 adds up, -1 cancels. Lined up is the "
              "same with the delay taken out. The pairs with the most to gain come first."), "", "| | | Delay | Correlation | Lined up |", "|---|---|---|---|---|",
              *[f"| {m['a']} | {m['b']} | {m['b_later_ms']:+.2f} ms | {m['correlation']:+.2f} | {m['lined_up']:+.2f} |"
                for m in s["mics"][:15]], "",
              *([f"{len(s['mics']) - 15} more pairs in session.json.", ""] if len(s["mics"]) > 15 else [])]
    L += ["## Tracks", "", "| Track | What | Fader | Pan | LUFS | Peak | |", "|---|---|---|---|---|---|---|"]
    for t in tracks:
        lv = t["qc"].get("levels", {})
        mark = [m for m, on in (("polarity flipped", t["flipped"]), ("muted", t["muted"]),
                                (f"{len(t['todo'])} to check", t["todo"])) if on]
        what = t["role"] + (" (a guess from the sound)" if t["role_from"] == "sound" else "") if t["role"] != "other" else "?"
        lu = lv.get("integrated_lufs")
        L.append(f"| {t['name']} | {what} | {_dbs(t['fader'])} | {_pan(t['pan'])} | {'' if lu is None else f'{lu:.1f}'} | "
                 f"{'' if t['peak_dbfs'] < -150 else format(t['peak_dbfs'], '.1f')} | {', '.join(mark)} |")
    L += ["", ("Session.RPP opens in REAPER. Session.dawproject opens in Bitwig Studio, Studio One 6.5 and Cubase 14 or later; "
          "that format has no polarity button, so a track to flip says so in its name.")]
    return "\n".join(L) + "\n"


def tracks_gain(use: list[dict]) -> str:
    g = next((t["clip_gain"] for t in use if not t["muted"]), 1.0)
    return _dbs(g)


def write(src: Path, out: Path, *, match: Path | None = None, balance: bool = False, align: bool = False,
          copy: bool = False, bpm: float | None = None) -> dict:
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output folder: {out}")
    if not src.is_dir():
        raise ValueError(f"Provide the folder that holds the tracks: {src}")
    if match is not None and not match.is_file():
        raise ValueError(f"No such rough mix: {match}")
    if match is not None and balance:
        raise ValueError("--match and --balance both set the faders: use one")
    if bpm is not None and not 20 <= bpm <= 400:
        raise ValueError("--bpm must be between 20 and 400")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        scratch, stage = Path(tmp) / "scratch", Path(tmp) / "result"
        scratch.mkdir()
        stage.mkdir()
        info, tracks, total = prepare(src, match=match, balance=balance, align=align, bpm=bpm, scratch=scratch)
        taken: set[str] = set()
        for t in tracks:
            p = Path(t["path"])
            t["copied"] = copy
            t["media"] = str(p)
            if copy:
                name = p.name
                if name.lower() in taken:
                    name = f"{p.parent.name} {p.name}"
                while name.lower() in taken:
                    name = "_" + name
                taken.add(name.lower())
                (stage / "Media").mkdir(exist_ok=True)
                shutil.copy2(p, stage / "Media" / name)
                t["media"] = f"Media/{name}"
        write_text(stage / "Session.RPP", _rpp(info, tracks))
        with zipfile.ZipFile(stage / "Session.dawproject", "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("project.xml", _dawproject(info, tracks))
            z.writestr("metadata.xml", '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<MetaData>'
                       f"<Title>{escape(src.resolve().name)}</Title></MetaData>\n")
            if copy:
                for t in tracks:
                    z.write(stage / t["media"], t["media"], zipfile.ZIP_STORED)
        save_wav(stage / "Rough.wav", total, info["rate_hz"])
        keep = ("name", "path", "role", "role_from", "group", "rate", "channels", "samples", "peak_dbfs", "at_s", "fader",
                "clip_gain", "pan", "muted", "flipped", "notes")
        info["tracks"] = [{**{k: t[k] for k in keep}, "todo": [{"what": w, "fix": f, "severity": v} for w, f, v in t["todo"]],
                           "levels": t["qc"].get("levels")} for t in tracks]
        write_json(stage / "session.json", info)
        write_text(stage / "SESSION.md", markdown(info, tracks))
        publish_folder(stage, out)
    return {"folder": str(out), **info}
