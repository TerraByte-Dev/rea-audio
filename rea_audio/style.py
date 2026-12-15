"""Style / genre tags: Essentia's Discogs-EffNet embedding + the genre_discogs400 head, on CPU.

What it answers: "what is this called?", so a non-musician can search for tutorials, presets and
sample packs. Output is 400 Discogs styles ("Electronic---Hardstyle"), averaged over the track.

Models (Alonso-Jimenez, Serra, Bogdanov, ISMIR 2022; https://essentia.upf.edu/models/), licence
CC BY-NC-SA 4.0 (personal use only). Never downloaded by this code: `rea-audio doctor` / setup.md
say where they go (config.MODELS / "essentia").
  - discogs-effnet-bsdynamic-1.onnx: mel patches -> 1280-d embedding (+ its own 400-style output,
    unused: the head below is the documented classifier).
  - genre_discogs400-discogs-effnet-1.pb: one dense layer, sigmoid(emb @ W.T + b), W 400x1280.
    Published only as a TensorFlow graph; its two constants are read straight out of the protobuf
    (no TensorFlow), checked against the graph's own op list on 2026-12-11.

Input features are a numpy port of Essentia's TensorflowPredictEffnetDiscogs (frame 512, hop 256,
patch 128 frames, patch hop 62, lastPatchMode discard) and TensorflowInputMusiCNN (16 kHz mono,
symmetric Hann not normalised, |FFT|^2, 96 Slaney-mel bands 0-8000 Hz with unit_tri weights,
log10(1 + 10000 x)); FrameCutter zero-centred (first frame centred on sample 0, zero padded).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import config

SR, FRAME, HOP, BANDS = 16000, 512, 256, 96
PATCH, PATCH_HOP = 128, 62
EMBED_ONNX = "discogs-effnet-bsdynamic-1.onnx"
HEAD_PB = "genre_discogs400-discogs-effnet-1.pb"
HEAD_JSON = "genre_discogs400-discogs-effnet-1.json"
FILES = {  # name: (bytes, sha256), as downloaded from essentia.upf.edu/models on 2026-12-11
    EMBED_ONNX: (18027718, "a280825b334797cf677939db8cd5762c0392aedd0ca6415dbc1cd083f045e43c"),
    HEAD_PB: (2057977, "3885ba078a35249af94b8e5e4247689afac40deca4401a4bc888daf5a579c01c"),
    HEAD_JSON: (14951, "2d367319d9b782ffa10f69abf0e805b3ac4e10899025e5bdbaceda3919b243e0"),
}
MODEL = "discogs-effnet-bsdynamic-1 + genre_discogs400-discogs-effnet-1 (Essentia)"
LICENCE = "CC BY-NC-SA 4.0 (Essentia models, MTG-UPF): personal, non-commercial use"
CAVEAT = ("Discogs style tags, learned from how releases are labelled on Discogs (release-level, not per song). "
          "Scores are independent 0-1 activations averaged over ~2 s windows, not probabilities, so several "
          "can be high at once and they need not sum to 1. Use the top names as search terms for tutorials, "
          "presets and sample packs; neighbouring styles (e.g. hardstyle / hard trance / gabber) blur.")


def model_dir() -> Path:
    return config.MODELS / "essentia"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def missing() -> list[str]:
    """Model files that are absent or whose size differs from the recorded one (cheap check)."""
    d = model_dir()
    return [n for n, (size, _) in FILES.items() if not (d / n).is_file() or (d / n).stat().st_size != size]


def verify() -> dict[str, bool]:
    d = model_dir()
    return {n: (d / n).is_file() and _sha256(d / n) == h for n, (_, h) in FILES.items()}


def labels() -> list[str]:
    return json.loads((model_dir() / HEAD_JSON).read_text(encoding="utf-8"))["classes"]


# ---------------------------------------------------------------- features (Essentia port)

def _hz2mel(f):
    f = np.asarray(f, dtype=np.float64)
    return np.where(f < 1000.0, f * 3 / 200.0, 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) / (np.log(6.4) / 27.0))


def _mel2hz(m):
    m = np.asarray(m, dtype=np.float64)
    return np.where(m < 15.0, m * 200.0 / 3, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)))


def mel_filterbank() -> np.ndarray:
    """(96, 257): MelBands(slaneyMel, weighting linear, normalize unit_tri) -> TriangularBands."""
    n_bins = FRAME // 2 + 1
    lo, hi = _hz2mel(0.0), _hz2mel(SR / 2)
    f = _mel2hz(lo + (hi - lo) / (BANDS + 1) * np.arange(BANDS + 2))
    scale = (SR / 2.0) / (n_bins - 1)
    fb = np.zeros((BANDS, n_bins))
    for i in range(BANDS):
        j = np.arange(int(np.ceil(f[i] / scale)), int(np.floor(f[i + 2] / scale)) + 1)
        b = j * scale
        up = (b - f[i]) / (f[i + 1] - f[i])
        down = (f[i + 2] - b) / (f[i + 2] - f[i + 1])
        fb[i, j] = np.where(b < f[i + 1], up, down) / ((f[i + 2] - f[i]) / 2.0)  # unit_tri: theoretical area
    return fb.astype(np.float32)


def melspec(y16: np.ndarray) -> np.ndarray:
    """(frames, 96) log-compressed mel bands of 16 kHz mono audio, as TensorflowInputMusiCNN."""
    y = np.asarray(y16, dtype=np.float32)
    n_frames = int(np.ceil(len(y) / HOP)) + 1          # FrameCutter: last frame is the one centred past the end
    pad = np.zeros(HOP + n_frames * HOP + FRAME, dtype=np.float32)
    pad[HOP:HOP + len(y)] = y                           # first frame starts at -256 (zero-centred)
    win = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(FRAME) / (FRAME - 1))).astype(np.float32)  # symmetric
    fb = mel_filterbank()
    out = np.empty((n_frames, BANDS), dtype=np.float32)
    step = 4096
    for s in range(0, n_frames, step):
        k = np.arange(s, min(s + step, n_frames))
        fr = pad[k[:, None] * HOP + np.arange(FRAME)[None, :]] * win
        p = np.abs(np.fft.rfft(fr, axis=1)) ** 2
        out[k] = np.log10(1.0 + 10000.0 * (p @ fb.T))
    return out


def patches(mel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n, 128, 96) patches every 62 frames (last incomplete patch discarded) and each patch's
    centre time in seconds. Audio shorter than one patch (~2 s) is zero-padded to one patch."""
    if len(mel) < PATCH:
        mel = np.vstack([mel, np.zeros((PATCH - len(mel), BANDS), dtype=mel.dtype)])
    starts = np.arange(0, len(mel) - PATCH + 1, PATCH_HOP)
    x = np.stack([mel[s:s + PATCH] for s in starts]).astype(np.float32)
    return x, (starts + (PATCH - 1) / 2.0) * HOP / SR


# ---------------------------------------------------------------- models

def _varint(b: bytes, i: int) -> tuple[int, int]:
    s = v = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << s
        s += 7
        if c < 0x80:
            return v, i


def _fields(b: bytes):
    i = 0
    while i < len(b):
        k, i = _varint(b, i)
        f, w = k >> 3, k & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 2:
            n, i = _varint(b, i)
            v, i = b[i:i + n], i + n
        elif w == 5:
            v, i = b[i:i + 4], i + 4
        elif w == 1:
            v, i = b[i:i + 8], i + 8
        else:
            raise ValueError(f"protobuf wire type {w}")
        yield f, v


def load_head(p: Path) -> tuple[np.ndarray, np.ndarray]:
    """(W 400x1280, b 400) from the head's GraphDef: top-level Const nodes 'Const' and 'Const_1'
    (NodeDef name=1, op=2, attr=5; AttrValue tensor=8; TensorProto tensor_content=4)."""
    consts = {}
    for f, node in _fields(p.read_bytes()):
        if f != 1:
            continue
        name = op = None
        content = None
        for nf, nv in _fields(node):
            if nf == 1:
                name = nv.decode()
            elif nf == 2:
                op = nv.decode()
            elif nf == 5:
                kv = dict(_fields(nv))  # map entry: key=1, AttrValue=2
                key, val = kv.get(1, b"").decode(), kv.get(2, b"")
                if key == "value":
                    for tf_, tv in _fields(val):
                        if tf_ == 8:
                            content = next((cv for cf, cv in _fields(tv) if cf == 4), None)
        if op == "Const" and content:
            consts[name] = np.frombuffer(content, dtype="<f4")
    w, b = consts["Const"].reshape(400, 1280), consts["Const_1"]
    return w.astype(np.float32), b.astype(np.float32)


def _session():
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = min(8, config.MAX_THREADS)
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(model_dir() / EMBED_ONNX), so, providers=["CPUExecutionProvider"])


def predict(y16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-patch genre_discogs400 activations (n, 400) and patch centre times (n,)."""
    x, times = patches(melspec(y16))
    sess = _session()
    name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    emb = np.concatenate([sess.run(None, {name: x[i:i + 64]})[out_names.index("embeddings")]
                          for i in range(0, len(x), 64)])
    w, b = load_head(model_dir() / HEAD_PB)
    return 1.0 / (1.0 + np.exp(-(emb @ w.T + b))), times


# ---------------------------------------------------------------- summary

def _top(mean: np.ndarray, labs: list[str], n: int) -> list[dict]:
    return [{"label": labs[i], "score": round(float(mean[i]), 3)} for i in np.argsort(-mean)[:n]]


def summarize(act: np.ndarray, times: np.ndarray, labs: list[str], sections: list[dict] | None = None) -> dict:
    mean = act.mean(axis=0)
    parents: dict[str, float] = {}
    for lab, v in zip(labs, mean):
        parents[lab.split("---")[0]] = parents.get(lab.split("---")[0], 0.0) + float(v)
    tot = sum(parents.values()) or 1.0
    parents = {k: round(v / tot, 3) for k, v in sorted(parents.items(), key=lambda kv: -kv[1]) if v / tot >= 0.01}
    res = {"model": MODEL, "licence": LICENCE, "top": _top(mean, labs, 8), "parents": parents,
           "parents_note": "share of summed style activation per Discogs parent genre (sums to ~1; under 1% dropped)",
           "patches": int(len(act)), "caveat": CAVEAT}
    if sections:
        loud = sorted((s for s in sections if s.get("energy_db") is not None), key=lambda s: -s["energy_db"])[:3]
        per = []
        for s in sorted(loud, key=lambda s: s["start"]):
            m = (times >= s["start"]) & (times < s["end"])
            if m.sum():
                per.append({"id": s["id"], "label": s.get("label"), "start": s["start"], "end": s["end"],
                            "top": _top(act[m].mean(axis=0), labs, 3)})
        res["per_section"] = per
    return res


def analyse(wav: Path | str, sections: list[dict] | None = None) -> dict:
    """Style tags for an audio file, or {'skipped': reason} when the models are not installed."""
    miss = missing()
    if miss:
        return {"skipped": f"Essentia style models not installed in {model_dir()}: {', '.join(miss)}",
                "model": MODEL, "licence": LICENCE}
    from .util import decode
    y = decode(wav, SR, mono=False).mean(axis=1)        # MonoLoader: (L + R) / 2
    act, times = predict(y)
    return summarize(act, times, labels(), sections)
