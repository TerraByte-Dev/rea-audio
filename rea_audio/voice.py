"""Build a reusable voice bank and convert new performances locally."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import soundfile as sf

from . import config
from .util import decode, publish_folder, read_json, run_model, write_json, write_text

RATE = 16000
HOP = 320
DIM = 1024
MAX_SECONDS = 600
FORMAT = "rea-audio/voice-bank/1"
ENCODER = "torchaudio-wavlm-large-layer-6"


def _hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _clip(path, minimum):
    if not path.is_file():
        raise ValueError(f"Choose a local audio file: {path}")
    x = decode(path, sr=RATE, mono=True)
    if not minimum * RATE <= len(x) <= MAX_SECONDS * RATE:
        raise ValueError(
            f"Use {minimum} to {MAX_SECONDS} seconds of clean audio per file."
        )
    if not np.isfinite(x).all() or np.std(x) < 1e-5:
        raise ValueError("The recording has no usable signal.")
    return x


def _validate(matrix, frames):
    if (
        matrix.shape != (frames, DIM)
        or matrix.dtype != np.float32
        or not np.isfinite(matrix).all()
        or not np.any(matrix)
    ):
        raise ValueError("Invalid voice feature matrix.")


def read_bank(folder):
    """Read only the two known local files, never follow paths from the manifest."""
    doc = read_json(folder / "bank.json")
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != FORMAT
        or doc.get("encoder") != ENCODER
        or doc.get("sample_rate") != RATE
        or doc.get("hop_samples") != HOP
        or doc.get("dimensions") != DIM
        or not isinstance(doc.get("references"), list)
    ):
        raise ValueError(
            "Expected a rea-audio voice bank folder containing bank.json and features.npy."
        )
    path = folder / "features.npy"
    frames = doc.get("frames")
    if (
        not isinstance(frames, int)
        or not 250 <= frames <= MAX_SECONDS * RATE // HOP
        or not path.is_file()
        or path.stat().st_size > frames * DIM * 4 + 4096
        or _hash(path) != doc.get("sha256")
    ):
        raise ValueError("Voice bank length or checksum mismatch.")
    _validate(np.load(path, allow_pickle=False, mmap_mode="r"), frames)
    count = 0
    for ref in doc.get("references", []):
        if (
            not isinstance(ref, dict)
            or not isinstance(ref.get("name"), str)
            or ref.get("first_frame") != count
            or not isinstance(ref.get("frames"), int)
            or ref["frames"] < 1
        ):
            raise ValueError("Invalid reference spans in bank.json.")
        count += ref["frames"]
    if count != frames:
        raise ValueError("The voice bank does not cover its reference frames.")
    return doc


def _references(paths, work):
    refs = []
    count = 0
    for i, path in enumerate(paths):
        x = _clip(path, 1)
        n = (len(x) + HOP - 1) // HOP
        if count + n > MAX_SECONDS * RATE // HOP:
            raise ValueError("Choose up to ten minutes of reference audio per bank.")
        np.save(work / f"ref-{i}.npy", x, allow_pickle=False)
        refs.append(dict(name=path.name, first_frame=count, frames=n, samples=len(x)))
        count += n
    if count < 250:
        raise ValueError(
            "Use at least five seconds of reference speech. One to three minutes is preferable."
        )
    return dict(
        schema=FORMAT,
        encoder=ENCODER,
        sample_rate=RATE,
        hop_samples=HOP,
        dimensions=DIM,
        frames=count,
        references=refs,
    )


def _preview(x):
    raw = io.BytesIO()
    gain = min(0.88 / max(1e-8, abs(x).max()), 0.105 / max(1e-8, np.std(x)))
    sf.write(raw, x * gain, RATE, format="WAV", subtype="PCM_16")
    return base64.b64encode(raw.getvalue()).decode("ascii")


def _curve(path, samples):
    """Absolute times, linearly interpolated at the centre of each frame."""
    points = read_json(path) if path else [[0, 1]]
    if (
        not isinstance(points, list)
        or not points
        or any(
            not isinstance(p, list)
            or len(p) != 2
            or any(type(v) not in (int, float) for v in p)
            for p in points
        )
    ):
        raise ValueError("Use a JSON array of [second, multiplier] points.")
    times, levels = np.asarray(points, dtype=float).T
    if (
        not np.isfinite(times).all()
        or not np.isfinite(levels).all()
        or times[0] < 0
        or times[-1] > samples / RATE
        or (np.diff(times) <= 0).any()
        or levels.min() < 0
        or levels.max() > 1
    ):
        raise ValueError(
            "Use increasing times inside the take and multipliers from 0 to 1."
        )
    ticks = (np.arange(0, samples, HOP) + HOP / 2) / RATE
    return points, np.interp(ticks, times, levels).astype("f")


def _projection(bank):
    """Approximate two principal directions for display, independent of retrieval."""
    vectors = np.load(bank / "features.npy", mmap_mode="r", allow_pickle=False)
    subset = vectors[:: max(1, len(vectors) // 1500)]
    unit = subset / np.maximum(1e-8, np.linalg.norm(subset, axis=1, keepdims=True))
    center = unit.mean(0)
    unit -= center
    # Subspace iteration avoids a full SVD of a long voice recording.
    basis = np.random.default_rng(0).standard_normal((DIM, 5)).astype("f")
    for _ in range(5):
        basis = np.linalg.qr(unit.T @ (unit @ basis))[0]
    _, _, axes = np.linalg.svd(unit @ basis, full_matrices=False)
    projection = basis @ axes[:2].T
    xy = (vectors @ projection) / np.maximum(
        1e-8, np.linalg.norm(vectors, axis=1, keepdims=True)
    )
    xy -= center @ projection
    lo, hi = np.percentile(xy, [0.25, 99.75], axis=0)
    scaled = np.clip((xy - lo + 1e-8) / (hi - lo + 2e-8), 0, 1)
    return np.rint(1000 * scaled).astype(int).tolist()


def _outputs(work, stage, doc, performance, x, strengths, points, weights, bank):
    frames = (len(x) + HOP - 1) // HOP
    with np.load(work / "neighbors.npz", allow_pickle=False) as z:
        ids, scores = z["indices"], z["cosine"]
    if (
        ids.shape != (frames, 4)
        or scores.shape != ids.shape
        or not np.isfinite(scores).all()
        or ids.min() < 0
        or ids.max() >= doc["frames"]
    ):
        raise ValueError("Incomplete retrieval path.")
    (work / "neighbors.npz").rename(stage / "neighbors.npz")
    takes = []
    # Cap listening-page size for longer recordings. The WAVs are always complete.
    limit = RATE * 60
    audio = [_preview(x[:limit])]
    for i, strength in enumerate(strengths):
        y = np.load(work / f"converted-{i}.npy", allow_pickle=False)
        if y.shape != x.shape or not np.isfinite(y).all() or np.std(y) < 1e-6:
            raise ValueError(
                "The decoder failed to produce an audible, full-length take."
            )
        name = "Converted.wav" if i == 0 else f"Take {i + 1}.wav"
        sf.write(stage / name, y, RATE, subtype="PCM_24")
        takes.append(dict(file=name, strength=strength, peak=float(np.max(abs(y)))))
        audio.append(_preview(y[:limit]))
    report = dict(
        schema="rea-audio/voice/1",
        performance=performance.name,
        samples=len(x),
        sample_rate=RATE,
        duration=len(x) / RATE,
        hop_samples=HOP,
        bank_sha256=doc["sha256"],
        takes=takes,
        strength_curve=points,
        device=(work / "device.txt").read_text(encoding="utf8"),
        references=doc["references"],
        retrieval="neighbors.npz contains four zero-based bank row indices and cosine scores per frame",
        reference_frames_used=int(np.unique(ids).size),
        bank_frames=doc["frames"],
        median_cosine=round(float(np.median(scores[:, 0])), 4),
        preview_seconds=min(limit, len(x)) / RATE,
    )
    write_json(stage / "voice.json", report)
    data = json.dumps(
        dict(
            **report,
            audio=audio,
            coordinates=_projection(bank),
            weights=weights[: limit // HOP].round(4).tolist(),
            rows=ids[: limit // HOP].tolist(),
            peaks=[
                round(float(np.max(abs(p))), 3) for p in np.array_split(x[:limit], 420)
            ],
        )
    )
    html = Path(__file__).with_name("voice.html").read_text(encoding="utf8")
    write_text(
        stage / "Voice.html", html.replace("__DATA__", data.replace("<", "\\u003c"))
    )
    return report


def write(
    folder, *, references=(), bank=None, performance=None, strengths=(1.0,), curve=None
):
    """One atomic publication. The neural runner sees local staging paths only."""
    folder = Path(folder).absolute()
    if folder.exists() or folder.is_symlink():
        raise ValueError("Choose a new folder to preserve existing work.")
    if bool(references) == bool(bank) or (bank and not performance):
        raise ValueError("Choose reference recordings or one existing bank.")
    if (
        not 1 <= len(strengths) <= 5
        or not all(0 <= v <= 1 for v in strengths)
        or len(set(strengths)) != len(strengths)
    ):
        raise ValueError("Choose one to five distinct strengths from 0 to 1.")
    x = _clip(performance, 0.25) if performance else None
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".voice-") as tmp:
        work = Path(tmp)
        stage = work / "result"
        stage.mkdir()
        doc = read_bank(bank) if bank else _references(references, work)
        if performance:
            points, weights = _curve(curve, len(x))
            np.save(work / "weights.npy", weights, allow_pickle=False)
        from .setup import VOICE_FILES

        models = config.MODELS / "voice"
        if not config.TORCH_PY.is_file() or not all(
            (models / name).is_file() and (models / name).stat().st_size == size
            for name, _, size, _ in VOICE_FILES
        ):
            raise ValueError(
                "Run rea-audio setup --only torch,voice to install the optional voice engine."
            )
        if performance:
            np.save(work / "performance.npy", x, allow_pickle=False)
        job = dict(
            models=str(models),
            references=len(references),
            convert=bool(performance),
            strengths=strengths,
            bank=str((bank / "features.npy").absolute()) if bank else None,
        )
        write_json(work / "job.json", job)
        run_model(
            config.TORCH_PY,
            [config.RUNNERS / "voice.py", work],
            work,
            "local kNN voice conversion",
        )
        if references:
            dest = stage / "Bank" if performance else stage
            dest.mkdir(exist_ok=True)
            path = dest / "features.npy"
            (work / "features.npy").rename(path)
            doc["sha256"] = _hash(path)
            write_json(dest / "bank.json", doc)
            read_bank(dest)
        report = (
            _outputs(
                work,
                stage,
                doc,
                performance,
                x,
                strengths,
                points,
                weights,
                bank or stage / "Bank",
            )
            if performance
            else doc
        )
        publish_folder(stage, folder)
    return report
