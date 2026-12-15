"""Grade the rebuilt sounds by ear: a tiny local page, and the loop that trains rea_audio.ear.

    python -m rea_audio.grade out/<slug> [--set SET.json] [--renders DIR] [--only 05-sub-bass] [--seconds 6] [--port 0]

Starts a page on 127.0.0.1 (a free port, printed as a URL; nothing leaves the machine, no external
requests). The page is up in a second or two: nothing is cut or scored before it starts. Each clip is
made the first time it is played (and by a background thread, in page order, so most are ready before
anyone presses play); the ear scores the candidates in the background too and is only needed when a
section is saved. Clips are written to a per-session folder under config.SCRATCH and removed on exit.

WHAT IS ON THE PAGE. Sections, each graded 1-5 per candidate, blind (A / B / C in a shuffled order, each
levelled to the reference), with an optional word, then saved: the page then says which was which, what
the ear scored it, how sure the ear is (its confidence and the independent numbers beside the score),
and the ear is refitted.
  * without --set: one section per instrument - the moment where it is most alone, the original mix, the
    separated part and every candidate (see WHERE THE CANDIDATES COME FROM);
  * with --set: exactly the rows of that file (see SET FILE) - blind pairs at chosen moments, and whole
    tracks as heard in a project.

Every grade is appended to out/<slug>/work/grades.jsonl and to ~/.rea-audio/grades.jsonl (the global
calibration set), and ear.calibrate() refits the ear's weights from all of them. Ctrl-C stops it.

WHERE THE CANDIDATES COME FROM (first that exists per instrument, all that exist are offered, max 6):
  1. out/<slug>/work/candidates.json - the contract for anything that builds sounds:
       {"version": 1, "instruments": {"05-sub-bass": [
           {"id": "tripleosc-v3", "label": "TripleOscillator from patch.json", "how": "synth",
            "wav": "D:/.../sub.wav", "time": "song" | "lmms" | "oneshot", "root_hz": 51.9}]}}
     "song" = already on the song's time, "lmms" = an LMMS render of the whole song (moved onto song
     time with the project's tempo map), "oneshot" = one note / hit, played on the measured hit list.
     Relative paths are read against out/<slug>.
  2. --renders DIR: a folder with manifest.json {"heard": [...], "audition": [...]}, each entry
     {"key": "<instrument>[~<how>]", "name", "how", "file"} - LMMS renders of the whole song.
  3. the lab's own one-shots in remake/instruments/<id>/ (sample.wav = cut from the song,
     recreated.wav = the rebuilt patch, recreated_synth.wav), played on the hit list.

SET FILE (--set), JSON:
  {"version": 1, "name": "first session", "seconds": 6,
   "rows": [
     {"id": "sub-1", "kind": "pair", "instrument": "05-sub-bass", "title": "Sub bass",
      "moment": [t0, t1] | "auto",
      "cands": [{"candidate": "rebuilt"}, {"candidate": "sample"}]},
     {"id": "mix-1", "kind": "pair", "instrument": "mix", "title": "The whole mix", "moment": [60.0, 66.0],
      "cands": [{"label": "first project", "how": "old", "wav": ["a.wav", "b.wav"], "time": "lmms"},
                {"label": "this project", "how": "new", "wav": "mix.wav", "time": "lmms"}]},
     {"id": "heard-sub", "kind": "heard", "instrument": "05-sub-bass", "title": "Sub bass, heard in the project",
      "cands": [{"label": "Sub bass (rebuilt synth)", "wav": "tracks/2_Sub bass.wav", "time": "lmms"}]}]}
  "kind": "pair" (two or more candidates, blind) or "heard" (whole tracks, the whole song long).
  "instrument": a lab instrument id (references: the original mix and its separated part; the ear judges
  against that part) or "mix" (reference: the original mix; the ear judges against it).
  A candidate is {"candidate": "<id>"} - looked up among the instrument's candidates (candidates.json,
  --renders, the lab) - or written out: "wav" (a path, or a list of paths played together), "time",
  "label", "how", "root_hz". "moment": seconds of the song, "auto" (where the part is most alone), or
  for "heard" rows the whole song. A row whose files are missing is left out and listed at start.

grades.jsonl, one JSON object per line:
  {"id": uuid, "ts": ISO time, "by": "listener", "slug", "instrument", "role",
   "candidate": {"id", "label", "how", "wav", "time", "sha"}, "blind": "B",
   "grade": 1-5, "word": "", "weight": 1.0, "moment": [t0, t1], "section", "kind", "set",
   "ear_version", "errs": {aspect: dB-like error | null}, "ear_score": 0-100, "ear_confidence",
   "independent": {...}, "source": "grade-page"}
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import secrets
import shutil
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import config, ear
from .util import log, read_json

SR = 44100
MAX_CANDS = 6
LETTERS = "ABCDEFGH"


# ------------------------------------------------------------------------------------------ candidates

def _sha(path) -> str:
    h = hashlib.sha256()
    for p in ([path] if isinstance(path, (str, Path)) else list(path)):
        try:
            with open(p, "rb") as f:
                h.update(f.read(1 << 22))
        except OSError:
            return ""
    return h.hexdigest()[:16]


def discover(out: Path, renders: Path | None = None) -> dict[str, list[dict]]:
    """{instrument id: [candidate]} from the three sources in the module docstring."""
    out = Path(out)
    lab = read_json(out / "work" / "instruments.json") or read_json(out / "remake" / "instruments" / "instruments.json") or {}
    got: dict[str, list[dict]] = {i["id"]: [] for i in lab.get("instruments") or [] if i.get("id")}

    def add(iid, c):
        p = Path(c["wav"])
        p = p if p.is_absolute() else out / p
        if iid in got and p.exists() and all(Path(x["wav"]) != p for x in got[iid]):
            got[iid].append(dict(c, wav=str(p)))

    for iid, cs in ((read_json(out / "work" / "candidates.json") or {}).get("instruments") or {}).items():
        for c in cs or []:
            if c.get("wav"):
                add(iid, {"id": str(c.get("id") or Path(c["wav"]).stem), "label": str(c.get("label") or c.get("id") or "candidate"),
                          "how": str(c.get("how") or "candidate"), "wav": c["wav"], "time": c.get("time") or "song",
                          "root_hz": c.get("root_hz"), "from": "candidates.json"})
    if renders:
        man = read_json(Path(renders) / "manifest.json") or {}
        seen = set()
        for kind in ("heard", "audition"):
            for t in man.get(kind) or []:
                iid, _, how = str(t.get("key") or "").partition("~")
                how = how or t.get("how") or "render"
                if iid in got and t.get("file") and (iid, how) not in seen:
                    seen.add((iid, how))
                    add(iid, {"id": f"lmms-{how}", "label": f"{t.get('name') or how} (LMMS render)", "how": how,
                              "wav": t["file"], "time": "lmms", "from": "renders"})
    for inst in lab.get("instruments") or []:
        iid, d = inst.get("id"), out / "remake" / "instruments" / str(inst.get("id"))
        hows = {c["how"] for c in got.get(iid, [])}
        root = (inst.get("pitch") or {}).get("hz")
        for name, label, how in (("sample.wav", "cut from the song, played on the hit list", "sample"),
                                 ("recreated.wav", "the rebuilt patch, played on the hit list", "patch"),
                                 ("recreated_synth.wav", "the rebuilt patch without the real transient", "patch-synth")):
            if how not in hows and (d / name).exists():
                add(iid, {"id": f"lab-{how}", "label": label, "how": how, "wav": str(d / name), "time": "oneshot",
                          "root_hz": root, "from": "lab"})
    return {k: v for k, v in got.items() if v}


# ------------------------------------------------------------------------------------------ clips

def _read(path, t0: float, t1: float) -> np.ndarray:
    import soundfile as sf
    with sf.SoundFile(str(path)) as f:
        sr = f.samplerate
        a, b = max(0, int(t0 * sr)), min(len(f), int(t1 * sr))
        f.seek(a)
        y = f.read(max(0, b - a), dtype="float32", always_2d=True)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    y = y[:, :2]
    if sr != SR:
        from scipy.signal import resample_poly
        g = math.gcd(sr, SR)
        y = resample_poly(y, SR // g, sr // g, axis=0).astype(np.float32)
    n = int(round((t1 - t0) * SR))
    return y[:n] if len(y) >= n else np.concatenate([y, np.zeros((n - len(y), 2), np.float32)])


def _read_sum(paths, t0: float, t1: float) -> np.ndarray:
    ps = [paths] if isinstance(paths, (str, Path)) else list(paths)
    return sum(_read(p, t0, t1) for p in ps)


def _write_wav(path: Path, y: np.ndarray) -> None:
    import soundfile as sf
    y = np.asarray(y, np.float32)
    f = min(len(y) // 2, int(0.008 * SR))
    if f > 1:
        y = y.copy()
        ramp = np.linspace(0.0, 1.0, f, dtype=np.float32)[:, None]
        y[:f] *= ramp
        y[-f:] *= ramp[::-1]
    tmp = path.with_suffix(".part.wav")
    sf.write(str(tmp), np.clip(y, -1.0, 1.0), SR, subtype="PCM_16", format="WAV")
    tmp.replace(path)


def _rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(y, np.float64) ** 2) + 1e-14))


def clip_of(cand: dict, t0: float, t1: float, ctx: dict, warp: dict | None) -> np.ndarray:
    """A candidate's audio for the moment [t0, t1] of the song, stereo at 44.1 kHz."""
    how = cand.get("time") or "song"
    if how == "oneshot":
        hits = [h for h in ctx.get("hits") or [] if t0 - 0.01 <= h["t"] < t1]
        return ear.place(cand["wav"], hits, t1 - t0, cand.get("root_hz"), bool(ctx.get("pitched")) and bool(cand.get("root_hz")),
                         sr=SR, t0=t0)
    if how == "lmms" and warp:
        c0, c1 = np.interp([t0, t1], warp["song"], warp["cand"])
        return _read_sum(cand["wav"], float(c0), float(c0) + (t1 - t0))      # the tempo differs by under 0.3%: not re-stretched
    return _read_sum(cand["wav"], t0, t1)


# ------------------------------------------------------------------------------------------ the session

class Session:
    """What the page serves. Built in a second: sections, blind order, tokens. Clips and the ear's scores
    are made on first use and by a background thread (start()); wait() lets a caller have them all."""

    def __init__(self, out: Path, renders: Path | None = None, only: list[str] | None = None, seconds: float = 6.0,
                 use_ear: bool = True, seed: int | None = None, by: str = "listener", set_file: Path | None = None,
                 cache_dir: Path | None = None):
        self.out = Path(out)
        self.slug = self.out.name
        self.by = by
        self.seconds = float(seconds)
        self.use_ear = use_ear
        self.saved = 0
        self.skipped: list[str] = []
        self.set_name: str | None = None
        self.instruments: list[dict] = []           # the sections, in page order (the name is kept for callers)
        self._specs: dict[str, tuple[dict, object]] = {}
        self._tok_locks: dict[str, threading.Lock] = {}
        self._lock = threading.RLock()
        self._ear_lock = threading.Lock()
        self._refs: dict = {}
        self._warp = None
        self._bg: threading.Thread | None = None
        self._stop = threading.Event()
        root = Path(config.SCRATCH) / "grade"
        root.mkdir(parents=True, exist_ok=True)
        self.cache = Path(cache_dir) if cache_dir else Path(tempfile.mkdtemp(prefix=f"{self.slug}-", dir=str(root)))
        self.cache.mkdir(parents=True, exist_ok=True)
        self.track = read_json(self.out / "track.json") or {}
        lab = read_json(self.out / "work" / "instruments.json") or read_json(self.out / "remake" / "instruments" / "instruments.json") or {}
        self._lab = {i["id"]: i for i in lab.get("instruments") or [] if i.get("id")}
        rng = random.Random(seed)
        found = discover(self.out, renders)
        if set_file:
            self._from_set(Path(set_file), found, rng)
        else:
            for iid, cands in found.items():
                if only and iid not in only:
                    continue
                self._section({"id": iid, "kind": "instrument", "instrument": iid, "name": self._role(iid), "moment": "auto"},
                              cands[:MAX_CANDS], rng)
        for s in self.skipped:
            log(f"grade: left out {s}")

    # ------------------------------------------------------------------ building
    def _from_set(self, path: Path, found: dict, rng: random.Random) -> None:
        spec = read_json(path) or {}
        self.set_name = str(spec.get("name") or path.stem)
        self.seconds = float(spec.get("seconds") or self.seconds)
        base = path.parent
        for row in spec.get("rows") or []:
            iid = str(row.get("instrument") or "")
            sid = str(row.get("id") or f"row-{len(self.instruments) + 1}")
            kind = row.get("kind") or "pair"
            cands = []
            for c in row.get("cands") or []:
                if c.get("candidate"):
                    m = next((x for x in found.get(iid, []) if x["id"] == c["candidate"]), None)
                    if m is None:
                        self.skipped.append(f"{sid}: no candidate {c['candidate']!r} for {iid}")
                        cands = None
                        break
                    cands.append(dict(m, **{k: v for k, v in c.items() if k in ("label", "how")}))
                    continue
                wav = c.get("wav")
                ws = [wav] if isinstance(wav, str) else list(wav or [])
                ws = [str(p if Path(p).is_absolute() else base / p) for p in ws]
                if not ws or not all(Path(p).is_file() for p in ws):
                    self.skipped.append(f"{sid}: missing {next((p for p in ws if not Path(p).is_file()), 'wav')}")
                    cands = None
                    break
                cands.append({"id": str(c.get("id") or Path(ws[0]).stem), "label": str(c.get("label") or Path(ws[0]).stem),
                              "how": str(c.get("how") or "render"), "wav": ws[0] if len(ws) == 1 else ws,
                              "time": c.get("time") or "song", "root_hz": c.get("root_hz"), "from": "set"})
            if not cands:
                if cands is not None:
                    self.skipped.append(f"{sid}: no candidates")
                continue
            if iid != "mix" and not self._has_stem(iid):
                self.skipped.append(f"{sid}: {iid} has no separated part in {self.out}")
                continue
            if iid == "mix" and not self._master():
                self.skipped.append(f"{sid}: no original mix (work/master.wav) to judge the mix against")
                continue
            mo = row.get("moment")
            moment = "whole" if kind == "heard" else (list(map(float, mo)) if isinstance(mo, list) else "auto")
            self._section({"id": sid, "kind": kind, "instrument": iid, "name": row.get("title") or self._role(iid), "moment": moment},
                          cands, rng, shuffle=kind != "heard")

    def _role(self, iid: str) -> str:
        return "the whole mix" if iid == "mix" else str((self._lab.get(iid) or {}).get("role") or iid)

    def _has_stem(self, iid: str) -> bool:
        inst = self._lab.get(iid)
        if not inst:
            return False
        stems = inst.get("stems") or [inst.get("stem")]
        return any(s and (self.out / "work" / "stems" / f"{s}.wav").exists() for s in stems)

    def _section(self, sec: dict, cands: list[dict], rng: random.Random, shuffle: bool = True) -> None:
        rows = [{"cand": dict(c), "ear": None} for c in cands]          # the file hash is taken when it is graded
        if shuffle:
            rng.shuffle(rows)
        for k, r in enumerate(rows):
            r["blind"] = LETTERS[k]
            r["token"] = self._token(sec, k)
        sec.update(cands=rows, graded=False, refs=[])
        if self._master():
            sec["refs"].append({"label": "original mix", "token": self._token(sec, "master")})
        if sec["instrument"] != "mix":
            sec["refs"].append({"label": "separated part", "token": self._token(sec, "stem")})
        self.instruments.append(sec)

    def _token(self, sec: dict, what) -> str:
        tok = secrets.token_hex(8)
        self._specs[tok] = (sec, what)
        self._tok_locks[tok] = threading.Lock()
        return tok

    def _master(self) -> str | None:
        p = self.out / "work" / "master.wav"
        return str(p) if p.exists() else None

    # ------------------------------------------------------------------ references, moments
    @property
    def warp(self) -> dict | None:
        if self._warp is None:
            try:
                self._warp = ear.lmms_warp(self.track)
            except Exception as e:  # a breakdown without a usable grid: LMMS renders sit at their own time
                log(f"grade: no tempo map for LMMS renders ({type(e).__name__}: {e})")
                self._warp = {}
        return self._warp or None

    def _ref(self, sec: dict) -> tuple[dict, dict]:
        iid = sec["instrument"]
        with self._lock:
            if iid not in self._refs:
                if iid == "mix":
                    beats = []
                    for b in self.track.get("bars") or []:
                        k = int(b.get("beats") or 4)
                        beats += [b["t0"] + i * (b["t1"] - b["t0"]) / k for i in range(k)]
                    self._refs[iid] = ({"stem": self._master()}, {"instrument": "mix", "role": "the whole mix", "beats": beats})
                else:
                    self._refs[iid] = ear.reference_for(self.out, iid, self.track)
            return self._refs[iid]

    def _duration(self) -> float:
        import soundfile as sf
        m = self._master()
        if m:
            return float(sf.info(m).duration)
        ref, _ = self._ref(self.instruments[0])
        s = ref["stem"] if isinstance(ref["stem"], str) else ref["stem"][0]
        return float(sf.info(s).duration)

    def moment(self, sec: dict) -> list[float]:
        with self._lock:
            mo = sec.get("moment")
            if isinstance(mo, list):
                return mo
            if mo == "whole":
                sec["moment"] = [0.0, round(self._duration(), 3)]
            elif sec["instrument"] == "mix":
                d = self._duration()
                sec["moment"] = [round(d / 2, 3), round(min(d, d / 2 + self.seconds), 3)]
            else:
                ref, ctx = self._ref(sec)
                with self._ear_lock:
                    sec["moment"] = list(ear.pick_moment(ref, ctx, self.seconds))
            return sec["moment"]

    # ------------------------------------------------------------------ clips
    def _level(self, sec: dict) -> float:
        with self._lock:
            if "_level" not in sec:
                t0, t1 = self.moment(sec)
                sec["_level"] = _rms(self._ref_audio(sec, "master" if sec["instrument"] == "mix" else "stem", t0, t1))
            return sec["_level"]

    def _ref_audio(self, sec: dict, what: str, t0: float, t1: float) -> np.ndarray:
        if what == "master":
            return _read(self._master(), t0, t1)
        ref, _ = self._ref(sec)
        return _read_sum(ref["stem"], t0, t1)

    def clip_path(self, tok: str) -> Path | None:
        """The clip file of a token, made now if it is not there yet."""
        if tok not in self._specs:
            return None
        p = self.cache / f"{tok}.wav"
        with self._tok_locks[tok]:
            if p.exists():
                return p
            sec, what = self._specs[tok]
            t0, t1 = self.moment(sec)
            if what in ("master", "stem"):
                y = self._ref_audio(sec, what, t0, t1)
            else:
                c = sec["cands"][what]["cand"]
                _, ctx = self._ref(sec)
                y = clip_of(c, t0, t1, ctx, self.warp if c.get("time") == "lmms" else None)
                r = _rms(y)
                if r > 1e-6:
                    y = y * min(self._level(sec) / r, 16.0)
                y = y * min(1.0, 0.98 / max(1e-9, float(np.max(np.abs(y))) if len(y) else 1.0))
            _write_wav(p, y)
            return p

    # ------------------------------------------------------------------ the ear
    def score(self, sec: dict, k: int) -> dict | None:
        """The ear's result for candidate k of a section (computed once)."""
        row = sec["cands"][k]
        if row.get("ear") is not None or not self.use_ear:
            return row.get("ear")
        t0, t1 = self.moment(sec)
        ref, ctx = self._ref(sec)
        c = row["cand"]
        try:
            with self._ear_lock:
                if row.get("ear") is not None:             # scored by the other thread while this one waited
                    return row["ear"]
                if isinstance(c["wav"], str) and c.get("time") in ("song", "lmms"):
                    cx = dict(ctx, warp=self.warp) if c.get("time") == "lmms" else dict(ctx)
                    if sec["kind"] != "heard":
                        cx["span"] = [t0, t1]
                    res = ear.compare(c["wav"], ref, cx)
                else:
                    y = clip_of(c, t0, t1, ctx, self.warp if c.get("time") == "lmms" else None)
                    res = ear.compare((y, SR), ref, dict(ctx, span=[t0, t1], offset=t0))
        except Exception as e:
            log(f"grade: ear failed on {sec['id']} {c['id']} ({type(e).__name__}: {e})")
            res = {"score": None, "errs": None, "words": [f"the ear could not judge it ({type(e).__name__})"]}
        row["ear"] = res
        return res

    # ------------------------------------------------------------------ background
    def start(self) -> None:
        """Make every clip and score, section by section in page order, on one background thread."""
        if self._bg is None:
            self._bg = threading.Thread(target=self._work, name="grade-prepare", daemon=True)
            self._bg.start()

    def _work(self) -> None:
        for sec in list(self.instruments):
            if self._stop.is_set():
                return
            try:
                for r in sec["refs"]:
                    self.clip_path(r["token"])
                for c in sec["cands"]:
                    self.clip_path(c["token"])
            except Exception as e:
                log(f"grade: {sec['id']} clips failed ({type(e).__name__}: {e})")
            for k in range(len(sec["cands"])):
                if self._stop.is_set():
                    return
                self.score(sec, k)

    def wait(self, timeout: float | None = None) -> bool:
        """Start the background work if needed and wait for it; True when all is done."""
        self.start()
        self._bg.join(timeout)
        return not self._bg.is_alive()

    def close(self) -> None:
        self._stop.set()
        if self._bg is not None:
            self._bg.join(30)
        shutil.rmtree(self.cache, ignore_errors=True)

    # ------------------------------------------------------------------ what the page sees
    def state(self) -> dict:
        """What the page may know: no labels until a section is graded."""
        out = []
        for s in self.instruments:
            if s.get("moment") == "whole":
                self.moment(s)                     # the song's length: cheap
            mo = s["moment"] if isinstance(s.get("moment"), list) else None
            item = {"id": s["id"], "name": s.get("name") or s["instrument"], "kind": s["kind"], "instrument": s["instrument"],
                    "moment": mo, "graded": s["graded"], "refs": s["refs"],
                    "cands": [dict({"blind": c["blind"], "token": c["token"]}, **(self._reveal(c) if s["graded"] else {}))
                              for c in s["cands"]]}
            for r in s["refs"]:
                item["master" if r["label"] == "original mix" else "stem"] = r["token"]
            out.append(item)
        return {"slug": self.slug, "set": self.set_name, "instruments": out, "saved": self.saved,
                "calibration": ear.calibration()}

    @staticmethod
    def _reveal(c: dict) -> dict:
        e = c.get("ear") or {}
        ind = e.get("independent") or {}
        return {"label": c["cand"]["label"], "how": c["cand"]["how"], "ear_score": e.get("score"),
                "ear_words": (e.get("words") or [])[:2], "confidence": e.get("confidence"),
                "confidence_words": e.get("confidence_words"),
                "independent": {k: ind.get(k) for k in ("envelope_r", "onset_f", "logmel_to_clean_db", "octave_agreement")},
                "warnings": e.get("warnings") or [], "grade": c.get("grade"), "word": c.get("word", "")}

    def grade(self, section: str, grades: list[dict]) -> dict:
        """Save the grades of one section (rows appended to both files), refit the ear, reveal."""
        sec = next((s for s in self.instruments if s["id"] == section), None)
        if sec is None:
            raise KeyError(section)
        rows = []
        for g in grades or []:
            k = next((i for i, c in enumerate(sec["cands"]) if c["blind"] == g.get("blind")), None)
            try:
                val = int(g.get("grade"))
            except (TypeError, ValueError):
                continue
            if k is None or not 1 <= val <= 5:
                continue
            c = sec["cands"][k]
            c["grade"], c["word"] = val, str(g.get("word") or "").strip()[:200]
            if "sha" not in c["cand"]:
                c["cand"]["sha"] = _sha(c["cand"]["wav"])
            e = self.score(sec, k) or {}
            rows.append({"id": uuid.uuid4().hex, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "by": self.by, "slug": self.slug,
                         "instrument": sec["instrument"], "role": sec.get("name"),
                         "candidate": {x: c["cand"].get(x) for x in ("id", "label", "how", "wav", "time", "sha")},
                         "blind": c["blind"], "grade": val, "word": c["word"], "weight": 1.0, "moment": self.moment(sec),
                         "section": sec["id"], "kind": sec["kind"], "set": self.set_name,
                         "ear_version": ear.VERSION, "errs": e.get("errs"), "ear_score": e.get("score"),
                         "ear_confidence": e.get("confidence"), "independent": e.get("independent"),
                         "source": "grade-page" + (f" set {self.set_name}" if self.set_name else "")})
        if rows:
            append_grades(self.out / "work" / "grades.jsonl", rows)
            append_grades(ear.grades_file(), rows)
            sec["graded"] = True
            self.saved += len(rows)
        fit = ear.calibrate() if rows else None
        return {"saved": len(rows), "reveal": [dict({"blind": c["blind"]}, **self._reveal(c)) for c in sec["cands"]],
                "fit": None if fit is None else {k: fit.get(k) for k in ("used", "beta", "pair_accuracy", "pair_accuracy_loo",
                                                                          "anchors", "beats_constant", "note")}}


def append_grades(path: Path, rows: list[dict]) -> None:
    """Append-only (a grade is never rewritten): one line per row, flushed. The folder is made if it
    is missing, except a breakdown's work/ folder, which must already exist."""
    path = Path(path)
    if not path.parent.exists():
        if path.parent.name == "work":
            raise FileNotFoundError(f"{path.parent} does not exist")
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()


# ------------------------------------------------------------------------------------------ the page

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>grade - __SLUG__</title>
<style>
:root{--page:#0C0B09;--panel:#14120F;--rule:#2A251E;--ink:#F3E9DB;--dim:#9A8E7C;--ember:#FF5D1F;--ember2:#C2410C;--ok:#D9A441}
*{box-sizing:border-box}
html,body{margin:0;background:var(--page);color:var(--ink)}
body{font-family:"Azeret Mono","Cascadia Mono",Consolas,"Courier New",monospace;font-size:13px;line-height:1.5}
main{max-width:920px;margin:0 auto;padding:36px 24px 80px}
h1{font-family:"Instrument Serif",Georgia,"Times New Roman",serif;font-style:italic;font-weight:400;font-size:44px;margin:0;letter-spacing:.2px}
h2{font-family:"Instrument Serif",Georgia,"Times New Roman",serif;font-style:italic;font-weight:400;font-size:28px;margin:0}
header{display:flex;justify-content:space-between;align-items:flex-end;border-bottom:1px solid var(--rule);padding-bottom:14px;margin-bottom:8px}
header .meta{color:var(--dim);text-align:right}
.scale{color:var(--dim);padding:10px 0 4px}
section{border-bottom:1px solid var(--rule);padding:26px 0 22px}
.head{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:12px;gap:16px}
.head span{color:var(--dim);white-space:nowrap}
.row{display:grid;grid-template-columns:44px 74px 1fr;gap:12px;align-items:center;padding:7px 0;border-top:1px solid var(--rule)}
.tag{font-family:"Instrument Serif",Georgia,serif;font-size:24px;color:var(--ember)}
.ref .tag{font-family:inherit;font-size:11px;color:var(--dim);text-transform:uppercase;letter-spacing:.08em}
button{font:inherit;color:var(--ink);background:transparent;border:1px solid var(--rule);border-radius:2px;padding:6px 10px;cursor:pointer}
button:hover{border-color:var(--dim)}
button.play{width:74px}
button.on{background:var(--ember);border-color:var(--ember);color:#0C0B09}
button.wait{color:var(--dim)}
button.save{border-color:var(--ember2);color:var(--ember);padding:8px 18px;margin-top:14px}
button.save:disabled{color:var(--dim);border-color:var(--rule);cursor:default}
.what{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.what .name{color:var(--ink)}
.g{display:flex;gap:4px}
.g button{width:34px;padding:6px 0}
input[type=text]{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--rule);border-radius:2px;padding:6px 8px;width:220px}
input[type=text]:focus{outline:none;border-color:var(--ember2)}
.bar{height:2px;background:var(--rule);margin-top:6px;position:relative}
.bar i{position:absolute;left:0;top:0;bottom:0;width:0;background:var(--ember)}
.rev{color:var(--dim);grid-column:3;padding-bottom:4px}
.rev b{color:var(--ok);font-weight:400}
.rev .low{color:var(--ember)}
footer{color:var(--dim);padding-top:22px;white-space:pre-wrap}
</style></head><body><main>
<header><h1>grade</h1><div class="meta">__SLUG__<span id="setname"></span><br><span id="count"></span></div></header>
<div class="scale">1 nothing like it &nbsp; 2 rough &nbsp; 3 passable &nbsp; 4 close &nbsp; 5 could be the original</div>
<div id="list"></div>
<footer id="foot"></footer>
</main>
<script>
const $=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!=null)e.textContent=x;return e};
const audio=new Audio();audio.preload='none';let playing=null;
function stop(){audio.pause();if(playing){playing.btn.textContent='play';playing.btn.classList.remove('on','wait');playing.bar.style.width='0'}playing=null}
audio.addEventListener('ended',stop);
audio.addEventListener('playing',()=>{if(playing){playing.btn.textContent='stop';playing.btn.classList.remove('wait')}});
audio.addEventListener('timeupdate',()=>{if(playing&&audio.duration)playing.bar.style.width=(100*audio.currentTime/audio.duration)+'%'});
function player(token){const b=$('button','play','play');const bar=$('div','bar');const fill=$('i');bar.append(fill);
  b.onclick=()=>{if(playing&&playing.btn===b){stop();return}stop();audio.src='/clip/'+token;b.textContent='...';b.classList.add('on','wait');playing={btn:b,bar:fill};audio.play().catch(()=>{})};
  return [b,bar]}
function refRow(label,token){const r=$('div','row ref');const [b,bar]=player(token);const w=$('div');w.append($('div','name',label),bar);r.append($('div','tag',''),b,w);return r}
function fmt(m){return m?(m[1]-m[0]>60?'whole track':m[0].toFixed(1)+' - '+m[1].toFixed(1)+' s'):''}
function num(k,v){if(v==null)return null;return k==='envelope_r'?'envelope r '+v.toFixed(2):k==='onset_f'?'onsets F '+v.toFixed(2):k==='logmel_to_clean_db'?v.toFixed(1)+' dB from the clean target':'octave '+Math.round(100*v)+'%'}
let cal=null;
function render(st){const list=document.getElementById('list');list.textContent='';cal=st.calibration;
  const n=st.instruments.length,done=st.instruments.filter(i=>i.graded).length;
  document.getElementById('count').textContent=done+' of '+n+' sections graded, '+st.saved+' grades saved';
  document.getElementById('setname').textContent=st.set?'  '+st.set:'';
  for(const ins of st.instruments){const s=$('section');const h=$('div','head');h.append($('h2',null,ins.name),$('span',null,ins.instrument+'  '+fmt(ins.moment)));s.append(h);
    for(const r of ins.refs)s.append(refRow(r.label,r.token));
    const picks={};
    for(const c of ins.cands){const r=$('div','row');const [b,bar]=player(c.token);const w=$('div');const what=$('div','what');const g=$('div','g');
      for(let k=1;k<=5;k++){const gb=$('button',null,String(k));if(c.grade===k)gb.classList.add('on');gb.onclick=()=>{picks[c.blind]=picks[c.blind]||{};picks[c.blind].grade=k;[...g.children].forEach(x=>x.classList.remove('on'));gb.classList.add('on');save.disabled=false};g.append(gb)}
      const word=$('input');word.type='text';word.setAttribute('aria-label','a word for '+c.blind);word.value=c.word||'';word.oninput=()=>{picks[c.blind]=picks[c.blind]||{};picks[c.blind].word=word.value};
      what.append(g,word);w.append(what,bar);r.append($('div','tag',c.blind),b,w);s.append(r);
      if(c.label){const v=$('div','row');const t=$('div','rev');t.append(c.label+'   ');
        if(c.ear_score!=null){t.append('ear ');t.append($('b',null,Math.round(c.ear_score)+'/100'));
          if(c.confidence!=null){t.append('   sure ');t.append($('b',c.confidence<0.5?'low':null,Math.round(100*c.confidence)+'%'))}
          const ns=Object.entries(c.independent||{}).map(([k,v])=>num(k,v)).filter(x=>x);if(ns.length)t.append('\n'+ns.join('   '));
          if(c.ear_words&&c.ear_words.length)t.append('\n'+c.ear_words.join('\n'));
          if(c.confidence_words)t.append('\n'+c.confidence_words);
          for(const x of c.warnings||[])t.append('\n'+x)}
        t.style.whiteSpace='pre-wrap';v.append(t);s.append(v)}}
    const save=$('button','save',ins.graded?'saved - save again':'save');save.disabled=true;
    save.onclick=async()=>{const grades=Object.entries(picks).filter(([,v])=>v.grade).map(([blind,v])=>({blind,grade:v.grade,word:v.word||''}));
      if(!grades.length)return;save.disabled=true;save.textContent='saving';
      const res=await fetch('/grade',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({instrument:ins.id,grades})});
      const j=await res.json();if(j.fit)cal=j.fit;load()};
    s.append(save);list.append(s)}
  foot()}
function foot(){document.getElementById('foot').textContent=cal&&cal.note?'the ear '+cal.note:''}
async function load(){stop();const y=window.scrollY;render(await (await fetch('/state')).json());window.scrollTo(0,y)}
load();
</script></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    session: Session = None  # type: ignore[assignment]
    server_version = "rea-audio-grade"

    def log_message(self, *a):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        s = self.session
        if path == "/":
            self._send(200, PAGE.replace("__SLUG__", s.slug).encode("utf-8"), "text/html; charset=utf-8")
        elif path == "/state":
            self._json(s.state())
        elif path.startswith("/clip/"):
            try:
                p = s.clip_path(path[6:].split(".")[0])
            except Exception as e:
                log(f"grade: clip failed ({type(e).__name__}: {e})")
                self._json({"error": "clip failed"}, 500)
                return
            if p is None:
                self._json({"error": "no such clip"}, 404)
                return
            size = p.stat().st_size
            rng = self.headers.get("Range") or ""
            i0, i1, code = 0, size - 1, 200
            if rng.startswith("bytes="):
                a, _, b = rng[6:].partition("-")
                try:
                    i0 = int(a) if a else 0
                    i1 = min(int(b), size - 1) if b else size - 1
                    code = 206 if 0 <= i0 <= i1 else 200
                except ValueError:
                    i0, i1 = 0, size - 1
                if code != 206:
                    i0, i1 = 0, size - 1
            with open(p, "rb") as f:
                f.seek(i0)
                data = f.read(i1 - i0 + 1)
            extra = {"Accept-Ranges": "bytes"}
            if code == 206:
                extra["Content-Range"] = f"bytes {i0}-{i1}/{size}"
            self._send(code, data, "audio/wav", extra)
        else:
            self._json({"error": "not found"}, 404)

    do_HEAD = do_GET

    def do_POST(self) -> None:
        if self.path.split("?", 1)[0] != "/grade":
            self._json({"error": "not found"}, 404)
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(min(n, 1 << 20)) or b"{}")
            self._json(self.session.grade(str(body.get("instrument") or body.get("section")), body.get("grades") or []))
        except KeyError:
            self._json({"error": "no such section"}, 404)
        except (ValueError, TypeError) as e:
            self._json({"error": f"bad request: {e}"}, 400)


def serve(session: Session, port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    """A server bound to 127.0.0.1 (never another interface) on `port` (0 = any free one), not yet
    running: call serve_forever() on it. Returns (server, url)."""
    handler = type("GradeHandler", (Handler,), {"session": session})
    srv = ThreadingHTTPServer(("127.0.0.1", port), handler)
    srv.daemon_threads = True
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/"


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m rea_audio.grade", description="Grade rebuilt sounds by ear on a local page.")
    ap.add_argument("out", help="a breakdown folder (out/<slug>)")
    ap.add_argument("--set", dest="set_file", help="a set file: exactly the rows to grade (see the module docstring)")
    ap.add_argument("--renders", help="folder with manifest.json of LMMS per-track renders")
    ap.add_argument("--only", action="append", help="instrument id (repeatable; without --set)")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--no-ear", action="store_true", help="do not score the candidates (grades then cannot train the ear)")
    ap.add_argument("--threads", type=int, default=3, help="CPU threads for the background work")
    ap.add_argument("--by", default="listener")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if not (out / "work").is_dir():
        ap.error(f"{out} is not a breakdown folder (no work/)")
    if a.set_file and not Path(a.set_file).is_file():
        ap.error(f"no set file {a.set_file}")
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(max(1, a.threads))
    except ImportError:
        pass
    t0 = time.monotonic()
    session = Session(out, Path(a.renders) if a.renders else None, a.only, a.seconds, not a.no_ear, by=a.by,
                      set_file=Path(a.set_file) if a.set_file else None)
    if not session.instruments:
        log("grade: nothing to grade (no section with a separated part and a candidate)")
        session.close()
        return 1
    srv, url = serve(session, a.port)
    session.start()
    n = sum(len(i["cands"]) for i in session.instruments)
    print(f"{url}   ({len(session.instruments)} sections, {n} clips to grade, up in {time.monotonic() - t0:.1f} s; "
          f"Ctrl-C to stop)", flush=True)
    try:
        srv.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        session.close()
    print(f"grade: stopped, {session.saved} grades saved", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
