"""Where things live: interpreters for heavy models, tools, caches. `rea-audio setup` builds what
is missing and `rea-audio doctor` checks each one.

Every setting is read in this order: environment variable, then the user config file
(`~/.rea-audio/config.json`, a flat {"REA_AUDIO_...": "value"} object written by
`rea-audio setup --home ...`; its own location can be moved with REA_AUDIO_CONFIG), then a default.

Rules this file encodes (measured, see docs/decisions.md):
- The main env never imports torch. Heavy models run as subprocesses in other interpreters.
- Interpreters, in order: rea-audio's own env under REA_AUDIO_HOME/envs (built by `rea-audio
  setup`, used once its `.setup-ok` marker exists), then REA_AUDIO_TORCH_PY / REA_AUDIO_SHEETSAGE_PY,
  then PianoReel's venvs, which are used READ-ONLY: never
  pip-install into them, never trigger their rebuild.
- HF_HOME / TORCH_HOME are never set by this process or by runner_env(). rea-audio's own envs carry
  a `rea_audio_home.pth` (written by setup) that points them at REA_AUDIO_MODELS when that
  interpreter starts, so weights are per-runner; a borrowed interpreter keeps its default ~/.cache.
- Runner TEMP/TMP point at REA_AUDIO_TMP.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parent.parent
RUNNERS = Path(__file__).resolve().parent / "runners"
_PROJECTS = Path.home() / ".rea-audio" / "optional"
_PIANOREEL = _PROJECTS / "PianoReel"
_KEYS = _PROJECTS / "Keys"

USER_DIR = Path.home() / ".rea-audio"          # tiny user data: config.json + corrections memory
OK_MARKER = ".setup-ok"                        # written into an env by setup when it imports cleanly
PTH_NAME = "rea_audio_home.pth"                # per-env weights location (see module docstring)


def config_file(environ: Mapping[str, str] | None = None) -> Path:
    environ = os.environ if environ is None else environ
    return Path(environ.get("REA_AUDIO_CONFIG") or USER_DIR / "config.json")


def load_user_config(environ: Mapping[str, str] | None = None) -> dict:
    """The user config file as a dict of strings; {} when missing or unreadable."""
    try:
        d = json.loads(config_file(environ).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: str(v) for k, v in d.items() if isinstance(k, str) and v not in (None, "")} if isinstance(d, dict) else {}


def default_home(environ: Mapping[str, str] | None = None, platform: str | None = None) -> Path:
    """The platform cache dir: where envs and weights go when REA_AUDIO_HOME is not chosen."""
    environ = os.environ if environ is None else environ
    platform = platform or sys.platform
    if platform.startswith("win"):
        base = environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "rea-audio"
    if platform == "darwin":
        return Path.home() / "Library" / "Caches" / "rea-audio"
    return Path(environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "rea-audio"


def _exists(path: Path) -> bool:
    """Path.exists(), but False when the drive itself can't be read (Windows raises OSError, e.g.
    WinError 1005, for an empty card reader or unformatted volume) instead of crashing resolve()."""
    try:
        return path.exists()
    except OSError:
        return False


def env_python(env_dir: Path, platform: str | None = None) -> Path:
    """The interpreter inside a venv folder."""
    win = (platform or sys.platform).startswith("win")
    return Path(env_dir) / ("Scripts/python.exe" if win else "bin/python")


def env_root(python: Path) -> Path:
    return Path(python).parent.parent


def resolve(environ: Mapping[str, str] | None = None, user: dict | None = None) -> dict:
    """Every path, from (environment, user config, defaults). Pure: tests call it with fakes."""
    environ = os.environ if environ is None else environ
    user = load_user_config(environ) if user is None else user

    def get(name: str) -> str | None:
        return environ.get(name) or user.get(name) or None

    def p(name: str, default: Path | str) -> Path:
        return Path(get(name) or default)

    home = p("REA_AUDIO_HOME", default_home(environ))
    envs = home / "envs"

    def interp(var: str, own_name: str, borrowed: Path) -> tuple[Path, str]:
        own = env_python(envs / own_name)
        if _exists(own) and _exists(env_root(own) / OK_MARKER):
            return own, "own"
        if get(var):
            return Path(get(var)), "env"
        if _exists(borrowed):
            return borrowed, "pianoreel"
        return own, "missing"

    torch_py, torch_src = interp("REA_AUDIO_TORCH_PY", "torch", env_python(_PIANOREEL / ".venv"))
    ss_py, ss_src = interp("REA_AUDIO_SHEETSAGE_PY", "sheetsage", env_python(_PIANOREEL / ".venv-sheetsage"))

    keys_sf2 = _KEYS / "soundfonts" / "GeneralUser-GS.sf2"
    own_sf2 = home / "soundfonts" / "GeneralUser-GS.sf2"
    fluid_default = Path("C:/tools/fluidsynth/bin/fluidsynth.exe")
    fluid = get("REA_AUDIO_FLUIDSYNTH") or (fluid_default if _exists(fluid_default) else None) \
        or shutil.which("fluidsynth") or fluid_default
    return {
        "APP_HOME": home, "ENVS": envs,
        "TORCH_PY": torch_py, "TORCH_SRC": torch_src,
        "SHEETSAGE_PY": ss_py, "SHEETSAGE_SRC": ss_src, "SHEETSAGE_OK": env_root(ss_py) / OK_MARKER,
        "EXTRA_PY": p("REA_AUDIO_EXTRA_PY", env_python(ROOT / ".venv-extra")),
        "KEYS_MUSIC": p("REA_AUDIO_KEYS_MUSIC", _KEYS / "backend" / "music.py"),
        "FLUIDSYNTH": Path(fluid),
        "SOUNDFONT": p("REA_AUDIO_SF2", keys_sf2 if _exists(keys_sf2) else own_sf2),
        "OWN_SOUNDFONT": own_sf2,
        "MODELS": p("REA_AUDIO_MODELS", home / "models"),
        "SCRATCH": p("REA_AUDIO_TMP", home / "tmp"),
        "HOME": p("REA_AUDIO_MEMORY", USER_DIR),
        "MAX_THREADS": int(get("REA_AUDIO_THREADS") or min(8, max(1, (os.cpu_count() or 2) // 2))),
    }


_R = resolve()
APP_HOME: Path = _R["APP_HOME"]            # REA_AUDIO_HOME: envs/, models/, soundfonts/, tmp/, setup.json
ENVS: Path = _R["ENVS"]
TORCH_PY: Path = _R["TORCH_PY"]            # Demucs, Beat This!, yt-dlp
TORCH_SRC: str = _R["TORCH_SRC"]           # "own" | "env" | "pianoreel" | "missing"
SHEETSAGE_PY: Path = _R["SHEETSAGE_PY"]    # SheetSage2 (torch 2.8 + transformers 4.45)
SHEETSAGE_SRC: str = _R["SHEETSAGE_SRC"]
SHEETSAGE_OK: Path = _R["SHEETSAGE_OK"]    # the pipeline runs SheetSage2 only when this marker exists
EXTRA_PY: Path = _R["EXTRA_PY"]
KEYS_MUSIC: Path = _R["KEYS_MUSIC"]
FLUIDSYNTH: Path = _R["FLUIDSYNTH"]
SOUNDFONT: Path = _R["SOUNDFONT"]
OWN_SOUNDFONT: Path = _R["OWN_SOUNDFONT"]  # where `rea-audio setup --only soundfont` puts one
MODELS: Path = _R["MODELS"]                # REA_AUDIO_MODELS: essentia/, hf/, torch/, bandit
SCRATCH: Path = _R["SCRATCH"]              # REA_AUDIO_TMP
HOME: Path = _R["HOME"]                    # REA_AUDIO_MEMORY: per-song user corrections (small, not a cache)
OUT = (ROOT if (ROOT / "BLIP.md").exists() else Path.cwd()) / "out"
MAX_THREADS: int = _R["MAX_THREADS"]       # REA_AUDIO_THREADS; default half the cores, at most 8


def ffmpeg_hint() -> str:
    if sys.platform.startswith("win"):
        return "winget install Gyan.FFmpeg   (then open a new terminal)"
    if sys.platform == "darwin":
        return "brew install ffmpeg"
    return "sudo apt install ffmpeg"


def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError(f"ffmpeg is not on PATH ({ffmpeg_hint()})")
    return exe


def ffprobe() -> str:
    exe = shutil.which("ffprobe")
    if not exe:
        raise RuntimeError(f"ffprobe is not on PATH ({ffmpeg_hint()})")
    return exe


def runner_env() -> dict:
    """Environment for a model subprocess: scratch dir, thread caps, UTF-8. No HF_HOME / TORCH_HOME
    here: rea-audio's own envs set theirs from their .pth file, borrowed ones keep their default."""
    SCRATCH.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(TEMP=str(SCRATCH), TMP=str(SCRATCH), PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
               OMP_NUM_THREADS=str(MAX_THREADS), MKL_NUM_THREADS=str(MAX_THREADS))
    return env


def doctor() -> list[tuple[str, bool, str]]:
    """(name, ok, detail) per check, kept for callers of the old shape. Optional pieces that are
    missing count as ok here; `rea_audio.setup.doctor()` has the full rows with fix commands."""
    from . import setup
    return [(r["name"], r["status"] != "BAD", r["detail"]) for r in setup.doctor()]
