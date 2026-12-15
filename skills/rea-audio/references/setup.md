# Setup

rea-audio is a Python CLI plus this skill. The CLI's own environment never imports torch: the
heavy models (Demucs, Beat This!, SheetSage2) run as subprocesses in **two more environments that
`rea-audio setup` builds**, one model per process. Nothing here needs an account, a key or money.

Below, `rea-audio` means the CLI inside the repo's `.venv`: `<repo>/.venv/Scripts/rea-audio.exe`
on Windows, `<repo>/.venv/bin/rea-audio` on macOS / Linux.

## 1. Check first

```bash
rea-audio doctor
```

Every line `OK` (or `WARN`, an optional extra): you're done. A `BAD` line is followed by
`fix: <the exact command>`; `rea-audio setup` fixes all the model lines at once.
`rea-audio doctor --json` gives the same rows as `{name, status, detail, fix}`.

The three `WARNING:root:... Coremltools / tflite / Tensorflow` lines basic-pitch prints are
expected: it runs on ONNX here.

## 2. Install (fresh machine)

Needs: [uv](https://docs.astral.sh/uv/), git, ffmpeg + ffprobe on PATH (Windows
`winget install Gyan.FFmpeg` then a new terminal; macOS `brew install ffmpeg`; Linux
`sudo apt install ffmpeg`). uv fetches Python 3.11 itself if the machine has none.

```bash
git clone https://github.com/TerraByte-Dev/rea-audio
cd rea-audio
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -e .      # macOS / Linux: .venv/bin/python
.venv/Scripts/rea-audio setup --dry-run        # the plan and its sizes; changes nothing
.venv/Scripts/rea-audio setup --link-skill     # build envs, fetch + verify weights, link the skill
.venv/Scripts/rea-audio doctor
mkdir out                                      # default output folder; or pass -o <folder> to `run`
```

Say the sizes from `--dry-run` to the user before the real run: it is a multi-GB download.

### What setup does

One home holds everything: `REA_AUDIO_HOME`, by default the platform cache folder
(`%LOCALAPPDATA%\rea-audio`, `~/Library/Caches/rea-audio`, `~/.cache/rea-audio`). Put it on
another drive once with `rea-audio setup --home <dir>`; the choice is written to
`~/.rea-audio/config.json` and used from then on.

| Step (`--only` name) | Builds | Download | On disk |
|---|---|---|---|
| `main` | basic-pitch 0.4.0 into the CLI's env, without its TensorFlow deps | 1 MB | 30 MB |
| `torch` | `<home>/envs/torch`: torch + torchaudio (CUDA wheels when `nvidia-smi` answers, else CPU), demucs 4.1.0, beat_this 1.1.0, yt-dlp | 2.1 GB | 3.2 GB |
| `sheetsage` | `<home>/envs/sheetsage`: torch 2.8.0 (cu126 or CPU) + transformers 4.45.2 and the other pins SheetSage2 runs with | 3.0 GB | 6.9 GB |
| `demucs` | htdemucs_6s + htdemucs weights into `<home>/models/hf` | 139 MB | 139 MB |
| `voice` (optional) | WavLM Large and the prematched kNN-VC decoder into `<home>/models/voice`, checked by SHA-256. Use `rea-audio setup --only torch,voice` for just this workflow. | 1.33 GB | 1.33 GB |
| `beats` | beat_this final0 into `<home>/models/torch` (size + sha256 checked) | 81 MB | 81 MB |
| `sheetsage-weights` | SheetSage2 at revision `b83c3d79` + MERT-v2-FullSong into `<home>/models/hf`; every weight file re-hashed, then loaded once with the network switched off | 2.8 GB | 2.8 GB |
| `style` | Discogs-EffNet + genre head into `<home>/models/essentia` (sha256 from `rea_audio/style.py`) | 20 MB | 20 MB |
| `soundfont` | GeneralUser GS into `<home>/soundfonts`, only if no soundfont is configured | 32 MB | 32 MB |
| `bandit` (only with `--with-bandit` or `--with bandit`) | BandIt v2 ONNX into `<home>/models` (sha256 checked). Needed to tell speech, free-time music and foley apart: without it anything with no steady beat is treated as a sound | 149 MB | 149 MB |
| `bandit-gpu` (only with `--with bandit-gpu`) | `<home>/envs/bandit`: a GPU build of onnxruntime (DirectML on Windows, CUDA on Linux), so BandIt takes seconds per minute of audio instead of minutes | 25-150 MB | 25-150 MB |
| `whisper` (only with `--with whisper`) | faster-whisper 1.2.1 into `<home>/envs/torch` + the `small` weights into `<home>/models/whisper`: the words of a speech or broadcast, with timings, on the CPU. Never used to imitate a voice | 610 MB | 610 MB |

Example setup measurements (RTX 3070 Laptop, Windows 11, home on a USB hard disk), 2026-12-11:
the whole setup took 22.3 minutes (torch env 7 min, sheetsage env 11.5 min, SheetSage2 + MERT weights 3 min, the rest under 1 min), downloads about 8 GB and leaves 13.0 GB in the home (envs 3.2 + 6.9 GB, weights 2.9 GB). A second run takes under a second. Disk and time are measured; the two env download figures are the wheel sizes. The first model run after a reboot is slow from a hard disk (Beat This! 65 s cold, 8 s warm). When uv's wheel cache (`UV_CACHE_DIR`) is on the same drive as the home, the envs are hard links into it and the cache costs no extra space. CPU-only (`--cpu`) the two environments are roughly 250 MB / 330 MB to download
and 1.1 GB / 1.3 GB on disk (estimates, not measured).

- **Idempotent and resumable.** Each step checks whether it is already done; a second run prints
  `nothing to do`. After an interruption run the same command again: uv and the Hugging Face hub
  resume their own downloads, plain files resume from a `.part` file. An environment counts as
  built only once it imports everything and its `.setup-ok` marker is written.
- **Flags:** `--cpu` (CPU wheels even with a GPU), `--torch-backend cu128` (choose the CUDA build
  for both envs when the automatic one does not see the GPU), `--only a,b` / `--skip a,b`,
  `--force` (redo), `--with bandit,bandit-gpu,whisper` (optional steps; `--with-bandit` still works),
  `--home <dir>`, `--tmp <dir>`, `--link-skill`,
  `--licences` (print the table in section 7).
- **Records:** `<home>/setup.json` (per step: seconds, bytes, versions), each env's
  `requirements.lock` (exact versions installed), `<home>/setup-runs.jsonl` (PID of every child
  process, written before it is waited on).
- It never installs into an interpreter it did not create, and never touches `~/.cache`.

## 3. Which interpreter runs what

For each of the two model environments rea-audio uses the first that exists:

1. its own env under `<home>/envs/` (once setup has written its `.setup-ok`);
2. the interpreter named by `REA_AUDIO_TORCH_PY` / `REA_AUDIO_SHEETSAGE_PY`
   (SheetSage2 is used only if a `.setup-ok` file sits beside that venv);
3. optional local fallback with PianoReel's `.venv` / `.venv-sheetsage`, **read-only** (never
   pip-install into them, never rebuild them from here).

`doctor` prints which one is in use in square brackets. `REA_AUDIO_EXTRA_PY`
(`<repo>/.venv-extra`) is reserved for models not wired yet (lv-chordia, ADTOF, PANNs).

## 4. Settings

Each is read from the environment variable, then `~/.rea-audio/config.json` (a flat
`{"REA_AUDIO_HOME": "D:/cache/rea-audio"}` object; move the file itself with `REA_AUDIO_CONFIG`),
then the default.

| Variable | Default | What |
|---|---|---|
| `REA_AUDIO_HOME` | platform cache folder | envs, weights, soundfont, setup records (several GB) |
| `REA_AUDIO_MODELS` | `<home>/models` | weights only |
| `REA_AUDIO_TMP` | `<home>/tmp` | TEMP/TMP for every model subprocess |
| `REA_AUDIO_MEMORY` | `~/.rea-audio` | per-song user corrections (small; not a cache, never wiped by setup) |
| `REA_AUDIO_THREADS` | half the cores, at most 8 | thread cap |
| `REA_AUDIO_SF2` | Keys' GeneralUser GS if present, else `<home>/soundfonts/GeneralUser-GS.sf2` | soundfont for the LMMS remake and the hear-alone players |
| `REA_AUDIO_FLUIDSYNTH` | `C:/tools/fluidsynth/bin/fluidsynth.exe`, else `fluidsynth` on PATH | MIDI -> audio for the hear-alone players and self-check |
| `REA_AUDIO_KEYS_MUSIC` | the listener's `Keys/backend/music.py` | optional theory module (key ranking, spelling). Missing: a built-in fallback runs |
| `REA_AUDIO_DAWS` | `lmms,kit` | which remake writers run (`reaper` is opt-in) |

## 5. Caches: never set HF_HOME

**Do not set `HF_HOME` or `TORCH_HOME`, globally or for a run.** rea-audio's own environments each
carry a `rea_audio_home.pth` file (written by setup) that points only that interpreter at
`<home>/models/hf` and `<home>/models/torch`, so their weights never mix with anyone else's cache
and nothing else on the machine is redirected. A borrowed interpreter (cases 2 and 3 above) keeps
its default `~/.cache`, where its weights already are; setting `HF_HOME` for it makes them vanish
and SheetSage2, which always runs offline, fails.

## 6. Output folder

Breakdowns go to `<repo>/out/<slug>/` unless `-o <folder>` is given. In a fresh clone create it
once (`mkdir out`).

## 7. Licences

Every model rea-audio runs or plans for, from `rea_audio/capabilities/models.yaml`
(`rea-audio setup --licences` prints the same). **Commercial = no** means the weights may not be
used in anything sold: as shipped, rea-audio is a personal study tool, and what it writes from
those models (stems, chord and melody readings, style names) carries the same limit.

| Model | What it does here | Code licence | Weights licence | Commercial use |
|---|---|---|---|---|
| `htdemucs_6s` | 6-stem separation | MIT | unclear (Meta research release) | no |
| `wavlm_large_knn_vc` | local speech conversion | MIT (kNN-VC), BSD (torchaudio) | check the encoder and decoder releases separately before distribution | unknown |
| `htdemucs` | 4-stem separation (refine rung) | MIT | unclear (Meta research release) | no |
| `beat_this_final0` | beats + downbeats | MIT | MIT (trained on copyrighted audio; the authors' README warns) | yes |
| `sheetsage2` | melody, chords, key, structure | custom (remote code, pinned revision) | CC BY-NC 4.0 (adapter on MERT-v2, also NC) | no |
| `basic_pitch_0.4.0` | bass transcription | Apache-2.0 | Apache-2.0 | yes |
| `chroma_template` | second chord reader (triads) | Apache-2.0 (this repo) | none (no weights) | yes |
| `keys_music` | key ranking, spelling (optional) | TerraByte-Dev/Keys | none (no weights) | yes |
| `band_onsets` | drum hit sketch | Apache-2.0 (this repo) | none (no weights) | yes |
| `essentia_discogs_effnet_genre400` | style / genre names | AGPL-3.0 upstream; preprocessing re-implemented here, not copied | CC BY-NC-SA 4.0 | no |
| `bandit_v2` | speech / music / effects split (optional) | Apache-2.0 | CC BY-SA 4.0 | conditional (share-alike) |
| `lv-chordia` | planned, not installed | MIT | verify before install | unknown |
| `adtof_pytorch` | planned, not installed | - | verify before install | unknown |
| `panns_cnn14` | planned, not installed | MIT | verify (AudioSet-trained) | unknown |

Not models, also fetched: GeneralUser GS soundfont (S. Christian Collins, GeneralUser GS License
v2.0: free for any use including commercial music); FFmpeg and FluidSynth are installed by the
user (LGPL/GPL builds). yt-dlp is Unlicense; what you download with it is your responsibility.

## Doctor lines and their fixes

`doctor` prints these itself; the table is for reading without running it.

| Line | Status when missing | Fix |
|---|---|---|
| ffmpeg / ffprobe | BAD | `winget install Gyan.FFmpeg` (new terminal) / `brew install ffmpeg` / `sudo apt install ffmpeg` |
| uv | BAD until the envs exist | the install line `doctor` prints (astral.sh/uv) |
| torch env | BAD | `rea-audio setup --only torch` |
| sheetsage env | BAD | `rea-audio setup --only sheetsage` |
| weights: htdemucs | BAD | `rea-audio setup --only demucs` |
| weights: beat_this | BAD | `rea-audio setup --only beats` |
| weights: SheetSage2 + MERT | BAD | `rea-audio setup --only sheetsage-weights` |
| weights: style | BAD | `rea-audio setup --only style` |
| basic-pitch | BAD | `rea-audio setup --only main` |
| soundfont | WARN (LMMS project has no sounds, no hear-alone clips) | `rea-audio setup --only soundfont` |
| fluidsynth | WARN (no hear-alone clips) | Windows: unzip a release from github.com/FluidSynth/fluidsynth/releases and set `REA_AUDIO_FLUIDSYNTH`; `brew install fluid-synth`; `sudo apt install fluidsynth` |
| Keys music.py | WARN (plainer note names) | nothing to install |
| BandIt v2 | WARN (sfx clips skip the speech/music/effects split) | `rea-audio setup --only bandit` |
| out/ | BAD | `mkdir out` in the repo, or `-o <folder>` |

A setup step that fails prints `BAD <step>: <reason>`; run the same command again to resume.
"CUDA wheels installed but torch sees no GPU" means the driver is older than the chosen CUDA
build: `rea-audio setup --only torch --force --torch-backend cu126` (or `--cpu`).
