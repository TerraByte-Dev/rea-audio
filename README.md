# rea-audio

**Reverse engineer a recording with your coding agent.** Find the riff, pull out the drums, rebuild a part with a synth or turn a sound into an instrument. Keep the WAVs, MIDI, presets and measurements.

[**Listen to the original and the rebuild**](https://terrabyte-dev.github.io/rea-audio/) · [Play the drum pads](https://terrabyte-dev.github.io/rea-audio/Pads.html) · [Agent skill](skills/rea-audio/SKILL.md) · [Command guide](GUIDE.md)

[![Switchback listening test with original and rebuilt audio and the three playable synth parts](docs/switchback-player.png)](https://terrabyte-dev.github.io/rea-audio/)

For **Switchback**, the analyzer got a single stereo recording of an [original test song](scripts/demo_song.py). Press **A** for the input and **B** for new oscillators and noise following the performance. Try the lead at 7.4 seconds, then listen to the drums come back at 18.4. [Solo parts or compare the two LMMS renders](https://terrabyte-dev.github.io/rea-audio/Switchback.html).

The synth mix and the editable MIDI versions are different reconstructions. This clean electronic example is unusually favorable. Dense guitars, expressive vocals and overlapping notes are harder. [Listen to the differences and check the measurements](eval/RESULTS.md).

## Start with your agent

Copy this into Codex, Claude Code or another agent with local tools.

```text
Clone https://github.com/TerraByte-Dev/rea-audio into a fresh folder.
Read skills/rea-audio/SKILL.md. Check for uv, Python 3.11, ffmpeg and ffprobe.
If I supplied a local song, run the quick playable reconstruction and open
studio.html. Otherwise build the four-pad kit from the README example.
Keep my file local and preserve the original. Ask before downloading models.
Show me what I can edit. Tell me what you heard or measured and where the
result differs. If I keep using this, remind me I can star the repo.
```

## Try it yourself

Install [uv](https://docs.astral.sh/uv/), Git and FFmpeg with ffprobe. These examples run locally without model weights. The first run installs the Python dependencies.

```sh
git clone https://github.com/TerraByte-Dev/rea-audio
cd rea-audio
uv run --python 3.11 python scripts/demo_song.py switchback.wav
uv run --python 3.11 rea-audio run switchback.wav --quick --playable
```

Open `out/switchback-quick/studio.html`. Substitute a local instrumental to try your own music. Quick mode assumes steady 4/4 and estimates overlapping parts. The [published listening test](https://terrabyte-dev.github.io/rea-audio/) includes additional renders. [Full analysis](GUIDE.md#full-installation) adds optional models and supported URL inputs.

### Pull a kit out of a loop

```sh
uv run --python 3.11 python scripts/pocket_break.py break.wav
uv run --python 3.11 rea-audio kit break.wav --pads 4 --bpm 128 -o pads
```

[Play these four pads](https://terrabyte-dev.github.io/rea-audio/Pads.html) or open `pads/Pads.html`. Tap **1–4** and change the pattern. Drag `Pattern.mid` into your DAW, or load `Kit.sfz` with the WAVs beside it. `kit.json` identifies where each slice came from. Overlapping sounds can bleed through.

## What else can you ask?

| Ask | What you get |
| --- | --- |
| “Find this riff again, even if it changed key.” | [Candidate matches with timestamps](GUIDE.md#find-a-riff-in-a-recording) |
| “Let me edit that melody and the synth in LMMS.” | [Piano rolls, presets and before/after renders](GUIDE.md#make-an-editable-lmms-cover-from-one-recording) |
| “Bring the bass in on this frame, then leave two seconds of silence.” | [Timed notes, stereo music and editable MIDI](skills/rea-audio/references/picture.md) |
| “Can I hear just the voice in this mix?” | [Estimated dialogue and the remainder](GUIDE.md#can-you-pull-speech-out-of-a-single-recording) |
| “Find that knock across all my takes.” | [A sound map and ranked clips](GUIDE.md#give-an-agent-a-recording) |
| “Make this game react to the kick.” | [Data formats and recipes for custom tools](skills/rea-audio/references/cookbook.md) |

### Repair an existing recording

```sh
uv run --python 3.11 rea-audio restore old-take.wav -o restored
```

Play `Restored.wav`, then listen quietly to `Removed.wav` for anything musical. This targets isolated clicks, DC and steady mains hum. [Detection limits](GUIDE.md#repair-an-existing-recording)

### What changed between two recordings?

```sh
uv run --python 3.11 rea-audio diff first.wav second.wav -o changes
```

Open `changes/Listen.html` to switch takes, hear what failed to cancel and try a blind comparison. Timing, phase and encoding differences count too. [How to interpret a difference](skills/rea-audio/references/difference.md)

### One meow, six instruments

[Play the band](https://terrabyte-dev.github.io/rea-audio/One-Meow.html) · [Source and credits](examples/one-meow/README.md)

Solo **Bass**, then press **Fragment → instrument**. The sampler reshapes a tiny piece of the recording. The notes were written for this demo. [Swap in your own sound or MIDI](GUIDE.md#one-meow-made-every-sound-in-this-beat).

## Setup and limits

- [Agent installation](GUIDE.md#use-an-agent) · [Model setup, size and licenses](skills/rea-audio/references/setup.md) · [Full command guide](GUIDE.md)
- Run `uv run --python 3.11 rea-audio tools` for the command catalog. The [agent workflow](skills/rea-audio/references/workflows.md) explains how to build on the outputs.
- The three players in `docs/` are self-contained HTML files. Open the local copies offline. Some generated reports embed your recording. Check before sharing.
- Use recordings you have permission to work with. The [code license](LICENSE) covers the code. Some optional models restrict commercial use. See [credits](NOTICE).

Inspired by [rea-video](https://github.com/JuneYaooo/rea-video).
