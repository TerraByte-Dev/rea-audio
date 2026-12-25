# rea-audio

**Reverse engineer audio with your coding agent.** Give it a recording and ask why the drop hits, where a riff returns or how to play that sound on a keyboard. Get timestamped evidence, audio you can solo and files you can edit.

[**Open the listening room →**](https://terrabyte-dev.github.io/rea-audio/) · [For audio engineers](#for-audio-engineers) · [15 agent prompts](https://terrabyte-dev.github.io/rea-audio/#recipes) · [Quick start](#start-with-your-agent) · [Command guide](GUIDE.md) · [Agent skill](skills/rea-audio/SKILL.md)

[![Three listening experiments. Click to compare exports, remove a buzz or build a drum kit.](docs/listen.gif)](https://terrabyte-dev.github.io/rea-audio/)

**Try it in headphones.** Press Play on [Night Bus](https://terrabyte-dev.github.io/rea-audio/#diff), then switch from **Mix A** to **A − B** mid-beat. The drums, bass and chords disappear. The lead and its echo stay. Both exports share the exact same backing. [Play the written lead in your DAW](https://terrabyte-dev.github.io/rea-audio/Lead.mid). The MIDI comes from the original score, before the delay effect. [Have only one mix?](#what-if-i-only-have-one-mix)

| Try in your browser | Take it with you |
| --- | --- |
| [Compare your own WAVs](https://terrabyte-dev.github.io/rea-audio/#diff) · Select **Use my files**. The first 30 seconds stay in your tab. | [Align full takes and export the difference](#what-changed-between-two-recordings) |
| [Remove the buzz](https://terrabyte-dev.github.io/rea-audio/#restore) · Switch to **Removed** and listen for any missing music. | [Reproduce the repair](#repair-an-existing-recording) |
| [Cut a drum break](https://terrabyte-dev.github.io/rea-audio/#kit) · Hear a new beat made from four slices. | [Play the sequencer](https://terrabyte-dev.github.io/rea-audio/Pads.html) · [Download WAVs + SFZ + MIDI](https://terrabyte-dev.github.io/rea-audio/Pocket.zip) |

## For audio engineers

The jobs around the mix, from a terminal or through your agent. These run on your machine, with no models, GPU or
upload. Your files are never changed. Results keep your sample rate,
channels and timecode, and go to a new folder you name with `-o`.

```sh
uv tool install --python 3.11 git+https://github.com/TerraByte-Dev/rea-audio     # needs uv, Git and FFmpeg
rea-audio session raw-tracks/ --match rough.wav -o prep
```

| You have | Run | You get |
| --- | --- | --- |
| A folder of raw tracks | [`session`](skills/rea-audio/references/session.md) `raw-tracks/ --match rough.wav` | A REAPER project and a DAWproject (Bitwig, Studio One, Cubase) with the faders and pans read back out of the rough mix, flipped mics set right, duplicates muted and a marker on every fault |
| Files that just came in, or are about to go out | [`qc`](skills/rea-audio/references/qc.md) `folder/ --spec spotify` | Clipping, clicks, dropouts, hum, DC, cut tails and mismatches, each with its time and the command that fixes it. Pass or fail for Spotify, Apple, YouTube, ACX, EBU R 128, ATSC, Netflix and CD |
| A clipped take | [`declip`](skills/rea-audio/references/declip.md) `take.wav` | The flattened peaks rebuilt, every other sample untouched |
| A noisy or roomy voice | [`dialogue`](#clean-a-voice-take) `take.wav` | Hum, clicks, pops, noise, room and harsh s taken down, with a file of what each stage removed |
| A cough, phone or siren | [`inpaint`](#take-out-a-cough-a-click-or-a-siren) `take.wav --find` | That box of time and frequency repaired, the rest bit-identical |
| Several takes of one part | [`comp`](#line-up-takes-and-comp-the-best-phrases) `take1.wav take2.wav take3.wav` | The takes lined up, each phrase scored for faults, and a comp to start from |
| A sound you want to copy | [`fxmatch`](#copy-a-chain-from-before-and-after) `dry.wav wet.wav --apply new.wav` | The compressor, EQ, saturation and reverb settings, and your take through them |
| A room you have to match | [`room`](#read-the-room) `take.wav --dry lav.wav` | Decay times, room tone to fill edits, and an impulse response for your reverb |
| A finished mix | [`master`](#master-toward-a-reference) `mix.wav --reference record.wav` | A master toward the reference, checked after AAC and MP3, with a delivery table |
| Two versions of anything | [`diff`](#what-changed-between-two-recordings) or [`proof`](#prove-the-change) `before.wav after.wav` | What changed, as numbers and as audio you can play |

This is the top of the `SESSION.md` it wrote for a 17-file test folder built from real CC0 stems, with faults added on
purpose:

> 15 tracks, 44.1 kHz, 0:30.000, 140 BPM (from the audio).
>
> The faders and pans rebuild rough3: together they explain 99.2% of it. The rest is EQ, compression, effects or
> tracks that aren't here.
>
> **Check before you mix**
> - FAULT **Audio 14**: Clipped: 25 flattened peaks, the longest 0.32 ms, at -6.0 dBFS (it was clipped first and
>   turned down later).
>
> **Done, and worth knowing**
> - **02_Kick Out**: Polarity flipped, as it is in rough3.
> - **Gtr1 dup**: The same recording as Gtr1: muted.
> - **Tom 2**: Nothing on it.

These commands were run on real multitracks, speech in real rooms and solo instruments. The misses are published next
to the hits: [what they got right and wrong](eval/RESULTS.md#engineer-commands-on-real-recordings). They measure and
repair. They don't know what the song needs, so listen before you deliver.

## One WAV, four worlds

[Drive an animation with sound](scripts/conductor/README.md). Drop a marble on piano attacks, grow a city with a drum break, fly a pixel ship with a voice or draw patterns in virtual sand. All four scenes can use the [same eight seconds of audio](docs/mix.wav).

```sh
uv run --python 3.11 rea-audio motion docs/mix.wav --fps 30 -o drives
```

That gives you 240 frames of controls, plus edit markers and MIDI triggers. Use them in your own engine or [render the four examples](scripts/conductor/README.md).

## From a band to a 49-key piano

[**Play the piano roll**](https://terrabyte-dev.github.io/rea-audio/#arrange) · [Download all four MIDI files](https://terrabyte-dev.github.io/rea-audio/Piano.zip) · [Rebuild it](GUIDE.md#arrange-a-piano-part)

A melody climbs past the top key. Folding just the high D down an octave breaks the climb. Move both phrases together and the peak survives. Switch between **Held** and **Answer**. The right hand stays identical while the left hand changes rhythm. At 9.33 seconds, listen for the bass moving under the last note.

## Start with your agent

Paste this into Claude Code, Codex or another agent with a local terminal. Attach a recording or try the bundled example.

```text
Use https://github.com/TerraByte-Dev/rea-audio and read skills/rea-audio/SKILL.md.
If I attached a song, find the biggest change in the arrangement. Give me
timestamps, let me hear the parts and show me what I can edit in MIDI.
Otherwise make Night Bus from the README and isolate the added melody.
Work locally in a fresh output folder. Ask before downloading models.
Verify the files and tell me which conclusions are estimates.
```

[Pick a different prompt](https://terrabyte-dev.github.io/rea-audio/#recipes) or ask your agent to run `rea-audio tools` for the command catalog.

## What can you make?

| Start with | Ask your agent | Open or reuse |
| --- | --- | --- |
| Two mics in one conversation | [Sync the recorders and reduce the other voice on each mic.](skills/rea-audio/references/mics.md) | Aligned WAVs, removed audio and switchable listening examples |
| A radio recording | [Mark every recurring beep.](skills/rea-audio/references/signals.md) | Clickable timestamps, frequencies by channel and Audacity labels |
| A call where I hear myself twice | [Is there a delayed copy?](skills/rea-audio/references/signals.md#check-an-echo) | Delay in samples, a reversible edit when supported and the audio removed |
| A voice memo or video | [Where can I fit a sound effect?](GUIDE.md#find-edit-points-and-trigger-sounds) | Quiet windows, Audacity labels and WebVTT cues |
| An object tapping a desk | [Turn my timing into a percussion track.](GUIDE.md#find-edit-points-and-trigger-sounds) | MIDI triggers with the original attack timing |
| A song | [What changed in the last chorus?](GUIDE.md#try-a-song-without-model-downloads) | [AUDIO.md](docs/audiomd.md), section times, estimated chords and notes |
| A guitar phrase | [Find the same riff in another key.](GUIDE.md#find-a-riff-in-a-recording) | Ranked matches with timestamps |
| A recording session | [Find a similar knock in another take.](GUIDE.md#give-an-agent-a-recording) | A searchable sound map and cut clips |
| A synth hook | [Give me a patch I can play in a blank LMMS project.](GUIDE.md#take-the-sound-to-a-blank-lmms-project) | Native XPF instruments and a keyboard project |
| A full arrangement | [Let me rewrite the bass line.](GUIDE.md#make-an-editable-lmms-cover-from-one-recording) | Editable piano rolls, MIDI and listening comparisons |
| A video cut | [Write a question, leave silence, land the answer on frame.](skills/rea-audio/references/picture.md) | [Six-second cue sheet](examples/question.json), stereo WAV and MIDI |
| A voice-over | [Let the score dip under my narration.](GUIDE.md#score-a-short-video) | Score, separate hook and timing data |
| A speech | [Where does the speaker leave space?](skills/rea-audio/references/speech.md) | Delivery and recording analysis |
| Two authorized vocal takes | [Try my reference tone at two strengths.](GUIDE.md#convert-a-performance-with-a-reusable-voice-bank) | Converted performances and a reusable local bank |
| A game prototype | [Trigger an event on each kick.](skills/rea-audio/references/cookbook.md) | Timed events for your own code |
| One short sound | [Turn it into six instruments.](https://terrabyte-dev.github.io/rea-audio/One-Meow.html) | [Source, score and credits](examples/one-meow/README.md) · [Make a song quiz](GUIDE.md#can-you-name-the-song-from-one-sound) |

### What if I only have one mix?

For **dialogue**, try [isolate](skills/rea-audio/references/isolate.md). Compare the estimated speech with the remainder. Music can leak through. For **music**, try the quick breakdown below or [set up full stem separation](GUIDE.md#full-installation). A stem is an estimate of the recorded part. A synth reconstruction plays new sounds.

[Explore the Switchback reconstruction](https://terrabyte-dev.github.io/rea-audio/Switchback.html) · [Read the measurements](eval/RESULTS.md)

Switchback is a controlled electronic test. Solo the lead around 7.4 seconds. Listen for differences in attacks and sustained notes. The oscillator render and editable MIDI projects use different methods. Dense guitars, overlapping notes and expressive vocals are harder. The native LMMS mix can use automated EQ. The [standalone presets](GUIDE.md#take-the-sound-to-a-blank-lmms-project) carry their own sound without samples or master automation.

## Run it locally

Install Git, [uv](https://docs.astral.sh/uv/) and FFmpeg with ffprobe. These examples use Python 3.11. The first run installs dependencies. No model weights are needed here. Use fresh output folders.

```sh
git clone https://github.com/TerraByte-Dev/rea-audio
cd rea-audio
uv run --python 3.11 python scripts/night_bus.py night
```

### What changed between two recordings?

```sh
uv run --python 3.11 rea-audio diff night/mix.wav night/bed.wav -o changes
```

Open `changes/Listen.html` for switching and blind listening. Check `diff.json` for zero offset on this pair. `Difference.wav` contains the added part at its original level. Other recordings can leave timing, phase, mastering or codec differences. [How to interpret the result](skills/rea-audio/references/difference.md)

Background not a sample-exact copy? Add `--robust`. Use it when B was recorded on another clock, played again,
remixed, put through a room or encoded. It follows the timing, fits B's room and EQ, then keeps what only A has.
On four real songs with the vocals put back over the instrumental, the vocals end up 38 to 53 dB clearer against
what is left of the background after an MP3 round trip, a remix, a wandering tempo or a room. Backgrounds that
are different music? `--stems` splits both files and compares part by part: only in A, shared or replaced.
[Numbers and limits](eval/RESULTS.md#when-the-background-is-not-the-same-render-real-songs)

### Repair an existing recording

```sh
uv run --python 3.11 rea-audio restore night/noisy.wav -o restored
```

The [generator](scripts/night_bus.py) adds a stable 60 Hz buzz with three harmonics. Check `repairs.json` for 60, 120, 180 and 240 Hz. Compare `Restored.wav` with `night/keys.wav`, then listen quietly to `Removed.wav`. [Detection limits](GUIDE.md#repair-an-existing-recording)

### Prove the change

```sh
uv run --python 3.11 rea-audio proof night/noisy.wav restored/Restored.wav --ref night/keys.wav -o proof
```

`proof` measures any before/after pair, from rea-audio or any other tool: loudness, loudness range, true peak, the change per octave band, a multi-resolution spectral distance, and what was removed (as `Removed.wav`). With `--ref` it adds SI-SDR against a clean original. It flags new clipping, loudness jumps, added latency and removed layers loud enough to hold program material. `PROOF.md` is a table ready for a report. [What each number means](skills/rea-audio/references/proof.md)

### Copy a chain from before and after

```sh
uv run --python 3.11 rea-audio fxmatch vocal-dry.wav vocal-mixed.wav --apply vocal-take2.wav -o fx
```

`fxmatch` reads what a chain did from a dry take and its processed version. It gives the compressor's threshold, ratio, attack and release, any saturation, the EQ curve, and the reverb's decay time, pre-delay and level. It then re-renders the dry take through that chain and reports how close the result is (`fit_db`), so a match is never only claimed. `--apply` puts another take through the same chain, and the impulse response is saved for any convolution plug-in. [How it estimates each stage](skills/rea-audio/references/fxmatch.md)

### Take out a cough, a click or a siren

```sh
uv run --python 3.11 rea-audio inpaint take.wav --find -o candidates
uv run --python 3.11 rea-audio inpaint take.wav --box 3.20-3.45@500-4000 --box 12.004-12.016 -o fixed
```

`inpaint` repairs a box of time and frequency. It turns an intruder down to the level of the music around it, rebuilds a dropout from both sides, or predicts a short gap or click sample by sample. Everything outside the box stays bit-identical, and `Removed.wav` lets you hear exactly what came out. `--find` lists the regions that stand out, for you or an agent to choose from. [The methods and their measured results](skills/rea-audio/references/inpaint.md)

### Line up takes and comp the best phrases

```sh
uv run --python 3.11 rea-audio align lead.wav take2.wav -o aligned
uv run --python 3.11 rea-audio comp take1.wav take2.wav take3.wav -o comp
```

`align` puts re-played takes on one clock, following a tempo that wanders, and keeps their pitch. On test takes it lands within about 2 ms of every syllable. `comp` aligns every take, cuts the part at the quiet points they share, and scores each phrase for clipping, clicks, dropouts, sounds only one take has, and notes the other takes outvote. It joins the cleanest phrases with short crossfades, and `--pick` lets you overrule any phrase. [How they work and what they were measured on](skills/rea-audio/references/align.md)

### Find a sound in a recording

```sh
uv run --python 3.11 rea-audio signals call.wav -o scan
```

Open `scan/Listen.html` to hear each match in context. Agents can read the same timestamps from `scan/signals.json`. The scan checks each channel for recurring beeps, persistent tones and a fixed delay. [How to check an echo and audition an edit](skills/rea-audio/references/signals.md#check-an-echo)

### Read the room

```sh
uv run --python 3.11 rea-audio room dialogue.wav -o room
uv run --python 3.11 rea-audio room dialogue.wav --dry lav.wav -o room
```

`room` reads how long a recording's room rings (RT60 and EDT per octave) from the recording alone, and loops its room tone to fill edits. Give it the same take from a close mic, or record a sweep from `--make-sweep`, and it exports the room's impulse response for any convolution reverb, with DRR, C50 and C80. On 30 simulated rooms the sweep read the decay time exactly and a dry take came within 3%. In real rooms, 86 of 96 fifteen-second clips with a dry take landed within 20%, and 8 were refused as too noisy. [How each number is measured](skills/rea-audio/references/room.md)

### Learn an instrument from a solo

```sh
uv run --python 3.11 rea-audio model flute.wav -o flute
```

`model` learns a monophonic instrument from one solo: how its harmonics and breath change with pitch and loudness, as a few kilobytes of readable tables. It also writes the performance as `Notes.mid`, with bends, expression and breath. It re-plays the solo through the tables and proves the fit on the last 30% of the solo, which the tables never saw. On synthetic flute and bowed solos, unseen notes scored within 3-8% of seen ones, and pitch landed within 1 cent. When two players overlap it says not to trust the result. [How it works and what it was measured on](skills/rea-audio/references/model.md)

### See it

```sh
uv run --python 3.11 rea-audio look night/noisy.wav restored/Restored.wav -o look
```

`look` draws a recording as one PNG: a reassigned spectrogram (held notes are thin lines, hits are sharp edges) with brightness and rolloff, mel, chroma, spectral contrast, noise vs tone with onsets, and a tempogram. The same views are written as numbers in `look.json`: key estimate, tempo, brightness, and a codec cutoff if there is one. With two files it aligns them and draws B - A (here: blue is what the repair took out), and lists the stretches that changed and at what frequency. [What each panel shows](skills/rea-audio/references/look.md)

### Clean a voice take

```sh
uv run --python 3.11 rea-audio dialogue interview.wav -o clean
```

`dialogue` runs a dialogue editor's chain in order: hum (the real mains frequency, found to 0.002 Hz), mouth clicks, plosive pops, room-tone noise, the late room tail and harsh s. Each stage writes what it found and a `Removed-<stage>.wav` you can listen to, and `PROOF.md` measures every step. Nothing generative runs, so it cannot invent a word. On 64 clips from real rooms, a standard intelligibility score rose in 51 and fell in 5. `--skip` any stage. [How each stage decides](skills/rea-audio/references/dialogue.md)

### Master toward a reference

```sh
uv run --python 3.11 rea-audio master mix.wav --reference record.wav -o mastered
```

`master` matches a finished record's tonal balance (one linear-phase EQ), width (above 150 Hz only) and loudness. Then it runs a true-peak limiter that is checked again after AAC and MP3 encoding. It never limits deeper than `--max-limit` (6 dB) to hit a number, and says how far short it stopped. `MASTER.md` adds a delivery table: what Spotify, Apple Music, YouTube, Amazon, EBU R128 and ATSC A/85 would turn it down to, and whether the peaks pass. [How each step decides](skills/rea-audio/references/master.md)

### Split into 12 stems

```sh
uv run --python 3.11 rea-audio stems song.wav --model deformer -o split
```

`stems` splits a song with htdemucs_6s (6 stems, MIT) or Meta's new DeFormer (12 stems, including strings, wind, keys and acoustic and electric guitar). Then it checks the split without a reference: each stem's level and activity, how closely the stems sum back to the mix, and which stems move together. DeFormer's code and weights are CC-BY-NC (non-commercial) and need a GPU. rea-audio doesn't ship them. [Setup and checks](skills/rea-audio/references/stems.md)

### Pull a kit out of a loop

```sh
uv run --python 3.11 rea-audio kit night/break.wav --pads 4 --bpm 120 -o pads
```

Open `pads/Pads.html` and tap **1–4**. Load `Kit.sfz` beside its WAVs and drag `Pattern.mid` into your DAW. The rhythm is new. `kit.json` records the source time and filtering for each slice. Busy recordings can leave bleed.

### Break down your own instrumental

```sh
uv run --python 3.11 rea-audio run song.wav --quick --playable
uv run --python 3.11 rea-audio check out/song-quick
```

Open `out/song-quick/studio.html`. Quick mode assumes steady 4/4 and can choose half or double tempo. Check the grid and listen before editing notes. [Full setup and optional models](skills/rea-audio/references/setup.md)

## Build on the results

Agents can read the [overview and topic files](docs/audiomd.md), inspect only the relevant section and keep measurements separate from guesses. Use [workflows](skills/rea-audio/references/workflows.md) to resume a session or the [cookbook](skills/rea-audio/references/cookbook.md) to build a new tool. The [listening room build](scripts/build_lab.py) shows how to call three processors directly. Browser previews use 24 kHz WAVs. Use the CLI for full-resolution output.

Keep generated reports private if they embed recordings. Use audio and voices you have permission to use. [Apache 2.0](LICENSE) covers the code. Optional models have their own terms. [Credits](NOTICE)

Took a song apart? [Come show me in the Discord](https://discord.gg/MXBYHMpWk8).

Inspired by [REA](https://github.com/morluto/rea) and [rea-video](https://github.com/JuneYaooo/rea-video).
