# rea-audio command guide

[Project and quick start](README.md) · [Live demos](https://terrabyte-dev.github.io/rea-audio/) · [Full installation](#full-installation) · [Agent skill](skills/rea-audio/SKILL.md)

Run commands from the checkout with your environment active, or prefix `rea-audio` commands with `uv run --python 3.11`. Most exports need a fresh destination.

### Drive an animation

Use [sound as motion input](scripts/conductor/README.md) for four renderers, frame controls, setup and limits.

### Arrange a piano part

[Play the four-bar study](https://terrabyte-dev.github.io/rea-audio/#arrange) · [How to listen and simplify](skills/rea-audio/references/arranging.md)

```sh
uv run --python 3.11 python scripts/keyboard_example.py Band.mid
uv run --python 3.11 rea-audio arrange Band.mid --track 1 --backing --range 36 84 -o piano
```

The original study from Trevor and the Keys project puts a D6 above the keyboard.
Both phrases come down twelve semitones. Compare the last B of phrase one with
the first A of phrase two. It should descend two semitones. In `Arrangement.json`,
check `source_interval` against `entry_interval` at each join. The `review_joins` list flags changed intervals by beat. Check `changed_steps` first for small steps that moved by an octave. Within each phrase
the entire line moves together. A half-beat rest or leap of seven semitones starts
a new phrase. Supply extra boundaries with `--breaks 4 8` in beats from zero.

### Choose what to keep

For an existing performance try `rea-audio arrange performance.mid --style source --listen -o check`.
`Source.mid` preserves the entire file byte for byte, including pedal, patches,
overlapping parts and timing. The WAV uses the local GM bank. Its instruments can
sound different from the original recording. No new accompaniment is inferred.

The default `auto` keeps ambiguous polyphony or multiple pitched tracks intact when
you give no reduction options. See `selection_reason` in `Arrangement.json`. For a
single melody, the default gives both piano versions. To request just one, use
`--style held` or `--style answer`. These are alternate arrangements of the same
music. They do not represent instruments detected in the recording.

For a deliberate reduction use `--track 1 --top-line`. Without a track number,
`--top-line` picks the pitched track with the highest mean pitch. It keeps the
highest new note at each onset and shortens overlaps. It can mistake a fill for
the tune. Inspect `input_diagnostics` for dropped attacks, same-key retriggers
and additional phrase breaks needed to fit the keyboard. To audit a folder
without rendering, run `python -m scripts.audit_midi DIR` in the project environment.
The strict and top-line checks cover input selection and range fitting only.

- `Melody.mid` plays the fitted line with shaped velocity. `Held.mid` holds compact
  chords. `Answer.mid` looks for spaces between attacks. All three share the same tune.
- `--listen` adds three stereo WAVs using local FluidSynth and a General MIDI bank
  (see [score setup](#score-a-short-video)). Target loudness is −21 LUFS, peak permitting.
  The [published example](scripts/build_piano.py) uses GeneralUser GS and a 12-second preview.
- `--track` uses a zero-based file track index. Percussion on MIDI channel 10 is ignored.
  With `--backing`, pitches sustained for at least one beat in a half-bar window are
  matched to chord templates. Fast changes or busy counterpoint can confuse this.
- For a single melody, try the following two versions. Suggested harmony is a musical
  choice based on pitch duration and chord motion. The second run supplies written chords.

```sh
uv run --python 3.11 rea-audio arrange docs/Lead.mid -o proposed
uv run --python 3.11 rea-audio arrange docs/Lead.mid --chords Fmaj7 E7 Am7 Dm7 -o written
```

Give one chord argument per bar. Use `"?"` for an automatic bar, `G/B` for an inversion
or `"F,G"` for two equal changes. Three, four or six equal changes also work. A new constraint can
change neighboring suggestions. Use a complete chart to lock every bar.

Already analyzed a recording? Try `rea-audio arrange out/song-quick --range 36 84 -o piano`.
MIDI reductions retain tempo and meter changes at 480 ticks per quarter. A meter
change starts a fresh bar. Breakdown inputs use the analysis clock, including
estimated tempo changes. Review inferred downbeats before trusting the chart.
The reduction limit is 512 bars through the last melody note. Listening renders
are limited to ten minutes. Source copies do not have the 512-bar limit.

Check each change's `source` (written, MIDI backing, analysis or suggested).
Written bars take priority. Suggestions weigh major, natural and harmonic minor,
Dorian and Mixolydian collections with some borrowed chords. They can miss a key
change. The chart accepts examples such as `C/E`, `Bbmaj7`, `Dm7b5`, `Csus2`,
`Fadd9`, `G7sus4` and `Am9`. A left hand has room for up to three pitches.
Check `omitted_pcs` for chord tones missing from the grip (C = 0). The melody
can still carry one of those tones.

For `--listen`, run `fluidsynth --version` first. If it is outside PATH, set
`REA_AUDIO_FLUIDSYNTH` to the executable itself, including `fluidsynth.exe` on Windows.
Set `REA_AUDIO_SF2` to the GM bank file. Installing the bank does not install the player.
Omit `--listen` for MIDI and the report alone.

### Find edit points and trigger sounds

```sh
uv run --python 3.11 rea-audio picture examples/question.json -o question
uv run --python 3.11 rea-audio cues question/Music.wav --gap 1 -o pauses
uv run --python 3.11 rea-audio cues docs/break.wav --bpm 120 -o triggers
```

Look for a quiet window ending at 4 seconds in the first example. The tail can fall
below the threshold before the written rest begins. The break gives 28 attacks.
Drop `Triggers.mid` on a percussion instrument to replace the hits. Each attack
drives note 37 on channel 10. Velocity follows nearby level. Set `--bpm` to your
session tempo to keep events in real time. It does not snap them to a grid.

Use `Cues.json` for automation, `Labels.txt` with Audacity or `Cues.vtt` as a timed
overlay. For example, let a game spawn one particle at each attack or audition a
transition at the midpoint of a quiet window. These are acoustic suggestions.
A pause can contain words and a sustained sound can produce several triggers.

Pass local audio or video up to two hours. FFmpeg reads the first audio stream.
Times start at its first decoded sample. Account for any video offset separately.
Quiet regions use 10 ms stereo power windows. Override the adaptive threshold
with `--threshold -45` in dBFS. Default minimum duration is 0.35 seconds.

For a recording with many small attacks inside a single gesture, try one trigger
per sound. Short gaps inside a sound are joined. Both sets of times stay in JSON.

```sh
uv run --python 3.11 rea-audio cues examples/one-meow/meow.mp3 --regions --threshold -35 --gap 0.2 -o gesture
```

### Pull a kit out of a loop

With [uv](https://docs.astral.sh/uv/) and FFmpeg installed, run from the checkout.
This example needs no model weights.

```sh
uv run --python 3.11 python scripts/pocket_break.py break.wav
uv run --python 3.11 rea-audio kit break.wav --pads 4 --bpm 120 -o pads
```

Open **pads/Pads.html** or [play the published pads](https://terrabyte-dev.github.io/rea-audio/Pads.html). Tap 1–4 to audition the slices. Change steps in the two-bar
pattern. Load **Kit.sfz** with the WAVs beside it in a sampler or drag **Pattern.mid**
into your DAW. **Groove.wav** plays a new rhythm. **kit.json** records source positions,
estimated families and any high-pass filtering. Sample positions are relative to
the chosen excerpt. A busy mix can leave overlapping instruments in a slice.
Use a drum stem when possible and choose audio you have permission to reuse.

### Score individual actions

Give `picture` [a list of notes and rests](skills/rea-audio/references/picture.md) or a frame cue sheet.
Use a fresh output directory. The separate `score` command below works from four equal scenes.

```sh
uv run --python 3.11 rea-audio picture examples/question.json -o answer
```

Open `Music.wav`, move a note in `Cues.json` and render it to another folder.
Compare the two takes. The MIDI contains editable notes with General MIDI program hints.
The WAV plays the built-in instruments. Add `--video dry.mp4` to score an aligned
six-second H.264 cut with this example. See the [cue sheet format](skills/rea-audio/references/picture.md) for audio replacement and duration limits.

### Score a short video

```sh
rea-audio score --style pocket --seconds 16 --take 6 -o cue
```

Requires FluidSynth and a local General MIDI SoundFont. Set `REA_AUDIO_FLUIDSYNTH`
and `REA_AUDIO_SF2` to the executable and instrument file paths. If you need a
SoundFont, `rea-audio setup --only soundfont` downloads GeneralUser GS. Set it
up before running the General MIDI playback tests with LMMS installed.
Choose `pocket`, `orbit` or `garage`. Four equal sections place the changes at 0, 4, 8 and 12 seconds
in this example. Add `--dialogue voice.wav` for a frame-zero voiceover that lowers
the backing while it plays. Keep **Score.mid**, **Score.wav** and **score.json**.
This is a written arrangement with variations. It does not analyze video cuts.

Want a more personal score? Record a single chime, click or pluck you own.
Add `--hook chime.wav --root-note 72` to play it as the melody and keep
`Hook.wav` as a separate stem. Use 72 for C5 or an unpitched sound, or specify
the recorded MIDI pitch. Trim silence first and supply at least 0.1 seconds.
The sampler takes the first 1.5 seconds. Faster notes shorten the sound.
MIDI channel 4 keeps the notes. Assign your sound there to replay them in a DAW.

Add `--rise 8.05 9.42 12` for an ascending figure under an action from 8.05
to 9.42 seconds with 12 moving parts. Repeat for another action. Listen for the
landing. Dense actions use at most twelve notes before the landing accent.

### More experiments

Try a [listening test](#what-changed-between-two-recordings), [find a sound](#give-an-agent-a-recording),
[repair a transfer](#repair-an-existing-recording), [build a voice bank](#convert-a-performance-with-a-reusable-voice-bank)
or [play a reconstruction](#hear-a-reconstruction-beside-its-source).

### Can you pull speech out of a single recording?

Try a scored film, a radio segment or a recording of a voice over a beat.

```sh
rea-audio setup --only bandit
rea-audio isolate mix.wav -o isolated
rea-audio isolate mix.wav --method faint --start 0 --seconds 6 -o search
```

Open **Listen.html** to switch between the mix, the estimated dialogue
and everything left over. Full-length floating-point WAVs and **isolate.json**
sit beside it. On a repeating backing track, try `--method repeat` for
a model-free foreground. The slow faint search can produce fragments or
mistake music for speech. [Listen and check the evidence](skills/rea-audio/references/isolate.md)
before drawing conclusions.

### What changed between two recordings?

Give an agent two exports of the same performance. Ask “Can you pull out the
edit and let me hear it by itself?” This also works for the original and its
MP3 encode. The difference includes codec artifacts and phase shifts.

```sh
rea-audio diff first.wav second.wav -o changes
```

Open **changes/Listen.html**. Switch between A and B mid-beat. Play **A − B**
to hear what failed to cancel. Try **X** to hear one version at random and
guess which one it is. The boost button raises only the difference for listening.
The full overlap is in **Difference.wav** at its true level. **diff.json** gives
the alignment and times of the biggest changes in both files. See the
[agent guide](skills/rea-audio/references/difference.md) for a controlled test
and the limits of this method.

### One meow made every sound in this beat

[![Watch a silent preview of One Meow](docs/One-Meow.gif)](https://terrabyte-dev.github.io/rea-audio/One-Meow.html)

**[Play the demo](https://terrabyte-dev.github.io/rea-audio/One-Meow.html)** · [Hear the original](examples/one-meow/meow.mp3) · [How it works](examples/one-meow/README.md)

From a clone you can also open the HTML player under `docs/` offline. Hit **Play**, solo **Bass**,
then press **Fragment → instrument**. You're hearing 80 samples from
[skymary’s recording](https://freesound.org/people/skymary/sounds/412017/)
looped, then played as a bass note. Grab the MIDI and kit from the player.
The silent preview above is sped up.

**Try saying “Catify this song”** to an agent with the rea-audio skill. Attach
a local recording or a MIDI file. With no attachment, “Make the One Meow video”
rebuilds the original from the bundled recording and written score.

```sh
rea-audio cats -o demo
rea-audio cats "my-song.wav" --title "My Song" --artist "My Band" -o quiz
rea-audio cats examples/one-meow/scores/bells.mid --title "Jingle Bells" --artist "J. Pierpont" --vertical --round 2 -o holiday
```

With Node 18+ and FFmpeg on PATH this gives you the video and offline player
in `Show/`, plus editable MIDI, stems and a mix in `Band/`. The automatic
hook and melody are estimates. For a precise arrangement pass a MIDI file.
See [the cat kit](examples/one-meow/README.md#give-an-agent-the-cat-kit) for a portable copy.

The recording is 1.75 seconds long. The score was written for the demo.
The sampler finds and reshapes the sounds automatically. Try the same score with a door,
a glass or your own voice. From the repo root with Python 3.11, uv and FFmpeg on PATH, run

```sh
uv run --python 3.11 rea-audio flip examples/one-meow/meow.mp3 -o band
uv run --python 3.11 rea-audio flip knock.wav --score band/Score.mid -o new-band
```

Open `band/Play.html` to hear the general-purpose player. No model downloads or DAW required.
The pixel band is a [custom renderer](examples/one-meow/stage.js) built from the exported notes and source ranges.

### Can you name the song from one sound?

The same band can play your own hook. An episode starts on the original sound,
builds the rhythm section, then gives listeners half the hook to name it.
The offline player pauses while you type. It can also export the MIDI and kit.

```sh
rea-audio episode examples/one-meow/meow.mp3 --sound-label meow --score band/Score.mid --start-beat 24 --bars 4 --title "One Meow" --artist "rea-audio" -o quiz
```

Play `quiz/Show/Quiz.mp4` or open `quiz/Show/Play.html`. The command above
uses the `band` folder from the first example and requires Node 18+ and FFmpeg.
You can substitute `--song your-recording.wav --start 12.5 --bpm 120` for
`--score band/Score.mid --start-beat 24` to estimate a lead and bass directly.
The recording route is experimental. Check the notes before sharing.
See [the episode guide](skills/rea-audio/references/episodes.md) for a repeatable production and review workflow.

### What would you like to do with a recording?

| Ask your agent | Start here |
|---|---|
| “I changed one thing in a mix. Can you find it?” | [Listen to a difference](#what-changed-between-two-recordings) |
| “Find that metallic sound across these takes. Give me the best three.” | [Map and search](#give-an-agent-a-recording) |
| “Make the voice change halfway through the line. Show which reference frames it used.” | [Voice banks](#convert-a-performance-with-a-reusable-voice-bank) |
| “Can I change this melody in LMMS and keep the synth editable?” | [Native instruments](#make-an-editable-lmms-cover-from-one-recording) |
| “Did this riff come back faster or in another key?” | [Trace a phrase](#find-a-riff-in-a-recording) |
| “Clean up this transfer. Let me hear everything you took out.” | [Repair and compare](#repair-an-existing-recording) |
| “Make a game react to the kick, or send me the note timings for my own renderer.” | [Agent cookbook](skills/rea-audio/references/cookbook.md) |
| “What changes at the drop? Show me the evidence.” | [Break down a song](#try-a-song-without-model-downloads) · [AUDIO.md](docs/audiomd.md) |

Start an agent in this checkout with **[the skill](skills/rea-audio/SKILL.md)** and a brief like this one.

> Read the rea-audio skill. Listen to my file and find the sound at 0:12.
> Show me where it repeats, turn the cleanest hit into an instrument, and
> give me something I can play. Keep the raw sound beside your result.
> If you need a new export, build it from the measurements and test it.

[Full installation](#full-installation) · [Agent workflows](skills/rea-audio/references/workflows.md) · [Listening tests and limits](eval/RESULTS.md)

## Give an agent a recording

Ask “Find sounds like the knock at 0:12 in these other recordings, and
give me the closest three as FLACs.” Or “Use my reference takes to change
the voice in this new line, and let me compare two strengths.”

Point an agent at [the skill](skills/rea-audio/SKILL.md). It can discover
commands with `rea-audio tools` and read their arguments with
`rea-audio tools COMMAND`. Use the [workflow guide](skills/rea-audio/references/workflows.md)
for the file schemas, limits and a Python example.

```sh
rea-audio map one.wav two.wav --window 0.4 -o sounds
rea-audio neighbors sounds --at 12 --source 0 --other
rea-audio cut two.wav --start 4.8 --end 5.2 -o hit.flac
```

Open **Map.html** to play a point and hear its closest matches. The last
command illustrates an export using a selected time range. Use the times
returned for your own recordings. Reuse `map.json`, `regions.csv` and
`vectors.npy` in a custom tool. The `--data-only` option skips the player.
The map compares short sound textures. For melodic phrases, try `trace`.

## Convert a performance with a reusable voice bank

Use a clean performance and an authorized or synthetic reference voice.
One to three minutes of varied reference speech works as a starting point.

```sh
rea-audio setup --only torch,voice
rea-audio voice line.wav --reference reading.wav --strength 1 0.55 -o first
rea-audio voice next-line.wav --bank first/Bank -o next
```

Open **Voice.html** to switch voices during a sentence and see which
reference moments contributed. Click a bright dot to jump to its first
use in the preview. Each full take is a 16 kHz mono WAV.
To change the strength mid-sentence, pass `--curve change.json` with
time and multiplier pairs such as `[[0,0],[1,0],[3,1]]` for a line
longer than three seconds.

This uses [kNN-VC](https://github.com/bshall/knn-vc) with WavLM and a
prematched HiFi-GAN decoder. It works from recorded speech and stores
reference features in an open NumPy array. It does not train or load RVC
checkpoints. Inspect the retrieval path in `neighbors.npz`. The bank can
reproduce vocal characteristics and the offline players contain audio.
Keep both private and identify converted speech as synthetic.

## Hear a reconstruction beside its source

**[Switchback listening room](https://terrabyte-dev.github.io/rea-audio/Switchback.html)** · [How the test song was made](scripts/demo_song.py)

From a clone you can also open the HTML player under `docs/` offline. Press Play and switch between
**A** for the original and **B** for the reconstruction. Solo the bass,
loop the break or compare the two MIDI arrangements. The analyzer received
only the stereo recording of this original test song.

## Make an editable LMMS cover from one recording

With FFmpeg, LMMS and the [model setup](skills/rea-audio/references/setup.md) available, run

```sh
rea-audio remix "song.mp3"
```

Play **`out/song-remix/Compare.mp4`**. It plays a phrase from the recording,
the same passage from LMMS, then a new melody over the same backing.
The volume is matched for listening. The video shows up to five of the active
parts. Each full song render comes directly from its project at the saved levels.

| In `out/song-remix/` | What to try |
|---|---|
| `Rebuilt.mmp` and `Rebuilt.wav` | Open the full transcription in LMMS or listen to its render |
| `Melody.mmp` and `Melody.wav` | Hear the effect of changing only the selected pitches |
| `Presets/*.xpf` | Drag an instrument into an empty project to edit the synth and its effects |
| `Rebuilt.mid` and `Melody.mid` | Reuse the notes and pitch bends in another DAW |
| `measurements.json` | Inspect the selected time, every pitch change, peak levels and whole-song scores |
| `Session.zip` | Take both editable projects, MIDI, presets and the guide together |

The program estimates a beat grid, separates the recording for analysis and
tracks pitches, attacks and slides. It measures how a sung note changes
between its attack and sustain, then assigns similar notes to the same Watsyn
preset. The numbered **Voice** tracks together play one line. For an edit,
change the note on the track where it appears. Backing parts can play
several chord notes with independent starts and releases.

For overdriven guitars the program tracks pick attacks separately from
pitch and groups notes into strums. It listens for a drop in level before
shortening a muted stroke. The piano roll keeps the pick strength, note
lengths and bends. A brief upper note can follow a swell on a held string.
On wide recordings, **Guitar** and **Guitar II** follow the left and right
parts separately. Each preset includes a Watsyn string, a Waveshaper and
two Dual Filters for the speaker sound. The pick briefly opens the string
filter at the start of each note. Try changing the Waveshaper input
gain to adjust the distortion. Cleaner parts use the general chord tracker.

LMMS renders each part in isolation. The program compares those renders with
the separated instruments, tries revised oscillator harmonics, stereo widths
and Kicker settings, then checks the new renders before choosing the patches.
It estimates cymbal decay between strikes and checks isolated hits when
setting percussion levels, so a loud snare can leave room for quieter hits.
The level check includes notes that were already ringing at the start
of a passage. It compares loud and typical moments, checks whether claps
double the snare and gives the synth melody less weight over dense backing.
Each track has a constant fader. The master has no effects or automation.
Temporary stems are discarded. Only the local `Compare.wav` and `Compare.mp4`
include part of your recording.
Check rights before sharing.

Expect an **instrumental cover**. A synth plays the estimated vocal line.
Lyrics, guitar tone and dense chords can sound very different. The piano roll
uses a fixed 4/4 grid and keeps events on the recording’s timeline. The
[measurements](eval/RESULTS.md) describe timing and sound differences.

Use `-o fresh-folder` for another pass, `--no-video` for audio only, or
`--quick` for a rough three-part estimate without model downloads. All modes
require LMMS. The default video also needs FFmpeg with libx264 and a font
such as DejaVu Sans, Segoe UI or Arial.

## Find a riff in a recording

Start with a recording of a phrase you can play. Search a second song for
similar movements in pitch, or find where a phrase returns in the same song.

```sh
rea-audio trace "riff.wav" --in "song.mp3" -o "riff-search"
rea-audio trace "song.mp3" --start 12.5 --length 6 -o "repeats"
```

Open **`Trace.html`** in the output folder and click **Cue → Found → Both**.
You'll hear the cue and the candidate at their original speeds. The third
pass shifts and stretches the cue to play them together. Keys 1–3 switch
parts. Drag the slider to blend them or click a waveform to seek. Each
page contains local audio excerpts. Check rights before sharing.

Use 2–20 seconds of changing notes. The default takes up to 8 seconds.
The search compares pitch classes every 40 ms, across all 12 transpositions
and durations from roughly 0.72× to 1.36× the cue. A second pass checks
attacks about every 5 ms and can move each boundary by up to 80 ms
when the rhythm makes a closer alignment possible. `matches.json` lists up
to four non-overlapping candidates in the target, with estimated semitones
and duration ratios **from cue to target**. Searching the same file skips
the cue itself. Only FFmpeg and the Python dependencies are needed.

The score is a correlation. Short phrases, common chords, buried leads and
unrelated songs can produce false matches. The weak label below 0.50 is a
listening aid. These results cannot establish how a recording was made.

## Repair an existing recording

To keep the original performance, run

```sh
rea-audio restore "old-take.wav" -o "old-take-restored"
```

Open `Restored.wav` and listen to `Removed.wav` at a low volume. The second
file contains just the difference, including any sharp clicks. Check for
musical sounds there before using the cleaned copy. The input is left
untouched. The command requires a new output folder and a local audio file
readable by SoundFile. Both WAV files use 32-bit float at the input sample
rate and keep the original channel count. See `repairs.json` for each
channel's click count, DC offset, hum frequencies and the output peak.

This is a conservative first pass for isolated one-to-three-sample clicks,
steady DC offset and stationary 50 or 60 Hz hum with several harmonics.
Detection needs four seconds for DC and eight for hum. A sustained
electronic drone can resemble hum. Tape hiss, wandering hum, clipping and
lost detail may remain. There is no automatic EQ, limiter or gain change.
This command runs independently of LMMS.

## Play an original LMMS score

**Afterimage** is a 172 BPM electronic track written directly with the project's
synth tools. It demonstrates composition and sound design. Switchback above
demonstrates reconstruction from audio. With LMMS and the project Python
environment available, run

```sh
python scripts/afterimage_club.py
```

Open **`out/afterimage-club/Afterimage.mmp`** or listen to **`Afterimage.wav`**
in the same folder. The breakbeat starts at bar 9. A longer kick takes over
at bar 41 and the hook returns in half-time at bar 49.

The ZIP contains the score, 29 standalone XPF presets, MIDI and an editing
guide. All sounds use stock LMMS instruments with no samples. The Kick space
lane dips the synth group under the drums. The master uses one fixed
Waveshaper and no EQ. Use `-o another-folder` to keep local edits.
Run `python scripts/afterimage.py` to build the original mix separately.

## Try a song without model downloads

From the checkout, with [uv](https://docs.astral.sh/uv/) and ffmpeg + ffprobe on PATH,

```sh
uv run --python 3.11 rea-audio run "song.wav" --quick --playable
uv run --python 3.11 rea-audio inspect out/song-quick --at 24 --kit
```

Open **`out/song-quick/studio.html`** to compare. This page contains the original
recording and extracted samples. Open **`rebuild/studio.html`** inside the same
folder for the generated parts alone. The browser exports preview audio.
Use **`rebuild/mix.wav`** for the 24-bit stereo master. Songs longer than ten
minutes skip the embedded player to limit browser memory.

Quick mode works on local music with a steady beat. It assumes 4/4, estimates overlapping
transient, bass and upper parts, and follows prominent pitches. It can choose half or double
tempo and mistake overtones for notes. Use the full analysis below for six-stem separation,
multiple musical readers, voice, free time, effects, recording history or links.
Quick mode cannot isolate vocals. Use an instrumental for the quick demo.

## Edit the synth itself in LMMS

Use the native export for an editable piano roll, oscillators and effects. It needs
LMMS during analysis. On an existing 4/4 song breakdown, run

```sh
rea-audio native out/song-quick
```

Open **`native/native.mmp`**. Click Lead to change the waveform in Watsyn,
move the A/B mix, tune the oscillators or adjust the filter and envelopes.
Double-click a colored pattern to edit notes. Pitch bends move with the notes.
The project and XPF files have no audio file or SoundFont dependencies.

| In `native/` | Use it for |
|---|---|
| `native.mmp` | The complete mix with editable synths, mixer moves and automated mastering EQ |
| `native.mid` | The same notes and pitch bends for other DAWs with a 12-semitone bend range |
| `light.mmp` | The same notes and patches without the CPU cost of the mastering EQ |
| `try-presets.mmp` | Writing new music without the original mix automation |
| `presets/*.xpf` | Loading a standalone instrument in another LMMS project |
| `mix.wav` and `measurements.json` | Hearing and checking the actual LMMS bounce |

The exporter measures harmonic levels across notes, generates four editable
oscillator shapes per Watsyn patch and estimates pitch motion inside each note.
TripleOscillator supplies noise through parallel Dual Filter sends. The exporter
renders the actual instruments and fits fader moves, then measures the sum and
fits stereo EQ. Each pass takes time. The full project uses the Single Band
Parametric effects and limiter bundled with the tested Windows LMMS 1.2.2 build.

The EQ and fader moves follow the original timing. For a very different tune,
start in the preset project or mute the corresponding automation lanes.
The patches approximate a recording and cannot identify the artist's exact settings.
Use `--out new-folder` to make another project after changes.

## Take the sound to a blank LMMS project

After the native export, fit instruments that carry their own dynamics and
tone when you move them between projects.

```sh
rea-audio standalone out/song-quick
```

Drag **`standalone/presets/Lead.xpf`** into an empty Song Editor, or open
**`standalone/keyboard.mmp`** to audition every patch. **`Presets.zip`**
contains the XPF files alone. Use the instrument's ENV/LFO, Watsyn controls
and local FX to edit its attack, sustain, tuning and color. No samples,
master chain, mixer routing or automation lanes travel with these presets.

The exporter solos each native instrument through its old mix, measures note
attacks and harmonic changes, then renders competing patches in clean LMMS
sessions. It tests the saved patch again on the following four bars when
available. In `standalone/compare/`, listen for the old dry sound, the solo
through the original mixer, then the new preset. Each clip uses the same
notes, velocities and bends. The reference is a synthesized solo.

With a Lead track, try **`hook.mmp`** and **`new-melody.mmp`**. Both use
plain notes at a single velocity, with shorter gates on fast runs. Use
**Lead Held** to sustain a line or **Kick Sweep** to play a falling kick on
a single key. Note-triggered envelopes follow your playing and have fixed
durations. They cannot predict the accompaniment or every mix move.

## Change the melody with multisampled instruments

Open **`playable/playable.mmp`** in your song folder. Double-click a pattern on
the Lead row. Move notes vertically to change pitch, drag the ends for longer
notes, or write a new phrase. Use Save As to keep both takes. Every audible
track plays notes. There is no original recording or rendered backing track.

Full 4/4 song runs include this export by default. Use `--no-playable` to skip it.
For an existing breakdown, the command below builds the project and optionally
renders it in LMMS. Omit `--preview` to export without having LMMS installed.

```sh
rea-audio playable out/song --preview
```

| File in `playable/` | What to use it for |
|---|---|
| `playable.mmp` | Piano roll editing with the learned instruments and master limiter |
| `try-presets.mmp` | A two-bar phrase on each preset, ready to edit or use in a new song |
| `playable.mid` | Note timing, pitches and velocities for other programs |
| `presets/Lead.xpf` | The performance instrument with velocity layers for different attacks |
| `presets/Lead Keys.xpf` | A steady version for writing new lines across the keyboard |
| `presets/Lead Synth.xpf` | A separate TripleOscillator approximation with editable tuning, envelopes and filter |
| `mix.wav`, `measurements.json` | Real LMMS playback and per-passage comparisons when previewing |

Drag an XPF onto another track in LMMS. Keep the adjacent SoundFonts and
single-cycle waves in place. The project references those assets by absolute path.
An edited export is protected. Generate another copy with `--out new-folder`.

The main instruments are multisampled synths. The analyzer measures note pitch
and timing, fits the tone of the generated parts to the recording, groups similar
attacks, then builds looped SoundFonts from representative synthesized notes.
Stable pitches support the keyboard and native presets. A slide can be part of a
gesture. A dense chord or a second line may stay together in one note. Start
with steady electronic music and distinct parts for the closest results.

## Make another take without the recording

Full song runs build the performance by default. Use `--no-rebuild` to skip synthesis.
After installing the CLI, an existing breakdown needs just the first command below.
The second works with a copy of the score folder on a different machine.

```sh
rea-audio rebuild out/song
rea-audio render out/song/rebuild/score --out take-two
```

The analyzer measures moving pitches, levels, and EQ envelopes per part. The score
holds those numbers and mixing automation. The renderer starts each oscillator with
a fresh seeded phase and creates the noise from scratch. It needs no audio files.
This is detailed resynthesis of a specific performance. It preserves much of the
original timing, texture and effects, including some separation mistakes.
Full analysis leaves out the vocal stem. Keep the score and renders private when
working with recordings you cannot redistribute.

| Inside a song breakdown | What plays |
|---|---|
| `rebuild/generated.mmp` | Generated 24-bit audio tracks for mixing in LMMS. Keep the parts in place. |
| `rebuild/score/score.json` | Change a seed, transpose a phrase, automate gain, mute or pan a part. See `EDITING.md` beside it. |
| `rebuild/measurements.json` | Whole-song and per-passage comparisons to the recording, including any vocals omitted in the reconstruction. |
| `source-stems.html` | Separated audio from the original recording. |
| `audition/spectral.mmp` | An optional, rougher MIDI arrangement with editable notes and reusable patches. |

For example, place `{"start": 4, "end": 8, "semitones": -5}` in a part's `edits`
array, then render to a **new** folder. The whole part moves together for those
four seconds. The score doesn't separate each note within a chord.

## Use an agent

The plugin adds the skill. The CLI runs on your machine. From the checkout you can register
the local marketplace in either client.

```sh
# Codex
codex plugin marketplace add .
codex plugin add rea-audio@rea-audio

# Claude Code
claude plugin marketplace add .
claude plugin install rea-audio@rea-audio
```

Try asking “Which part gets louder at 0:24?”, “Give me this song’s drum kit” or
“Which chords repeat at the chorus, and where are the readers unsure?”

Give your agent a file or a YouTube, TikTok or SoundCloud link. Open **`report.html`** for
the breakdown. Your agent starts at [`AUDIO.md`](docs/audiomd.md) and reads only the layers
your question needs. Measurements, guesses (`~`) and unresolved questions stay separate.

| Recording | Start with a question | What you can take away |
|---|---|---|
| Songs and beats | Which sound carries the drop? How does the bass pulse? | Separated parts, samples, patch recipes, MIDI, a DAW kit and an LMMS project |
| Speech and broadcasts | Where does the speaker slow down? | Phrases, pauses, pitch and delivery notes, plus a transcript with the optional speech models |
| Foley and effects | How do those footsteps differ? | Events grouped by sound, comparison clips and synthesis recipes |

## Compare editable MIDI arrangements

With the CLI installed and [LMMS](https://lmms.io/) available, run

```sh
rea-audio run "song.wav" --audition
# Already have a breakdown? Reuse the stored stems and notes.
rea-audio audition out/song
```

Open **`out/song/audition/index.html`**. Press play and switch with **1** for the original,
**2** for the saved project and **3** for the alternate when available. Click a bar to
hear a passage with a large difference. Loop it to check a drum hit or a note ending.
The player works offline and contains the recording.

LMMS renders the actual projects. Where repeated notes or hits agree, the alternate builds
new SoundFonts from measured overtones, drum pitch sweeps and noise envelopes. It keeps
the original project intact. Open `audition/spectral.mmp` to edit notes, change a sound
or solo a part. Save edits under a new name before regenerating the audition.

The remake is an approximation. A chord reader can miss a change, one synth can appear as
several layers, and an echo can become another note. The LMMS remake uses
synth notes for the vocal line. Voice conversion is a separate command.
See the [listening test and measured limits](eval/RESULTS.md) for a reproducible example
and a song you can generate locally.

## Full installation

Tell your coding agent (Claude Code, Codex, ...):

> Install https://github.com/TerraByte-Dev/rea-audio and break down `<file or link>`. If LMMS is available, render the remake and compare it with the original.

The agent runs the steps below. They also work by hand. The model setup is optional for quick mode.

**You need:** [uv](https://docs.astral.sh/uv/), git, ffmpeg + ffprobe on PATH (Windows:
`winget install Gyan.FFmpeg`, macOS: `brew install ffmpeg`, Linux: `sudo apt install ffmpeg`), and
disk space: about 13 GB with an NVIDIA GPU (measured), roughly 5.5 GB CPU-only (estimate). A GPU is optional:
CPU-only works but is slower (not measured yet).

```bash
git clone https://github.com/TerraByte-Dev/rea-audio
cd rea-audio
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -e .     # macOS / Linux: .venv/bin/python

.venv/Scripts/rea-audio setup --dry-run       # shows what will be downloaded and how big it is
.venv/Scripts/rea-audio setup --link-skill    # builds the model environments, fetches weights, adds the skill
.venv/Scripts/rea-audio doctor                # every line OK (WARN = an optional extra is missing)
mkdir out                                     # default output folder (or pass -o <folder> to run)
```

`setup` is safe to run again: finished steps are skipped and an interrupted download resumes.
Useful flags:

| Flag | What it does |
|---|---|
| `--home D:/rea-audio` | put the environments and weights on another drive (remembered; default is your user cache folder) |
| `--cpu` | CPU-only torch even if a GPU is present (smaller download) |
| `--torch-backend cu128` | pick the CUDA build yourself if the automatic choice does not see your GPU |
| `--only torch,demucs` / `--skip sheetsage,sheetsage-weights` | run or leave out single steps |
| `--with-bandit` | also fetch the speech / music / effects splitter used for foley and film audio (149 MB) |

Use the CLI in the virtual environment, or activate it to use the shorter commands above.
LMMS is optional for analysis. For auditions the CLI looks for LMMS on PATH and in standard
Windows install folders. Set `REA_AUDIO_LMMS` to its executable if installed elsewhere.

```bash
.venv/Scripts/rea-audio run "song.mp3"                       # or a YouTube / TikTok / SoundCloud link
```

What gets installed, every model's licence and whether it may be used commercially, and the fix
for each `doctor` line: [skills/rea-audio/references/setup.md](skills/rea-audio/references/setup.md).
Several of the models are **non-commercial** (SheetSage2, the Demucs weights, the style tagger):
check the relevant licenses before using their outputs commercially.

## For agents

Read the [skill](skills/rea-audio/SKILL.md). Use `rea-audio files out/song` to resume,
`rea-audio check out/song` to validate the package, and `rea-audio review out/song` for
uncertain musical decisions. Audio stays local. The design follows
[rea-video](https://github.com/JuneYaooo/rea-video). See [NOTICE](NOTICE) for credits.
