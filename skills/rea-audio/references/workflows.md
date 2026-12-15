# Working directly with recordings

Use `rea-audio tools` to discover installed commands and `rea-audio tools voice`
to inspect a command's flags and argument groups. These listings reflect the
CLI that actually runs. `doctor --json` checks dependencies. Only the voice
workflows on this page need the optional voice models. Use local input files.
Keep the user's original and choose new output names.

## Turn one sound into six instruments

Use this for creative sound design. For an estimate of what someone played,
start with a breakdown or `remix`. The instruments here use sampled audio.

```sh
rea-audio flip knock.wav -o band
rea-audio flip voice.wav --score band/Score.mid -o alternate
rea-audio flip glass.wav --bpm 112 --no-player -o slower
```

Choose a local sound lasting 0.1–12 seconds. A clear attack, a ringing part
and a little high-frequency texture make for a useful combination. Try
`cut` first on a longer recording. FFmpeg decodes its first audio stream to
mono at 48 kHz. The player also needs FFmpeg's libmp3lame encoder.

| File | What to do with it |
|---|---|
| `Play.html` | Open locally. The six pads play the kit. Solo follows the score. Fragment → instrument plays selected source regions, then the hit. Short regions repeat and long ones are capped at 1.25 seconds. The stem previews are MP3. |
| `Source.wav` | Check the decoded source against the region boundaries. The source track in the score has gain, DC removal and fades. |
| `Score.mid` | Change notes and timing. Re-render with `--score` to run the actual sampler and effects again. |
| `Kit/` | Load any of six 24-bit WAVs or SFZ instruments. Keep each pair together. These are snapshots at one pitch. External samplers change duration when transposing. |
| `Stems/`, `Mix.wav` | Import the 48 kHz stereo float stems from zero with unity faders. The shared gain and ducking are printed into the stems. Summing them reproduces the mix. Keep the Mix track muted during that check. |
| `flip.json` | Drive a new renderer, label a source or verify which fragment went into each sound. |

The HTML includes the decoded recording, previews, MIDI and a downloadable
kit. Treat it as the recording itself when deciding what can be shared.
Use `--no-player` to omit it. The MIDI can include metadata from its author.

### Score contract

Use synchronous MIDI with ticks per beat. Name each playing track
`kick`, `snare`, `hat`, `bass`, `keys`, `lead` or `source`. Names ignore case.
Use separate tracks for different roles. Tempo changes, note times,
velocities and the last end-of-track time matter. An explicit empty tail
gives the last notes room to decay. Pitch affects bass, keys and lead.
Kick and snare are fixed hits. Hat duration follows note length up to a
short cap. A source note plays from the beginning and stops at the note
end or clip end. An isolated source note clears the other tracks' effect
tails. Program changes, controllers, pitch bends and pedals have no effect.

Use 1 ms to 12 s per note and close every note before retriggering the same
key on that track and channel. Keep the piece within 60 seconds, 2,500 notes
and 360 seconds of combined note lengths. For a tempo change to the built-in
12-bar score, use `--bpm` from 70 to 180. A user score carries its own tempo.
The demo's one-bar source break truncates recordings longer than that bar.
Use `--expressive` for a scooped lead with octave doubling, pitch vibrato
and a release bend. Use the same option on replay if `flip.json` has
`expressive` set to true. A shared constant gain attenuates mixes above
−16 LUFS. Quieter mixes keep their level. The player starts at 60% volume
and has a separate volume control for all audition modes.

For an animated cover or timed guessing game, see [episodes](episodes.md).

### Reading the manifest

`rea-audio/flip/1` uses two timelines. `samples` is the source length.
Each `regions` entry is a pair of zero-based source sample offsets with
the end excluded. `tone` identifies the analysis window, `cycle` the short
loop, `attack` a rise in energy, `air` a bright region, `phrase` the active
span and `source` the whole clip. Divide by `rate` for seconds. The input
SHA-256 covers the supplied file. Use Source.wav for sample-level comparisons.

The pitch estimate comes from a 50 ms frame chosen by normalized
autocorrelation and level. `periodicity` measures similarity at a delay.
It is not a probability. A null `pitch_hz_estimate` means the sampler
used a design fallback, a short loop near a peak. Listen for pitch
errors, toneless clicks or excess brightness before calling a result useful.

`length` is the mix length in samples. Each row of `events` gives a
role, start and exclusive end on the mix timeline, MIDI key and velocity.
These are score gates. Effect tails can extend past them. Look up the role
in `instruments` for contributing regions, method and kit root where applicable.
The [cookbook](cookbook.md) shows how to turn these events into a new output.

## Search collections and deliver clips

```sh
rea-audio map room.wav drums.wav take.flac --window 0.4 -o sounds
rea-audio neighbors sounds --source 0 --at 1.3 --other --limit 4
rea-audio neighbors sounds --like 14
rea-audio cut drums.wav --start 5.2 --end 5.6 -o hit.flac
```

The times on the last line are illustrative. Read the actual match and use its
source index, start and end. Source indexes follow the argument order from
zero. Verify the user's original path before export. `--other` excludes the
query's file. Match scores are similarities, with no semantic or identity
guarantee. Use short windows for clicks and longer ones for ambience. Windows
range from 0.1 to 10 seconds. Quiet windows can be absent. Crop more tightly
after listening if the user wants a single event.

Open `Map.html` to audition a point and its closest matches. The two display
coordinates are projections. The search uses all dimensions. `--data-only`
omits audio from the package and is required above 20 minutes total.
Each file is decoded into memory in turn.

The numbered rows in `vectors.npy` correspond to `regions.csv` and
`map.json`. A row describes the overall spectrum, its change over four
intervals and relative energy. Use the unit vectors directly in a custom
editor or index. For example, this exports a list of the brightest regions
as JSON for an agent to sample.

```python
import json
from pathlib import Path

data = json.loads(Path("sounds/map.json").read_text(encoding="utf8"))
regions = sorted(data["regions"], key=lambda item: item["centroid_hz"], reverse=True)
print(json.dumps(regions[:5]))
```

`cut` uses the original's first audio stream. Give a new filename ending in
.wav, .flac, .aiff, .mp3, .m4a, .ogg or .opus. A lossy encoder may add
padding. Omit both times to transcode a complete take. For another downstream
format, use the time metadata and a local exporter appropriate for the target.
Check the output opens and matches the requested duration and channel layout.

## Voice conversion and reusable banks

Use clean, isolated speech. The performance supplies the words and timing.
The reference recordings should be of one voice the user has permission to
use. Keep banks and listening pages private. Label rendered speech as synthetic.
Standard `run`, `restore` and `remix` never start voice conversion.

```sh
rea-audio setup --only torch,voice
rea-audio voice performance.wav --reference reference.wav --strength 1 0.55 -o audition
rea-audio voice new-line.wav --bank audition/Bank -o take
rea-audio voice-bank reading1.wav reading2.wav -o reader
```

The reusable files are `bank.json` and `features.npy`. Keep them together.
Each row is a 1,024-dimensional WavLM feature at a 20 ms step. The JSON
gives each reference's first frame, length and a checksum for the feature
file. This is the kNN-VC workflow. It does not import or train RVC checkpoints.
Use at least five seconds of reference material and preferably one to three
clean minutes. The maximum is ten minutes per bank and per performance.
A reference file must last at least one second. A performance must last at
least 0.25 seconds. Try speech before evaluating singing, accents or noise.

Open `Voice.html` to compare up to five conversions against the performance.
Each dot in the projection represents one frame from the reference bank.
Click a bright point to hear the conversion from its first use in the
preview. The four rings track the nearest reference frames at the playhead.
Distances on the page are approximate. Conversion uses the full vectors.
The player matches preview levels and includes up to the first minute.
Full rendered audio is in `Converted.wav`, then `Take 2.wav` and subsequent
takes, in argument order. WAVs are 16 kHz mono. `voice.json` holds timing
and settings. In `neighbors.npz`, each performance frame has four reference
row indices and cosine scores. A score is a retrieval measurement, never a
claim about a person's identity.

For a changing voice, write a JSON file containing time and multiplier pairs
such as `[[0,0],[1,0],[3,1],[5,1]]` for a take longer than five seconds.
Run `rea-audio voice line.wav --bank reader --curve change.json -o transition`.
Multipliers run from 0 to 1 and scale the strength of each take. The program
interpolates between points and holds the outer values. Even at zero the
performance passes through the decoder. For untouched audio use the original.

## Other routes

Use `trace cue.wav --in song.wav` for multiple seconds of changing pitches,
`restore old.wav` for brief clicks, stable mains hum and DC offset,
or `remix song.wav` for a native LMMS instrumental arrangement.
Listen to differences before reporting a repair or match. A short pitched
phrase can coincide with another recording by chance. These workflows
produce distinct outputs that can be combined with the map and export commands.
