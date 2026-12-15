# One Meow

**[Play the instrument](https://terrabyte-dev.github.io/rea-audio/One-Meow.html)** or open the local `docs/One-Meow.html`
file in a browser. Click the band to play. Solo Bass, press **Fragment → instrument**,
then try the six instrument keys on your keyboard. The download inside the page
includes MIDI, WAVs, SFZ instruments and the manifest. No server or login is needed.

The only audio input is [cat meow short by skymary](https://freesound.org/people/skymary/sounds/412017/),
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
[meow.mp3](meow.mp3) is the unmodified [HQ preview](https://cdn.freesound.org/previews/412/412017_3652520-hq.mp3).
Its SHA-256 is `f03862bbf71599e324b4091381acb34915f38fb459f0a3ae62413bd05c6ee4b5`.
The clip includes a brief sound after the cry. Listen for it in the hi-hat.

## The trick to listen for

The band plays for one bar. The recording plays alone on the second bar.
The kick, snare, hat, bass, keys and lead come back in stages. At 13.125 seconds
all six players are on screen again. Their paws, expressions and jumps follow
the note events. The bright range under each close-up is taken from the input.

| Part | What the sampler takes from this recording | How it changes |
|---|---|---|
| Kick | A cycle and the 795–855 ms transient | Pitch drops rapidly. A short high-frequency attack cuts through the low end. |
| Snare | The same cycle and a 90 ms treble slice | A tuned body and four bursts of scattered grains form the clap. |
| Hi-hat | 955–1045 ms | Reversed and forward grains, high-pass filter and a short decay. |
| Bass | Samples 35,000 through 35,079 at 48 kHz | Repeat the cycle at the written pitches, shape the harmonics and duck under the kick. |
| Keys | The same 80 samples | Layer detuned copies across the stereo field. |
| Lead | A phrase from 260–1065 ms and the short cycle | Transpose the phrase, layer the loop and add stereo echoes. |

The sampler estimates a local pitch around 596 Hz and selects the slices.
The 128 BPM score, effects recipes and pixel art were written for this example.
The clip supplies all the sound. This is creative resampling. For native LMMS
synthesis from a song, see [remix](../../GUIDE.md#make-an-editable-lmms-cover-from-one-recording).

## Reproduce it

The shortcut is `rea-audio cats -o demo`. To hear your song as a quiz, use
`rea-audio cats "your-song.wav" -o quiz` or pass a MIDI file for a written hook.
Read [AGENT.md](AGENT.md) for the portable instructions and output guide.

## Give an agent the cat kit

From the repo root build the portable source package in a new directory.
Add `--web` with the project dependencies, Node and FFmpeg available to
generate the poster, film, raw cry and six solo videos for a listening page.

```sh
python scripts/cat_kit.py --web -o out/cat-funnel/media
```

Share `cats.zip` and its SHA-256 with the agent. After verification, extract
the ZIP, read `AGENT.md` and run `uv run --script run.py -o demo` inside it.
The score lives in `flip.score()`. The kit builder uses an explicit file list
and renders only the included original. It never pulls in a private cover.

## Build the two stages separately

From the project root, use the installed CLI with FFmpeg on PATH.
No optional models are needed. Use fresh output folders.

```sh
rea-audio flip examples/one-meow/meow.mp3 -o band
node examples/one-meow/build.cjs band show
```

The first command works on your own sounds and creates the general player.
The second command uses Node 18+ and FFmpeg with libx264 and AAC. It builds
the custom One Meow player, silent accelerated GIF, square poster and
22.5-second film from the default example. The Node step is only for the
example's presentation. Its source check keeps the caption and timing tied
to the recording they describe.

Edit `band/Score.mid` in a DAW, preserve the playing track names and save
as `edited.mid`. Or swap out the cat and leave the score untouched.

```sh
rea-audio flip examples/one-meow/meow.mp3 --score edited.mid -o variation
rea-audio flip your-sound.wav --score band/Score.mid -o new-band
```

For a sample-accurate check, load all seven files from `band/Stems` at
time zero. The source track carries the original recording break. Sum the
tracks at unity and compare with `band/Mix.wav`. Use the WAVs for this check.
The player uses compressed audio for the instrument previews.

See the [sampler](../../rea_audio/flip.py), [data and MIDI contracts](../../skills/rea-audio/references/workflows.md)
and [two small example adapters](../../skills/rea-audio/references/cookbook.md)
for a new animation, label track or arrangement.
