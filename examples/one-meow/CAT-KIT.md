# rea-audio · One Meow

[**Play the band and copy the prompt**](https://t8.dev/cats/) · [Agent instructions](AGENT.md)

One meow supplies the kick, snare, hi-hat, bass, keys and lead. The bass is
a loop just 80 samples long. The cats play the same notes you can edit in the MIDI.

This is the standalone cat kit from rea-audio. It runs locally with Python
3.11 or 3.12, uv, Node 18+ and FFmpeg with libmp3lame, libx264 and AAC.
No GPU, login, API key or optional model downloads. The first run may
download Python packages. Your music stays on your machine.

## Make the video

Give a coding agent the [prompt](https://t8.dev/cats/agent.txt) or run these
from the root of this repo in a terminal. Choose a new output folder for each take.

```sh
uv run --script run.py -o demo
uv run --script run.py "your-song.wav" --title "My Song" --artist "My Band" --vertical -o cats
```

Open the MP4 or the interactive HTML in `Show/`. The HTML player lets you
solo instruments and download the kit. Edit `Band/Score.mid` in a DAW,
or take the individual WAVs in `Band/Stems/` into another mix.

## Replay a round

These four short arrangements use the MIDI files in this repo. Drop
`--vertical --round N` to make a square cut.

```sh
uv run --script run.py scores/folk.mid --title Korobeiniki --artist "Russian folk" --vertical --round 1 -o round-01
uv run --script run.py scores/bells.mid --title "Jingle Bells" --artist "J. Pierpont" --vertical --round 2 -o round-02
uv run --script run.py scores/mountain.mid --title "The Mountain King" --artist Grieg --vertical --round 3 -o round-03
uv run --script run.py scores/joy.mid --title "Ode to Joy" --artist Beethoven --vertical --round 4 -o round-04
```

The default One Meow beat and these MIDI arrangements were written by hand.
On a new audio file the kit estimates a repeating hook, lead and bass and
writes the backing. Busy mixes are harder. Give it a clear downbeat with
`--start 32.5 --bpm 120`, or use your own MIDI for exact pitches and timing.
See [AGENT.md](AGENT.md) for track names and limits.

## Where the sound comes from

[skymary's cat meow short](https://freesound.org/people/skymary/sounds/412017/)
is CC0. The program, original arrangements and artwork are Apache-2.0.
Use music you can share when posting. See [NOTICE](NOTICE) and [LICENSE](LICENSE).

If you find yourself coming back to this, a GitHub star helps other people find it.
