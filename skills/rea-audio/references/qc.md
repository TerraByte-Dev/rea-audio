# What is wrong with this file (`rea-audio qc`)

The first command to run on audio someone hands you. It names each problem, says where it is, and gives the command
that fixes it. It changes nothing and runs no model.

```sh
rea-audio qc vocal.wav
rea-audio qc stems/                                    # every file, then what doesn't match between them
rea-audio qc master.wav --spec spotify --spec cd       # pass or fail against published delivery specs
rea-audio qc chapter-*.wav --spec acx -o report        # QC.md and qc.json
```

Each finding is a **fault** (repair it or ask for the file again), a **warning** (check it) or a **note** (good to
know). `--json` prints the same for a script. The exit code is 1 when a `--spec` fails, so it works as a gate.

| It looks for | How | Fix it suggests |
|---|---|---|
| Clipping | flat tops on the channel's own ceiling, at full scale or below it (clipped, then turned down) | `declip` |
| Clicks | a snap far over the local high end that the sound does not carry on from. A hit repeated through the track is taken for music | `inpaint` with the boxes filled in |
| Dropouts | the signal vanishes mid-sound and comes back | `inpaint` |
| Mains hum | a steady line within 0.25 Hz of 50 or 0.15 Hz of 60, with its harmonics | `dialogue`, hum stage only |
| DC offset, hot true peaks, NaN samples | measured | an `ffmpeg` line |
| Stereo | a dead side, two identical sides, sides out of polarity, bass out of phase, what mono loses | an `ffmpeg` line |
| Edges | starts or ends mid-sound, long silence | |
| Format | 16-bit audio in a 24-bit file, a 96 kHz file with nothing above 22 kHz, the cliff an MP3 leaves | ask for the original |

In a folder it also lists mixed sample rates, bit depths and channel counts, and files more than 2 LU from the median.

## Specs

`spotify`, `apple-music`, `youtube`, `apple-podcasts`, `ebu-r128`, `atsc-a85`, `netflix`, `acx`, `cd`. The numbers come
from the published documents (named in `qc.json` as `source`). YouTube publishes none, so its line is a measured
playback level. A streaming loudness is how loud the service plays the file, not a limit: the row says what will be
turned up or down and passes. Netflix gates on dialogue; qc measures the whole programme and says so.

When a spec fails, the fixes are listed in the order to run them, each on the file the one before it wrote.

## How far to trust it

`python scripts/eval_qc.py FILES` plants faults in clean recordings and counts what comes back. On 64 real files
(CC0 multitracks, read speech close and far, orchestra, jazz, folk), 14 seconds each:

| Planted | Found | Invented |
|---|---|---|
| Clicks 0 to 9 dB over the local peak: one-sample spikes, steps, bursts | 57%, 54%, 62% | 0 |
| Dropouts | 89% | 0 |
| Clipping | 52 of 64 files | |
| Hum 30 dB under the programme | 39 of 64 files | |
| One side flipped | 64 of 64 files | |

Tuned to stay quiet: it misses clicks that sit inside dense consonants or cymbals (about 45% found in speech, 79% in
finished music) rather than call a snare a click. 6 of the 64 untouched files report clicks. The ones checked by hand
are real edits in the source loop. Glitch music and sampled loops do contain clicks on purpose, so listen before you
repair.
