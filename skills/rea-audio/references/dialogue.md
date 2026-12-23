# Clean a voice take (`rea-audio dialogue`)

`dialogue` runs the chain a dialogue editor runs, in the same order, and every stage shows its work: what it
found, a `Removed-<stage>.wav` and its own proof numbers. Nothing generative runs. A stage can take away or rebuild
a few milliseconds, but it cannot make up a word. It runs no model and needs no GPU.

```sh
rea-audio dialogue take.wav -o clean
rea-audio dialogue take.wav --skip reverb,sibilance --noise-db 9 -o clean
rea-audio dialogue take.wav --ref studio-take.wav -o clean     # adds SI-SDR against a clean original
```

The folder holds `Cleaned.wav`, `Removed-all.wav`, one `Removed-<stage>.wav` for each stage that changed
something, `dialogue.json`, `PROOF.md` (the [proof](proof.md) table plus one line per stage) and `Listen.html`
(take / cleaned / removed). A mono take stays mono.

| Stage | What it does | When it leaves the take alone |
|---|---|---|
| `hum` | A 10 Hz high-pass for DC and rumble. Finds the actual mains frequency to 0.002 Hz (59.97 Hz, not "60"). Removes only harmonics that stand as sharp lines, each tracked in half-second windows with a running median so a voice crossing the line is ignored. | No 50/60 Hz line family. |
| `clicks` | Mouth clicks and ticks of 0.3 to 6 ms: high-band bursts 12 dB above the loud moments of the 30 ms on *both* sides (so glottal pulses and word onsets don't count), rebuilt by least-squares autoregressive interpolation (Janssen et al. 1986). | Nothing stands out on both sides. |
| `plosives` | Pops at a "p" or "b": a burst under 70 Hz (below any speaking pitch) that jumps 12 dB over its usual level and rivals the voice's body. Only there is the take high-passed at 120 Hz, with 10 ms crossfades. | No such burst. |
| `noise` | Learns the room tone from the quietest 15% of the take (the pauses), then takes it out with a spectral gain that never goes deeper than `--noise-db` (default 12), so the voice never sits in a gate. | Always runs; on a clean take it removes almost nothing. |
| `reverb` | Measures the room's decay time from how words die away, then takes out the tail that decay predicts 50 ms after each moment (late-reverb suppression, Lebart et al. 2001 / Habets 2007), never deeper than 15 dB. | The decay time is under 0.25 s. |
| `sibilance` | Turns 4.5–10 kHz down where the s band climbs past the take's loud vowels minus 6 dB, and only in frames where the s band outweighs the voice's body. A bright vowel is left alone. Up to 10 dB. | No harsh s. |

On a stereo take, `hum`, `reverb` and `sibilance` decide from the mid and move both sides together, so the
image does not wobble.

## What it was tested on

A synthetic voice with every problem added on purpose, so each stage has an answer key
(`tests/test_dialogue.py`): mains at 59.97 Hz is found to 0.005 Hz and drops more than 12 dB; all 8 clicks are
found with none on the clean voice; only the 2 real pops are touched; the pauses lose more than 6 dB of hiss;
the late tail drops more than 3 dB; harsh s lose 4 to 12 dB while a natural s loses under 2. The whole chain
takes the dirty take from 5.8 dB to 20.4 dB SI-SDR against the clean one (+14.6 dB).

On real sung vocals separated from songs, no false hum, clicks or plosives were found, and the reverb stage took
the (intended) reverb out. So on music, or any take where the room is part of the sound, use `--skip reverb`.

## Real rooms

64 clips from [VOiCES](https://arxiv.org/abs/1804.05053) (CC BY 4.0): one voice at a time, played from a loudspeaker and
recorded in 4 real rooms by a close and a far mic. A quarter had no other sound playing, the rest had babble, music or
a television. The score is ESTOI, a standard intelligibility measure from 0 to 1, against the dry recording that was
played.

| | Before | After |
|---|---|---|
| All 64 clips | 0.420 | 0.460 |
| Nothing else playing | 0.489 | 0.548 |
| Close mic | 0.520 | 0.557 |
| Far mic | 0.319 | 0.363 |
| Speech over the pauses (median) | 13.3 dB | 17.2 dB |

It scored better in 51 clips, the same in 8 (within 0.01) and worse in 5, all far mics with other sound playing. The
gain is modest and real. It won't turn a far mic into a close one, and it doesn't take out a second voice or a television.

## Limits

- `reverb` is gentle: a few dB of late tail, not a dry booth. Early reflections stay.
- `noise` is stationary. A passing car or a fridge that cycles is not learned. Listen to `Removed-noise.wav`.
- Nothing checks your take for intelligibility. Check by ear against the transcript, and report the proof flags.
