# Read a room, loop its tone, export its IR (`rea-audio room`)

Estimate how long a sound rings out. A dry take of the same performance lets you measure the impulse response.
For a voice that repeats at a fixed delay in a single file, start with [signals](signals.md#check-an-echo).

```sh
rea-audio room recording.wav -o room                      # blind: decay times and room tone
rea-audio room recording.wav --dry close-mic.wav --tone-s 0 -o paired
rea-audio room --make-sweep -o sweep                      # Sweep.wav to play in the room
rea-audio room swept.wav --dry sweep/Sweep.wav -o room    # the IR from that sweep
```

Use a new output folder for each run. `--tone-s 0` skips the room-tone loop.

Read `paired/room.json` first. If `ir.fit_db` is above −15 dB, check the take and alignment before interpreting
the response. `ir.isolated_returns_ms` lists distinct peaks relative to the strongest impulse. An empty list
means the scan found no clear pattern of isolated returns. A train of echoes can make decay times misleading.

## From one recording

This mode reads RT60 and EDT per octave from the recording's own free decays: every place a word or note stops and
the room rings out.

1. In each octave band, the 10 ms level envelope is searched for stretches that fall by 15 dB or more. A stretch
   ends where the level climbs 3 dB over its lowest point so far, or comes within 5 dB of the band's floor.
2. A line is fitted to each stretch past its first 5 dB, which is the source letting go. Only straight ones count
   (r² ≥ 0.9).
3. The headline RT60 is the median of every clean decay from 500 Hz to 2 kHz. Each octave gets its own median when
   it has 4 decays or more.

The confidence depends on how many decays the headline rests on:

| Decays (500 Hz-2 kHz) | Confidence |
|---|---|
| under 4 | none |
| 4-9 | low |
| 10-24 | medium |
| 25 or more | high |

A dense mix or a held drone has no free decays. The report then says so and gives no number.

## With `--dry` or a sweep: the impulse response

`--dry` is the same performance before the room: a close mic, a DI, or the sweep you played. The two files are
aligned first.

- **Estimating the IR:**
  - Long material (24 s or more) uses Welch cross-spectra over 6 s windows. Those windows read late echoes low by a
    known amount, which is put back.
  - A sweep (`--make-sweep`: exponential, 20 Hz-20 kHz, 8 s, -6 dBFS) uses one regularized deconvolution over the
    whole file.
- **Trimming** normally stops at the noise floor. The export keeps strong late returns across quiet gaps
  and retains a tail that is still falling at the end. For timing, the floor's power is subtracted and the energy past
  the cut is added back (Lundeby, ISO 3382-1). `IR.wav` keeps its samples as they are.

From the IR, the report gives:

- RT60 (T20) and EDT per octave. The headline is T_mid, the mean of the 500 Hz and 1 kHz octaves; broadband T20,
  T30 and EDT are also given;
- DRR: the direct sound (2.5 ms after the peak) against the rest;
- C50 and C80;
- pre-delay;
- `clear_of_noise_db`: how far the decay stands above the noise in the impulse response. An octave is timed only where
  25 dB or more stand clear (from -5 to -15 dB at 25, to -25 dB at 35 or more). With less, the time read would be the
  noise's, so the report gives none and says why;
- `fit_db`: how much of the recording the dry take through this IR explains. -15 dB or lower is a good fit.

`IR.wav` is normalized to a -1 dBFS peak. The gain taken off is in `room.json`.

## Room tone

- **Stitched:** the pauses are cut out and joined with 30 ms equal-power crossfades, in shuffled order, looped to
  `--tone-s` seconds (default 30). A pause is a frame within 4 dB of the recording's quietest level and at least
  10 dB under its loud parts, lasting 200 ms or more.
- **Synthesized:** with under a second of pause, the tone is instead noise shaped to the quietest frames, and the
  report says so.

The tone's level, its octave spectrum and any mains hum are reported.

## Measured

Tested on 30 simulated shoebox rooms (pyroomacoustics, image source method), with true RT60 from 0.26 to 2.59 s
and the source and mic placed at random. The source was 60 s of sung-like phrases with pauses. The truth is the
same measurement on the room's own simulated IR.

| Mode | RT60 error, median | 90th percentile | Worst | DRR error |
|---|---|---|---|---|
| Sweep | 0% | 0% | 0% | ≤ 0.1 dB |
| Dry take | 0% | 2% | 3% | ≤ 0.1 dB |
| Blind | 10% | 18% | 28% | not estimated |

In the dry-take mode, the dry take through the exported IR.wav explained the recording to -25 dB (median), -16 dB at
worst. The blind readings rated 6 rooms high confidence, 20 medium and 4 low. The simulator is not repeatable to the
digit: blind's worst room moved between 21% and 41% over several runs.

The research targets were within 10% with a reference and within 20% blind. The reference modes meet theirs. The
blind median does too, but 1 room in 10 misses by more than 20%: treat a single blind number as a guide, and
measure with a sweep when it matters.

### In real rooms

Speech played from a loudspeaker and recorded by two mics in each of 4 real rooms ([VOiCES](https://arxiv.org/abs/1804.05053), CC BY 4.0). The dry take is
the recording that was played. We have no survey of these rooms, so the test is agreement: between mics, between
different minutes of speech, and with the short impulse the corpus recorded in each room.

| Room | Dry take, close mic / far mic | Blind, close / far | The room's recorded impulse |
|---|---|---|---|
| 1 | 0.54 / 0.66 s | 0.63 / 0.73 s | 0.50 / 0.59 s |
| 2 | 0.45 / 0.46 s | 0.54 / 0.61 s | 0.41 / 0.40 s |
| 3 | 1.56 / 1.58 s | 1.55 / 1.84 s | too noisy to read |
| 4 | 0.56 / 0.61 s | 0.56 / 0.69 s | 0.40 s / too noisy |

Each figure is the median of three separate minutes. One minute with a dry take lands within 17% of its room's median
at worst. Of 96 single 15 s clips, 86 landed within 20%, 8 were refused as too noisy and 2 were further off. Blind
readings run high in real rooms: 15% over the dry take in the middle, 34% at worst.

On a dense 10 s mix, blind mode found no usable decays and said so.

To reproduce: `uv run --python 3.11 --with pyroomacoustics --with pytest python scripts/room_eval.py --rooms 30`.

## Words

ROOM.md opens with a sentence, for example: "It sounds like a medium room: RT60 0.74 s at 500 Hz-1 kHz, darker at
the top (highs die away faster); the mic hears about as much room as source (DRR +1.2 dB)."

The size bands are:

| RT60 | Words |
|---|---|
| under 0.25 s | a very dry space |
| under 0.5 s | a small room |
| under 0.9 s | a medium room |
| under 1.6 s | a large room |
| 1.6 s or more | a hall |
