# Read a room, loop its tone, export its IR (`rea-audio room`)

`room` tells you what room a recording was made in. It writes that room's tone as a loop to fill edits. Given a dry
take or a sweep, it also exports the room's impulse response for any convolution reverb. It runs no model.

```sh
rea-audio room recording.wav -o room                      # blind: decay times and room tone
rea-audio room recording.wav --dry close-mic.wav -o room  # plus the IR, DRR, C50, C80
rea-audio room --make-sweep -o sweep                      # Sweep.wav to play in the room
rea-audio room swept.wav --dry sweep/Sweep.wav -o room    # the IR from that sweep
```

## Blind: from any recording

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
  - Long material (24 s or more) uses Welch cross-spectra over 6 s windows.
  - A sweep (`--make-sweep`: exponential, 20 Hz-20 kHz, 8 s, -6 dBFS) uses one regularized deconvolution over the
    whole file.
- **Trimming:** the IR is cut where it meets its own noise floor, and that floor's power is subtracted (Lundeby
  style). A tail that is still falling at its end, such as a clean synthetic IR, is kept whole.

From the IR, the report gives:

- RT60 (T20) and EDT per octave. The headline is T_mid, the mean of the 500 Hz and 1 kHz octaves; broadband T20,
  T30 and EDT are also given;
- DRR: the direct sound (2.5 ms after the peak) against the rest;
- C50 and C80;
- pre-delay;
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

Tested on 30 simulated shoebox rooms (pyroomacoustics, image source method), with true RT60 from 0.24 to 2.47 s
and the source and mic placed at random. The source was 60 s of sung-like phrases with pauses. The truth is the
same measurement on the room's own simulated IR.

| Mode | RT60 error, median | 90th percentile | Worst | DRR error |
|---|---|---|---|---|
| Sweep | 0% | 0% | 0% | ≤ 0.1 dB |
| Dry take | 2% | 5% | 7% | ≤ 0.1 dB |
| Blind | 9% | 21% | 41% | not estimated |

In the dry-take mode, the dry take through the exported IR explained the recording to -34 dB (median), -28 dB at
worst. The blind readings rated 7 rooms high confidence, 20 medium and 3 low.

The research targets were within 10% with a reference and within 20% blind. The reference modes meet theirs. The
blind median does too, but 1 room in 10 misses by more than 20%: treat a single blind number as a guide, and
measure with a sweep when it matters.

On a dense 10 s mix, blind mode found no usable decays and said so.

To reproduce: `uv run --python 3.11 --with pyroomacoustics python scripts/room_eval.py --rooms 30`.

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
