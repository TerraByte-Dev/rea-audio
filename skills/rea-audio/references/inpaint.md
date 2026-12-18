# Repair a box of time and frequency (`rea-audio inpaint`)

`inpaint` takes a cough, a squeak, a phone ring, a siren, a click or a dropout out of a recording and fills the hole
from the sound around it. You say where with a box: a time range, and optionally a frequency range. It runs no
model.

```sh
rea-audio inpaint take.wav --box 3.20-3.45@500-4000 -o fixed
rea-audio inpaint take.wav --box 12.004-12.016 --box 40.1-40.6@2000-6000 --method replace -o fixed
rea-audio inpaint take.wav --find -o candidates
```

A box is `T0-T1` (seconds, all frequencies) or `T0-T1@LO-HI` (Hz). Give `--box` once per box.

## Finding the boxes

`--find` changes nothing. It lists regions that stand 12 dB or more above the same frequency bins' running median
over 1.5 s. Each region is labelled `click`, `tone` or `burst` and comes with a ready box string. It skips the first
and last 60 ms of the file and regions smaller than 40 time-frequency cells.

Drum hits and note starts qualify too. So the list is something to choose from, with `look` to see each region,
and never something to apply blindly.

## The three methods

- **attenuate** (default): turns each cell in the box down to the level the music around it has in that bin. It
  never turns a cell up.
  - That level is the higher of two estimates:
    - the 150 ms before and after the box, carried across in dB;
    - a running 90th percentile of the bin over a window of three times the box plus 0.6 s.
  - `--strength gentle` lets a cell stand 6 dB over that level before it is touched. `strong` uses the 75th
    percentile.
  - Gains are linked across channels, so the stereo image holds. The box's edges are tapered in time and frequency.
- **replace**: rebuilds the box's magnitudes from the context. Each bin's phase is continued from the left edge at
  its measured instantaneous frequency (averaged over 8 frames) and blended into the right edge's. Use it for
  dropouts and long intruders where the original cells hold nothing worth keeping.
- **ar**: autoregressive prediction in the time domain, forward from the left and backward from the right, then
  crossfaded. It uses least squares with an order up to 256, so low notes carry across. Use it for full-band gaps
  and clicks up to 30 ms. It refuses boxes over 100 ms.

`--method auto` picks `ar` for a full-band box up to 30 ms and `attenuate` otherwise.

Only samples near a box change. Everything else in the file is bit-identical to the input.

## What it writes

| File | What it is |
|---|---|
| `Repaired.wav` | the file with every box repaired |
| `Removed.wav` | input minus output: listen to it to check that only the intruder came out |
| `inpaint.json` | `audio-inpaint/1`: each box, the method used and `removed_db` (energy taken out, relative to the box) plus `proof`'s numbers for the whole file |
| `INPAINT.md` | the same as a table |

With `--find`, only `inpaint.json` (with `candidates`) and `INPAINT.md` are written.

## How well it works

Measured as waveform SNR against the clean signal, in dB, before and after repair.

On synthetic tests (four sustained notes plus noise):

| Damage | Method | Before | After |
|---|---|---|---|
| 300 ms band-passed cough, 500 Hz to 4 kHz | attenuate | 3.4 | 8.6 |
| same cough | replace | 3.4 | 17.9 |
| 10 ms full-band gap | ar | gap | 16.7 |
| 200 ms dropout | replace | gap | 14.0 |

On a dense real mix (a 30 s private excerpt, not published):

- On clean music with no intruder, an attenuate box changes the music by little: SNR 15 dB in the box, so about
  3% of its energy.
- A synthetic cough added at full level goes from -1.6 to 1.6 dB.
- A siren sweep at 0.3 goes from 4 to 10.7 dB.

So:

- `attenuate` is the safe default. It trades depth of removal for not damaging music under the box. On dense
  material it takes an intruder down by several dB, not out.
- When the music under the box is steady (a held chord, room tone), `replace` removes far more.
- On a busy passage, `replace` rebuilds from context and can smear. Check `Removed.wav` and listen.
- It is not a learned inpainting model. Gaps of several hundred milliseconds in changing music, such as the middle
  of a melody, need one.
