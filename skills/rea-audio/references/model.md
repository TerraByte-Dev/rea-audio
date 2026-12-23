# Learn an instrument from a solo (`rea-audio model`)

`model` listens to a monophonic solo and learns two things from it:

- **the instrument**: how its harmonics and its breath or bow noise change with pitch and loudness;
- **the performance**: the notes, the pitch bends, the vibrato and the dynamics.

It plays the performance back through what it learned and proves how close the result is. One part of the proof
uses notes the model never saw. The instrument is a few kilobytes of JSON tables you can read. There is no neural
net, and it needs no GPU.

```sh
rea-audio model flute.wav -o flute
rea-audio model sax.wav --range 100-1200 -o sax      # the pitch range to track, in Hz (default 60-2000)
```

Monophonic only: one note at a time (a voice, flute, sax, violin, trumpet or bass line). A chord, two players, or a
solo over a loud backing breaks the pitch tracker. The proof says so (see "Honesty flags").

## What it writes

| File | What it is |
|---|---|
| `instrument/patch.json` | The instrument. Harmonic levels (up to 60) and noise in 16 bands, each relative to loudness, in a grid of up to 5 pitch ranges by 3 loudness ranges. Also a table for unvoiced noise (breaths) and the vibrato rate and depth. |
| `performance/Notes.mid` | Notes with velocity, pitch bend (±2 semitones), CC11 expression and CC2 breath, ready for any synth or sampler. |
| `performance/lanes.csv` | Every 5.8 ms frame: f0, voicing, loudness and noise bands. Use it for a faithful re-render or your own analysis. |
| `render/Dry.wav` | The model: the lanes played through the tables. |
| `render/Copy.wav` | The measured harmonics replayed frame by frame. This is a re-encoding and the ceiling of what the lanes hold. |
| `residual/Residual.wav` | The part of the recording's spectrum the model does not account for, on the recording's own phase. |
| `residual/Noise.wav` | The stationary floor from the pauses. When there is under 1 s of pause, this is shaped noise instead. |
| `proof.json`, `MODEL.md` | The numbers below, and the same in words. |

## How it works

1. **Analysis**, every 256 samples:
   - f0 by pYIN, refined from the peaks of the first six harmonics;
   - A-weighted loudness;
   - each harmonic's amplitude (parabolic peak);
   - the median power left between the harmonics in 16 log bands from 80 Hz to 18 kHz.
2. **Instrument**: every voiced frame's harmonic and noise levels, relative to its loudness, go into the cell for
   its pitch range and loudness range. Each cell takes the median. Cells with too few frames are filled from their
   nearest neighbour. Lookup is bilinear between cell centres, so timbre moves smoothly with pitch and dynamics
   (the MIDI-DDSP idea, as tables).
3. **Render**: an additive oscillator bank with continuous phase plays the harmonics. White noise, shaped per band
   and frame in the STFT, plays the noise. Breaths come from the unvoiced table.
4. **Notes.mid**: a new note starts at each voicing onset, each pitch jump over 0.6 semitone that holds for 40 ms,
   and each 6 dB loudness jump. Pitch bend is sent at 50 Hz on changes over about 2 cents. Expression and breath
   are sent on change.

## The proof

- **Pitch**: the render is analysed again. The median error in cents is reported, and separately the % of frames
  more than 50 cents off (octave slips or wrong notes).
- **Timbre**: multi-resolution STFT distance (lower is closer) to the recording, for three renders:
  - the model;
  - the frame-by-frame copy, which is the floor;
  - a plain sawtooth on the same pitch and loudness, which is what a table has to beat.
- **Held out**: tables are fitted on the first 70% of the solo only. The last 30% is played through them and
  scored against the real last 30%. This is the number that says whether it learned the instrument or only
  re-encoded the take. It is shown next to the same stretch rendered with tables that did see it.
- **Residual**: the level of what the model misses, and the 3 worst seconds.

## Measured

These are 20 s synthetic solos with known physics. The flute gets brighter when louder and darker when higher, has
5.5 Hz vibrato and band-passed breath, and plays in a 0.4 s room unless noted. The bowed solo is a sawtooth with a
formant at 1.2 kHz. Timbre and held-out columns are MR-STFT distances; lower is closer.

| Solo | Pitch (median / slips) | Model | Copy | Sawtooth | Held out: unseen / seen / sawtooth | Residual |
|---|---|---|---|---|---|---|
| Flute, seed 0 | 0.6 c / 0.0% | 1.15 | 0.98 | 2.77 | 1.22 / 1.18 / 2.76 | -13.7 dB |
| Flute, seed 1 | 0.6 c / 0.3% | 1.20 | 1.01 | 2.83 | 1.32 / 1.28 / 2.84 | -14.7 dB |
| Flute, seed 2 | 0.7 c / 2.0% | 1.15 | 0.98 | 2.81 | 1.28 / 1.19 / 2.86 | -15.4 dB |
| Flute, no room | 0.7 c / 0.0% | 0.90 | 0.78 | 2.81 | 0.86 / 0.82 / 2.74 | -23.1 dB |
| Flute, 1.5 s room | 0.5 c / 2.9% | 1.39 | 1.06 | 3.17 | 1.74 / 1.42 / 3.15 | -5.5 dB |
| Bowed, formant 1.2 kHz | 0.7 c / 0.0% | 0.95 | 0.93 | 4.00 | 0.91 / 0.89 / 3.69 | -12.0 dB |
| Two flutes at once (should fail) | 0.7 c / **13.9%** | 1.69 | 1.43 | 3.44 | 1.95 / 1.78 / 3.46 | -3.7 dB |

- The tables close 84-99% of the gap between a sawtooth and a frame-by-frame copy.
- On notes they never saw, the tables stay within 3-8% of their score on notes they did see, except in the 1.5 s
  room (23%). There, long reverb tails sit in the noise lanes and do not carry over.
- The vibrato rate came out at 5.36-5.43 Hz (true 5.5) and 6.01 Hz on the bowed solo (true 6).
- Two players at once is caught by the slip rate, and MODEL.md says not to trust the tables.
- About 18 s of CPU for a 20 s solo.

On one real recording, a solo trumpet (librosa's `trumpet` example), pitch came out at 0.6 cents median with no
slips, and the tables closed 93% of the gap between a sawtooth and the copy. That is one instrument in one room, not a
survey.

## Limits

- **The room stays in.** The lanes are read as the mic heard them, so the tables learn the instrument in its room:
  reverb tails land in the noise lanes and in the harmonic levels. In testing, splitting the room back out from a
  synth whose phases are its own was off by 2-3x, so `model` does not try. Use [`room`](room.md) for the room. For
  the cleanest model, record close or run [`dialogue`](dialogue.md) stages first.
- **Attacks are averaged.** Tables are per frame, so a pluck or tongued attack is smoothed. Copy.wav shows what the
  frames hold.
- **No GPU path yet.** A neural pitch tracker (CREPE-style) would help on breathy or noisy solos. It is a later
  option, not a requirement.

## Honesty flags

`proof.json` → `honesty` and the end of MODEL.md say when not to trust the result:

- **Over 10% of voiced frames slip by more than 50 cents.** This is probably not one note at a time, or `--range`
  is wrong.
- **Notes.mid carries over 60 events a second** (heavy vibrato or expression). A re-render from it is close to a
  re-encoding of the take, so judge the model on the held-out score, not the MIDI.
