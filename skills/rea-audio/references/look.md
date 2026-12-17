# See a recording (`rea-audio look`)

`look` draws a recording the way a listener hears it, on one PNG, and writes the same views as numbers. An agent
reads `look.json` and `LOOK.md`; a person, or an agent that can see images, reads `Look.png`. It runs no model.

```sh
rea-audio look song.wav -o look
rea-audio look song.wav --start 62 --length 8 -o look-drop        # zoom: a short stretch shows more detail
rea-audio look before.wav after.wav -o look-compare               # A, B and B - A
```

The sheet, top to bottom:

- **Reassigned spectrogram** on a log frequency axis, 30 Hz to 22 kHz. Time-frequency reassignment (Auger and
  Flandrin 1995; Fulop and Fitz 2006) moves each STFT cell's energy to its own instantaneous frequency and group
  delay, so a held note is a thin line and a hit is a sharp edge. Overlaid: the spectral centroid in blue
  (brightness) and the 50, 85 and 95 % rolloff in white and grey (that share of the energy lies below).
- **Mel**: 128 bands, spaced the way pitch is heard.
- **Chroma**: energy per pitch class, C to B, octaves folded together. Chords read as stacked rows.
- **Spectral contrast** per octave band (Jiang et al., ICME 2002): peak over valley. Bright = clear notes in that
  band, dark = noise or a dense wash.
- **Noise vs tone**: spectral flatness (purple, log scale: 0 = a pure tone, 1 = white noise), onset strength
  (gold) and the detected onsets (ticks).
- **Tempogram** from 30 to 300 BPM (Fourier tempogram, Grosche, Muller and Kurth, ICASSP 2010), with the local
  tempo followed near the global tempo.

`look.json` (format `audio-look/1`):

- `brightness`: centroid and rolloff medians over the loud frames, and `top_end_hz` with `cliff`. A cliff is a
  20 dB drop within a kilohertz: a lowpass or a lossy encoder's cutoff (a 128k MP3 stops near 16.5 kHz). A natural
  roll-off is not a cliff. `rea-audio probe` names the codec.
- `noise`: median and 90th-percentile flatness, and the three noisiest moments.
- `contrast_db`: median contrast per octave band.
- `harmony`: the pitch-class profile, the three strongest classes and a Krumhansl-Kessler key estimate with its
  correlation and its margin over the runner-up. A margin under 0.05 is weak: say so.
- `rhythm`: tempo (refined on the onset autocorrelation, so a 120 BPM loop reads 120), onsets and onsets per
  second, and the 10th-90th percentile range of the local tempo. Under 4 s there is no tempo.

All times are on the file's clock, including with `--start`.

## Two files

With a second file, B is aligned to A first (as `proof` does: a look-ahead or a linear-phase filter adds latency)
and drawn on A's clock. The sheet shows A's and B's spectrograms, B - A in dB (orange = more in B, blue = less in
B, ±24 dB full scale), both chromas, and A's and B's level, brightness and flatness curves on top of each other.

`most_different` lists the stretches where B changed, loudest first in the selection and then in time order:
`from_s`, `to_s`, `peak_at_s`, `change_db` (the level of what changed against the program there, like `proof`'s
removed layer but per moment) and the frequency with the most added (`more_in_b_hz`) or removed (`less_in_b_hz`)
energy. A stretch counts from -30 dB. The edges where B has no audio on A's clock are not counted.

Use it after `diff`, `proof`, `dialogue` or `master` to show where a change happened: a de-esser should show
short blue marks at 5-10 kHz on the s's and nothing else; a mastering EQ a steady tint; a robust diff of two takes
the added part only. Say what the picture shows in words and cite the stretches from `look.json`.
