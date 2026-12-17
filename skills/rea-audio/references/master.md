# Master toward a reference (`rea-audio master`)

`master` does what an engineer does with a reference track open: match its tonal balance, width and loudness,
then hold the true peak under a ceiling that still holds after streaming codecs. Every step is written down.
No GPL code: the idea behind matchering is rebuilt from the standards (ITU-R BS.1770, EBU Tech 3342) with scipy.

```sh
rea-audio master mix.wav --reference record.wav -o mastered
rea-audio master mix.wav --lufs -14 -o mastered                   # loudness and peaks only
rea-audio master mix.wav --reference record.wav --lufs -14 --skip width -o mastered
```

The folder holds `Master.wav`, `MASTER.md`, `master.json` and `Listen.html` (mix / master / difference).

| Step | What it does |
|---|---|
| tone | The reference's long-term spectrum (1/3 octave, loud passages only) minus the mix's, both at the same level. It is smoothed, capped at `--max-eq` (default 6 dB) and faded out below 30 Hz and above 16 kHz, then applied as one linear-phase EQ, the same on both sides. |
| width | The side-to-mid balance above 150 Hz moves toward the reference's, by 3 dB at most. The low end is untouched, so mono bass stays mono. |
| loudness | Gain to the target: `--lufs`, else the reference's integrated loudness, else -14 LUFS. |
| limiter | A look-ahead true-peak limiter: 4x oversampled detection, linked channels, 5 ms look-ahead, smooth release. It never limits deeper than `--max-limit` (default 6 dB). If the target needs more, the master stops short and says by how much. |
| codecs | The master is encoded to AAC 256k and MP3 320k, then decoded. If the decoded peaks pass the ceiling, the ceiling is lowered by the overshoot and the limiter runs again (`--no-codecs` skips this). |

`MASTER.md` then reports:
- the mix against the master: loudness, true peak, range and crest factor
- the tone error against the reference before and after
- how hard the limiter worked
- the peaks after codecs
- a delivery table: what Spotify, Apple Music, YouTube, Amazon Music, EBU R128 and ATSC A/85 would do with
  the master, and whether its true peak meets each spec

## What it was tested on

Synthetic mixes with known answers (`tests/test_master.py`):
- a mix tilted 5 dB (bass up, top down) comes back to within 1.5 dB RMS of the reference curve (60 Hz to 12 kHz);
- a -14 LUFS target lands within 0.5 LU;
- true peak stays at or under -1 dBTP, and under -0.95 after the AAC and MP3 round trips;
- an impossible target stops at the limiting cap and says so.

On real stems mastered toward a different finished song, the tone error dropped from 2.4 to 1.4 dB RMS.

## Limits

- A reference brickwalled to -5 LUFS can't be matched under the default 6 dB cap. That is on purpose.
- One EQ curve for the whole song. A song whose sections differ a lot gets the average.
- No multiband compression or clipper yet.
