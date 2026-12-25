# Align takes and comp the best phrases (`rea-audio align`, `rea-audio comp`)

For two microphones recording the same event, check [clock drift and spill](mics.md) first.

## align

`align` puts takes of the same part on one clock without changing their pitch. That covers a vocal sung twice, a
guitar part played again, or a live and a studio version. It runs no model.

```sh
rea-audio align lead.wav take2.wav take3.wav -o aligned
```

How it works:

1. **Features**, every 5.8 ms:
   - chroma (which notes sound);
   - the shape of a 40-band log-mel spectrum (timbre);
   - an onset curve;
   - loudness against the file's own median.
2. **Multi-resolution DTW.** This is the idea of Müller's MrMsDTW and synctoolbox, written fresh: no code from
   either.
   - A full path is found on frames 16 times coarser.
   - The search is repeated at 4x and then full resolution, inside a band around the previous path. Cost grows
     with the length of the file, not its square.
   - A step that changes tempo costs extra unless both takes are resting. So one wrong note can't drag the path
     onto a neighbouring note, and rests take up timing differences for free.
3. **Time map.** The DTW path is exact at onsets but wanders inside held notes, so the map is drawn through
   anchors.
   - Each onset of the reference is placed by the path and sharpened by a local cross-correlation of the onset
     curves (±25 ms).
   - A correction that its neighbours don't share is dropped.
   - Where onsets are more than a second apart, the smoothed path fills in.
4. **Warp.** A phase vocoder reads the take at the mapped positions.
   - Identity phase locking (Laroche and Dolson) keeps partials coherent.
   - The phase resets at the take's onsets, so attacks stay sharp.
   - The mid channel's phases drive every channel, so the stereo image holds.
   - Where the map is a pure shift, the output is the input moved sample for sample.

It writes:

- `Aligned-<take>.wav` for each take, the same length as the reference;
- `align.json` (`audio-align/1`). Per take it holds the offset, the range of its pace against the reference, how
  many seconds needed more than 2x stretch, and the time map (`map_s`, 100 points a second);
- `ALIGN.md`, the same in words.

### Measured

These are synthetic sung lines re-rendered with a different clock, timbre, level and noise. The error is at
every syllable onset.

| Case | Median | 95th percentile |
|---|---|---|
| Pace wandering ±8% | 0.5-0.9 ms | 2.2 ms |
| Pace wandering ±15% | 0.9-1.0 ms | 2.6 ms |
| Pace wandering ±30% | 1.5-1.9 ms | 3.8 ms |
| Six wrong notes in a row in one take | under 1 ms | under 20 ms |
| A real 10 s mix, cut into 2 s pieces each time-stretched 0.85x-1.15x | 5.8 ms | 13 ms |

The research target was 20 ms median and 50 ms 95th percentile.

A pitch check: a 440 Hz sine read at 0.7x to 1.3x pace comes out at 440 Hz and within 2% of its level.

It cannot align material that is not the same part, such as another arrangement or another melody. A take that
leaves out or repeats a section is stretched through it; the report flags stretches beyond 2x.

## comp

`comp` builds one take from the cleanest phrase of several.

```sh
rea-audio comp take1.wav take2.wav take3.wav -o comp
rea-audio comp take1.wav take2.wav take3.wav --pick 1,-,3 -o comp
```

1. Every take is aligned to the first one (or to `--ref`) and level-matched to it over the moments both play.
2. The part is cut into phrases at quiet points every take shares: 18 dB under the part's typical level for
   120 ms. Phrases are kept between 1.5 and 10 s.
3. Each take is scored in each phrase. Lower is cleaner.

| Defect | What it measures | Weight |
|---|---|---|
| clipping | samples at or over -0.1 dBFS in the take as recorded | 3 x log2(1 + count) |
| clicks | short high-band bursts (the `dialogue` detector) | 2 per click |
| dropouts | 60 ms or more where the take is near silent and 25 dB under the other takes while the part plays | 4 per 50 ms |
| extra | sound this take has and no other take has: a cough, a bump, a noise (worst 200 ms, dB over the loudest other take) | 1 per dB over the takes' median |
| disagreement (3+ takes) | distance from the median of all takes' log-mel spectrum (worst 200 ms): a wrong note, a missed entry | 1 per dB over the takes' median |

4. The lowest total wins the phrase. A different take wins only if it is at least 1 point better than the take
   that won the previous phrase, so the comp doesn't hop between near-equal takes.
5. Phrases are joined with 20 ms equal-power crossfades at the shared quiet points.

`--pick` sets the take per phrase (1-based). `-` keeps the score's choice. COMP.md prints the full pick string to
edit.

It writes:

- `Comp.wav`, on the reference's clock;
- `Aligned-<take>.wav` for each take;
- `comp.json` (`audio-comp/1`): each phrase with every take's measures, total and reasons;
- `COMP.md`, the same as a table.

### Measured

These are synthetic trials, each with 10 songs of 8 phrases. In each phrase, one or more takes get a defect: a
click, clipping, a 150 ms dropout, a cough or a wrong note. The count is the phrases where a clean take existed
and the comp chose one.

| Takes | Damaged per phrase | Clean pick |
|---|---|---|
| 4 | 1-2 | 100% |
| 3 | 1-2 | 85% |
| 2 | 1 | 87% |

- **Three takes:** the misses are phrases where two of the three takes share a problem, so the majority is wrong.
- **Two takes:** the misses are wrong notes. With two takes there is no majority to say which note is right.

It finds clean takes, not the best performance. Timing feel, emotion, tuning every take shares and a phrase every
take gets wrong are for a person. Read COMP.md, listen, and use `--pick`.

It has not yet been run on a real multi-take session. All the numbers above are synthetic.
