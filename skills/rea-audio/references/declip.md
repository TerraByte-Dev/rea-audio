# Rebuild clipped peaks (`rea-audio declip`)

```sh
rea-audio declip take.wav -o fixed
rea-audio declip take.wav --fit -o fixed                  # turned down so the new peaks sit at -1 dBFS
rea-audio declip old.mp3 --threshold -1.5 -o fixed        # no flat tops left: say where the clipping starts
```

The folder holds `Declipped.wav` (32-bit float), `Added.wav` (only the peaks put back), `Listen.html`, `declip.json`
and `DECLIP.md`.

- **Only clipped samples change.** Every sample below the ceiling is bit-identical to your file.
- **The ceiling is found per channel and per side**, at full scale or below it, so a take that clipped and was turned
  down later works too.
- **The method** is A-SPADE (Kitić, Bertin and Gribonval, 2015): in windows of 46 ms it looks for the sound with the
  fewest frequencies that agrees with every intact sample and stays beyond the ceiling wherever the file hit it. No
  model runs, and nothing is generated that the samples around it don't imply.
- **Rebuilt peaks go over 0 dBFS.** That is the point. The file is float, so nothing is lost, but turn it down before
  writing 16 or 24 bits, or use `--fit`.

## Measured

`python scripts/eval_declip.py FILES` clips clean recordings so that a known share of samples is lost and compares the
result with the original on the lost samples. Twelve real recordings, 0.1% to 5% of samples lost. The gain is how much
closer the lost samples get to the truth.

| Recording | Gain on the lost samples |
|---|---|
| Solo trumpet | +20 to +30 dB |
| Orchestra | +18 to +25 dB |
| Bells, clean synths and chords | +5 to +13 dB |
| Speech | +4 to +9 dB |
| Finished electronic mixes | +2 to +9 dB |
| Snares and noise | +0 to +1 dB |
| **Median of all** | **+5 to +6 dB** (`ffmpeg adeclip` on the same files: +1.7 dB) |

Noise can't be rebuilt from its neighbours, so a clipped snare stays a clipped snare. When more than 3% of a file is
clipped, `DECLIP.md` says so: a master crushed into its ceiling needs a better source, not this.
