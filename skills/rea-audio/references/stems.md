# Split a song into stems and check the split (`rea-audio stems`)

```sh
rea-audio stems song.wav -o split                       # htdemucs_6s: 6 stems
rea-audio stems song.wav --model deformer -o split      # DeFormer: 12 stems
```

| Separator | Stems | Licence | Runs on |
|---|---|---|---|
| `htdemucs_6s` (default) | vocals, drums, bass, guitar, piano, other | Demucs (Meta): MIT | CPU or GPU, from `rea-audio setup` |
| `deformer` | drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys, sitar, sfx, strings | **CC-BY-NC 4.0: code and weights, non-commercial only** | NVIDIA GPU |

The folder holds one WAV per stem, `Residual.wav` (the mix minus every stem), `stems.json` and `STEMS.md`.

## What the split is checked for

There is no clean original to compare against, so these checks are reference-free:

- **Level and activity.** Each stem's share of the mix, and the seconds it plays. A stem 38 dB under the mix is
  marked silent.
- **Sum back.** The mix minus the sum of the stems. Real 6-stem splits of four songs land at -16 to -24 dB. Above
  -10 dB, sound was lost or invented, and the report says so. A DeFormer run with random weights sat at +0.4 dB and
  was flagged.
- **Bleed.** Two stems whose band envelopes move together (correlation over 0.7) probably hold one part between
  them. The pair is listed.

`rea-audio diff A B --stems --separator deformer` compares two songs part by part on the 12 stems. A swapped string
section or wind line is then its own verdict, not a change inside `other`.

## DeFormer setup (once)

DeFormer is Meta's 12-stem separator (Tal and Adi, 2026, [arXiv 2612.27220](https://arxiv.org/abs/2612.27220)).
rea-audio ships neither its code nor its weights. Both are CC-BY-NC 4.0, so stems made with it are for personal,
research or other non-commercial use. Use `htdemucs_6s` (MIT) for paid work.

```sh
git clone https://github.com/facebookresearch/DeFormer
uv pip install --python <TORCH_PY> --no-deps ./DeFormer        # torch and torchaudio >= 2.6 in that env
# a checkpoint from https://huggingface.co/facebook/DeFormer into <REA_AUDIO_MODELS>/deformer/
```

`deformer_m.pt` (152M parameters) is the strongest. Mean cSDR on MoisesDB is 5.29 dB against 4.93 for
`deformer_s.pt` (46M). `--ckpt` or `REA_AUDIO_DEFORMER_CKPT` picks another checkpoint.

It needs a GPU. On CPU, one 4-second window of DeFormer-S went past 14 GB of RAM and was killed. Without CUDA the
runner stops (exit 4) unless you pass `--device cpu` to it directly.

How it was checked here: the runner and the whole `stems` path were run end to end with DeFormer's own package. The
checkpoints were built from its released configs, because the real weights could not be downloaded in the test
environment. The DeFormer-S config's parameter count matches the release (46.0M). The audio quality of the real
weights is not measured by rea-audio yet. Run `rea-audio stems` on a song you know and read `STEMS.md`.
