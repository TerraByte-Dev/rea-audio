"""Isolated WavLM / kNN-VC inference. No network access or executable model code."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio

HOP = 320
BLOCK = 600
CONTEXT = 50


def encoder(models, device):
    # The representation used by kNN-VC is the sixth transformer output.
    # Loading only those six blocks keeps the model usable on a laptop.
    params = dict(torchaudio.pipelines.WAVLM_LARGE._params, encoder_num_layers=6)
    model = torchaudio.models.wavlm_model(**params)
    params = torch.load(
        models / "wavlm_large.pth", weights_only=True, mmap=True, map_location="cpu"
    )
    prefix = "encoder.transformer.layers."
    model.load_state_dict(
        {
            k: v
            for k, v in params.items()
            if not k.startswith(prefix) or int(k.split(".")[3]) < 6
        }
    )
    return model.eval().to(device)


def blocks(n):
    for start in range(0, n, BLOCK):
        end = min(n, start + BLOCK)
        left, right = max(0, start - CONTEXT), min(n, end + CONTEXT)
        yield left, right, start - left, end - left


def encode(model, y, device):
    frames = (len(y) + HOP - 1) // HOP
    # A 400-sample convolution every 320 samples, centred on each cell.
    padded = F.pad(torch.from_numpy(y), (40, 40 + frames * HOP - len(y)))
    outputs = []
    for left, right, lo, hi in blocks(frames):
        audio = padded[left * HOP : right * HOP + 80].to(device)
        features = model.extract_features(audio[None], num_layers=6)[0][-1][0]
        outputs.append(features[lo:hi].cpu())
    return torch.cat(outputs)


def decoder(models, device):
    """Inference for the prematched kNN-VC HiFi-GAN generator.

    Its learned projection takes WavLM vectors. Fold weight normalization
    once on load and apply the four upsampling stages to a frame sequence.
    """
    weights = torch.load(
        models / "prematch_g_02500000.pt", weights_only=True, map_location="cpu"
    )["generator"]
    tensors = {}
    for name, v in weights.items():
        if name.endswith(".weight_v"):
            scale = weights[name[:-1] + "g"]
            v = v * scale / torch.linalg.vector_norm(v, dim=(1, 2), keepdim=True)
            name = name[:-2]
        elif name.endswith(".weight_g"):
            continue
        tensors[name] = v.to(device)

    def params(name):
        return tensors[name + ".weight"], tensors[name + ".bias"]

    def conv(x, name, dilation=1):
        weight, bias = params(name)
        padding = dilation * (weight.size(-1) // 2)
        return F.conv1d(x, weight, bias, padding=padding, dilation=dilation)

    def residual(x, branch):
        for j, dilation in enumerate((1, 3, 5)):
            z = conv(F.leaky_relu(x, 0.1), f"resblocks.{branch}.convs1.{j}", dilation)
            x = x + conv(F.leaky_relu(z, 0.1), f"resblocks.{branch}.convs2.{j}")
        return x

    def render(features):
        x = F.linear(features.to(device), *params("lin_pre")).T[None]
        x = conv(x, "conv_pre")
        for level, stride in enumerate((10, 8, 2, 2)):
            x = F.conv_transpose1d(
                F.leaky_relu(x, 0.1),
                *params(f"ups.{level}"),
                stride=stride,
                padding=stride // 2,
            )
            x = sum(residual(x, 3 * level + j) for j in range(3)) / 3
        return conv(F.leaky_relu(x), "conv_post").tanh().flatten().cpu()

    return render


def retrieve(features, bank, device):
    # Keep the long reference on CPU. Bound the distance matrix by the
    # query chunk length and the maximum number of reference frames.
    unit = F.normalize(bank, dim=1).to(device)
    original = []
    scores = []
    for query in features.split(BLOCK):
        values, indices = (F.normalize(query, dim=1).to(device) @ unit.T).topk(4)
        scores.append(values.cpu())
        original.append(indices.cpu())
    nearest = torch.cat(original)
    selected = torch.cat([bank[part].mean(1) for part in nearest.split(BLOCK)])
    return selected, nearest.numpy(), torch.cat(scores).numpy()


def convert(features, selected, weight, render):
    mixed = torch.lerp(features, selected, weight)
    return torch.cat(
        [
            render(mixed[left:right])[lo * HOP : hi * HOP]
            for left, right, lo, hi in blocks(len(mixed))
        ]
    ).numpy()


@torch.inference_mode()
def run(work, device):
    job = json.loads((work / "job.json").read_text(encoding="utf8"))
    models = Path(job["models"])
    model = encoder(models, device)
    if job["references"]:
        refs = [
            encode(model, np.load(work / f"ref-{i}.npy", allow_pickle=False), device)
            for i in range(job["references"])
        ]
        bank = torch.cat(refs)
        del refs
        np.save(work / "features.npy", bank.numpy(), allow_pickle=False)
    else:
        bank = torch.from_numpy(np.load(job["bank"], allow_pickle=False))
    if job["convert"]:
        audio = np.load(work / "performance.npy", allow_pickle=False)
        features = encode(model, audio, device)
        del model
        selected, indices, scores = retrieve(features, bank, device)
        np.savez(work / "neighbors.npz", indices=indices, cosine=scores)
        del bank
        weights = torch.from_numpy(np.load(work / "weights.npy", allow_pickle=False))[
            :, None
        ]
        render = decoder(models, device)
        for i, strength in enumerate(job["strengths"]):
            y = convert(features, selected, weights * strength, render)
            np.save(work / f"converted-{i}.npy", y[: len(audio)], allow_pickle=False)
    (work / "device.txt").write_text(device, encoding="utf8")


if __name__ == "__main__":
    work = Path(sys.argv[1])
    use_cuda = (
        torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 1200 * 1024**2
    )
    if use_cuda:
        try:
            run(work, "cuda")
        except torch.cuda.OutOfMemoryError:
            use_cuda = False
    if not use_cuda:
        run(work, "cpu")
