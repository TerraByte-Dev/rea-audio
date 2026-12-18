"""How well does `room` read a room? Simulated shoebox rooms with a known impulse response.

Each room is a pyroomacoustics shoebox (image source method) with a random size, an RT60 target of 0.25-1.5 s and
the source and mic at random places. The source is 60 s of sung-like phrases with pauses. The truth is
room.ir_metrics on the room's own simulated IR. For each room this reads the RT60 three ways (blind from the
recording, from the dry take, from a sweep) and the DRR two ways.

Needs pyroomacoustics (MIT), which rea-audio itself does not depend on:

    uv run --python 3.11 --with pyroomacoustics python scripts/room_eval.py --rooms 30
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from test_room import speech

from rea_audio import room
from rea_audio.fxmatch import _conv
from rea_audio.util import SR


def simulated_room(seed: int) -> np.ndarray:
    import pyroomacoustics as pra
    rng = np.random.default_rng(seed)
    rt = rng.uniform(0.25, 1.5)
    dims = np.array([rng.uniform(3, 15), rng.uniform(3, 12), rng.uniform(2.5, 6)])
    absorption, order = pra.inverse_sabine(rt, dims)
    r = pra.ShoeBox(dims, fs=SR, materials=pra.Material(absorption), max_order=min(order, 60), use_rand_ism=True,
                    max_rand_disp=0.05)
    src = rng.uniform(0.5, 1, 3) * dims * rng.uniform(0.2, 0.8, 3) + 0.3
    r.add_source(np.minimum(src, dims - 0.3))
    r.add_microphone(dims * rng.uniform(0.2, 0.8, 3))
    r.compute_rir()
    h = np.array(r.rir[0][0])
    return h / np.abs(h).max()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rooms", type=int, default=30)
    args = ap.parse_args()
    err = {"blind": [], "dry": [], "sweep": []}
    drr = {"dry": [], "sweep": []}
    fits, conf, truths = [], [], []
    for k in range(args.rooms):
        h = simulated_room(100 + k)
        true = room.ir_metrics(h)
        truths.append(true["rt60_s"])
        noise = np.random.default_rng(k)
        x = speech(k, d=60.0)
        y = signal.fftconvolve(x, h)[: len(x)] + 1e-4 * noise.standard_normal(len(x))
        b = room.blind(y)
        conf.append(b["confidence"])
        if b["rt60_s"]:
            err["blind"].append(b["rt60_s"] / true["rt60_s"] - 1)
        hd, pre = room.estimate_ir(x, y)
        d = room.ir_metrics(hd)
        err["dry"].append(d["rt60_s"] / true["rt60_s"] - 1)
        drr["dry"].append(d["drr_db"] - true["drr_db"])
        fits.append(10 * np.log10(np.sum((y - _conv(x, hd, pre)) ** 2) / np.sum(y ** 2)))
        s = room.make_sweep()
        ys = signal.fftconvolve(s, h)[: len(s)] + 1e-4 * noise.standard_normal(len(s))
        sw = room.ir_metrics(room.estimate_ir(s, ys)[0])
        err["sweep"].append(sw["rt60_s"] / true["rt60_s"] - 1)
        drr["sweep"].append(sw["drr_db"] - true["drr_db"])
        print(f"room {k + 1:2d}: RT60 {true['rt60_s']:.2f} s | blind {b['rt60_s']} ({b['confidence']}) | "
              f"dry {d['rt60_s']} | sweep {sw['rt60_s']}", flush=True)
    print(f"\n{args.rooms} rooms, true RT60 {min(truths):.2f}-{max(truths):.2f} s")
    for mode, e in err.items():
        a = np.abs(e) * 100
        print(f"{mode:6s} RT60 error: median {np.median(a):.0f}%, 90th percentile {np.percentile(a, 90):.0f}%, "
              f"worst {a.max():.0f}% ({len(e)} rooms)")
    for mode, e in drr.items():
        print(f"{mode:6s} DRR error: worst {np.max(np.abs(e)):.1f} dB")
    print(f"dry-take fit: median {np.median(fits):.1f} dB, worst {np.max(fits):.1f} dB")
    print("blind confidence:", {c: conf.count(c) for c in sorted(set(conf))})


if __name__ == "__main__":
    main()
