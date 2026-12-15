"""Speech / music / effects split with BandIt v2 on the GPU. Run by file path in an interpreter that
has a GPU build of onnxruntime (rea-audio's own envs/bandit: `rea-audio setup --only bandit-gpu`
installs onnxruntime-directml on Windows, onnxruntime-gpu elsewhere):

    python -X utf8 bandit.py IN.wav OUT_DIR [--device auto|gpu|cpu]

Writes OUT_DIR/{speech,music,effects}.wav (48 kHz mono) and OUT_DIR/bandit.json
({ok, provider, seconds, audio_seconds, shares, ...}). The DSP and the chunking are the package's
own (rea_audio/lifted/bandit.py, imported from this file's repo: it needs numpy + soundfile only),
so the CPU and GPU paths cannot drift apart. Exit 3 = onnxruntime is not in this interpreter (the
caller then runs on the CPU in the main env).
"""

import json
import os
import sys
from pathlib import Path


def main() -> int:
    args = [a for a in sys.argv[1:]]
    device = "auto"
    if "--device" in args:
        i = args.index("--device")
        device = args[i + 1]
        del args[i:i + 2]
    src, out = Path(args[0]), Path(args[1])
    try:
        import onnxruntime  # noqa: F401
    except ImportError as e:
        print(f"onnxruntime is not installed in {sys.executable}: {e}")
        return 3
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from rea_audio.lifted import bandit
    res = bandit.separate(src, device)
    facts = {k: v for k, v in res.items() if k not in bandit.STEMS}
    if res.get("ok"):
        bandit.write_stems(res, out)
        facts["shares"] = bandit.shares(res)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "bandit.json.tmp"
    tmp.write_text(json.dumps(facts, indent=1), encoding="utf-8")
    os.replace(tmp, out / "bandit.json")
    print(json.dumps(facts))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
