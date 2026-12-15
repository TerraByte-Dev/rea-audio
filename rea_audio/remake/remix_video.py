"""Draw the actual note events and aligned A/B/C audio as a vertical listening test."""

import functools
import subprocess

import numpy as np
from PIL import Image, ImageFont, ImageDraw

from ..config import ffmpeg
from ..util import SR
from .remix import HOOK, _part


def write(folder, root, alt, comparison, start, length, focus, changes):
    W, H = 1080, 1920
    fps = 30
    sr = SR
    data = comparison.reshape(3, -1, 2)
    N = len(data[0]) // (sr // fps)
    bpm = int(root.find("head").get("bpm"))
    end = start + min(HOOK, round(length * bpm * 48 / (60 * sr)))
    color = ["#73f1c0", "#b19bff", "#ff875f", "#f8ce74", "#80b8ff"]
    paper = "#f5f7ef"
    dim = "#a3afbb"
    ink = "#0d1117"
    hair = "#2b343f"

    @functools.lru_cache(None)
    def font(n, kind="body"):
        bold = kind in ("code", "heavy", "big")
        family = "DejaVuSansMono" if kind in ("code", "mono") else "DejaVuSans"
        win = {"body": "segoeui", "heavy": "segoeuib", "big": "seguibl", "mono": "consola", "code": "consolab"}[kind]
        for file in (
            f"C:/Windows/Fonts/{win}.ttf",
            family + ("-Bold" if bold else "") + ".ttf",
            "Arial Bold.ttf" if bold else "Arial.ttf",
        ):
            try:
                return ImageFont.truetype(file, n)
            except OSError:
                pass
        raise ValueError("Install a TrueType font such as DejaVu Sans or use --no-video.")

    def put(g, x, y, t, n, c=paper, kind="body", align="lm", maxw=None):
        while maxw and g.textlength(t, font=font(n, kind)) > maxw:
            n -= 1
        g.text((x, y), t, fill=c, font=font(n, kind), anchor=align)

    def tint(c, p, bg=ink):
        def chan(a):
            return np.array([int(a[i : i + 2], 16) for i in (1, 3, 5)])

        return tuple(np.round(chan(bg) * (1 - p) + chan(c) * p).astype(int))

    def notes(song):
        rows = {}
        for tr in song.iter("track"):
            events = []
            for p in tr.findall("pattern"):
                for n in p.findall("note"):
                    t = int(p.get("pos")) + int(n.get("pos"))
                    a, b = max(start, t), min(end, t + int(n.get("len")))
                    if b > a:
                        events.append((a - start, b - a, int(n.get("key")) + 12, int(n.get("vol"))))
            if events:
                rows.setdefault(_part(tr.get("name")), []).extend(events)
        for events in rows.values():
            events.sort(key=lambda event: event[0])
        return rows

    before, after = notes(root), notes(alt)
    engines = {
        t.get("name"): t.find(".//instrument").get("name").upper().replace("TRIPLEOSCILLATOR", "TRI OSC")
        for t in root.iter("track")
    }
    order = [focus, "Bass", "Kick", "Guitar", "Keys", "Lead", "Snare", "Hats", *before]
    names = list(dict.fromkeys(n for n in order if n in before))[:5]
    A = [before[k] for k in names]
    B = [after[k] for k in names]
    count = sum(map(len, before.values()))
    head = ["One recording.", f"{len(engines)} native patches.", "New melody."]
    tag = ["Listen to the source phrase.", "Here’s how LMMS plays it.", f"Only the pitches on {focus} changed."]
    detail = ["Detected notes", "Rebuilt notes", "Edited notes"]
    top = ["SOURCE", "REBUILD", "EDIT"]
    stages = ["ORIGINAL", "LMMS", "NEW MELODY"]
    hero = [paper, color[0], "#eaba70"]

    duration = [length / sr] * 3
    pitches = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

    def note(k):
        return pitches[k % 12] + str(k // 12 - 1)

    def wave(part):
        raw = data[part, : round(duration[part] * sr)]
        samples = np.array([np.max(abs(a)) for a in np.array_split(raw, 149)])
        return 96 * (samples / max(samples)) ** 0.88

    def draw_wave(g, values, xmin=69, xmax=1011, at=575, progress=0, c=paper):
        for i, val in enumerate(values):
            x = xmin + (xmax - xmin) * i / (len(values) - 1)
            g.line((x, at - val, x, at + val), c if i / (len(values) - 1) <= progress else "#50606f", width=4)

    edge = np.linspace(854, 1615 - 130, len(names) + 1).round().astype(int)
    edge[1:] += 130
    panels = [(t, b - 6) for t, b in zip(edge, edge[1:])]
    ranges = []
    for i, rows in enumerate(A):
        keys = [row[2] for row in rows + B[i]]
        ranges.append((min(keys), max(keys)))

    def piano(i, k):
        lo, hi = ranges[i]
        t, b = panels[i]
        return round((t + b) * 0.5 - (k - (lo + hi) * 0.5) * min(15, (b - t - 40) / max(1, hi - lo)))

    gx, gw = 226, 796

    def px(t):
        return round(gx + gw * t / (end - start))

    def box(i, row):
        t, n, k, v = row
        x = px(t)
        yy = piano(i, k)
        h = [10, 14, 19, 14, 17][i]
        return (x + 1, yy - h // 2, max(x + 2, px(t + n) - 1), yy + h // 2)

    def grid(part):
        im = Image.new("RGB", (W, H), ink)
        g = ImageDraw.Draw(im)
        c = hero[part]
        # A compact oscillator mark.
        for j, size in enumerate([19, 40, 64, 31, 48, 22]):
            g.rounded_rectangle((62 + j * 12, 124 - size // 2, 68 + j * 12, 124 + size // 2), 3, color[0])
        put(g, 154, 121, "rea-audio", 46, paper, "heavy")
        put(g, W - 61, 128, f"{len(names)} OF {len(engines)} TRACKS", 27, dim, "code", "rm")
        g.line((58, 185, 1022, 185), hair, 2)
        put(g, 59, 244, "0" + str(part + 1) + "   /   " + top[part], 32, c, "code")
        put(g, 54, 330, head[part], 107, paper, "big", "lm", 970)
        put(g, 59, 419, tag[part], 41, dim, "body", "lm", 965)
        g.rounded_rectangle((53, 479, 1027, 700), 24, "#141b23")
        put(g, 61, 762, detail[part], 42, paper, "heavy")
        put(
            g, 1022, 762, [f"{count} MIDI NOTES", "NO SAMPLES", f"{changes} PITCH CHANGES"][part], 27, c, "code", "rm"
        )
        for j in range((end - start + 191) // 192):
            put(g, px(j * 192) + 3, 829, str(j + 1), 23, dim, "code")
        # Track backgrounds and contrast.
        for i, (t, b) in enumerate(panels):
            centre = (t + b) // 2
            g.rounded_rectangle((55, t, 1026, b), 16, fill="#141c25")
            g.rounded_rectangle((55, t + 12, 61, b - 12), 3, color[i])
            put(g, 82, centre - 12, names[i], 32, paper, "heavy", "lm", 133)
            put(g, 82, centre + 24, engines[names[i]] if part else f"{len(A[i])} NOTES", 21, dim, "code")
            for j in range((end - start + 47) // 48):
                xx = px(j * 48)
                g.line((xx, t, xx, b), "#32404c" if j % 4 == 0 else "#212c36", 2 if j % 4 == 0 else 1)
            if i == 0:
                for k in range(ranges[0][0], ranges[0][1] + 1):
                    if k % 12 in (0, 3, 7):
                        g.line((gx, piano(0, k), px(end - start), piano(0, k)), "#25333b", 1)
                if part == 2:
                    for u, v in zip(A[i], B[i]):
                        if u[2] != v[2]:
                            x0, y0, x1, y1 = box(i, u)
                            g.rounded_rectangle((x0, y0, x1, y1), 3, outline="#506073", width=2)
                            g.line((x0 + 2, piano(0, u[2]), x0 + 2, piano(0, v[2])), "#3f4c57", 2)
            for j, row in enumerate((B if part == 2 else A)[i]):
                co = c if part == 2 and i == 0 and row[2] != A[i][j][2] else color[i]
                g.rounded_rectangle(box(i, row), 3, fill=tint(co, 0.41 if not part else 0.85))
        return im

    cards = [grid(i) for i in range(3)]
    waves = [wave(i) for i in range(3)]

    def frame(part, t):
        im = cards[part].copy()
        g = ImageDraw.Draw(im)
        c = hero[part]
        progress = min(1, t / duration[part])
        tick = (end - start) * progress
        draw_wave(g, waves[part], at=590, progress=progress, c=c)
        x = round(69 + 942 * progress)
        g.line((x, 485, x, 694), c, 3)
        rows = B if part == 2 else A
        for i, items in enumerate(rows):
            for j, r in enumerate(items):
                t0, n, k, v = r
                if t0 <= tick and part == 0:
                    g.rounded_rectangle(box(i, r), 3, fill=color[i])
                if t0 <= tick < t0 + n:
                    g.rounded_rectangle(box(i, r), 3, fill=paper)
                    if i == 0:
                        put(g, 81, panels[0][1] - 31, note(k), 33, c, "code")
                    break
        cursor = px(tick)
        g.line((cursor, 850, cursor, 1611), paper, 3)
        g.polygon([(cursor - 9, 846), (cursor + 9, 846), (cursor, 859)], paper)
        for j in range(3):
            x0 = 60 + j * 327
            g.rounded_rectangle((x0, 1690, x0 + 302, 1698), 4, hair)
            if j <= part:
                g.rounded_rectangle(
                    (x0, 1690, x0 + max(6, round(302 * (1 if j < part else progress))), 1698), 4, hero[j]
                )
            put(g, x0, 1747, stages[j], 32, hero[j] if j == part else "#91a0b1", "code")
        put(
            g,
            60,
            1820,
            ["Original recording", "Stock LMMS instruments", "Same instruments and mix"][part],
            30,
            dim,
            "body",
        )
        put(g, 1021, 1820, str(bpm) + " BPM", 27, dim, "mono", "rm")
        return im

    dest = folder / "Compare.mp4"
    ff = [
        str(ffmpeg()),
        "-nostdin",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1080x1920",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(folder / "Compare.wav"),
        "-c:v",
        "libx264",
        "-threads",
        "5",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    with subprocess.Popen(ff, stdin=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as p:
        with p.stdin:
            for part in range(3):
                for i in range(N):
                    p.stdin.write(frame(part, i / fps).tobytes())
        if p.wait():
            raise ValueError("Video encoding failed. Check FFmpeg or run with --no-video.")
