"""Render a rea-audio motion map. See GUIDE.md for a complete run."""

from pathlib import Path
import argparse
import hashlib
import json
import math
import subprocess
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
import moderngl as gl  # noqa: E402

V = """#version 330
void main(){
 vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
 gl_Position=vec4(p*2.-1.,0.,1.);
}"""


@lru_cache(None)
def font(px, name):
    try:
        return ImageFont.truetype(name + ".ttf", px)
    except OSError:
        for f in ["DejaVuSans-Bold.ttf", "Arial.ttf", "LiberationSans-Bold.ttf"]:
            try:
                return ImageFont.truetype(f, px)
            except OSError:
                pass
        return ImageFont.load_default()


class Film:
    def __init__(self, folder, name, w):
        self.name = name
        self.w = w
        self.h = h = w * 5 // 4
        doc = self.doc = json.loads((folder / "Motion.json").read_text())
        self.fps = fps = doc["fps"]
        self.data = x = np.array(doc["values"])
        self.length = doc["seconds"]
        self.ctx = ctx = gl.create_standalone_context()
        self.screen = ctx.simple_framebuffer((w, h), components=3)
        self.screen.use()
        shader = (HERE / "common.glsl").read_text() + (
            HERE / (name + ".glsl")
        ).read_text()
        self.prog = ctx.program(vertex_shader=V, fragment_shader=shader)
        self.vao = ctx.vertex_array(self.prog, [])
        self.uniform(size=(w, h), duration=self.length, info=0)
        self.energy = gaussian_filter1d(x[:, :4], fps * 0.037, axis=0)
        self.notes = pts = (
            find_peaks(
                np.r_[0, x[:, 5], 0],
                height=0.18,
                distance=max(2, int(fps * 0.16)),
                prominence=0.105,
            )[0]
            - 1
        )
        if not len(pts):
            raise ValueError("No attacks to animate in this recording.")
        self.events = (
            np.array([a["time"] for a in doc["events"]]) if doc["events"] else pts / fps
        )
        self.times = pts / fps - 0.019
        self.info = np.zeros((32, 32, 4), "f4")
        if name == "city":
            cells = [
                (a, b)
                for a in range(-7, 7)
                for b in range(-7, 7)
                if a not in (-1,) and math.hypot(a + 0.5, b + 0.5) < 7.0
            ]
            cells.sort(key=lambda pos: math.hypot(pos[0] + 0.5, pos[1] + 0.5))
            self.events = self.events[: len(cells)]
            for j, (t, (a, b)) in enumerate(zip(self.events, cells)):
                i = min(len(x) - 1, round(t * fps) + 1)
                ht = 0.6 + 2.9 * x[i, 1] + 1.21 * x[i, 3] + 0.91 * x[i, 0]
                self.info[b + 16, a + 16, :2] = [
                    t,
                    ht * (1.23 - 0.105 * math.hypot(a, b)),
                ]
        if name == "marble":
            if len(pts) > 1024:
                raise ValueError("Choose a shorter piano phrase.")
            self.info = np.zeros((1, 1024, 4), "f4")
            self.info[0, : len(pts), 0] = np.clip(
                np.log2(np.maximum(1, x[pts, 4]) / 430) / 2, 0.0, 1.0
            )
            self.uniform(count=len(pts))
        if name == "pilot":
            self.flight = gaussian_filter1d(
                np.clip((x[:, 4] - 310) / 950, 0.0, 1.0) * np.sqrt(x[:, 2]), fps * 0.081
            )
            self.flight = 0.645 - 0.39 * self.flight
        if name == "glass":
            self.modes = []
            for i in pts:
                freq = x[min(i + 1, len(x) - 1), 4]
                a = int(np.clip(round(12 * math.log2(max(freq, 245) / 205)), 3, 18))
                b = 1 + round(6 * x[i, 1] + x[i, 2] * 2)
                if a == b:
                    b += 2
                self.modes.append((a, b))
        tex = self.tex = ctx.texture(
            self.info.shape[:2][::-1], 4, self.info.tobytes(), dtype="f4"
        )
        tex.use(0)

    def uniform(self, **kwargs):
        for k, v in kwargs.items():
            if k in self.prog:
                self.prog[k].value = v

    def render(self, i):
        w, h, fps = self.w, self.h, self.fps
        t = i / fps
        L, B, _, A = self.energy[i]
        j = np.searchsorted(self.times, t, side="right") - 1
        dt = t - self.times[max(j, 0)]
        pulse = math.exp(-max(0, dt) * 7) if j >= 0 else 0.0
        self.uniform(time=t, power=L, bass=B, air=A, hit=pulse)
        if self.name == "marble":
            n = len(self.times)
            path = np.r_[-0.38, self.times, self.length + 10]
            jj = max(0, j + 1)
            d = path[jj + 1] - path[jj]
            f = np.clip((t - path[jj]) / max(0.001, d), 0, 1)
            pos = j + f
            z = self.info[0, :, 0]
            zz = (z[max(0, j)] * (1 - f) + z[min(j + 1, n - 1)] * f - 0.5) * 1.33
            y = -0.46 * pos + 0.32 + min(3.5, 36 * d * d) * f * (1.0 - f)
            if j == n - 1:
                pos = j
                y = (
                    -0.46 * j
                    + 0.32
                    + 0.45 * abs(math.sin(dt * 12)) * math.exp(-2.85 * dt)
                )
            phase = np.interp(t, self.times, np.arange(n))
            self.uniform(phase=phase, ball=(pos, y, zz))
        if self.name == "glass":
            self.uniform(
                modes=(*self.modes[max(j - 1, 0)], *self.modes[max(j, 0)]),
                blend=float(np.clip(dt * 4.0, 0.0, 1.0)),
            )
        self.vao.render(mode=gl.TRIANGLES, vertices=3)
        im = Image.frombytes(
            "RGB", (w, h), self.screen.read(components=3, alignment=1)
        ).transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if self.name == "pilot":
            self.arcade(im, i)
        return im

    def arcade(self, im, i):
        t = i / self.fps
        overlay = Image.new("RGBA", (360, 450))
        d = ImageDraw.Draw(overlay)

        # A delayed trail traces the pitch energy. Gates are placed at real attacks.
        def y(at):
            return int(
                450
                * self.flight[np.clip(round(at * self.fps), 0, len(self.flight) - 1)]
            )

        x = 109
        cy = y(t)
        for ii, c in enumerate(["#ff5259", "#ffb841", "#ffe569", "#4df0dd", "#7a64ff"]):
            trail = [(a, y(t - (x - a) / 216) + ii * 3 - 5) for a in range(0, x - 8, 2)]
            d.line(trail, c, 3)
        gates = []
        for tm in self.events:
            if gates and tm - gates[-1] < 0.43:
                continue
            gates.append(tm)
            px = round(x + (tm - t) * 216)
            py = y(tm)
            if not -35 < px < 390:
                continue
            for r, color in [
                (32, "#342154"),
                (30, "#fe624b"),
                (28, "#ffda56"),
                (26, "#fff2ab"),
            ]:
                d.ellipse(
                    (px - r // 2, py - r, px + r // 2, py + r), outline=color, width=2
                )
            if 0 < t - tm < 0.42:
                for j in range(12):
                    angle = j * math.pi / 6
                    r = 32 + (t - tm) * 120
                    a = px + math.cos(angle) * r
                    b = py + math.sin(angle) * r
                    d.rectangle((a, b, a + 2, b + 2), "#fff0aa")
        earned = len([a for a in gates if a <= t])
        d.text(
            (335, 384),
            f"{earned:02d} / {len(gates):02d} RINGS",
            anchor="rm",
            font=font(11, "consolab"),
            fill="#ffe785",
        )
        outline = "#231739"

        def poly(points, fill):
            d.polygon([(x + a, cy + b) for a, b in points], fill, outline, width=2)

        poly([(-23, -5), (-31, -21), (-22, -17), (-11, -5)], "#e33c59")
        poly([(-16, 7), (-28, 22), (-7, 14), (9, 6)], "#f4425c")
        poly([(-27, -5), (14, -5), (31, 3), (13, 12), (-20, 10)], "#f54a49")
        d.rectangle((x - 19, cy, x + 11, cy + 5), "#ffe29c")
        # Original tabby pilot in a glass helmet.
        d.ellipse((x - 14, cy - 27, x + 15, cy + 1), "#65d8ea", outline, width=2)
        d.arc((x - 11, cy - 24, x + 12, cy - 2), 194, 280, "white", 2)
        poly(
            [
                (-10, -2),
                (-9, -18),
                (-3, -14),
                (4, -14),
                (9, -19),
                (11, -3),
                (7, 0),
                (-6, 0),
            ],
            "#ffb254",
        )
        d.rectangle((x - 4, cy - 6, x + 8, cy - 2), "#ffe7bb")
        for a in [-3, 6]:
            d.rectangle((x + a, cy - 11, x + a + 1, cy - 8), outline)
        d.line((x, cy - 6, x + 3, cy - 6), outline)
        d.rectangle((x + 18, cy + 2, x + 24, cy + 4), "#fff6ce")
        d.rectangle((x - 29, cy - 4, x - 23, cy + 9), "#635097", outline, 2)
        for j, color in enumerate(["#ff6839", "#fff7a9"]):
            poly(
                [
                    (-29, -3 + j * 3),
                    (-38 - j * 3 - int(self.energy[i, 2] * 12), 1),
                    (-29, 8 - j * 3),
                ],
                color,
            )
        overlay = overlay.resize(im.size, Image.Resampling.NEAREST)
        im.paste(overlay, (0, 0), overlay)


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("scene", choices=["marble", "glass", "pilot", "city"])
    ap.add_argument("--width", type=int, default=1080, choices=[480, 720, 1080])
    a = ap.parse_args()
    d = a.dest
    if (d / "Film.mp4").exists():
        raise FileExistsError("Choose a fresh motion folder.")
    film = Film(d, a.scene, a.width)
    with a.audio.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != film.doc["sha256"]:
            raise ValueError("Sound does not match motion data.")
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(film.fps),
        "-s",
        f"{film.w}x{film.h}",
        "-i",
        "-",
        "-i",
        str(a.audio),
        "-map",
        "0:v",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "16",
        "-preset",
        "fast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(d / "Film.mp4"),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        for i in range(film.doc["frames"]):
            p.stdin.write(film.render(i).tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("Encoder failed")


if __name__ == "__main__":
    run()
