"""Helpers for galleries and animations (used by notebooks/gallery.ipynb)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Optional, Sequence

from PIL import Image, ImageDraw, ImageFont


def _font(size: int = 16):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def grid(rows: Sequence[Sequence[Image.Image]], col_titles: Optional[Sequence[str]] = None,
         row_titles: Optional[Sequence[str]] = None, size: int = 192, pad: int = 4) -> Image.Image:
    """Image grid with optional column and row titles."""
    font = _font(15)
    top = 26 if col_titles else 0
    left = 130 if row_titles else 0
    n_cols = max(len(r) for r in rows)
    W = left + n_cols * (size + pad)
    H = top + len(rows) * (size + pad)
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    if col_titles:
        for c, t in enumerate(col_titles):
            d.text((left + c * (size + pad) + size // 2, 13), t, fill="black", font=font, anchor="mm")
    for r, row in enumerate(rows):
        y = top + r * (size + pad)
        if row_titles:
            d.text((6, y + size // 2), row_titles[r], fill="black", font=font, anchor="lm")
        for c, im in enumerate(row):
            canvas.paste(im.convert("RGB").resize((size, size), Image.LANCZOS), (left + c * (size + pad), y))
    return canvas


def label(im: Image.Image, text: str, size: int = 256) -> Image.Image:
    """Image with a caption bar on top."""
    font = _font(16)
    out = Image.new("RGB", (size, size + 24), "white")
    out.paste(im.convert("RGB").resize((size, size), Image.LANCZOS), (0, 24))
    ImageDraw.Draw(out).text((size // 2, 12), text, fill="black", font=font, anchor="mm")
    return out


def hstack(images: Sequence[Image.Image], pad: int = 4) -> Image.Image:
    W = sum(i.width for i in images) + pad * (len(images) - 1)
    H = max(i.height for i in images)
    out = Image.new("RGB", (W, H), "white")
    x = 0
    for im in images:
        out.paste(im, (x, 0)); x += im.width + pad
    return out


def save_gif(frames: Sequence[Image.Image], path, fps: float = 12, loop: int = 0) -> Path:
    """Save frames as a looping GIF (shared palette keeps the file small and stable)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb = [f.convert("RGB") for f in frames]
    pal = rgb[len(rgb) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in rgb]
    q[0].save(path, save_all=True, append_images=q[1:], duration=int(1000 / fps), loop=loop, optimize=True)
    return path


def show(img: Image.Image, quality: int = 88):
    """Display a PIL image inline as one JPEG (keeps notebooks small)."""
    import io
    from IPython.display import Image as IPImage
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return IPImage(data=buf.getvalue(), format="jpeg")


def show_gif(path, width: Optional[int] = 640):
    """Display a GIF inline in Jupyter; a smaller copy is embedded if it is wider than `width`."""
    import io
    from IPython.display import Image as IPImage
    data = Path(path).read_bytes()
    gif = Image.open(io.BytesIO(data))
    if width and gif.width > width:
        frames, dur = [], gif.info.get("duration", 80)
        for k in range(getattr(gif, "n_frames", 1)):
            gif.seek(k)
            f = gif.convert("RGB")
            frames.append(f.resize((width, round(f.height * width / f.width)), Image.LANCZOS))
        tmp = io.BytesIO()
        pal = frames[len(frames) // 2].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
        q[0].save(tmp, format="GIF", save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=True)
        data = tmp.getvalue()
    return IPImage(data=data, format="gif")


def pingpong(peak: float, n: int, symmetric: bool = True) -> list:
    """0 -> +peak -> 0 -> -peak -> 0 (symmetric) or 0 -> peak -> 0, smooth (cosine)."""
    if symmetric:
        return [peak * math.sin(2 * math.pi * i / n) for i in range(n)]
    return [peak * 0.5 * (1 - math.cos(2 * math.pi * i / n)) for i in range(n)]


SWEEPS = {
    # name: (value -> edit_params kwargs, values)
    "turn head": (lambda v: dict(yaw=v), pingpong(30, 24)),
    "nod": (lambda v: dict(pitch=v), pingpong(15, 20)),
    "smile": (lambda v: dict(expression="smile", expression_strength=v), pingpong(1.8, 24, symmetric=False)),
    "surprise": (lambda v: dict(expression="surprised", expression_strength=v), pingpong(1.0, 16, symmetric=False)),
    "open mouth": (lambda v: dict(jaw_open=v), pingpong(18, 16, symmetric=False)),
    "moving light": (lambda v: dict(light_shift=(0.3 * math.cos(v), 0.3 * math.sin(v))),
                     [2 * math.pi * i / 24 for i in range(24)]),
}


def sweep(editor, source, name: str, seed: int = 42) -> list:
    """Frames of one animation for one (already personalized) identity."""
    fn, values = SWEEPS[name]
    return [editor.edit_params(source, seed=seed, **fn(v)).image for v in values]


def combine_animations(named_frames: dict, size: int = 256) -> list:
    """Side-by-side animation: {title: frames} -> frames of one wide labelled GIF."""
    n = max(len(f) for f in named_frames.values())
    out = []
    for i in range(n):
        tiles = [label(fr[i * len(fr) // n], title, size) for title, fr in named_frames.items()]
        out.append(hstack(tiles))
    return out


def wall(frames_per_identity: Sequence[Sequence[Image.Image]], cols: int = 3, size: int = 224) -> list:
    """Grid animation of several identities doing the same motion."""
    n = min(len(f) for f in frames_per_identity)
    rows = math.ceil(len(frames_per_identity) / cols)
    out = []
    for i in range(n):
        canvas = Image.new("RGB", (cols * size, rows * size), "white")
        for k, fr in enumerate(frames_per_identity):
            canvas.paste(fr[i].resize((size, size), Image.LANCZOS), ((k % cols) * size, (k // cols) * size))
        out.append(canvas)
    return out
