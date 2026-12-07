"""Render the README animation: one crop travelling through the model.

The crop is a synthetic seven-segment display (no customer photo is used).
The nine views shown are the real ones, computed by ``svtrv3.imaging.views``,
and the lamp pattern comes from ``svtrv3.decoding.segments``.

    make assets
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from svtrv3.decoding.segments import text_to_lamps  # noqa: E402
from svtrv3.imaging.views import VIEW_NAMES, build_views  # noqa: E402
from svtrv3.models.variants import VARIANTS  # noqa: E402

OUTPUT = ROOT / "docs" / "assets" / "pipeline.gif"
READING = "004208.1"
WIDTH, HEIGHT, SCALE = 1280, 660, 2
FRAME_MS, FRAMES, HOLD_MS = 70, 96, 2600

BG, CARD, EDGE = (10, 14, 28), (18, 25, 46), (40, 52, 86)
TEXT, DIM, FAINT = (232, 238, 255), (140, 152, 188), (70, 82, 120)
TEAL, AMBER, VIOLET, GREEN = (79, 209, 197), (246, 193, 119), (167, 139, 250), (110, 231, 160)

FONT_DIRS = (Path.home() / ".local/share/fonts", Path("/usr/share/fonts/truetype"))
FONTS = {
    "bold": ("Inter/InterVariable.ttf", "dejavu/DejaVuSans-Bold.ttf"),
    "regular": ("Inter/InterVariable.ttf", "dejavu/DejaVuSans.ttf"),
    "mono": ("JetBrainsMono/JetBrainsMono-Medium.ttf", "dejavu/DejaVuSansMono.ttf"),
}
# Seven-segment geometry on a unit cell: (x0, y0, x1, y1) for a..g.
SEGMENTS = (
    (0.18, 0.00, 0.82, 0.10),
    (0.84, 0.06, 0.98, 0.47),
    (0.84, 0.53, 0.98, 0.94),
    (0.18, 0.90, 0.82, 1.00),
    (0.02, 0.53, 0.16, 0.94),
    (0.02, 0.06, 0.16, 0.47),
    (0.18, 0.45, 0.82, 0.55),
)
# Stage boundaries, in frames.
T_CROP, T_VIEWS, T_GATE, T_TRUNK, T_HEADS, T_READ, T_DONE = 0, 8, 28, 38, 54, 68, 86


def font(size: float, kind: str = "regular") -> ImageFont.FreeTypeFont:
    for directory in FONT_DIRS:
        for name in FONTS[kind]:
            path = directory / name
            if path.is_file():
                loaded = ImageFont.truetype(str(path), int(size * SCALE))
                if "Variable" in name:
                    loaded.set_variation_by_name("Bold" if kind == "bold" else "Regular")
                return loaded
    return ImageFont.load_default()


def box(x: float, y: float, w: float, h: float) -> tuple[int, int, int, int]:
    return tuple(int(round(v * SCALE)) for v in (x, y, x + w, y + h))


def mix(a: tuple[int, ...], b: tuple[int, ...], t: float) -> tuple[int, ...]:
    t = min(1.0, max(0.0, t))
    return tuple(int(round(p + (q - p) * t)) for p, q in zip(a, b, strict=True))


def ease(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def progress(frame: int, start: int, end: int) -> float:
    return ease((frame - start) / max(1, end - start))


def text(draw, x, y, value, size=13, color=TEXT, kind="regular", anchor="la") -> None:
    draw.text((x * SCALE, y * SCALE), value, font=font(size, kind), fill=color, anchor=anchor)


def card(draw, x, y, w, h, title, step, active: float) -> None:
    draw.rounded_rectangle(
        box(x, y, w, h),
        radius=14 * SCALE,
        fill=mix(CARD, (24, 36, 62), active),
        outline=mix(EDGE, TEAL, active),
        width=SCALE * (2 if active > 0.5 else 1),
    )
    text(draw, x + 16, y + 14, f"{step}", 11, mix(FAINT, TEAL, active), "mono")
    text(draw, x + 38, y + 12, title, 14, mix(DIM, TEXT, 0.4 + 0.6 * active), "bold")


def digit(draw, x, y, w, h, lamps, on, off, lit: float = 1.0) -> None:
    for (x0, y0, x1, y1), state in zip(SEGMENTS, lamps[:7], strict=True):
        color = mix(off, on, lit) if state else off
        draw.rounded_rectangle(
            box(x + x0 * w, y + y0 * h, (x1 - x0) * w, (y1 - y0) * h),
            radius=max(1, int(w * 0.05 * SCALE)),
            fill=color,
        )
    r = w * 0.09
    dot_color = mix(off, on, lit) if lamps[7] else off
    draw.ellipse(box(x + w * 1.10 - r, y + h - 2 * r, 2 * r, 2 * r), fill=dot_color)


def synthetic_crop(lamps: list[list[float]]) -> np.ndarray:
    """A 96x304 RGB display: dark segments on LCD glass, with glare and a shadow."""
    w, h, s = 304, 96, 4
    image = Image.new("RGB", (w * s, h * s), (158, 172, 152))
    draw = ImageDraw.Draw(image)
    cell, gap, top = 30 * s, 10 * s, 20 * s
    for i, cell_lamps in enumerate(lamps):
        x = 14 * s + i * (cell + gap)
        for (x0, y0, x1, y1), state in zip(SEGMENTS, cell_lamps[:7], strict=True):
            draw.rounded_rectangle(
                (x + x0 * cell, top + y0 * 56 * s, x + x1 * cell, top + y1 * 56 * s),
                radius=2 * s,
                fill=(28, 34, 32) if state else (146, 160, 141),
            )
        if cell_lamps[7]:
            draw.ellipse(
                (x + cell + 1 * s, top + 50 * s, x + cell + 7 * s, top + 56 * s), fill=(28, 34, 32)
            )
    pixels = np.asarray(image.resize((w, h), Image.LANCZOS), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    glare = np.exp(-(((xx - 232) / 46.0) ** 2 + ((yy - 22) / 20.0) ** 2))[..., None]
    shadow = (1.0 - 0.38 * np.clip(1 - xx / 120.0, 0, 1))[..., None]
    pixels = pixels * shadow + (255 - pixels * shadow) * 0.82 * glare
    return np.clip(pixels, 0, 255).astype(np.uint8)


def colorize(plane: np.ndarray, tint: tuple[int, int, int]) -> Image.Image:
    unit = np.clip((plane + 1.0) / 2.0, 0, 1)[..., None]
    rgb = np.array(BG, np.float32) * (1 - unit) + np.array(tint, np.float32) * unit
    return Image.fromarray(rgb.astype(np.uint8))


def paste(frame: Image.Image, image: Image.Image, x, y, w, h, alpha: float = 1.0) -> None:
    if alpha <= 0:
        return
    resized = image.resize((int(w * SCALE), int(h * SCALE)), Image.LANCZOS)
    mask = Image.new("L", resized.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, resized.size[0] - 1, resized.size[1] - 1), radius=5 * SCALE, fill=int(255 * alpha)
    )
    frame.paste(resized, (int(x * SCALE), int(y * SCALE)), mask)


def arrow(draw, x0, x1, y, frame: int, start: int) -> None:
    lit = progress(frame, start - 3, start + 2)
    draw.line(box(x0, y, x1 - x0, 0), fill=mix(EDGE, TEAL, lit), width=2 * SCALE)
    draw.polygon(
        [
            (x1 * SCALE, y * SCALE),
            ((x1 - 7) * SCALE, (y - 5) * SCALE),
            ((x1 - 7) * SCALE, (y + 5) * SCALE),
        ],
        fill=mix(EDGE, TEAL, lit),
    )
    travel = (frame - (start - 5)) / 6
    if 0 <= travel <= 1:
        cx = x0 + (x1 - x0) * ease(travel)
        draw.ellipse(box(cx - 4, y - 4, 8, 8), fill=AMBER)


def build_assets() -> dict:
    lamps = text_to_lamps(READING)
    crop = synthetic_crop(lamps)
    views = build_views(crop, VIEW_NAMES)
    tints = [TEXT, TEAL, AMBER, GREEN, VIOLET, TEAL, AMBER, VIOLET, GREEN]
    fused = colorize(np.clip(views[[1, 4, 5, 8]].mean(0) * 1.6, -1, 1), (200, 240, 235))
    steps = 38
    centers = np.linspace(4.5, steps - 6.5, len(lamps))
    column = np.arange(steps)[None, :]
    occupancy = np.exp(-(((column - centers[:, None]) / 1.15) ** 2))  # (cells, steps)
    heat = np.einsum("cs,cl->ls", occupancy, np.asarray(lamps, np.float32))  # (8, steps)
    return {
        "lamps": lamps,
        "crop": Image.fromarray(crop),
        "views": [colorize(v, t) for v, t in zip(views, tints, strict=True)],
        "fused": fused,
        "heat": np.clip(heat, 0, 1),
        "blank": 1 - np.clip(occupancy.sum(0), 0, 1),
        "centers": centers,
    }


def draw_frame(frame: int, assets: dict) -> Image.Image:
    image = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), BG)
    draw = ImageDraw.Draw(image)
    lamps = assets["lamps"]

    # ---- header
    text(draw, 40, 26, "SVTRv3", 30, TEXT, "bold")
    text(draw, 164, 40, "meter reading engine", 15, DIM)
    stages = ["crop", "nine views", "ViewGate", "backbone", "heads", "reading"]
    bounds = [T_CROP, T_VIEWS, T_GATE, T_TRUNK, T_HEADS, T_READ, 10**6]
    current = next(i for i in range(6) if bounds[i] <= frame < bounds[i + 1])
    x = WIDTH - 40
    for i in reversed(range(6)):
        label = stages[i]
        width = draw.textlength(label, font=font(12, "mono")) / SCALE + 22
        x -= width
        on = i == current and frame < T_DONE
        done = i < current or frame >= T_DONE
        draw.rounded_rectangle(
            box(x, 30, width - 6, 24),
            radius=12 * SCALE,
            fill=(22, 60, 66) if on else CARD,
            outline=TEAL if on else EDGE,
            width=SCALE,
        )
        text(draw, x + 8, 35, label, 12, TEAL if on else (DIM if done else FAINT), "mono")

    top, tall = 86, 300

    # ---- 1 crop
    card(draw, 40, top, 230, tall, "Meter crop", "01", 1 - progress(frame, T_VIEWS, T_VIEWS + 6))
    paste(image, assets["crop"], 56, top + 52, 198, 62.5, progress(frame, 0, 5))
    text(draw, 56, top + 128, "any size, glare and shadow", 11.5, DIM)
    text(draw, 56, top + 162, "canvas", 11, FAINT, "mono")
    for i, (name, size) in enumerate(
        (("short", "96x240"), ("medium", "96x304"), ("long", "96x408"))
    ):
        chosen = name == "medium" and frame >= 4
        y = top + 182 + i * 30
        draw.rounded_rectangle(
            box(56, y, 198, 24),
            radius=6 * SCALE,
            outline=TEAL if chosen else EDGE,
            fill=(22, 60, 66) if chosen else CARD,
            width=SCALE,
        )
        text(draw, 66, y + 5, name, 11.5, TEXT if chosen else DIM, "mono")
        text(draw, 244, y + 5, size, 11.5, TEAL if chosen else FAINT, "mono", "ra")
    arrow(draw, 270, 296, top + 150, frame, T_VIEWS)

    # ---- 2 nine views
    active = progress(frame, T_VIEWS - 2, T_VIEWS + 2) - progress(frame, T_GATE, T_GATE + 5)
    card(draw, 296, top, 300, tall, "Nine views", "02", active)
    for i, view in enumerate(assets["views"]):
        cx, cy = 310 + (i % 3) * 94, top + 50 + (i // 3) * 80
        shown = progress(frame, T_VIEWS + i * 2, T_VIEWS + i * 2 + 3)
        paste(image, view, cx, cy, 86, 27, shown)
        text(draw, cx, cy + 32, VIEW_NAMES[i].replace("_", " "), 10, mix(CARD, DIM, shown), "mono")
    text(draw, 310, top + 276, "each one counters a failure", 11.5, DIM)
    arrow(draw, 596, 622, top + 150, frame, T_GATE)

    # ---- 3 gate
    active = progress(frame, T_GATE - 2, T_GATE + 2) - progress(frame, T_TRUNK, T_TRUNK + 5)
    card(draw, 622, top, 190, tall, "ViewGate", "03", active)
    grown = progress(frame, T_GATE, T_GATE + 8)
    weights = (0.30, 0.62, 0.48, 0.20, 0.88, 0.70, 0.26, 0.18, 0.55)
    for i, weight in enumerate(weights):
        y = top + 52 + i * 15
        draw.rounded_rectangle(box(638, y, 158, 8), radius=4 * SCALE, fill=(26, 34, 58))
        draw.rounded_rectangle(
            box(638, y, max(8, 158 * weight * grown), 8),
            radius=4 * SCALE,
            fill=mix(EDGE, TEAL, grown),
        )
    text(draw, 638, top + 192, "which view to trust,", 11.5, mix(CARD, DIM, grown))
    text(draw, 638, top + 208, "pixel by pixel", 11.5, mix(CARD, DIM, grown))
    paste(image, assets["fused"], 638, top + 238, 158, 50, progress(frame, T_GATE + 5, T_GATE + 10))
    arrow(draw, 812, 838, top + 150, frame, T_TRUNK)

    # ---- 4 backbone
    active = progress(frame, T_TRUNK - 2, T_TRUNK + 2) - progress(frame, T_HEADS, T_HEADS + 5)
    card(draw, 838, top, 402, tall, "SVTR backbone", "04", active)
    rows = (
        ("stage 1", "96", "LLL", "24 x 76"),
        ("stage 2", "192", "LLLGGG", "12 x 76"),
        ("stage 3", "384", "GGG", "12 x 38"),
    )
    block_index = 0
    for r, (name, width, blocks, shape) in enumerate(rows):
        y = top + 54 + r * 50
        text(draw, 854, y + 6, name, 11.5, DIM, "mono")
        for b, kind in enumerate(blocks):
            lit = progress(frame, T_TRUNK + block_index, T_TRUNK + block_index + 3)
            block_index += 1
            draw.rounded_rectangle(
                box(920 + b * 30, y, 24, 26),
                radius=6 * SCALE,
                fill=mix((26, 34, 58), TEAL if kind == "L" else VIOLET, lit),
            )
            text(draw, 932 + b * 30, y + 13, kind, 11, mix(FAINT, BG, lit), "bold", "mm")
        text(draw, 1224, y - 1, f"width {width}", 11, DIM, "mono", "ra")
        text(draw, 1224, y + 14, shape, 11, FAINT, "mono", "ra")
    draw.rounded_rectangle(box(854, top + 208, 12, 12), radius=3 * SCALE, fill=TEAL)
    text(draw, 872, top + 207, "L  local: convolutions see strokes", 11.5, DIM)
    draw.rounded_rectangle(box(854, top + 228, 12, 12), radius=3 * SCALE, fill=VIOLET)
    text(draw, 872, top + 227, "G  global: attention sees the reading", 11.5, DIM)
    ready = progress(frame, T_HEADS - 4, T_HEADS)
    text(draw, 854, top + 262, "feature rearrangement", 11.5, mix(CARD, TEXT, ready), "bold")
    text(
        draw, 1224, top + 262, "38 steps, left to right", 11.5, mix(CARD, TEAL, ready), "mono", "ra"
    )

    # ---- 5 heads: lamp occupancy over time
    base = top + tall + 22
    active = progress(frame, T_HEADS - 2, T_HEADS + 2) - progress(frame, T_READ, T_READ + 5)
    card(draw, 40, base, 590, 226, "Lamp-CTC head", "05", active)
    text(draw, 614, base + 14, "blank + 8 lamps per step", 11.5, DIM, "mono", "ra")
    swept = progress(frame, T_HEADS, T_HEADS + 12) * 38
    names = ("a", "b", "c", "d", "e", "f", "g", "dp")
    cell_w, cell_h, left, grid_top = 13.3, 15, 92, base + 50
    text(draw, 56, grid_top + 1, "blank", 10, DIM, "mono")
    for step in range(38):
        shown = min(1.0, max(0.0, swept - step))
        draw.rounded_rectangle(
            box(left + step * cell_w, grid_top, cell_w - 2, cell_h - 3),
            radius=2 * SCALE,
            fill=mix((26, 34, 58), (96, 108, 150), assets["blank"][step] * shown),
        )
    for lamp in range(8):
        y = grid_top + (lamp + 1) * cell_h + 4
        text(draw, 56, y + 1, names[lamp], 10, DIM, "mono")
        for step in range(38):
            shown = min(1.0, max(0.0, swept - step))
            draw.rounded_rectangle(
                box(left + step * cell_w, y, cell_w - 2, cell_h - 3),
                radius=2 * SCALE,
                fill=mix((26, 34, 58), AMBER, assets["heat"][lamp, step] * shown),
            )
    text(draw, 56, base + 200, "trained with CTC from the digit label alone", 11.5, DIM)
    arrow(draw, 630, 656, base + 113, frame, T_READ)

    # ---- 6 reading
    card(draw, 656, base, 584, 226, "Reading", "06", progress(frame, T_READ - 2, T_READ + 2))
    for i, cell_lamps in enumerate(lamps):
        lit = progress(frame, T_READ + i * 2, T_READ + i * 2 + 3)
        digit(draw, 680 + i * 54, base + 56, 34, 66, cell_lamps, AMBER, (30, 38, 62), lit)
    done = progress(frame, T_DONE - 4, T_DONE + 2)
    text(draw, 1146, base + 66, READING, 22, mix(CARD, TEXT, done), "mono", "ma")
    text(draw, 1146, base + 98, "lamp head", 11, mix(CARD, DIM, done), "mono", "ma")
    draw.line(box(680, base + 150, 536, 0), fill=EDGE, width=SCALE)
    text(draw, 680, base + 164, "character head", 11.5, mix(CARD, DIM, done), "mono")
    text(draw, 806, base + 162, READING, 14, mix(CARD, TEXT, done), "mono")
    text(draw, 900, base + 163, "agrees", 12, mix(CARD, GREEN, done), "bold")
    sizes = "   ".join(VARIANTS)
    text(draw, 680, base + 194, "six sizes", 11.5, mix(CARD, DIM, done), "mono")
    text(draw, 760, base + 194, sizes, 11.5, mix(CARD, TEAL, done), "mono")

    return image.resize((WIDTH, HEIGHT), Image.LANCZOS)


def main() -> None:
    assets = build_assets()
    frames = [draw_frame(i, assets) for i in range(FRAMES)]
    reference = (
        frames[-1]
        .filter(ImageFilter.SMOOTH)
        .quantize(colors=160, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    )
    indexed = [f.quantize(palette=reference, dither=Image.Dither.NONE) for f in frames]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    indexed[0].save(
        OUTPUT,
        save_all=True,
        append_images=indexed[1:],
        duration=[FRAME_MS] * (FRAMES - 1) + [HOLD_MS],
        loop=0,
        optimize=False,
        disposal=1,
    )
    print(f"{OUTPUT.relative_to(ROOT)}: {FRAMES} frames, {OUTPUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
