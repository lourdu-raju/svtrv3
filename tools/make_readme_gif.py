"""Generate the animated SVTRv3 pipeline graphic used by README.md."""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "assets" / "pipeline.gif"

WIDTH, HEIGHT = 1200, 675
SCALE = 2

BG_TOP = (10, 15, 30, 255)
BG_BOTTOM = (16, 25, 45, 255)
GRID = (22, 34, 60, 255)
PANEL = (17, 27, 49, 255)
PANEL_LIGHT = (24, 39, 68, 255)
PANEL_DIM = (14, 22, 39, 255)
BORDER = (39, 58, 96, 255)
TEXT = (235, 243, 255, 255)
MUTED = (148, 166, 199, 255)
ACCENT = (76, 201, 240, 255)
ACCENT_DARK = (33, 105, 133, 255)
GREEN = (87, 204, 153, 255)
AMBER = (255, 183, 3, 255)
RED = (239, 71, 111, 255)
PURPLE = (199, 146, 234, 255)
DARK_SEGMENT = (24, 48, 54, 255)
LIT_SEGMENT = (196, 255, 223, 255)
GLASS = (95, 116, 145, 255)

FONTS = {
    "regular": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "bold": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "mono": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
}

VIEW_NAMES = (
    "luma",
    "clahe",
    "specular_free",
    "lab_a",
    "ink",
    "retinex",
    "saturation",
    "lab_b",
    "local_contrast",
)

DIGIT_SEGMENTS = {
    "0": "abcdef",
    "1": "bc",
    "2": "abged",
    "3": "abgcd",
    "4": "fgbc",
    "5": "afgcd",
    "6": "afgecd",
    "7": "abc",
    "8": "abcdefg",
    "9": "abfgcd",
}


def scaled(*values: float) -> tuple[int, ...]:
    return tuple(round(value * SCALE) for value in values)


def bounds(x: float, y: float, width: float, height: float) -> tuple[int, int, int, int]:
    left, top = scaled(x, y)
    right, bottom = scaled(x + width, y + height)
    return left, top, right, bottom


@cache
def font(size: int, *, bold: bool = False, mono: bool = False) -> ImageFont.FreeTypeFont:
    kind = "mono" if mono else "bold" if bold else "regular"
    path = Path(FONTS[kind])
    if path.is_file():
        return ImageFont.truetype(str(path), size * SCALE)
    return ImageFont.load_default()


def write(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    value: str,
    *,
    size: int = 16,
    fill: tuple[int, int, int, int] = TEXT,
    bold: bool = False,
    mono: bool = False,
    anchor: str | None = None,
) -> None:
    draw.text(
        scaled(*xy),
        value,
        font=font(size, bold=bold, mono=mono),
        fill=fill,
        anchor=anchor,
    )


def panel(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    radius: int = 14,
    fill: tuple[int, int, int, int] = PANEL,
    outline: tuple[int, int, int, int] = BORDER,
    stroke: int = 1,
) -> None:
    draw.rounded_rectangle(
        bounds(x, y, width, height),
        radius=radius * SCALE,
        fill=fill,
        outline=outline,
        width=stroke * SCALE,
    )


def stroke(
    draw: ImageDraw.ImageDraw,
    points: list[tuple[float, float]],
    *,
    fill: tuple[int, int, int, int] = ACCENT,
    width: int = 2,
) -> None:
    draw.line([scaled(x, y) for x, y in points], fill=fill, width=width * SCALE, joint="curve")


def dot(
    draw: ImageDraw.ImageDraw,
    center: tuple[float, float],
    radius: float,
    fill: tuple[int, int, int, int],
) -> None:
    x, y = center
    draw.ellipse(bounds(x - radius, y - radius, radius * 2, radius * 2), fill=fill)


def pill(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    width: float,
    height: float,
    label: str,
    *,
    fill: tuple[int, int, int, int] = ACCENT_DARK,
    fg: tuple[int, int, int, int] = ACCENT,
    size: int = 11,
) -> None:
    panel(draw, x, y, width, height, radius=int(height / 2), fill=fill, outline=fg, stroke=1)
    write(draw, (x + width / 2, y + height / 2), label, size=size, fill=fg, anchor="mm")


def flow(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    frame: int,
    color: tuple[int, int, int, int] = ACCENT,
    show_dot: bool = True,
) -> None:
    stroke(draw, [start, end], fill=color, width=2)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    size = 10
    left = (end[0] - size * math.cos(angle - 0.55), end[1] - size * math.sin(angle - 0.55))
    right = (end[0] - size * math.cos(angle + 0.55), end[1] - size * math.sin(angle + 0.55))
    draw.polygon([scaled(*end), scaled(*left), scaled(*right)], fill=color)
    if show_dot:
        travel = ((frame % 6) + 1) / 7
        point = (
            start[0] + (end[0] - start[0]) * travel,
            start[1] + (end[1] - start[1]) * travel,
        )
        dot(draw, point, 5, color)


def draw_segments(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    width: float,
    height: float,
    digit: str,
    *,
    on: tuple[int, int, int, int] = LIT_SEGMENT,
    off: tuple[int, int, int, int] = DARK_SEGMENT,
    thickness: int = 6,
) -> None:
    thick = max(3, round(thickness))
    horizontal = {
        "a": ((x + thick, y + thick / 2), (x + width - thick, y + thick / 2)),
        "g": ((x + thick, y + height / 2), (x + width - thick, y + height / 2)),
        "d": ((x + thick, y + height - thick / 2), (x + width - thick, y + height - thick / 2)),
    }
    vertical = {
        "f": ((x + thick / 2, y + thick), (x + thick / 2, y + height / 2 - thick / 2)),
        "b": (
            (x + width - thick / 2, y + thick),
            (x + width - thick / 2, y + height / 2 - thick / 2),
        ),
        "e": ((x + thick / 2, y + height / 2 + thick / 2), (x + thick / 2, y + height - thick)),
        "c": (
            (x + width - thick / 2, y + height / 2 + thick / 2),
            (x + width - thick / 2, y + height - thick),
        ),
    }
    for _name, ends in {**horizontal, **vertical}.items():
        stroke(draw, list(ends), fill=off, width=thick)
    active = DIGIT_SEGMENTS.get(digit, "")
    for name in active:
        if name in horizontal:
            stroke(draw, list(horizontal[name]), fill=on, width=thick)
        elif name in vertical:
            stroke(draw, list(vertical[name]), fill=on, width=thick)


def background(draw: ImageDraw.ImageDraw) -> None:
    for y in range(HEIGHT):
        mix = y / max(HEIGHT - 1, 1)
        color = tuple(round(BG_TOP[i] * (1 - mix) + BG_BOTTOM[i] * mix) for i in range(4))
        draw.rectangle(bounds(0, y, WIDTH, 1), fill=color)
    for x in range(0, WIDTH, 60):
        stroke(draw, [(x, 0), (x, HEIGHT)], fill=GRID, width=1)
    for y in range(0, HEIGHT, 60):
        stroke(draw, [(0, y), (WIDTH, y)], fill=GRID, width=1)


def header(draw: ImageDraw.ImageDraw, frame: int) -> None:
    write(draw, (60, 34), "SVTRv3", size=40, bold=True)
    write(draw, (61, 84), "LAMP RECONSTRUCTION PIPELINE", size=14, mono=True, fill=ACCENT)
    pill(draw, 900, 40, 240, 34, "9 VIEWS · CTC · LAMPS · INK", size=11)
    write(draw, (1140, 48), f"{frame + 1:02d}", size=12, mono=True, fill=MUTED, anchor="ra")


def crop_card(draw: ImageDraw.ImageDraw, *, corrupted: bool) -> None:
    panel(draw, 60, 135, 520, 235, fill=PANEL, outline=BORDER, stroke=2)
    write(draw, (80, 153), "01  RGB METER CROP", size=12, mono=True, fill=ACCENT)
    write(draw, (560, 153), "uint8 RGB", size=11, mono=True, fill=MUTED, anchor="ra")

    panel(draw, 82, 174, 476, 158, radius=18, fill=GLASS, outline=(124, 145, 174, 255))
    panel(draw, 98, 190, 444, 126, radius=12, fill=(13, 23, 29, 255), outline=(5, 9, 13, 255))

    reading = "001234.5"
    for index, char in enumerate(reading):
        x = 112 + index * 53
        if char == ".":
            dot(draw, (x + 16, 300), 7, LIT_SEGMENT if not corrupted else GLASS)
            continue
        draw_segments(
            draw,
            x,
            207,
            38,
            80,
            char,
            thickness=6,
        )
        if corrupted and index in {2, 5}:
            stroke(draw, [(x + 4, 216), (x + 35, 282)], fill=(69, 91, 98, 255), width=8)

    if corrupted:
        draw.polygon(
            [
                scaled(150, 190),
                scaled(255, 190),
                scaled(185, 316),
                scaled(110, 316),
            ],
            fill=(39, 57, 67, 255),
        )
        pill(draw, 432, 174, 112, 26, "CORRUPTION", fill=(87, 42, 20, 255), fg=AMBER, size=9)

    write(draw, (82, 342), "crop_001.jpg", size=12, mono=True, fill=MUTED)
    write(
        draw,
        (560, 342),
        "aligned clean target retained for training",
        size=11,
        fill=MUTED,
        anchor="ra",
    )


def source_cards(draw: ImageDraw.ImageDraw, frame: int) -> None:
    highlight = frame in {1, 2}
    border = ACCENT if highlight else BORDER
    panel(draw, 60, 390, 246, 105, fill=PANEL_LIGHT if highlight else PANEL, outline=border)
    write(draw, (78, 406), "labels.txt", size=12, mono=True, fill=ACCENT)
    write(draw, (78, 432), "crop_001.jpg   001234.5", size=13, mono=True)
    write(draw, (78, 460), "digits + decimal → lamp targets", size=11, fill=MUTED)

    panel(draw, 326, 390, 254, 105, fill=PANEL_LIGHT if highlight else PANEL, outline=border)
    write(draw, (344, 406), "SEGMENT TARGETS", size=12, mono=True, fill=GREEN)
    draw_segments(draw, 344, 428, 42, 50, "5", thickness=5)
    write(draw, (402, 430), "a b c d e f g dp", size=13, mono=True)
    write(draw, (402, 458), "extracted from digit labels", size=11, fill=MUTED)


def stage_base(
    draw: ImageDraw.ImageDraw,
    title: str,
    subtitle: str,
    *,
    accent: tuple[int, int, int, int] = ACCENT,
) -> None:
    panel(draw, 610, 135, 530, 360, fill=PANEL, outline=BORDER, stroke=2)
    write(draw, (634, 158), title, size=17, bold=True, fill=accent)
    write(draw, (634, 187), subtitle, size=12, fill=MUTED)
    stroke(draw, [(634, 209), (1116, 209)], fill=BORDER, width=1)


def stage_overview(draw: ImageDraw.ImageDraw, frame: int) -> None:
    stage_base(draw, "FROM CROP TO CELLS", "One shared feature stack, three supervised objectives")
    rows = [
        ("01", "Nine views", "complementary appearance channels", ACCENT),
        ("02", "SVTR + FRM", "sequence features and timestep order", PURPLE),
        ("03", "CTC + lamps + ink", "reading, segment states, reconstruction", GREEN),
    ]
    for index, (num, label, detail, color) in enumerate(rows):
        y = 235 + index * 78
        panel(draw, 634, y, 482, 62, fill=PANEL_LIGHT, outline=BORDER)
        dot(draw, (668, y + 31), 16, color)
        write(draw, (668, y + 31), num, size=10, mono=True, fill=(8, 14, 26, 255), anchor="mm")
        write(draw, (700, y + 18), label, size=15, bold=True)
        write(draw, (700, y + 41), detail, size=11, fill=MUTED)
    flow(draw, (580, 254), (606, 254), frame=frame)


def stage_labels(draw: ImageDraw.ImageDraw, frame: int) -> None:
    stage_base(
        draw,
        "DIGITS BECOME LAMPS",
        "No separate seven-segment annotations are required",
        accent=GREEN,
    )
    panel(draw, 640, 236, 206, 190, fill=PANEL_LIGHT, outline=GREEN)
    write(draw, (658, 254), "LABEL", size=11, mono=True, fill=MUTED)
    write(draw, (658, 290), "5", size=76, bold=True, anchor="la")
    write(draw, (658, 391), "digit at cell 7", size=11, fill=MUTED)

    flow(draw, (852, 330), (902, 330), frame=frame, color=GREEN)

    panel(draw, 906, 236, 204, 190, fill=PANEL_LIGHT, outline=GREEN)
    write(draw, (924, 254), "TARGET", size=11, mono=True, fill=MUTED)
    labels = ["a", "b", "c", "d", "e", "f", "g", "dp"]
    for index, label in enumerate(labels):
        x = 924 + (index % 2) * 84
        y = 291 + (index // 2) * 29
        active = label in DIGIT_SEGMENTS["5"]
        dot(draw, (x + 7, y + 6), 5, GREEN if active else DARK_SEGMENT)
        write(draw, (x + 20, y), label, size=11, mono=True, fill=TEXT if active else MUTED)
    write(draw, (924, 412), "8 probabilities per cell", size=10, fill=MUTED)


def stage_views(draw: ImageDraw.ImageDraw, frame: int, count: int) -> None:
    stage_base(
        draw, "NINE COMPLEMENTARY VIEWS", "Deterministic channels; one learned ViewGate fuses them"
    )
    for index, name in enumerate(VIEW_NAMES):
        col, row = index % 3, index // 3
        x = 636 + col * 164
        y = 228 + row * 76
        shown = index < count
        panel(
            draw,
            x,
            y,
            150,
            64,
            fill=PANEL_LIGHT if shown else PANEL_DIM,
            outline=ACCENT if shown else BORDER,
        )
        draw_segments(
            draw,
            x + 10,
            y + 13,
            26,
            38,
            "5" if shown else "0",
            on=ACCENT if shown else DARK_SEGMENT,
            off=DARK_SEGMENT,
            thickness=4,
        )
        write(draw, (x + 46, y + 17), name, size=10, mono=True, fill=TEXT if shown else MUTED)
        write(draw, (x + 46, y + 37), f"view {index + 1}", size=9, fill=MUTED)
    pill(draw, 636, 462, 478, 24, "ViewGate learns per-view trust", size=10)
    flow(draw, (580, 300), (606, 300), frame=frame)


def stage_backbone(draw: ImageDraw.ImageDraw, frame: int) -> None:
    stage_base(
        draw,
        "SHARED FEATURE PATH",
        "Views are fused once, then encoded as a sequence",
        accent=PURPLE,
    )
    cards = [
        (636, "9 views", ACCENT),
        (812, "ViewGate", ACCENT),
        (988, "SVTR", PURPLE),
    ]
    for x, label, color in cards:
        panel(draw, x, 240, 150, 92, fill=PANEL_LIGHT, outline=color)
        write(draw, (x + 75, 286), label, size=16, bold=True, anchor="mm")
    flow(draw, (788, 286), (810, 286), frame=frame)
    flow(draw, (964, 286), (986, 286), frame=frame, color=PURPLE)

    panel(draw, 734, 372, 322, 76, fill=PANEL_LIGHT, outline=PURPLE)
    write(draw, (895, 399), "FEATURE REARRANGEMENT", size=13, mono=True, fill=PURPLE, anchor="mm")
    write(draw, (895, 423), "ordered timesteps for every head", size=11, fill=MUTED, anchor="mm")
    flow(draw, (1060, 334), (960, 370), frame=frame, color=PURPLE)


def stage_heads(draw: ImageDraw.ImageDraw, frame: int, active: str) -> None:
    stage_base(draw, "THREE SUPERVISED HEADS", "Reading, segment state, and aligned clean ink")
    heads = [
        ("CTC", "character alignment + posterior", ACCENT),
        ("LAMPS", "eight logits per cell", GREEN),
        ("INK", "training-only clean-ink decoder", AMBER),
    ]
    panel(draw, 786, 228, 178, 54, fill=PANEL_LIGHT, outline=PURPLE)
    write(draw, (875, 255), "SVTR + FRM", size=13, bold=True, anchor="mm", fill=PURPLE)
    for index, (name, detail, color) in enumerate(heads):
        y = 298 + index * 68
        is_active = name == active
        outline = color if is_active else BORDER
        fill = PANEL_LIGHT if is_active else PANEL_DIM
        panel(draw, 650, y, 450, 54, fill=fill, outline=outline, stroke=2 if is_active else 1)
        dot(draw, (678, y + 27), 7, color if is_active else MUTED)
        write(draw, (700, y + 10), name, size=13, mono=True, fill=color if is_active else MUTED)
        write(draw, (700, y + 30), detail, size=11, fill=TEXT if is_active else MUTED)
        flow(draw, (875, 282), (700, y), frame=frame, color=color if is_active else BORDER)


def stage_lamp_detail(draw: ImageDraw.ImageDraw, frame: int) -> None:
    stage_base(
        draw, "LAMP RECONSTRUCTION", "Segment probabilities are retained at inference", accent=GREEN
    )
    panel(draw, 640, 234, 150, 210, fill=PANEL_LIGHT, outline=GREEN)
    write(draw, (715, 253), "CELL 7", size=11, mono=True, fill=MUTED, anchor="mm")
    draw_segments(draw, 666, 275, 98, 145, "5", thickness=10)

    probabilities = [("a", 0.96), ("b", 0.92), ("c", 0.11), ("d", 0.94)]
    probabilities += [("e", 0.08), ("f", 0.95), ("g", 0.97), ("dp", 0.02)]
    for index, (name, value) in enumerate(probabilities):
        x = 820 + (index % 2) * 154
        y = 236 + (index // 2) * 51
        write(draw, (x, y), name, size=11, mono=True, fill=MUTED)
        panel(draw, x + 22, y + 3, 88, 10, radius=5, fill=PANEL_DIM, outline=BORDER)
        panel(
            draw,
            x + 22,
            y + 3,
            max(4, 88 * value),
            10,
            radius=5,
            fill=GREEN if value > 0.5 else BORDER,
            outline=GREEN if value > 0.5 else BORDER,
        )
        write(draw, (x + 118, y - 1), f"{value:.2f}", size=10, mono=True, fill=TEXT)

    pill(
        draw,
        816,
        416,
        302,
        26,
        "legal mass + repair diagnostics in JSONL",
        fill=(20, 60, 46, 255),
        fg=GREEN,
        size=10,
    )
    flow(draw, (580, 330), (606, 330), frame=frame, color=GREEN)


def stage_repair(draw: ImageDraw.ImageDraw, frame: int) -> None:
    stage_base(
        draw,
        "GUARDED REPAIR",
        "Lamp evidence can repair a digit only when gates agree",
        accent=AMBER,
    )
    panel(draw, 638, 244, 172, 92, fill=PANEL_LIGHT, outline=ACCENT)
    write(draw, (724, 279), "CTC", size=15, bold=True, anchor="mm", fill=ACCENT)
    write(draw, (724, 304), "confidence", size=10, fill=MUTED, anchor="mm")
    panel(draw, 638, 360, 172, 92, fill=PANEL_LIGHT, outline=GREEN)
    write(draw, (724, 395), "LAMPS", size=15, bold=True, anchor="mm", fill=GREEN)
    write(draw, (724, 420), "pattern margin", size=10, fill=MUTED, anchor="mm")
    flow(draw, (812, 290), (878, 340), frame=frame, color=ACCENT)
    flow(draw, (812, 404), (878, 354), frame=frame, color=GREEN)

    panel(draw, 884, 300, 214, 100, fill=PANEL_LIGHT, outline=AMBER, stroke=2)
    write(draw, (991, 329), "LEGAL-PATTERN", size=12, mono=True, fill=AMBER, anchor="mm")
    write(draw, (991, 353), "REPAIR", size=18, bold=True, anchor="mm")
    write(draw, (991, 380), "accept / reject", size=10, fill=MUTED, anchor="mm")
    flow(draw, (1100, 350), (1114, 350), frame=frame, color=AMBER, show_dot=False)


def stage_export(draw: ImageDraw.ImageDraw, frame: int) -> None:
    stage_base(
        draw,
        "PUBLISH AN INFERENCE BUNDLE",
        "Training-only ink and semantic weights are stripped",
        accent=GREEN,
    )
    cards = [
        (638, "PyTorch ckpt", ACCENT),
        (848, "Inference ckpt", GREEN),
        (1058, "ONNX bundle", AMBER),
    ]
    for index, (x, label, color) in enumerate(cards):
        width = 150 if index < 2 else 62
        panel(draw, x, 258, width, 86, fill=PANEL_LIGHT, outline=color)
        write(draw, (x + width / 2, 301), label, size=12, mono=True, fill=color, anchor="mm")
    flow(draw, (790, 301), (846, 301), frame=frame)
    flow(draw, (1000, 301), (1056, 301), frame=frame, color=AMBER)

    checks = ["state-dict contract", "decoder metadata", "canvas parity", "numeric + text parity"]
    for index, label in enumerate(checks):
        x = 640 + (index % 2) * 238
        y = 382 + (index // 2) * 44
        dot(draw, (x + 9, y + 9), 9, (20, 60, 46, 255))
        write(draw, (x + 9, y + 9), "✓", size=12, bold=True, fill=GREEN, anchor="mm")
        write(draw, (x + 28, y), label, size=11, fill=TEXT)


def stage_final(draw: ImageDraw.ImageDraw, frame: int) -> None:
    stage_base(
        draw,
        "READY FOR OPERATIONS",
        "The same API backs training, evaluation, inference and exports",
    )
    stages = [
        ("TRAIN", "configs + grouped splits", ACCENT),
        ("PREDICT", "JSONL lamps + repairs", GREEN),
        ("EXPORT", "safe ckpt + ONNX", AMBER),
    ]
    for index, (label, detail, color) in enumerate(stages):
        x = 640 + index * 160
        panel(draw, x, 246, 144, 126, fill=PANEL_LIGHT, outline=color, stroke=2)
        write(draw, (x + 72, 281), label, size=14, mono=True, fill=color, anchor="mm")
        write(draw, (x + 72, 315), detail, size=10, fill=MUTED, anchor="mm")
        write(draw, (x + 72, 345), "✓", size=22, bold=True, fill=GREEN, anchor="mm")
        if index < 2:
            flow(draw, (x + 146, 309), (x + 158, 309), frame=frame, color=color)
    pill(
        draw,
        640,
        408,
        464,
        32,
        "python -m svtrv3  ·  svtrv3 --help",
        fill=(20, 60, 46, 255),
        fg=GREEN,
        size=12,
    )


def bottom_bar(draw: ImageDraw.ImageDraw, frame: int) -> None:
    panel(draw, 60, 548, 1080, 92, fill=PANEL, outline=BORDER, stroke=2)
    write(draw, (80, 566), "RESULT CONTRACT", size=11, mono=True, fill=ACCENT)
    chips = [
        ("text", "001234.5", ACCENT),
        ("cell_lamps", "8 × [0..1]", GREEN),
        ("legal_mass", "per cell", PURPLE),
        ("repairs", "accept / reject", AMBER),
    ]
    for index, (name, value, color) in enumerate(chips):
        x = 80 + index * 205
        panel(draw, x, 590, 186, 34, radius=8, fill=PANEL_LIGHT, outline=BORDER)
        dot(draw, (x + 12, 607), 4, color)
        write(draw, (x + 24, 596), name, size=10, mono=True, fill=MUTED)
        write(draw, (x + 24, 610), value, size=11, mono=True, fill=TEXT)
    if frame >= 9:
        pill(draw, 900, 566, 220, 20, "JSONL DEFAULT · CSV OPTIONAL", size=9)


def draw_frame(frame: int) -> Image.Image:
    image = Image.new("RGBA", (WIDTH * SCALE, HEIGHT * SCALE), BG_TOP)
    draw = ImageDraw.Draw(image)
    background(draw)
    header(draw, frame)
    crop_card(draw, corrupted=frame in {2, 8})
    source_cards(draw, frame)
    bottom_bar(draw, frame)

    if frame == 0:
        stage_overview(draw, frame)
    elif frame == 1:
        stage_labels(draw, frame)
    elif frame == 2:
        stage_views(draw, frame, count=4)
    elif frame == 3:
        stage_views(draw, frame, count=9)
    elif frame == 4:
        stage_backbone(draw, frame)
    elif frame == 5:
        stage_heads(draw, frame, active="CTC")
    elif frame == 6:
        stage_heads(draw, frame, active="LAMPS")
    elif frame == 7:
        stage_heads(draw, frame, active="INK")
    elif frame == 8:
        stage_lamp_detail(draw, frame)
    elif frame == 9:
        stage_repair(draw, frame)
    elif frame == 10:
        stage_export(draw, frame)
    else:
        stage_final(draw, frame)

    return image.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def main() -> None:
    frames = [draw_frame(index) for index in range(12)]
    palette = [frame.convert("P", palette=Image.ADAPTIVE, colors=128) for frame in frames]
    durations = [700] * 11 + [1400]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    palette[0].save(
        OUTPUT,
        save_all=True,
        append_images=palette[1:],
        duration=durations,
        loop=0,
        disposal=2,
        optimize=True,
    )
    print(f"wrote {OUTPUT.relative_to(ROOT)} ({OUTPUT.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
