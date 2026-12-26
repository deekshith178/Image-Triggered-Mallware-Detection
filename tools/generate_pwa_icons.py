"""Render the StegoShield scanner mark for browsers and installed apps."""
from pathlib import Path

from PIL import Image, ImageDraw

BACKGROUND = "#111720"
BORDER = "#24303d"
MINT = "#47e2c0"
SHIELD_TINT = "#18313a"

SHIELD_TOP = [(16, 3), (27, 7.5), (27, 14.7)]
SHIELD_CURVES = [((27, 20.7), (21.8, 25.5), (16, 29)), ((10.2, 25.5), (5, 20.7), (5, 14.7))]
SHIELD_TAIL = [(5, 7.5), (16, 3)]
SCAN_LINES = [
    [(12.8, 10.5), (10.5, 10.5), (10.5, 12.8)],
    [(19.2, 10.5), (21.5, 10.5), (21.5, 12.8)],
    [(10.5, 17.9), (10.5, 20.2), (12.8, 20.2)],
    [(19.2, 20.2), (21.5, 20.2), (21.5, 17.9)],
    [(9, 15.4), (23, 15.4)],
]


def outline_points():
    points = SHIELD_TOP.copy()
    for first_control, second_control, end in SHIELD_CURVES:
        start = points[-1]
        for step in range(1, 17):
            t = step / 16
            s = 1 - t
            points.append(tuple(
                s**3 * a + 3 * s**2 * t * b + 3 * s * t**2 * c + t**3 * d
                for a, b, c, d in zip(start, first_control, second_control, end)
            ))
    return points + SHIELD_TAIL


def raster_icon(size, *, maskable=False):
    full = size * 4
    image = Image.new("RGBA", (full, full), BACKGROUND if maskable else (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    if not maskable:
        draw.rounded_rectangle((0, 0, full - 1, full - 1), radius=round(full * .22),
                               fill=BACKGROUND, outline=BORDER, width=round(full * .012))
    proportion = .67 if maskable else .8
    offset = full * (1 - proportion) / 2
    scale = full * proportion / 32

    def position(point):
        return tuple(offset + coordinate * scale for coordinate in point)

    shield = list(map(position, outline_points()))
    draw.polygon(shield, fill=SHIELD_TINT)
    draw.line(shield, fill=MINT, width=round(1.7 * scale), joint="curve")
    for line in SCAN_LINES:
        draw.line(list(map(position, line)), fill=MINT, width=round(1.5 * scale), joint="curve")
    x, y = position((16, 15.4))
    r = 2.1 * scale
    draw.ellipse((x - r, y - r, x + r, y + r), fill=MINT)
    return image.resize((size, size), Image.Resampling.LANCZOS)


def generate():
    icons_dir = Path(__file__).resolve().parents[1] / "app" / "static" / "icons"
    icons_dir.mkdir(parents=True, exist_ok=True)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
  <rect x="3" y="3" width="506" height="506" rx="110" fill="{BACKGROUND}" stroke="{BORDER}" stroke-width="6"/>
  <g transform="translate(51.2 51.2) scale(12.8)" stroke="{MINT}" stroke-linecap="round" stroke-linejoin="round">
    <path d="M16 3 27 7.5v7.2c0 6-5.2 10.8-11 14.3C10.2 25.5 5 20.7 5 14.7V7.5Z" fill="{SHIELD_TINT}" stroke-width="1.7"/>
    <path d="M12.8 10.5h-2.3v2.3m8.7-2.3h2.3v2.3m0 5.1v2.3h-2.3m-8.7-2.3v2.3h2.3M9 15.4h14" fill="none" stroke-width="1.5"/>
    <circle cx="16" cy="15.4" r="2.1" fill="{MINT}" stroke="none"/>
  </g>
</svg>
'''
    (icons_dir / "icon.svg").write_text(svg, encoding="utf-8")
    for size in (192, 512):
        raster_icon(size).save(icons_dir / f"icon-{size}.png")
    raster_icon(512, maskable=True).save(icons_dir / "icon-maskable.png")
    raster_icon(64).save(icons_dir / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48), (64, 64)])


if __name__ == "__main__":
    generate()
