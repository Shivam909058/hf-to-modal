"""ASCII banner shown at CLI startup.

Inspired by https://github.com/oharu121/cli-ascii-logo — figlet-style ANSI
shadow text with a gradient applied across rows. Implemented in Python with
pyfiglet + rich.
"""

from __future__ import annotations

from typing import Iterable

from pyfiglet import Figlet
from rich.console import Console
from rich.text import Text


# Hand-picked palettes — ordered top→bottom, gradient is applied row by row.
PALETTES: dict[str, list[str]] = {
    "cyberpunk": ["#ff00ff", "#c93dff", "#7c5cff", "#5e8cff", "#00d4ff"],
    "sunset":    ["#ff5e62", "#ff9966", "#ffcc70", "#ffe27a", "#fff4a3"],
    "ocean":     ["#0077be", "#0094c6", "#1abcfe", "#5dd9ff", "#a3edff"],
    "matrix":    ["#003b00", "#006400", "#00a000", "#00d000", "#39ff14"],
    "lava":      ["#1a0000", "#7a0000", "#cc1f1a", "#ff5722", "#ffb347"],
    "aurora":    ["#7c5cff", "#5e8cff", "#3ddad7", "#7af0c2", "#c1f7c1"],
}


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _interpolate(stops: list[str], n: int) -> list[str]:
    """Produce `n` hex colors interpolated across the given stops."""
    if n <= 1:
        return [stops[0]]
    rgb = [_hex_to_rgb(s) for s in stops]
    out: list[str] = []
    for i in range(n):
        t = i / (n - 1)
        # locate which segment of the gradient we're in
        seg_pos = t * (len(rgb) - 1)
        idx = int(seg_pos)
        local = seg_pos - idx
        if idx >= len(rgb) - 1:
            r, g, b = rgb[-1]
        else:
            r1, g1, b1 = rgb[idx]
            r2, g2, b2 = rgb[idx + 1]
            r = int(r1 + (r2 - r1) * local)
            g = int(g1 + (g2 - g1) * local)
            b = int(b1 + (b2 - b1) * local)
        out.append(f"#{r:02x}{g:02x}{b:02x}")
    return out


def render_banner(
    text: str = "hf-to-modal",
    palette: str = "cyberpunk",
    font: str = "ansi_shadow",
    width: int = 200,
) -> Text:
    """Build a rich.Text gradient banner. Returns a renderable Text."""
    try:
        fig = Figlet(font=font, width=width)
    except Exception:
        fig = Figlet(font="standard", width=width)
    art = fig.renderText(text).rstrip("\n")
    # trim trailing whitespace per row so blank tails don't make the banner feel huge
    lines = [line.rstrip() for line in art.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    colors = _interpolate(PALETTES.get(palette, PALETTES["cyberpunk"]), len(lines))
    out = Text()
    for line, color in zip(lines, colors):
        out.append(line + "\n", style=color)
    return out


def print_banner(
    console: Console,
    *,
    text: str = "hf-to-modal",
    palette: str = "cyberpunk",
    tagline: str = "paste a HuggingFace link → live demo on Modal",
) -> None:
    console.print(render_banner(text, palette=palette))
    console.print(f"  [dim italic]{tagline}[/]\n")
