from __future__ import annotations

from html import escape
from pathlib import Path

from ..util import atomic_write_text


def optimization_history_svg(points: list[tuple[int, float]], path: Path) -> None:
    if not points:
        return
    width, height = 900, 420
    left, top, right, bottom = 70, 30, 30, 55
    plot_w, plot_h = width - left - right, height - top - bottom
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if x_min == x_max:
        x_max += 1
    if y_min == y_max:
        y_max += 1

    def x(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_w

    def y(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_h

    incumbent: list[tuple[int, float]] = []
    best = float("-inf")
    for trial, score in points:
        best = max(best, score)
        incumbent.append((trial, best))
    raw_circles = "\n".join(
        f'<circle cx="{x(trial):.2f}" cy="{y(score):.2f}" r="3" fill="#7aa2f7"/>'
        for trial, score in points
    )
    line = " ".join(f"{x(trial):.2f},{y(score):.2f}" for trial, score in incumbent)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
viewBox="0 0 {width} {height}" role="img" aria-label="Optimization history">
<rect width="100%" height="100%" fill="#ffffff"/>
<text x="{left}" y="20" font-family="sans-serif" font-size="15">Optimization history</text>
<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>
<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>
<polyline points="{escape(line)}" fill="none" stroke="#0f766e" stroke-width="3"/>
{raw_circles}
<text x="{left + plot_w / 2}" y="{height - 12}" text-anchor="middle"
 font-family="sans-serif" font-size="13">Trial</text>
<text x="18" y="{top + plot_h / 2}" text-anchor="middle"
 transform="rotate(-90 18 {top + plot_h / 2})" font-family="sans-serif"
 font-size="13">Balanced score</text>
<text x="{left}" y="{top + plot_h + 20}" font-family="sans-serif" font-size="11">{x_min}</text>
<text x="{left + plot_w}" y="{top + plot_h + 20}" text-anchor="end"
 font-family="sans-serif" font-size="11">{x_max}</text>
<text x="{left - 8}" y="{top + plot_h}" text-anchor="end"
 font-family="sans-serif" font-size="11">{y_min:.3f}</text>
<text x="{left - 8}" y="{top + 10}" text-anchor="end"
 font-family="sans-serif" font-size="11">{y_max:.3f}</text>
</svg>
"""
    atomic_write_text(path, svg)


def scatter_svg(
    points: list[tuple[float, float, str]],
    path: Path,
    *,
    title: str,
    x_label: str,
    y_label: str,
) -> None:
    """Render exact raw points with labels and no smoothing."""
    if not points:
        return
    width, height = 900, 480
    left, top, right, bottom = 85, 40, 35, 70
    plot_w, plot_h = width - left - right, height - top - bottom
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if x_min == x_max:
        x_max += 1
    if y_min == y_max:
        y_max += 1
    x_padding = (x_max - x_min) * 0.04
    y_padding = (y_max - y_min) * 0.08
    x_min, x_max = x_min - x_padding, x_max + x_padding
    y_min, y_max = y_min - y_padding, y_max + y_padding

    def x(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * plot_w

    def y(value: float) -> float:
        return top + (y_max - value) / (y_max - y_min) * plot_h

    circles = "\n".join(
        f'<circle cx="{x(px):.2f}" cy="{y(py):.2f}" r="4" fill="#2563eb">'
        f"<title>{escape(label)}: ({px:.5g}, {py:.5g})</title></circle>"
        for px, py, label in points
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">
<rect width="100%" height="100%" fill="#ffffff"/>
<text x="{left}" y="24" font-family="sans-serif" font-size="15">{escape(title)}</text>
<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>
<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>
{circles}
<text x="{left + plot_w / 2}" y="{height - 18}" text-anchor="middle"
 font-family="sans-serif" font-size="13">{escape(x_label)}</text>
<text x="20" y="{top + plot_h / 2}" text-anchor="middle"
 transform="rotate(-90 20 {top + plot_h / 2})" font-family="sans-serif"
 font-size="13">{escape(y_label)}</text>
<text x="{left}" y="{top + plot_h + 20}" font-family="sans-serif" font-size="11">{x_min:.5g}</text>
<text x="{left + plot_w}" y="{top + plot_h + 20}" text-anchor="end"
 font-family="sans-serif" font-size="11">{x_max:.5g}</text>
<text x="{left - 8}" y="{top + plot_h}" text-anchor="end"
 font-family="sans-serif" font-size="11">{y_min:.5g}</text>
<text x="{left - 8}" y="{top + 10}" text-anchor="end"
 font-family="sans-serif" font-size="11">{y_max:.5g}</text>
</svg>
"""
    atomic_write_text(path, svg)
