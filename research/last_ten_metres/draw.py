"""The picture of the study: the way of the puck in the last second before goals and before saves, seen from above."""
import numpy as np

from research.last_ten_metres.shots import HALF

WIDE, HIGH, SCALE = 500, 470, 36                                    # one panel in pixels, pixels for a metre
TOP, INK, SOFT, LINE = 92, "#191919", "#666666", "#dddddd"
BLUE, ORANGE = "#257de0", "#f47230"


def ways(found):
    """The shots on target after half a second with the puck, turned so that every puck leaves on the right."""
    p = found["people"]
    keep = (p["shots/had"] >= .5) & (p["shots/on"] > 0) & (p["shots/goalie_out"] > 0) & (p["shots/goalie_out"] < 5)
    way, goal = p["paths"][keep].astype(float), p["shots/goal"][keep] > 0
    way[..., 0] *= np.where(way[:, -1, 0] < 0, -1, 1)[:, None]
    return way, goal


def panel(way, colour, x0, title, note):
    def at(x, out):
        return f"{x0 + WIDE / 2 + SCALE * x:.0f} {TOP + SCALE * out:.0f}"

    parts = [f'<text x="{x0 + 20}" y="{TOP - 44}" font-size="20" font-weight="700" fill="{INK}">{title}</text>',
             f'<text x="{x0 + 20}" y="{TOP - 24}" font-size="14" fill="{SOFT}">{note}</text>']
    for far in (5, 10):
        side = min(6.6, (far ** 2 - .01) ** .5)
        out = (far ** 2 - side ** 2) ** .5
        parts.append(f'<path d="M{at(-side, out)}A{SCALE * far} {SCALE * far} 0 0 0 {at(side, out)}" fill="none" stroke="{LINE}" stroke-width="1"/>')
    parts.append(f'<path d="M{at(-6.6, 0)}L{at(6.6, 0)}" stroke="{LINE}" stroke-width="1"/><path d="M{at(-HALF, 0)}L{at(HALF, 0)}" stroke="{INK}" stroke-width="5"/>')
    lines, dots = [], []
    for w in way:
        w = w[(w[:, 6] > 0) & np.isfinite(w[:, 0])][::-3]           # from the shot backwards, ten points a second, while he had it
        inside = (np.abs(w[:, 0]) < 6.7) & (w[:, 1] < 10.2) & (w[:, 1] > -.4)
        w = w[:len(w) if inside.all() else inside.argmin()]
        if len(w):
            lines.append("M" + "L".join(at(*q) for q in w[:, :2]))
            dots.append(at(*w[0, :2]).split())
    parts.append(f'<path d="{"".join(lines)}" fill="none" stroke="{colour}" stroke-width="1.5" stroke-opacity=".32" stroke-linejoin="round" stroke-linecap="round"/>')
    parts.append(f'<g fill="{colour}" stroke="#ffffff" stroke-width="1.5">' + "".join(f'<circle cx="{x}" cy="{y}" r="4.5"/>' for x, y in dots) + "</g>")
    for far, x in ((5, -4.2), (10, -5.7)):
        left, down = at(x, (far ** 2 - x ** 2) ** .5).split()
        parts.append(f'<text x="{left}" y="{int(down) + 5}" font-size="13" text-anchor="middle" fill="{SOFT}" stroke="#ffffff" stroke-width="6" paint-order="stroke">{far} m</text>')
    return "\n".join(parts)


def draw(found):
    way, goal = ways(found)
    goals, saves = way[goal], way[~goal]
    some = np.sort(np.random.default_rng(1).choice(len(saves), len(goals), replace=False))
    label = f"{len(goals)} goals, and as many of the {len(saves)} saves"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {2 * WIDE} {HIGH}" width="{2 * WIDE}" height="{HIGH}" role="img" aria-labelledby="name desc" font-family="system-ui, Arial, sans-serif">
<title id="name">The way of the puck in the last second before a shot</title>
<desc id="desc">{label}, seen from above with the net on top. Before goals the puck leaves nearer to the net and more often after a move across.</desc>
<rect width="{2 * WIDE}" height="{HIGH}" fill="#ffffff"/>
{panel(goals, BLUE, 0, f"{len(goals)} goals", "Line: the puck in the last second. Dot: it leaves the stick")}
{panel(saves[some], ORANGE, WIDE, f"{len(goals)} saves", f"Drawn by lot from {len(saves)}. All turned so that the puck leaves on the right")}
</svg>
"""
