"""Draw two 30 Hz shot preparations in the skater's frame from a verified replay pack."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from phl_brains.ctu.geometry import NET, length
from phl_brains.ctu.reference import arrays, intervals
from phl_brains.challenge.archive import blocks, DEFAULT
from .run import screens


def extract(folder):
    p, b = arrays(next(intervals(blocks(9, folder, game="G090"))))
    roster = next(blocks(9, folder, game="G090")).roster
    for i, t in ((0, 351), (3, 4876)):
        ix = t + np.arange(-12, 9)
        u = b[ix, i]
        q = p[ix]
        d = length(u[:, 7:10] - q[:, :3])
        h = roster[i][1]
        scores = screens(q, u, h, 1, d)
        f = u[:, 4:6]
        f /= np.maximum(length(f)[:, None], 0.0001)
        r = f[:, [1, 0]] * [1.0, -1.0]

        def local(a):
            delta = a - u[:, :2]
            return np.stack([(delta * r).sum(1), (delta * f).sum(1)], 1)

        player = local(q[:, [0, 2]])
        tip = local(u[:, [7, 9]])
        g = local(np.array([0.0, NET]))
        side = np.where(g[:, 0] < player[:, 0], 1.0, -1.0)
        blade = np.arctan2(side * (tip[:, 0] + 0.5 * h), tip[:, 1] - 0.3)
        puck = np.arctan2(side * (player[:, 0] + 0.5 * h), player[:, 1] - 0.3)
        arc = puck - np.arctan2(side * (g[:, 0] - player[:, 0]), g[:, 1] - player[:, 1])
        slip = length(q[:, [3, 5]] - u[:, 2:4])
        depth = NET - q[:, 2] - 0.15 * q[:, 5]
        lateral = q[:, 0] + 0.15 * q[:, 3]
        opening = np.degrees(np.arctan2(3.4382 * depth, depth * depth + lateral * lateral - 1.7191**2))
        reach = np.hypot(player[:, 0] + 0.5 * h, player[:, 1] - 0.3)
        yield dict(
            t=t,
            hand=h,
            actor=i,
            tip=tip,
            puck=player,
            goal=g,
            check=scores,
            height=u[:, 8],
            gap=d,
            speed=length(q[:, 3:6]),
            slip=slip,
            opening=opening,
            arc=arc,
            behind=blade - puck,
            reach=reach,
        )


def draw(folder):
    """Two strips in common physical units. Only observed points are drawn."""
    items = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 734" width="1200" height="734" role="img">',
        "<title>Two shot preparations in G090</title>",
        "<desc>The longer backswing finds the first shot sooner. Both rules miss a shot from further out.</desc>",
        "<style>text{font-family:system-ui,Arial,sans-serif;fill:#d7e4f3} .sm{font-size:15px} "
        ".head{font-weight:700;font-size:21px;fill:white} .light{fill:#a7bdd4} "
        ".hi{fill:#6eecd1;font-weight:bold} .num{font-weight:650;font-size:17px;fill:#112e47}</style>",
        '<rect width="1200" height="734" rx="20" fill="#0b182a"/>',
        '<text x="30" y="44" class="head">How far back does the blade go?</text>',
        '<circle cx="774" cy="36" r="7" fill="#ffa940"/><text x="790" y="42">Blade</text>',
        '<circle cx="888" cy="36" r="7" fill="#071222" stroke="#eef6ff" stroke-width="2"/>'
        '<text x="905" y="42">Puck</text>',
        '<path d="M992 35h32" stroke="#a4c0da" stroke-width="2" stroke-dasharray="5 3"/>'
        '<text x="1036" y="42">Gap on ice</text>',
        '<text x="30" y="73" class="light">PHL · G090 · 30 Hz · Facing up in each frame. Eligibility below uses the full 3D gap.</text>',
    ]
    for row, case in enumerate(extract(folder)):
        y = 92 + row * 302
        items.append(f'<rect x="29" y="{y}" width="564" height="290" rx="13" fill="#16354a"/>')
        title = (
            "A    •    A longer backswing gives more time"
            if row == 0
            else "B    •    The shooter is more than 25 m out"
        )
        items.append(f'<text x="43" y="{y + 29}" class="head">{title}</text>')
        items.append(
            f'<text x="605" y="{y + 29}" class="sm light">Release frame {case["t"]}    ·    Slot {case["actor"]}    ·    {case["speed"][12]:.1f} m/s</text>'
        )
        for col, dt in enumerate((-8, -6, -4, -2, 0, 2)):
            i = 12 + dt
            x = 42 + col * 188
            label = f"{dt * 1000 / 30:+.0f} ms" if dt else "Release"
            style = "hi" if dt <= -4 else "light"
            items.append(
                f'<text x="{x + 87}" y="{y + 60}" text-anchor="middle" class="{style}">{label}</text>'
            )
            items.append(f'<rect x="{x}" y="{y + 70}" width="174" height="147" rx="8" fill="#edf6fe"/>')

            def position(p):
                return x + 87 + p[0] * 33, y + 193 - p[1] * 33

            def trail(key, color):
                curve = (position(p) for p in case[key][i - 3 : i + 1])
                pts = " ".join(f"{u:.1f},{v:.1f}" for u, v in curve)
                return (
                    f'<polyline points="{pts}" stroke="{color}" stroke-width="3" fill="none" opacity=".48"/>'
                )

            a, b = position(case["tip"][i])
            c, d = position(case["puck"][i])
            items.append(f'<path d="M{x + 87} {y + 87}v97" stroke="#c5d9ed" stroke-dasharray="4 5"/>')
            items.append(trail("puck", "#405e7b"))
            items.append(trail("tip", "#f8a338"))
            items.append(
                f'<path d="M{a:.1f} {b:.1f}L{c:.1f} {d:.1f}" stroke="#718ba0" stroke-width="2" stroke-dasharray="4 3"/>'
            )
            items.append(f'<circle cx="{x + 87}" cy="{y + 193}" r="13" fill="#2a6c9c"/>')
            items.append(
                f'<path d="M{x + 81} {y + 195}l6-7 6 7" stroke="white" stroke-width="2.3" fill="none"/>'
            )
            items.append(
                f'<circle cx="{a:.1f}" cy="{b:.1f}" r="7.5" fill="#ffab40" stroke="#a45d14" stroke-width="1.5"/>'
            )
            items.append(
                f'<circle cx="{c:.1f}" cy="{d:.1f}" r="5.3" fill="#061629" stroke="white" stroke-width="1.5"/>'
            )
            ok, wide = case["check"][i]
            status = "Both" if ok else "1.10 m only" if wide else "Neither"
            style = "hi" if wide else "light"
            items.append(
                f'<text x="{x + 87}" y="{y + 244}" text-anchor="middle">{case["gap"][i]:.3f} m</text>'
            )
            items.append(
                f'<text x="{x + 87}" y="{y + 269}" text-anchor="middle" class="{style}">{status}</text>'
            )
    items.append(
        '<text x="38" y="717" class="sm light">The shaded columns sample the 4–8 frames before release. Short trails cover the previous 100 ms.</text>'
    )
    return "\n".join([*items, "</svg>", ""])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument(
        "--out", type=Path, help="Write an SVG to a new path, or omit to verify the published film."
    )
    a = p.parse_args()
    art = draw(a.folder).encode("utf-8")
    if a.out:
        with a.out.open("xb") as file:
            file.write(art)
    elif art != Path(__file__).with_name("shots.svg").read_bytes().replace(b"\r\n", b"\n"):
        raise SystemExit("Image differs from the two recorded plays")
    else:
        print("Both shot preparations match the public tape.")
