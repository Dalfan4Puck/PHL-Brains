"""Draw two matched turns. Write the SVG to standard output."""

import numpy as np
from examples.craft import pairs


def render(d):
    puck, blade, clean, dark, gray = "#d35c1f", "#1f5292", "#087b66", "#132946", "#576777"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="716" viewBox="0 0 1080 716" role="img" aria-labelledby="name desc">',
        '<title id="name">Two sharp turns with the net on the far side</title>',
        '<desc id="desc">Lateral blade and puck positions relative to the carrier. Touch keeps the puck in start 15, then loses it in start 96. Pulse has the opposite outcomes.</desc>',
        '<rect width="1080" height="716" fill="white"/>',
        '<g font-family="system-ui, sans-serif">',
    ]

    def text(x, y, value, size=15, fill=dark, weight=450, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{value}</text>'
        )

    def bar(x, y, w, h, c):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    text(36, 45, "Two sharp turns with a defender nearby", 28, dark, 700)
    text(36, 77, "Lateral distance in metres. Positive is toward the stick hand.", 16, gray)
    for x, c, s in [(635, blade, "Blade"), (745, puck, "Puck"), (850, clean, "Time in control")]:
        bar(x, 65, 26, 8, c)
        text(x + 34, 76, s, 15, dark, 600)
    for row, (i, note) in enumerate(
        [(14, "Start 15  /  Touch keeps control"), (95, "Start 96  /  Touch loses the puck")]
    ):
        y = 95 + row * 289
        bar(30, y, 1020, 34, "#ecf2fa")
        text(44, y + 24, note, 17, dark, 670)
        for col, (slot, policy) in enumerate([(28, "Pulse"), (31, "Touch")]):
            x = 80 + col * 516
            v = d["obs"][i, slot]
            h = v[0, 10]
            held = d["custody"][i, slot]
            text(x, y + 64, policy, 18, dark, 700)
            text(x + 440, y + 64, f"{10 * held.sum()} of 800 ms in control", 15, clean, 620, "end")
            zero = y + 171
            for mark in (2, 1, 0, -1):
                at = zero - 33 * mark
                bar(x, at, 440, 1.6 if mark == 0 else 1, "#adb9c8" if mark == 0 else "#dce5ef")
                text(x - 11, at + 5, str(mark), 13, gray, 460, "end")
            for key, c in [(24, blade), (15, puck)]:
                pos = np.stack([x + pairs.START * 5.5, zero - v[:, key] * h * 33], axis=1)
                pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in pos)
                parts.append(
                    f'<polyline fill="none" stroke="{c}" stroke-linecap="round" stroke-linejoin="round" stroke-width="3.5" points="{pts}"/>'
                )
                for a, b in pos[::3]:
                    parts.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3" fill="{c}"/>')
            bar(x, y + 228, 440, 11, "#e1e9f0")
            for a, b in np.flatnonzero(np.diff(np.r_[0, held, 0])).reshape(-1, 2):
                bar(x + 5.5 * a, y + 228, 5.5 * (b - a), 11, clean)
            for k in range(5):
                text(x + k * 110, y + 260, f"{200 * k}" + (" ms" if k == 4 else ""), 13, gray, 460, "middle")
    text(
        36,
        693,
        "Skate inputs match in each row. Positions sampled at 30 Hz. Control measured at 100 Hz.",
        15,
        gray,
    )
    return "\n".join([*parts, "</g></svg>"]) + "\n"


if __name__ == "__main__":
    print(render(pairs.data()), end="")
