"""Inspect prolonged stops away from the puck using 30 Hz public coordinates."""

from itertools import groupby


def stops(film, side):
    """Return first frame and duration in frames for the indicated forward.

    Film data uses centimetres. Smooth velocity over the preceding tenth of
    a second. Ignore short turns, visits to the puck and periods off the rail.
    The rounded boards have a 13.5 m corner radius around (±9 m, ±33 m).
    """
    if side not in (0, 1):
        raise ValueError("Expected a red or blue forward.")
    pos = 3 + 20 * side

    def flagged(j):
        a = film[j]
        b = film[j - 3]
        x, z = a[pos : pos + 2]
        wall = max(abs(x) - 900, 0) ** 2 + max(abs(z) - 3300, 0) ** 2 >= 1200**2
        away = (a[0] - x) ** 2 + (a[2] - z) ** 2 > 400**2
        slow = (b[pos] - x) ** 2 + (b[pos + 1] - z) ** 2 < 15**2
        return wall and away and slow

    for flag, group in groupby(range(3, len(film)), key=flagged):
        if flag:
            start = next(group)
            length = 1 + sum(1 for _ in group)
            if length >= 30:
                yield start, length


def summarize(films, solo):
    """Report by entrant after swapping sides, including each solo attempt once."""
    records = [[], []]
    for j, film in enumerate(films):
        for side in range(1 if solo else 2):
            player = (j % 2) ^ side
            for start, length in stops(film, side):
                records[player].append(dict(shift=j, frame=start, frames=length))
    return records


def clock(periods):
    return round(sum(p["frames"] for p in periods) / 30, 2)
