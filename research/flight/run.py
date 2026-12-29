"""Check completed shots on any computer. Reruns require a local CTU installation."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from examples.drive.duels import verified
from examples.pulse import approach
from examples.release import _read
from research.drive.run import data as more_starts
from .score import COLUMNS, flags

BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-flight-v1/"
DEFAULT = Path("local/flight")
# Byte count, SHA-256, starts, 30 Hz decisions and 100 Hz physics samples.
TABLE = {
    "drive-dev-hold.npz": [
        4209487,
        "184f70561b7d7f4bb92ac886354b3f78f58285bfba497048903167b4cc5ab036",
        317,
        7922,
        29947,
    ],
    "drive-dev-linear.npz": [
        4215088,
        "cfb8c15a6a308556311a6a39d7a3249be9df44f2c9264608519c7dd0c1417d9e",
        317,
        7991,
        29937,
    ],
    "pulse-dev-hold.npz": [
        4201694,
        "c7b64d1eaf154fc293f4e0adbc22738ffe7467e178c8dcfff5d316b954db6d08",
        317,
        7944,
        30019,
    ],
    "drive-late-hold.npz": [
        6625489,
        "6e0e239d79da538196d2157e556a7191164f735633b428dbff60eb4cfe7ebd70",
        492,
        12406,
        47229,
    ],
    "pulse-late-hold.npz": [
        6646163,
        "7d29b070f4f2538b9fdc1c0832783401ca7232b1ee04c3ce0577360a2804aca8",
        492,
        12511,
        47602,
    ],
    "drive-late-linear.npz": [
        6721477,
        "89ccd4260d434ac9c65f3a2b9ec34c5eda847718b45432ebe53bcf4693e2d0e6",
        492,
        12513,
        48062,
    ],
    "film-dev-hold.npz": [
        4010787,
        "07ab9a113a6dcd8214363a3f2e6ea38a3920581329e85e426b94c69711a1e39e",
        317,
        8028,
        28586,
    ],
}
ASSETS = {k: v[:2] for k, v in TABLE.items()}


def schema(n, m, t):
    return dict(
        game=("<i4", (n,)),
        pos=("<i8", (n + 1,)),
        obs=("<f4", (m, 41)),
        ctrl=("<f4", (m, 8)),
        events=("i1", (m, 2)),
        stats=("<f8", (n, 7)),
        y=("<f8", (n, 10)),
        ticks=("<i8", (n + 1,)),
        data=("<f4", (t, 33)),
    )


def sources(split):
    if split == "dev":
        return approach.data()
    if split == "late":
        return more_starts()
    raise ValueError("Use dev or late")


def check(d, source):
    n = len(d["game"])
    if not np.array_equal(d["game"], source["game"]):
        raise ValueError("Different starts")
    pos = d["pos"]
    ticks = d["ticks"]
    events = d["events"]
    raw = d["data"]
    if (
        pos[0]
        or ticks[0]
        or pos[-1] != len(d["obs"])
        or ticks[-1] != len(raw)
        or np.any((np.diff(pos) < 1) | (np.diff(pos) > 33))
        or np.any(np.diff(ticks) < d["stats"][:, 1])
        or not np.array_equal(np.rint(np.diff(pos) * 10 / 3), d["stats"][:, 1])
        or not (raw[:, 17] == 1).all()
        or not np.isin(raw[:, 16], (0.0, 1.0, -1.0)).all()
        or not np.isin(events, (0, 1)).all()
    ):
        raise ValueError("Inconsistent clocks or events")
    for i in range(n):
        j = slice(pos[i], pos[i + 1])
        at = np.arange(pos[i + 1] - pos[i])
        arms = np.flatnonzero(events[j, 0])
        if (arms[0] if len(arms) else -1) != d["stats"][i, 0]:
            raise ValueError("Swing does not match the event log")
        if not np.array_equal(d["ctrl"][j, :5], source["moves"][i, at.clip(max=25)]):
            raise ValueError("Different skating controls")
        p = raw[ticks[i] : ticks[i + 1]]
        last = np.rint((at + 1) * 10 / 3).astype(int) - 1
        if not np.allclose(p[last[:-1], 1], d["obs"][j][1:, 18], rtol=0, atol=0.0001):
            raise ValueError("Puck does not match the recording")
    return d


def load(player="drive", split="dev", mode="hold", folder=DEFAULT, fetch=False):
    name = f"{player}-{split}-{mode}.npz"
    if name not in TABLE:
        raise ValueError("No such published flight recording")
    verified(folder, name, fetch, assets=ASSETS, base=BASE)
    _, h, n, m, t = TABLE[name]
    return check(_read(Path(folder) / name, h, schema(n, m, t)), sources(split))


def actor(name):
    from phl_brains.ctu import cli
    from examples.pulse.player import Pulse
    from examples.release.skater import Skater
    from examples.drive import check as drive

    if name == "drive":
        return drive.practice()
    body = cli.entry(str(Path(approach.ROOT).parent / "cradle.brain.json"))
    if name == "pulse":
        return Pulse(body, "quick")
    if name == "film":
        return Skater(body, "film")
    raise ValueError("Unknown player")


def compare(a, b):
    if not np.array_equal(a["game"], b["game"]):
        raise ValueError("Different starts")
    v = flags(a)
    w = flags(b)
    print("Change from first to second")
    print(*COLUMNS)
    print("Gained", *(w & ~v).sum(0))
    print("Lost", *(~w & v).sum(0))
    print("Per game, starts and hard goals then quick hard goals before and after")
    games = [a["game"] == g for g in np.unique(a["game"])]
    for game in np.unique(a["game"]):
        j = a["game"] == game
        print(f"G{game:03d}", sum(j), *[q[j, k].sum() for k in (3, 5) for q in (v, w)])

    sample = np.random.default_rng(156).integers(0, len(games), (10000, len(games)))
    change = np.stack([(w[mask].astype(int) - v[mask]).sum(0) for mask in games])
    counts = np.array([mask.sum() for mask in games])
    point = 100 * change.sum(0) / counts.sum()
    means = 100 * change[sample].sum(1) / counts[sample].sum(1)[:, None]
    ci = np.quantile(means, [0.025, 0.975], axis=0)
    for j in (0, 3, 5):
        print(
            COLUMNS[j],
            "change in percentage points and paired 95% interval",
            np.round([point[j], *ci[:, j]], 2),
        )


def main():
    from .local import play, MODES

    p = ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=DEFAULT)
    p.add_argument("--fetch", action="store_true", help="Get missing numeric recordings. No game needed.")
    p.add_argument("--split", choices=("dev", "late"), default="dev")
    p.add_argument("--mode", choices=MODES, default="hold")
    p.add_argument("--players", nargs="+", choices=("film", "pulse", "drive"))
    p.add_argument(
        "--play", type=Path, help="Run each player in your local CTU. Use an unused output directory."
    )
    args = p.parse_args()
    names = args.players or (["pulse", "drive"] if args.mode == "hold" else ["drive"])
    if len(set(names)) != len(names):
        p.error("Use each player once")
    if args.play:
        if args.play.exists():
            p.error("Choose a new directory")
        d = sources(args.split)
    last = None
    for name in names:
        print(name, args.split, args.mode)
        if args.play:
            row = check(play(d, actor(name), args.play / name, args.mode), d)
        else:
            row = load(name, args.split, args.mode, args.dir, args.fetch)
        flags(row, True)
        if last is not None:
            compare(last, row)
        last = row


if __name__ == "__main__":
    main()
