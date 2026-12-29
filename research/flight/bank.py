"""Load or replay fixed swing choices. Only current observations are model inputs."""

from argparse import ArgumentParser
from pathlib import Path
import numpy as np
from examples import strikes
from examples.drive.duels import verified
from examples.release import _read, load, moving

BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-swing-banks-v1/"
DEFAULT = Path("local/swing-banks")
ASSETS = {
    "fixed16-check.npz": (470929, "d0f84b529fa1aaabd0f000c49787ece41adb370ebd981fde31ca8ba0794d30d3"),
    "drive-finalists.npz": (812035, "a7a460e81948bf93a4b528b265dac0ac802322bb6a785b9b9323792c28a0b5e9"),
    "starts-drive.npz": (70245, "dc9a584298ba34fa2da56af166e2cd043116f30560f44c8e31d4f1c05def3d0e"),
    "drive-second-hold.npz": (6361127, "e6650a19c34168faf95c1f2e86d3dbe308d391646ef0d51bf3bda990cd30d6e6"),
    "drive-second-linear.npz": (6313345, "db8d5564eff0441807ae5ea5fc7bc7edfe12ac7773e3d187333b0b3307e5c13b"),
    "fixed22-train156.npz": (282826, "dbaa6e3c385fa4a093642d4173783d26efe3cbe340d4b28bf42dd45943692c95"),
    "resets22.npz": (349740, "c1f81cf69e750a00e78348a9f93d527b79ab63d0f4b3b9a96ae61d6dd161f3f2"),
    "resets16.npz": (843688, "34b289d554742ead41bf2c43cc7e000b6054abc0339c0731c27952a399af3393"),
    "fixed24-check.npz": (222463, "fe64ebca5a5a0fd5eb921e3541b0db480bb9f400cb155e84b357e3cdfbb19df3"),
    "fixed22-check.npz": (869649, "8a0c1d6ffa49cf32ceb940ff0ed80e6bd43aebec20de40bd2e05c0984114f2ab"),
}
RELEASE = ("touch", "shot", "on", "placed", "corner", "speed", "delta_v", "tick", "x", "height", "peak_blade")


def read(folder, file, signature, fetch=False):
    verified(folder, file, fetch, assets=ASSETS, base=BASE)
    return _read(Path(folder) / file, ASSETS[file][1], signature)


def source(n):
    if n == 16:
        return strikes.load()
    if n == 22:
        return moving.data()
    if n == 24:
        return load()
    raise ValueError("Pick 16, 22 or 24 choices")


def resets(d, n, folder=DEFAULT, fetch=False):
    if n == 24:
        return dict(pose=d["pose"], feet=np.repeat(d["obs"][:, None, 152:157], 13, axis=1))
    if n == 22:
        return read(
            folder, "resets22.npz", dict(pose=("<f4", (2524, 67)), feet=("<f4", (2524, 13, 5))), fetch
        )
    if n != 16:
        raise ValueError("Unknown table")
    r = read(
        folder,
        "resets16.npz",
        dict(
            pose=("<f4", (1584, 67)),
            pos=("<i4", (1585,)),
            control=("<f4", (17636, 8)),
            override=("<f4", (17636, 4, 4)),
        ),
        fetch,
    )
    if (
        r["pos"][0] != 0
        or r["pos"][-1] != len(r["control"])
        or not np.all(np.diff(r["pos"]) > d["groups"][:, 3])
    ):
        raise ValueError("Bad control offsets")
    return r


def rows(d, n, part):
    if n == 24:
        check = d["split"][:, 1] > 0
    elif n == 22:
        check = d["game"] >= 85
    elif n == 16:
        check = d["groups"][:, 5] > 0
    else:
        raise ValueError("Unknown table")
    if part == "check":
        return np.flatnonzero(check)
    all_train = np.flatnonzero(~check)
    if part == "train":
        return all_train
    if n != 22 or part not in ("train156", "rest"):
        raise ValueError("Unknown split")
    rng = np.random.default_rng(80773)
    first = np.sort(
        np.concatenate(
            [
                rng.choice(np.flatnonzero((d["game"] == g) & (d["source"] == j)), 3, replace=False)
                for g in range(59, 85)
                for j in (1, 2)
            ]
        )
    )
    return first if part == "train156" else np.setdiff1d(all_train, first)


def signature(m, n):
    def cell(size=0, kind="<f4"):
        return (kind, (m, n, size) if size else (m, n))

    return dict(
        row=("<i4", (m,)),
        release=cell(11),
        goal=cell(3, "i1"),
        line=cell(4),
        ticks=cell(kind="<i4"),
        peak=cell(kind="<i4"),
        extra=cell(kind="<i4"),
        censored=cell(kind="i1"),
        launch=cell(6),
        obstructed=cell(kind="i1"),
        impulse=cell(),
        drift=cell(4),
        stable=cell(kind="i1"),
        early=cell(13),
    )


def validate(a, indices, n):
    spec = signature(len(indices), n)
    if list(a) != list(spec) or not np.array_equal(a["row"], indices):
        raise ValueError("Wrong table or source row order")
    for k, (dtype, shape) in spec.items():
        v = a[k]
        if v.dtype != np.dtype(dtype) or v.shape != shape or not np.isfinite(v).all():
            raise ValueError("Invalid values in " + k)
        if dtype == "i1" and not np.isin(v, [0, 1]).all():
            raise ValueError("Invalid flags in " + k)
    if np.any(a["goal"][:, :, 0] & a["censored"]) or (np.diff(a["goal"], axis=-1) > 0).any():
        raise ValueError("Bad goal flags")
    if not np.array_equal(a["stable"], (a["drift"] < [0.02, 0.55, 0.005, 0.11]).all(-1)):
        raise ValueError("Bad reset mask")
    if np.any(a["ticks"] <= 0) or np.any(a["release"][:, :, 7] > a["ticks"]):
        raise ValueError("Bad timing")
    return a


def outcomes(n=22, part="check", folder=DEFAULT, *, fetch=False):
    """Return the observation bank and measured outcomes. Index the former with a['row']."""
    d = source(n)
    indices = rows(d, n, part)
    file = f"fixed{n}-{part}.npz"
    if file not in ASSETS:
        raise ValueError(f"Missing published measurements for {file}")
    a = read(folder, file, signature(len(indices), n), fetch)
    return d, validate(a, indices, n)


def selection(a, pick):
    """One option per original start in this slice. Return raw counts and a paired-comparison mask."""
    pick = np.asarray(pick)
    if (
        pick.shape != a["row"].shape
        or pick.dtype.kind not in "iu"
        or np.any((pick < 0) | (pick >= a["goal"].shape[1]))
    ):
        raise ValueError("Give one integer option per row")
    j = (np.arange(len(pick)), pick)
    r = a["release"][j]
    ok = a["stable"][j].astype(bool) & ~a["censored"][j].astype(bool)
    goal = a["goal"][j][:, 0] > 0
    hard = goal & (r[:, 1] > 0) & (r[:, 5] >= 32)
    return dict(
        complete=ok,
        goal=goal,
        placed=a["goal"][j][:, 1] > 0,
        hard=hard,
        quick=hard & (r[:, 7] <= 18),
        power=hard & (r[:, 5] >= 36),
    )


def drive(o, arms, spin):
    """Apply the frozen Drive ranker only. The caller provides the candidate paths."""
    from examples.drive import choose, check
    from examples.pulse import release

    actor = check.practice()
    choices = []
    for j in range(0, len(o), 24):
        x, u, w = [q[j : j + 24] for q in (o, arms, spin)]
        pred = moving.predict(release.inputs(x, u, w), actor.base.nets)
        prior = choose.refine(pred, x, u)
        y = choose.predict(actor.strike, choose.features(x, u, w))
        choices.append(np.argmax(choose.value(y) + 0.81 * prior, axis=1))
    return np.concatenate(choices)


def describe(n, d, a):
    original = d["events"] if n == 16 else d["outcomes"]
    drift = a["early"][:, :, 2] != original[a["row"], :, 2]
    print(f"{len(a['row'])} starts x {n} options")
    print("All goals / placed / high corner", *a["goal"].sum((0, 1)))
    print(
        "Unstable / censored / old label changed",
        int((a["stable"] == 0).sum()),
        int(a["censored"].sum()),
        int(drift.sum()),
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--choices", type=int, choices=(16, 22, 24), default=22)
    p.add_argument("--split", choices=("check", "train", "train156", "rest"), default="check")
    p.add_argument("--folder", type=Path, default=DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--play", type=Path, help="Repeat all options in CTU and save to a fresh path")
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.play is None:
        if args.offset != 0 or args.limit is not None:
            p.error("--offset and --limit need --play")
        d, a = outcomes(args.choices, args.split, args.folder, fetch=args.fetch)
    else:
        from .collect import replay

        d, a = replay(
            args.choices,
            args.split,
            args.play,
            args.folder,
            fetch=args.fetch,
            offset=args.offset,
            limit=args.limit,
        )
    describe(args.choices, d, a)
    if args.choices == 22:
        ix = a["row"]
        chosen = drive(d["obs"][ix], d["arms"][ix], d["spin"][ix])
        result = selection(a, chosen)
        print("Drive, all selections", {k: int(v.sum()) for k, v in result.items()})


if __name__ == "__main__":
    main()
