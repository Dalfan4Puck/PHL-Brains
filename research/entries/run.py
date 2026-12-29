"""Check a 1.5 s solo approach on six paired controllers. Optional local CTU rerun."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import io
import math
import numpy as np

from phl_brains import CONTROLS, FIELDS
from phl_brains.ctu import cli, score, skater
from phl_brains.ctu.protocol import timing
from examples.craft import pairs, shifts, wrist
from examples.craft.forward import carrying

NAMES = ("None", "Inside", "Inside+Reach", "Inside+Touch", "None+Touch", "None+Reach")
DIGEST = "a53b1965739580660765a6dbceac7b2965c1ff71edfcd8d148dccbf7706561e3"
SIZE = 8358343
ROLES = np.array([1] + [0] * 9)


def load(folder, fetch=False):
    path = Path(folder) / "inside-turns.npz"
    new = not path.exists()
    if not new:
        with path.open("rb") as r:
            body = r.read(SIZE + 1)
    elif fetch:
        with urlopen(shifts.BASE + "/" + path.name, timeout=90) as r:
            body = r.read(SIZE + 1)
    else:
        raise FileNotFoundError("Download inside-turns.npz or use --fetch")
    if len(body) != SIZE or sha256(body).hexdigest() != DIGEST:
        raise ValueError("Unexpected turn data")
    with np.load(io.BytesIO(body), allow_pickle=False) as f:
        data = dict(f)
    validate(data)
    if new:
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as r:
            r.write(body)
    return data


def validate(data):
    n = len(data["game"])
    shapes = dict(
        game=((n,), "i1"),
        obs=((n, 6, 46, 41), "<f4"),
        move=((n, 6, 45, 8), "<f4"),
        custody=((n, 6, 150), "?"),
    )
    if set(data) != set(shapes) or not 0 < n <= 243:
        raise ValueError("Unexpected keys or length")
    for k, (s, t) in shapes.items():
        v = data[k]
        if v.shape != s or v.dtype != np.dtype(t) or not np.isfinite(v).all():
            raise ValueError("Invalid " + k)
    if (np.abs(np.diff(data["move"][..., 5:8], axis=2)) > [1.001, 11.501, 17.001]).any():
        raise ValueError("Wrist exceeded the carry limits")


def tables(data):
    validate(data)
    z = data["obs"]
    h = data["custody"]
    ok = np.ptp(z[:, :, 0], axis=1).max(-1) < 0.0001
    phi = np.degrees(np.abs(np.arctan2(z[..., 30], z[..., 31])))
    stick = (z[:, 0, 0, 10] * z[:, 0, 0, 30]) > 0
    end = h[:, :, -15:].mean(-1)
    visible = phi[:, :, -1] <= 30
    for title, case in [("Stick", stick), ("Other", ~stick), ("All", ok)]:
        select = ok & case
        if title != "All":
            select &= phi[:, 0, 0] >= 25
        if not select.any():
            continue
        for j, name in enumerate(NAMES):
            subset = select, j
            yield dict(
                group=title,
                n=int(select.sum()),
                name=name,
                angle=float(phi[select, j, -1].mean()),
                control=h[subset].mean(),
                end=end[subset].mean(),
                ready=(end[subset] * visible[subset]).mean(),
                last=int((h[select, j, -1] & visible[subset]).sum()),
                inside=(z[select, j, -1, 32] < 22).mean(),
            )


def one(ice, d, i, feet, hand):
    b = np.zeros((10, 48), "f")
    b[0] = d["players"][i, -1, 0]
    f = np.zeros(12, "f")
    f[4:10] = d["puck"][i]
    p = ice.begin(f, b, np.array([0, 0, 0, 1, 0, 0, 0], "f"))
    last = p.hold()[0, 5:8].copy()
    previous = d["pre"][i]
    state = (math.atan2(*previous),) + (0.0,) * 7
    w = None
    frames = [p]
    raw = []
    log = []
    controls = []
    for k in range(46):
        v = np.zeros((10, 12), "f")
        v[0, 5:8] = last
        x = skater.view(p.b, p.b, p.f[4:10], ROLES, 0, v[0], k + 30, 900)
        log.append([x[j] for j in FIELDS[:41]])
        if k == 45:
            break
        r = feet.step(x, state)

        state = r.memory
        v[0, :8] = [r.controls[j] for j in CONTROLS]
        if hand is not None and carrying(x):
            if w is None:
                w = wrist.start(previous, last)
            request, w = hand.step(x, v[0, :5].copy(), w)
            v[0, 5:8] = request
        else:
            w = None
        bounds = np.array([1.0, 11.5, 17.0])
        v[0, 5:8] = last + np.clip(v[0, 5:8] - last, -bounds, bounds)
        controls.append(v[0, :8].copy())
        previous = x["attack_right"], x["attack_ahead"]
        last = v[0, 5:8].copy()
        n = timing(k)
        p, t = ice.interval(n, v, {0: np.tile(last, (n, 1))})
        frames.append(p)
        raw.append(t)
        if p.f[11]:
            raise ValueError("stoppage")
    tape = np.vstack(raw)
    bod, h = score.samples(frames, tape)
    own = score.custody(tape[:, 4:10], bod, h) == 0
    return np.asarray(log, "f"), np.asarray(controls, "f"), own


def play(folder, coaches, count):
    from phl_brains.ctu import install, series
    from examples.craft.practice import TrainingIce

    if not 0 < count <= 243:
        raise ValueError("Choose 1 to 243 starts")
    if folder.resolve().is_relative_to(series.ROOT) or folder.resolve().is_relative_to(install.CACHE):
        raise ValueError("Choose a separate practice folder")
    cli.numerics()
    version = series.cached_version("B1692")
    runtime, _ = install.installed(version)
    d = pairs.data()
    a, b = [cli.entry(str(c)) for c in coaches]
    hands = [
        None,
        None,
        wrist.Wrist("reach"),
        wrist.Wrist("touch"),
        wrist.Wrist("touch"),
        wrist.Wrist("reach"),
    ]
    rows = []
    folder.mkdir(exist_ok=False, parents=True)
    with TrainingIce(runtime, version.ctu, folder / "practice") as ice:
        for i in range(count):
            group = [one(ice, d, i, b if j in (1, 2, 3) else a, hand) for j, hand in enumerate(hands)]
            rows.append(group)
            if i % 40 == 0:
                print("Start", i + 1, flush=True)
    data = {
        key: np.array([[r[k] for r in g] for g in rows]) for k, key in enumerate(("obs", "move", "custody"))
    }
    data["game"] = d["game"][:count]
    validate(data)
    np.savez_compressed(folder / "local.npz", **data)
    return data


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=shifts.DEFAULT)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--play", type=Path, help="New folder for a fresh practice run")
    p.add_argument("--feet", nargs=2, metavar=("NONE", "INSIDE"))
    p.add_argument("--count", type=int, default=243)
    args = p.parse_args()
    if bool(args.play) != bool(args.feet):
        p.error("--play and --feet go together")
    data = play(args.play, args.feet, args.count) if args.play else load(args.dir, args.fetch)
    print("Group · n · controller · degrees · control · end · end within 30° · last count · inside 22 m")
    for row in tables(data):
        print(
            "{group} {n:3} {name:14} {angle:5.1f} {control:6.1%} {end:6.1%} {ready:6.1%} {last:3} {inside:6.1%}".format(
                **row
            )
        )


if __name__ == "__main__":
    main()
