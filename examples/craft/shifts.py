"""Eight true 1v1 development shifts per experiment. Decode and audit without Puck."""

from argparse import ArgumentParser
from hashlib import sha256
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from phl_brains.ctu import report, series

DEFAULT = Path("local/entries")
BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-entries-v1"
# ZIP bytes and hash, JSON bytes and hash, total CTU ticks.
PACKS = {
    "short-base": (
        16751086,
        "b96ed885fac707934cd4503e144531f06f937fccb417e1cc10858025ea2b8c0d",
        80161,
        "886c52f7942f03d292ea00d2e3edd8c78eafe1ea1b8851a7e80d4f4070559fed",
        24000,
    ),
    "short-touch": (
        16684679,
        "6843795cfad8d59a7230bfe72f436bc2a1b9f2e8a202d72f312dd9942920c126",
        86848,
        "7b0fdd0e570465f5ccd8c10b2147bc354cbd258f08628437e624af3ec5fbe138",
        24000,
    ),
    "none-touch": (
        16350722,
        "4cdac2dc80c61ffe8f38a46092c6f40f4d0facce431b45b990393efd2a79353a",
        85417,
        "0e34a30ad081c66e048681437c1944da5ff2b44b5fe1a281a180c0518e61a9ea",
        23573,
    ),
    "inside-touch": (
        16695020,
        "0e9949230f2d66f3052d656531ccfc352d59fbd8452c1df526caa54224c01110",
        88117,
        "634c44f1e231461aa12ba2187ae600f6f4b696168e05b3fb4520387665d79869",
        24000,
    ),
}


def verified(folder, name, ext, fetch):
    if name not in PACKS or ext not in (".zip", ".json"):
        raise ValueError("Unknown entry recording")
    n, h = PACKS[name][0:2] if ext == ".zip" else PACKS[name][2:4]
    path = Path(folder) / (name + ext)
    local = path.exists()
    if local:
        with path.open("rb") as f:
            body = f.read(n + 1)
    elif fetch:
        with urlopen(BASE + "/" + path.name, timeout=90) as f:
            body = f.read(n + 1)
    else:
        raise FileNotFoundError(f"Download {path.name} or pass --fetch")
    if len(body) != n or sha256(body).hexdigest() != h:
        raise ValueError(f"Size or SHA-256 differs for {path.name}")
    if not local:
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")      # a stop never leaves half a file under the right name
        part.write_bytes(body)
        part.replace(path)
    return body


def outcomes(name, folder=DEFAULT, *, fetch=False):
    doc = json.loads(verified(folder, name, ".json", fetch))
    legs = doc["legs"]
    if len(legs) != 8 or name != doc["pack"] or doc["opponent"] != "Gather":
        raise ValueError("Unexpected series")
    spec = dict(
        starts=[[f"D{i + 1:02d}", leg["pose"]] for i, leg in enumerate(legs[::2])],
        game="B1692",
        ctu="0.6a-b1127",
        mode="1v1-g",
        solo=False,
        frames=900,
        roles=[[1, 0, 0, 0, 3] * 2 for _ in range(4)],
        brains=[p["brain"] for p in legs[0]["players"]],
    )
    summary = report.summarize(spec, legs)
    if sum(leg["physics"]["ticks"] for leg in legs) != PACKS[name][4]:
        raise ValueError("Unexpected number of ticks")
    return dict(spec=spec, summary=summary, legs=legs)


def readings(name, folder=DEFAULT, *, fetch=False, audit=False):
    """Yield 1-based leg, outcome with pairing information, and the seven arrays from examples.rink."""
    import numpy as np

    legs = outcomes(name, folder, fetch=fetch)["legs"]
    with ZipFile(io.BytesIO(verified(folder, name, ".zip", fetch))) as packet:
        if packet.namelist() != [f"leg-{j:02d}.npz" for j in range(1, 9)]:
            raise ValueError("Missing or extra shift")
        for j, leg in enumerate(legs, 1):
            raw = io.BytesIO(packet.read(f"leg-{j:02d}.npz"))
            if audit:
                series.audit_tape(raw, leg)
                raw.seek(0)
            with np.load(raw, allow_pickle=False) as f:
                tape = dict(f)
            sides = [name, "Gather"][:: 1 if j % 2 else -1]
            detail = dict(
                pack=name,
                leg=j,
                check=0,
                candidate="red" if j % 2 else "blue",
                red=sides[0],
                blue=sides[1],
                red_sha256=leg["players"][0]["brain"],
                blue_sha256=leg["players"][1]["brain"],
                initial_sha256=leg["initial"],
                house_seed=43,
            )
            yield j, {**leg, **detail}, tape


def film(name, folder=DEFAULT):
    """Rebuild the offline match viewer from the physical positions."""
    import numpy as np
    from phl_brains.ctu.geometry import blade
    from progress.build import film as draw

    movies = []
    for _, _, t in readings(name, folder, audit=True):
        b = t["b"]
        people = np.concatenate((b[..., [4, 6]], blade(b)[0][..., [0, 2]]), axis=-1)
        rows = np.column_stack((t["f"][:, 4:7], people.reshape(len(b), -1)))
        movies.append(np.rint(rows * 100).astype(int).tolist())
    label = "Short + Base" if name == "short-base" else name.split("-")[0].capitalize() + " + Touch"
    replay = draw(
        outcomes(name, folder),
        movies,
        dict(candidate=label.replace(" + ", " and "), opponent="Gather", id=name),
    )
    back = f"../index.html?run={name}".encode()
    link = b"https://github.com/Dalfan4Puck/PHL-Brains/tree/main/research/entries"
    return replay.replace(back, link).replace(b"All benchmarks", b"Approach study")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=[*PACKS, "all"])
    parser.add_argument("--dir", type=Path, default=DEFAULT)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--film", action="store_true", help="Save an offline replay under --dir.")
    args = parser.parse_args()
    for name in PACKS if args.name == "all" else (args.name,):
        total = 0
        for _, _, tape in readings(name, args.dir, fetch=args.fetch, audit=args.audit):
            total += len(tape["ticks"])
        if args.film:
            data = film(name, args.dir)
            with (args.dir / (name + ".html")).open("xb") as out:
                out.write(data)
        print(f"{name} · 8 shifts · {total:,} ticks", flush=True)


if __name__ == "__main__":
    main()
