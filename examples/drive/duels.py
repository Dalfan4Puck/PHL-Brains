"""Replay all 12 shifts that produced the five swings. Only NumPy is needed."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import io
import json
import numpy as np

from phl_brains import FIELDS, CONTROLS
from phl_brains.ctu import cli, report, series, geometry
from examples import handoff
from examples.release.skater import CARRY, SHOT
from .player import Drive
from . import ROOT

DEFAULT = Path("local/drive-games")
BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-drive-games-v1/"
ASSETS = {
    "drive-duels.zip": (24590822, "a4f221945623c27ccca022d94b0677a9ae990da087604f40e0ff5bbd6c48240d"),
    "drive-duels.json": (130140, "92787baa6e3c7a4f641fdeb987f382d53c94f3c3e96e49b30cb3099d7b047bf4"),
    "drive-reads.npz": (3643312, "0cbc3bfd48dd2c633349d14f99dba456b1f307cbd33ac6a0192be468317ddbb3"),
}


def verified(folder, name, fetch=False, *, assets=ASSETS, base=BASE):
    n, h = assets[name]
    path = Path(folder) / name
    local = path.exists()
    if local:
        with path.open("rb") as f:
            body = f.read(n + 1)
    elif fetch:
        with urlopen(base + path.name, timeout=90) as f:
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


def outcomes(folder=DEFAULT, *, fetch=False):
    doc = json.loads(verified(folder, "drive-duels.json", fetch))
    legs = doc["legs"]
    if len(legs) != 12 or doc["candidate"] != "Drive" or doc["opponent"] != "Gather":
        raise ValueError("Unexpected series")
    spec = dict(
        starts=[[f"D{i + 1:02d}", leg["pose"]] for i, leg in enumerate(legs[::2])],
        game="B1692",
        ctu="0.6a-b1127",
        mode="1v1-g",
        solo=False,
        frames=900,
        roles=[[1, 0, 0, 0, 3] * 2 for _ in range(6)],
        brains=[p["brain"] for p in legs[0]["players"]],
    )
    summary = report.summarize(spec, legs)
    return dict(spec=spec, summary=summary, legs=legs)


def sensors(folder=DEFAULT, *, fetch=False):
    with np.load(io.BytesIO(verified(folder, "drive-reads.npz", fetch)), allow_pickle=False) as z:
        return dict(z)


def readings(folder=DEFAULT, *, fetch=False, audit=False):
    """Yield a 1-based shift, its outcome and the raw position and input arrays."""
    legs = outcomes(folder, fetch=fetch)["legs"]
    with ZipFile(io.BytesIO(verified(folder, "drive-duels.zip", fetch))) as packet:
        if packet.namelist() != [f"leg-{j:02d}.npz" for j in range(1, 13)]:
            raise ValueError("Missing or extra shift")
        for j, leg in enumerate(legs, 1):
            raw = io.BytesIO(packet.read(f"leg-{j:02d}.npz"))
            if audit:
                series.audit_tape(raw, leg)
                raw.seek(0)
            with np.load(raw, allow_pickle=False) as tape:
                yield j, leg, dict(tape)


def rerun(j, tape, d, model):
    """Check the original requests and the timing of all swings on the measured inputs."""
    a, b = d["offset"][j - 1 : j + 1]
    slot = 0 if j % 2 else 5
    target = tape["commands"][:, slot, :8]
    state = handoff.ZERO
    controls = []
    begins = []
    phase = []
    for obs in d["obs"][a:b]:
        r = model.step(dict(zip(FIELDS, obs.tolist(), strict=True)), state)
        state = r.memory
        controls.append([r.controls[key] for key in CONTROLS])
        begins.append(state[31] == 2)
        phase.append(2 if SHOT in r.fired else 1 if CARRY in r.fired else 0)
    if (
        not np.allclose(target, np.array(controls, "f"), rtol=0, atol=0.0002)
        or not np.array_equal(begins, d["begins"][a:b])
        or not np.array_equal(phase, d["phase"][a:b])
    ):
        raise ValueError(f"Different player decisions in shift {j}")
    return len(controls)


def clip(j, leg, tape, frame):
    """Measured at 100 Hz. Keep world coordinates and the recorded side of the rink."""
    slot = 0 if j % 2 else 5
    start = round(frame * 10 / 3)
    events = [
        e
        for e in leg["events"]
        if e["event"] == "shot" and e["actor"] == slot and 0 <= e["tick"] - start < 50
    ]
    if len(events) > 1:
        raise ValueError("Ambiguous release")
    shot = events[0] if events else None
    a = max(start - 239, 0)
    raw = tape["ticks"][a : max(start + 135, shot["end"] + 62 if shot else 0)]
    puck = raw[:, 4:10]
    b = raw[:, 19:619].reshape(-1, 10, 60)[:, [slot, 5 - slot, 9 - slot], :48]
    # A line through the measured shaft. Stop at the upper grip for
    # skaters and at the near grip on the shorter goalie marker.
    origin = b[..., 22:25] + geometry.rot(b[..., 25:29], [0, 0, -1.18])
    origin[:, 2] = b[:, 2, 22:25]
    blade, _ = geometry.blade(b)
    _, heading = geometry.body_axes(b)
    positions = np.concatenate((b[..., 4:7], heading, origin, blade), axis=-1)
    q = np.column_stack((puck, positions.reshape(len(puck), -1)))
    track = np.rint(q.astype(float) * 1000).astype(int)
    return dict(
        shift=j,
        start=leg["start"],
        first=a,
        swing=start,
        shot=shot,
        hand=int(b[0, 0, 1]),
        track=track.tolist(),
    )


def films(folder=DEFAULT):
    from progress.build import film
    from phl_brains.ctu import tracking

    movies = []
    clips = []
    d = sensors(folder)
    for j, leg, t in readings(folder, audit=True):
        b = t["b"]
        people = np.concatenate((b[..., [4, 6]], geometry.blade(b)[0][..., [0, 2]]), axis=-1)
        rows = np.column_stack((t["f"][:, 4:7], people.reshape(len(b), -1)))
        movies.append(np.rint(rows * 100).astype(int).tolist())
        a, c = d["offset"][j - 1 : j + 1]
        for frame in np.flatnonzero(d["begins"][a:c]):
            clips.append(clip(j, leg, t, int(frame)))
    movie = film(outcomes(folder), movies, dict(candidate="Drive", opponent="Gather", id="drive-duels"))
    movie = movie.replace(b"../index.html?run=drive-duels", b"./").replace(b"All benchmarks", b"Drive shots")
    yield "games.html", movie
    packet = dict(clips=clips, half=tracking.HALF, net=tracking.NET, height=tracking.HEIGHT)
    payload = json.dumps(packet, separators=(",", ":"), sort_keys=True, allow_nan=False)
    yield "swings.js", ("window.DRIVE_GAMES=" + payload + ";\n").encode("ascii")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--dir", type=Path, default=DEFAULT)
    p.add_argument("--fetch", action="store_true", help="Download the three files when missing")
    p.add_argument("--check", action="store_true", help="Rerun the Drive decisions in each shift")
    p.add_argument("--film", action="store_true", help="Build the offline films in the data folder")
    args = p.parse_args()
    d = sensors(args.dir, fetch=args.fetch)
    model = Drive(cli.entry(ROOT / "inside.brain.json")) if args.check else None
    count = 0
    ticks = 0
    shots = []
    for j, leg, tape in readings(args.dir, fetch=args.fetch, audit=True):
        ticks += len(tape["ticks"])
        if model is not None:
            count += rerun(j, tape, d, model)
        shots.extend(e for e in leg["events"] if e["event"] == "shot" and e["actor"] == 5 * ((j - 1) % 2))
    print("Audited 12 shifts,", ticks, "physics ticks and", d["begins"].sum(), "swing starts")
    print(
        "Drive shots / targets / goals",
        len(shots),
        sum(e["onTarget"] for e in shots),
        sum(e["result"] == "goal" for e in shots),
    )
    if count:
        print("Matched", count, "skating and wrist requests")
    if args.film:
        for name, movie in films(args.dir):
            dest = args.dir / name
            if dest.exists():
                if dest.read_bytes() != movie:
                    raise FileExistsError(f"Choose a new path for {dest}")
            else:
                with dest.open("xb") as f:
                    f.write(movie)
            print(dest)


if __name__ == "__main__":
    main()
