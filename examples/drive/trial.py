"""Pick one of 22 measured swings from a moving pose. NumPy is enough to score a new ranking."""

from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import json
import numpy as np

from examples.pulse import members, release, signature, approach
from examples.release import moving
from . import choose, MODELS
from .features import features
from .check import practice


def local_weights(path, kind):
    """Read a local numeric fit with the published architecture."""
    _, width, out, widths = MODELS[kind]
    schema = {}
    for i, w in enumerate(widths):
        schema.update(signature((width, w, w, w, out), prefix=f"{i}."))
    if path.stat().st_size > 12 * 1024**2:
        raise ValueError("Large fit. Check your model and file format.")
    raw = path.read_bytes()
    with ZipFile(BytesIO(raw)) as z:
        if (
            sorted(z.namelist()) != sorted(k + ".npy" for k in schema)
            or sum(m.file_size for m in z.infolist()) > 12 * 1024**2
        ):
            raise ValueError("Wrong arrays in local fit")
    with np.load(BytesIO(raw), allow_pickle=False) as arrays:
        result = {}
        for key, (dtype, shape) in schema.items():
            a = arrays[key]
            if (
                a.dtype != np.dtype(dtype)
                or a.shape != shape
                or not np.isfinite(a).all()
                or (key.endswith(".sd") and (a <= 0).any())
            ):
                raise ValueError("Wrong local array " + key)
            result[key] = a
    return members(result), sha256(raw).hexdigest()


def replace(skater, *, draw=None, strike=None):
    """Install local fits on one new player in memory. Leave the checkout alone."""
    for kind, path in (("draw", draw), ("strike", strike)):
        if path is not None:
            nets, digest = local_weights(path, kind)
            if kind == "strike":
                skater.strike = nets
            else:
                skater.draw.actor.nets = nets
            skater.manifest[kind] = digest
    skater.digest = sha256(json.dumps(skater.manifest, sort_keys=True).encode()).hexdigest()
    return skater


def select(skater, obs, arms, spin):
    """An editable score per possible swing, computed before reading the outcomes."""
    power = moving.predict(release.inputs(obs, arms, spin), skater.base.nets)
    prior = choose.refine(power, obs, arms)
    forecast = choose.predict(skater.strike, features(obs, arms, spin))
    return choose.value(forecast) + 0.81 * prior


def indices(skater, obs, arms, spin):
    scores = []
    for i in range(0, len(obs), 48):
        batch = slice(i, i + 48)
        scores.append(select(skater, obs[batch], arms[batch], spin[batch]))
    values = np.concatenate(scores, axis=0)
    if values.shape != arms.shape[:2] or not np.isfinite(values).all():
        raise ValueError("Provide one finite value per candidate")
    return values.argmax(axis=1)


def fields(r):
    on = r[..., 2].astype(bool)
    placed = r[..., 3].astype(bool) & on
    hard = on & (r[..., 5] >= 32)
    quick = hard & (r[..., 7] > 0) & (r[..., 7] <= 18)
    return np.stack([on, placed, hard, placed & hard, quick], axis=-1)


def compare(skater):
    d = moving.data()
    keep = (d["game"] >= 85) & (d["game"] <= 89)
    obs, arms, spin = (d[k][keep] for k in ("obs", "arms", "spin"))
    chosen = indices(skater, obs, arms, spin)
    labels = fields(d["outcomes"][keep])
    got = labels[np.arange(len(chosen)), chosen]
    print("Measured swings · on / placed / hard / placed hard / quick hard")
    print("Uniform draw, expectation", *labels.mean(1).sum(0).round(1))
    print("Selected", *got.sum(0), "from", len(chosen), "starts")
    print("Possible for each measure", *labels.any(1).sum(0))
    for game in np.unique(d["game"][keep]):
        k = d["game"][keep] == game
        print(f"G{game:03d}", *got[k].sum(0), "from", sum(k))
    return chosen, got


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--strike", type=Path, help="Local output of train strike --fit")
    p.add_argument("--draw", type=Path, help="Local output of train draw --fit for --play")
    p.add_argument("--play", type=Path, help="Also run the full 317 moving approaches with local CTU")
    args = p.parse_args()
    if args.draw and not args.play:
        p.error("The ranking task starts at the swing. Use --play with --draw.")
    skater = replace(practice(), draw=args.draw, strike=args.strike)
    compare(skater)
    if args.play:
        result, info = approach.local(approach.data(), "quick", args.play, actor=skater)
        print("Moving approaches", approach.summary(result, info))


if __name__ == "__main__":
    main()
