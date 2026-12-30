"""A measured wrist and a short-horizon catch predictor for offline CTU."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

WEIGHTS = {
    "nerve1.npz": (553289, "9ad19132ae8a0e31925b22d50b6c665cb548611636ee5da5d9ecea4c718be40e"),
    "value1.npz": (331964, "d4fad848b1a6ce9e8e493d4669f84c31e41045d7a067dfe1a8768f4b92656bf9"),
}
NIGHT4 = "b37cef5e3fb6b27bdd0d262133aacdb22e42e0d62158f27c0bf068fc06e58982"


def weights(path, name, refit=False):
    """Read numeric arrays. Loader accepts the published pair or an explicit local refit."""
    path = Path(path)
    size, key = WEIGHTS[name]
    if path.stat().st_size > 2_000_000:
        raise ValueError("Expected a small set of wrist weights")
    raw = path.read_bytes()
    if not refit and (len(raw) != size or sha256(raw).hexdigest() != key):
        raise ValueError("Get " + name + " from the sight-1 release")
    with np.load(BytesIO(raw), allow_pickle=False) as source:
        q = dict(source)
    if name == "nerve1.npz":
        expected = {"mean": (90,), "sigma": (90,), "scale": (4, 3)}
        dims = (90, 144, 144, 96, 12)
        for i in range(3):
            for k, cols in enumerate(dims[:-1]):
                expected[f"{i}_{2 * k}.weight"] = (dims[k + 1], cols)
                expected[f"{i}_{2 * k}.bias"] = (dims[k + 1],)
    else:
        expected = {"mean": (126,), "std": (126,)}
        dims = (126, 128, 128, 80, 14)
        for i, cols in enumerate(dims[:-1]):
            expected[f"w{i}"] = (2, dims[i + 1], cols)
            expected[f"b{i}"] = (2, dims[i + 1])
    if set(q) != set(expected):
        raise ValueError("Unexpected tensors")
    for k, v in q.items():
        if (
            v.shape != expected[k]
            or v.dtype.kind != "f"
            or not np.isfinite(v).all()
            or np.any(abs(v) > 1e5)
        ):
            raise ValueError("Bad tensor " + k)
        if k in ("sigma", "std", "scale") and np.any(v < 1e-5):
            raise ValueError("Bad scale " + k)
    return q
