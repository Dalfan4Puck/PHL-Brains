"""A measured wrist and a short-horizon catch predictor for offline CTU."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

WEIGHTS = {
    "pace1.npz": (837272, "533069e3370177567061d1d3d30d3eb5b0689963276d7e6b9fa87d450c2ddb32"),
    "touch2.npz": (117357, "59b98a5e6afe3be506549edd6591de891a925ca6d6d1dfcd4d4a64002b1f0d66"),
    "lane1.npz": (4806, "96d59eeb6c55d6d8ee1fa495d347464d4ffe774694e2e0ff795247dfaf4b247a"),
    "wall-1.npz": (240528, "2eaf0d9411f1a656a712ba40adaa116e19300bd58cb16064f9669406c778c1c7"),
    "turn-sync.npz": (425124, "a728240c3bf85c4887e2b2e9ac341f360b87acdc8f1e6b13f5820a56ede76642"),
    "nerve1.npz": (553289, "9ad19132ae8a0e31925b22d50b6c665cb548611636ee5da5d9ecea4c718be40e"),
    "value1.npz": (331964, "d4fad848b1a6ce9e8e493d4669f84c31e41045d7a067dfe1a8768f4b92656bf9"),
}
NIGHT4 = "b37cef5e3fb6b27bdd0d262133aacdb22e42e0d62158f27c0bf068fc06e58982"


def weights(path, name, refit=False):
    """Read numeric arrays. Loader accepts the published weights or an explicit local refit."""
    path = Path(path)
    size, key = WEIGHTS[name]
    if path.stat().st_size > 2_000_000:
        raise ValueError("Expected a small set of weights")
    raw = path.read_bytes()
    if not refit and (len(raw) != size or sha256(raw).hexdigest() != key):
        release = "turn-sync" if name in ("turn-sync.npz", "wall-1.npz", "lane1.npz") else "sight-1"
        if name == "touch2.npz":
            release = "contact-2"
        if name == "pace1.npz":
            release = "carry-1"
        raise ValueError(f"Get {name} from the {release} release")
    with np.load(BytesIO(raw), allow_pickle=False) as source:
        q = dict(source)
    if name == "touch2.npz":
        expected = {"mu": (29,), "scale": (29,)}
        dims = (8 * 29, 96, 64, 32, 6)
        for i, cols in enumerate(dims[:-1]):
            expected[f"w{i}"] = (cols, dims[i + 1])
            expected[f"b{i}"] = (dims[i + 1],)
    elif name == "pace1.npz":
        expected = {"mu": (75,), "sd": (75,), "scale": (28,)}
        dims = (75, 160, 144, 128, 15 * 30)
        for i, cols in enumerate(dims[:-1]):
            expected[f"w{i}"] = (2, cols, dims[i + 1])
            expected[f"b{i}"] = (2, dims[i + 1])
    elif name == "nerve1.npz":
        expected = {"mean": (90,), "sigma": (90,), "scale": (4, 3)}
        dims = (90, 144, 144, 96, 12)
        for i in range(3):
            for k, cols in enumerate(dims[:-1]):
                expected[f"{i}_{2 * k}.weight"] = (dims[k + 1], cols)
                expected[f"{i}_{2 * k}.bias"] = (dims[k + 1],)
    elif name == "lane1.npz":
        expected = {"mu": (9,), "sd": (9,)}
        dims = (9, 24, 20, 4)
        for i, cols in enumerate(dims[:-1]):
            expected[f"{2 * i}.weight"] = (dims[i + 1], cols)
            expected[f"{2 * i}.bias"] = (dims[i + 1],)
    elif name == "wall-1.npz":
        expected = {"mean": (62,), "scale": (62,)}
        dims = (62, 88, 72, 48, 11)
        for i, cols in enumerate(dims[:-1]):
            expected[f"w{i}"] = (4, dims[i + 1], cols)
            expected[f"b{i}"] = (4, dims[i + 1])
    elif name == "turn-sync.npz":
        expected = {"u": (93,), "s": (93,)}
        dims = (93, 112, 96, 64, 13)
        for i, cols in enumerate(dims[:-1]):
            expected[f"w{i}"] = (4, dims[i + 1], cols)
            expected[f"b{i}"] = (4, dims[i + 1])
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
        if k in ("sigma", "std", "scale", "s", "sd") and np.any(v < 1e-5):
            raise ValueError("Bad scale " + k)
    return q
