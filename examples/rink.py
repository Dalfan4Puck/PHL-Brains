"""Access the public B1692 development tapes on any NumPy machine. No game required."""

import hashlib
import io
import json
from argparse import ArgumentParser
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile

BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-practice-v1"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT = Path("local/rink")
PACKS = {
    "team-1v1-g": (23761402, "e321a55bc7b8c32b34f63d309f9823801587ec5107747f603a5f4325ae6eb5b3", 34567),
    "gather-1v1": (22322615, "3d53dda1b6a0586c960d03688b01f9c6b7c403f81772573deab435adf0ec1c0b", 32320),
    "pickup-duel": (23883406, "b3112144778ad8ce2e10cd7da90890235d47ba42c66b0c5fdf172aeee7e9d240", 34814),
    "route-gather": (24299598, "97b76592318c6ea3303faf7f8e7b4eccdc46979c5d490e37e73ecb36538db343", 35087),
    "route-duel": (25031471, "00c730e6db987c386102c731abd73758f4f303035ff90721dd6bc93262a0022f", 36000),
    "bend-gather": (23870556, "c9fe3e1d895428809628af53476c4f65061254086ff600e5f4415d890bfee24e", 34430),
    "advance-gather": (23758416, "608fc928884f53ae9749fb9ee81ae4bf684a90c665909e3ace797068d75a40b9", 34283),
    "tempo-gather": (24711308, "11f243cda90f306ca4abfb4053354834746e71633e66445cc7fe478b18e98980", 36000),
    "patient-gather": (23109795, "dda11a3beab6f57b73972bdddb4542bcfa3139355dc3249ff17976643c05caf7", 33604),
}


# The first release keeps its original 1v1 selection for reproducible comparisons.
LINES_BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-lines-v1"
LINES = {
    "s5-dev": (54841403, "9969054063b1fc6af22973f2b53d9acfeb0443ffb741bc35c4714667592cf945", 34736),
    "team-2v2-g": (31155728, "da9d9480e3c851eb58f50af5b32c2af0a9257fb910864d74e52cc22fad0d41ee", 31543),
    "stride-2v2": (31146007, "c36579a0164b975cd0c7c0a1073052898f07d9a5bf21b52774f89263ad73d30e", 31543),
    "stride-dev": (54820544, "b33e34134d2e84dcc4a86c1b6a109d942c79f55f626a3c946d765680ccac562c", 34736),
    "lines-rush": (33902407, "08f17482f345280f1bd920714c34187a5fbe6394d9f9e170ec05974a4d5fba4f", 34217),
    "lines-full": (56845539, "49edba6186e34c02f807cb4fc50082a15064b3ab60cb97b7cc096248a54a0db6", 36000),
    "cradle-gather": (25003930, "c900134719cae3fdf20fb6e0bf2fec6e230d3e058759cc30a17f5aa2db67e87a", 36000),
    "cradle-full": (56828841, "4260eb08c820f593b0e49b8b83a9ecfe1cb9d29cc9d5754311dd3f31eced40a1", 36000),
    "cradle-lines": (33914926, "9890ac6d153fbdaacdc6fadab7098ae9601d7450db0fc12f044c8680f6791f29", 34217),
}


def spec(name):
    return LINES[name] if name in LINES else PACKS[name]


MATCHES = {
    "s5-dev": ("Edge", "Rush"),
    "team-2v2-g": ("Edge", "Rush"),
    "stride-2v2": ("Stride", "Rush"),
    "stride-dev": ("Stride", "Rush"),
    "lines-rush": ("Gather Lines", "Rush"),
    "lines-full": ("Gather Lines", "Rush"),
    "cradle-gather": ("Cradle", "Gather"),
    "cradle-lines": ("Cradle Lines", "Rush"),
    "cradle-full": ("Cradle Lines", "Rush"),
    "team-1v1-g": ("Edge", "Rush"),
    "gather-1v1": ("Gather", "Rush"),
    "pickup-duel": ("Gather", "Gather"),
    "route-gather": ("Route", "Gather"),
    "route-duel": ("Route", "Route"),
    "bend-gather": ("Bend", "Gather"),
    "advance-gather": ("Advance", "Gather"),
    "tempo-gather": ("Tempo", "Gather"),
    "patient-gather": ("Patient", "Gather"),
}


def metadata(name, j, leg):
    """Describe the split and the two policy slots without exposing any outcomes."""
    if name not in MATCHES or not 1 <= j <= 12 or leg["start"] != f"D{(j + 1) // 2:02d}":
        raise ValueError("Unexpected development pairing")
    red, blue = MATCHES[name] if j % 2 else MATCHES[name][::-1]
    return dict(
        pack=name,
        leg=j,
        start=leg["start"],
        check=int(leg["start"] in ("D05", "D06")),
        candidate="red" if j % 2 else "blue",
        red=red,
        blue=blue,
        red_sha256=leg["players"][0]["brain"],
        blue_sha256=leg["players"][1]["brain"],
        initial_sha256=leg["initial"],
        house_seed=43,
    )


def index(names=PACKS):
    """Regenerate the small cross-platform split manifest from the public summaries."""
    import csv

    output = io.StringIO(newline="")
    for name in names:
        doc = json.loads((ROOT / "progress" / "runs" / (name + ".json")).read_bytes())
        for j, leg in enumerate(doc["legs"], 1):
            d = metadata(name, j, leg)
            if not output.tell():
                writer = csv.DictWriter(output, fieldnames=d.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(d)
    return output.getvalue()


def download(name, size):
    """Retry one interrupted transfer. No partial file is ever passed to the decoder."""
    for attempt in range(2):
        try:
            base = LINES_BASE if name in LINES else BASE
            with urlopen(f"{base}/{name}.zip", timeout=90) as request:
                body = request.read(size + 1)
            if len(body) < size:
                raise ConnectionError("Incomplete response")
            return body
        except (HTTPException, OSError) as e:
            permanent = isinstance(e, HTTPError) and e.code < 500 and e.code not in (408, 429)
            if attempt or permanent:
                raise ConnectionError(
                    f"Could not fetch {name}. Check your connection and rerun --fetch."
                ) from None


def verified(name, folder=DEFAULT, fetch=False):
    """Read a pinned archive before opening it. Never unpack into the checkout."""
    size, digest, _ = spec(name)
    file = Path(folder) / (name + ".zip")
    online = fetch and not file.exists()
    if online:
        body = download(name, size)
    else:
        with file.open("rb") as raw:
            body = raw.read(size + 1)
    if len(body) != size or hashlib.sha256(body).hexdigest() != digest:
        raise ValueError(f"Size or digest differs for {name}")
    if online:
        file.parent.mkdir(parents=True, exist_ok=True)
        part = file.with_name(file.name + ".part")      # a stop never leaves half a file under the right name
        part.write_bytes(body)
        part.replace(file)
    return body


def readings(name, folder=DEFAULT, *, fetch=False, audit=False):
    """Yield (one-based leg, public outcome, arrays) in order. No model loading."""
    import numpy as np

    from phl_brains.ctu.series import audit_tape

    results = json.loads((ROOT / "progress" / "runs" / (name + ".json")).read_bytes())
    expected = [f"leg-{i:02d}.npz" for i in range(1, 13)]
    with ZipFile(io.BytesIO(verified(name, folder, fetch))) as packet:
        if packet.namelist() != expected:
            raise ValueError("Missing or extra recording")
        for j, (record, leg) in enumerate(zip(expected, results["legs"], strict=True), 1):
            raw = io.BytesIO(packet.read(record))
            if audit:
                audit_tape(raw, leg)
                raw.seek(0)
            with np.load(raw, allow_pickle=False) as f:
                arrays = dict(f)
            yield j, {**leg, **metadata(name, j, leg)}, arrays


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("packs", nargs="*", help="Use all for the original set, lines for the second set or name individual packs.")
    p.add_argument("--dir", type=Path, default=DEFAULT)
    p.add_argument("--fetch", action="store_true", help="Download missing verified packs from GitHub.")
    p.add_argument("--audit", action="store_true", help="Recompute contacts, replay events and results.")
    args = p.parse_args()
    names = list(PACKS) if args.packs == ["all"] else args.packs or ["team-1v1-g"]
    if names == ["lines"]:
        names = list(LINES)
    if not set(names) <= set(MATCHES):
        p.error("Choose all, lines or " + ", ".join(MATCHES))
    for name in names:
        total = 0
        try:
            for n, leg, tape in readings(name, args.dir, fetch=args.fetch, audit=args.audit):
                total += len(tape["ticks"])
        except (OSError, ValueError) as e:
            p.error(str(e))
        if total != spec(name)[2]:
            raise ValueError("Wrong clock")
        status = "scores verified" if args.audit else "hash verified"
        print(f"{name} · 12 legs · {total:,} physics samples · {status}", flush=True)


if __name__ == "__main__":
    main()
