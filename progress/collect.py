"""Review one official local series and export only counters and rink coordinates.

This writes to a fresh local directory. It never publishes, uploads or
copies a brain, a raw physics tape, a game file, a log or an HTML file.
"""

import gzip
import json
import re
from argparse import ArgumentParser
from pathlib import Path

from phl_brains.ctu import assets, cli, hockey, reference, series
from phl_brains.ctu.install import encoded, sha

SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,47}")
DIGEST = re.compile(r"[0-9a-f]{64}")


def verify(doc, films):
    spec = doc["spec"]
    legs = doc["legs"]
    current = series.revision()
    if spec["runner"] != current:
        raise ValueError(
            f"This run used runner {spec['runner'][:12]}, but this checkout has {current[:12]}. "
            "Use the commit that matches the run."
        )
    if not (
        spec["format"] == series.FORMAT
        and spec["tuner"] == "s5"
        and spec["traces"]
        and spec["tapes"]
        and spec["weights"] == assets.HASH
        and spec["openings"] == assets.POSES
        and spec["layout"] == assets.LAYOUT
        and spec["human"] == sha(reference.PATH)
        and len(spec["brains"]) == 2
        and all(DIGEST.fullmatch(s) for s in spec["brains"])
        and 1 <= len(spec["starts"]) <= 24
        and 1 <= spec["frames"] <= 900
    ):
        raise ValueError("Use a complete official series with traces and --tapes.")
    if len(legs) != len(films) or len(legs) != len(spec["starts"]) * 2:
        raise ValueError("Incomplete series.")
    for leg, film in zip(legs, films, strict=True):
        if leg["tracking"]["version"] != hockey.VERSION or len(film) != leg["frames"] + 1:
            raise ValueError("Mismatched tracking data.")
        if any(
            len(frame) != 43 or any(type(x) is not int or abs(x) > 15000 for x in frame) for frame in film
        ):
            raise ValueError("Invalid coordinate film.")
    if series.report.summarize(spec, legs) != doc["summary"]:
        raise ValueError("Counters do not reproduce the official result.")


def collect(folder, brains, destination, name):
    if not SLUG.fullmatch(name):
        raise ValueError("Use a short lowercase run ID with digits or dashes.")
    doc = series.audit(folder, brains)
    films = []
    for j in range(len(doc["legs"])):
        info = series.load_receipt(folder, doc["spec"], j)
        films.append(json.loads((folder / info["directory"] / "rink.json").read_bytes()))
    verify(doc, films)
    destination.mkdir(parents=True, exist_ok=True)
    result = destination / (name + ".json")
    film = destination / (name + ".json.gz")
    if result.exists() or film.exists():
        raise ValueError("Choose a new run ID.")
    with result.open("xb") as f:
        f.write(encoded(doc) + b"\n")
    with film.open("xb") as f:
        # Blank name and mtime to keep paths and dates out of the gzip header.
        with gzip.GzipFile(fileobj=f, mode="wb", filename="", mtime=0, compresslevel=6) as gz:
            gz.write(encoded(films))
    print("Ready for local review", result, film)
    return doc


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("directory", type=Path)
    parser.add_argument("brain", nargs="?", default="edge")
    parser.add_argument("--against", default="rush")
    parser.add_argument("--out", type=Path, default=Path("local/review"))
    args = parser.parse_args()
    try:
        collect(args.directory, (cli.entry(args.brain), cli.entry(args.against)), args.out, args.name)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
