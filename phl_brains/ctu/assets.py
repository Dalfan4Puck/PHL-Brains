"""Versioned, data-only inference parameters and public opening poses."""

import os
import tempfile
import urllib.request
from pathlib import Path

from .install import CACHE, require, sha

TAG = "ctu-s5-v1"
NAME = "phl-house-s5-v1.npz"
URL = f"https://github.com/Dalfan4Puck/PHL-Brains/releases/download/{TAG}/{NAME}"
SIZE = 62_048_608
HASH = "6a70175d20cdaf29a5d6d03c87aee187f6100e6fe8e1724b560d1f96e5e59e4c"
LAYOUT = "82b932804ae0973e3a7d8439652abf97c1b6355c8a444206dc949260e5811831"
POSES = "becb962f454318fb36c32c33704480598327692a4b6ea86ec4c41f499714be68"
ROOT = Path(__file__).resolve().parent
LAYOUT_FILE = ROOT / "roster/layout.json"
OPENINGS = ROOT / "openings.npz"


def check_assets():
    require(LAYOUT_FILE, LAYOUT)
    require(OPENINGS, POSES)


def weights(path=None, download=False):
    """Only setup downloads, and custom locations are always read-only."""
    check_assets()
    asset = Path(path).resolve() if path else CACHE / NAME
    if not asset.exists():
        if not download or path:
            raise ValueError(f"Missing {NAME}. Run match setup or use --weights with the official file.")
        CACHE.mkdir(exist_ok=True, parents=True)
        print(f"Fetching {NAME} ({SIZE / 1e6:.1f} MB) from GitHub Releases.", flush=True)
        with tempfile.TemporaryDirectory(dir=CACHE, prefix="model-") as folder:
            part = Path(folder) / NAME
            request = urllib.request.Request(URL, headers={"User-Agent": "PHL-Brains/ctu"})
            with urllib.request.urlopen(request, timeout=90) as remote, part.open("xb") as stream:
                total = 0
                while chunk := remote.read(1 << 20):
                    total += len(chunk)
                    if total > SIZE:
                        raise ValueError("Oversize model download")
                    stream.write(chunk)
            if total != SIZE or sha(part) != HASH:
                raise ValueError("Model download failed verification.")
            if not asset.exists():
                os.replace(part, asset)
    require(asset, HASH)
    return asset


def cache_copy(source):
    """Make an optional verified offline download available to later runs."""
    import shutil

    target = CACHE / NAME
    if source != target and not target.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE, prefix="copy-") as d:
            file = Path(d) / NAME
            shutil.copyfile(source, file)
            require(file, HASH)
            if not target.exists():
                os.replace(file, target)
    return weights()
