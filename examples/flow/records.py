"""Checked public recordings for Flow. No game or sign-in required."""

from pathlib import Path
import json
import io
from zipfile import ZipFile
import numpy as np
from phl_brains import FIELDS, CONTROLS
from phl_brains.ctu import series, report
from examples import handoff
from examples.drive.duels import verified
from examples.release import _read

DEFAULT = Path("local/flow")
BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-flow-v1/"
ASSETS = {
    "smooth.zip": [25138585, "21599af0bf9aeca1b68da1cd85e2dd59ea24fc028867393a3241f1b06710d10f"],
    "smooth.json": [136180, "fa26542fd6cd49537d7585da901dd4894349fb770061b5c564390cc9f6b43b02"],
    "smooth-inputs.npz": [3727213, "412eb9497e9f6a39546a0b67cf33ebcdefd12942cb76c130c74bdbbc0e076bc6"],
    "turn-starts.npz": [46097, "11e383abb23f7d2874a8dbb8ab0d2b58dad2c1c816153a0e953130ff602ad5fb"],
    "turn-comparison.npz": [18910809, "91eca556a9394394f161ded86400ec9ee3f45ad4cc300b59835f63b3deef409e"],
    "active.zip": [24313678, "ed24f719fa1cffb4a866f5a5555000b315d8ed7c0c66b69e1af690ea72347ef4"],
    "active.json": [134483, "1b69aa2d5da770fb84833a977d865e2c22276aad0b5dc872ada83290067b4c4b"],
    "active-inputs.npz": [3607091, "f8f2ed05e4f1744cde8ceca4a90a69874d990d342912639a405073f8ddceb6f3"],
}
NAMES = ("Craft", "Draw", "Previous", "Smooth", "Active", "Wide")
START = {
    "game": ("<i4", (288,)),
    "body": ("<f4", (288, 48)),
    "puck": ("<f4", (288, 6)),
    "previous": ("<f4", (288, 2)),
    "keys": ("<f4", (288, 45, 5)),
}
TRIAL = {
    "obs": ("<f4", (288, 6, 45, 41)),
    "commands": ("<f4", (288, 6, 45, 8)),
    "length": ("<i4", (288, 6)),
    "data": ("<f4", (288, 6, 150, 14)),
}


def read(folder, filename, fetch):
    return verified(folder, filename, fetch, assets=ASSETS, base=BASE)


def arrays(filename, spec, folder, fetch):
    read(folder, filename, fetch)
    return _read(Path(folder) / filename, ASSETS[filename][1], spec)


def starts(folder=DEFAULT, fetch=False):
    d = arrays("turn-starts.npz", START, folder, fetch)
    if not (np.isin(d["game"], range(85, 90)).all() and np.isin(d["keys"], [-1, 0, 1]).all()):
        raise ValueError("Not the recorded starts")
    return d


def trials(folder=DEFAULT, fetch=False):
    d = arrays("turn-comparison.npz", TRIAL, folder, fetch)
    if not np.isin(d["data"][..., 8:10], [0, 1]).all() or not np.isin(d["length"], range(1, 151)).all():
        raise ValueError("Invalid turn lengths or flags")
    return d


def meet(folder=DEFAULT, fetch=False, *, style="smooth"):
    if style not in ("smooth", "active"):
        raise ValueError("Unknown series")
    doc = json.loads(read(folder, style + ".json", fetch))
    legs = doc["legs"]
    if (
        len(legs) != 12
        or doc["candidate"] != ("Flow" if style == "smooth" else "Active")
        or doc["opponent"] != "Gather"
    ):
        raise ValueError("Unknown series")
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
    return dict(legs=legs, spec=spec, summary=report.summarize(spec, legs))


def shifts(folder=DEFAULT, fetch=False, *, style="smooth", audit=False):
    legs = meet(folder, fetch, style=style)["legs"]
    n = sum(leg["frames"] for leg in legs)
    d = arrays(
        style + "-inputs.npz", {"obs": ("<f8", (n, len(FIELDS))), "offset": ("<i4", (13,))}, folder, fetch
    )
    if d["offset"][0] != 0 or not np.array_equal(np.diff(d["offset"]), [leg["frames"] for leg in legs]):
        raise ValueError("Broken input offsets")
    with ZipFile(io.BytesIO(read(folder, style + ".zip", fetch))) as z:
        if z.namelist() != [f"leg-{j:02d}.npz" for j in range(1, 13)]:
            raise ValueError("Different shifts")
        for j, leg in enumerate(legs, 1):
            tape = io.BytesIO(z.read(f"leg-{j:02d}.npz"))
            if audit:
                series.audit_tape(tape, leg)
                tape.seek(0)
            with np.load(tape, allow_pickle=False) as f:
                a, b = d["offset"][j - 1 : j + 1]
                yield j, leg, dict(f), d["obs"][a:b]


def check_controls(entry, inputs, commands, *, atol=0.00002, requests=None):
    """Return the first different decision. Comparing later inputs is no longer causal."""
    if len(inputs) != len(commands):
        raise ValueError("Unequal clocks")
    state = handoff.ZERO
    for k, (obs, ref) in enumerate(zip(inputs, commands, strict=True)):
        r = entry.step(dict(zip(FIELDS, obs.tolist(), strict=True)), state)
        state = r.memory
        if requests is not None and state[31] == 2:
            requests.append(k)
        action = np.array([r.controls[c] for c in CONTROLS], "f")
        if not np.allclose(action, ref, rtol=0, atol=atol):
            return k, action, ref
    return None
