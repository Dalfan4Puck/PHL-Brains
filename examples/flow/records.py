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
ROUTE_BASE = BASE.replace("ctu-flow-v1", "ctu-routes-v1")
ROUTE_ASSETS = {
    "coach-inputs.npz": [3721530, "89dd400ecbd3e9ec708f90b80030afa479e6912650803e31dae3272ca2b9a9be"],
    "coach.json": [136001, "9d2a9eb91fd7cd716bf94ea789c510629c442dbce289d0d9c300289c11ae8a88"],
    "coach.zip": [25116443, "859835442e94dd09a7f34962abef5a5faab5b9b0260023f637c05cdd69b2a991"],
    "course-inputs.npz": [3724161, "68ae5c9baa8dc17988c1ff5aaea253737165f0a16d108ae7981e600ae2a11520"],
    "course.json": [131144, "588cd677e8fa107be3747060710f6fcf63b091002aa51bdaccaa946db7356670"],
    "course.zip": [25080794, "92024a9f85b576471e47a7c61b188dbe6fe3f19cdada651caffc5a3c41bd12fb"],
    "finish-inputs.npz": [3709655, "c6b49da97ad47c8383cd4bcddf845dcc0a3360b35b73071f01a0fb36dd947cfd"],
    "finish.json": [131026, "d8af4f8883a3e0487c0178eafba520a941f3c9b65d3c0ba0f1d446c2d74e63ce"],
    "finish.zip": [25024294, "5c51dcccdd92b995065e710fcc0134a53c182c225c52cfa025e55407be6d2062"],
    "snap-inputs.npz": [3661874, "b888d41adae62361279ff16cc1eac80428f0494b75e2e0f6428967777cc4a7c7"],
    "snap.json": [137137, "dce078e38b163fdafe796906c06a5cfc7ce3c5ec3db4860baa2d96edb61b100a"],
    "snap.zip": [24760291, "747917f44b689de8d7c4a4281a1973234b953479b15c473673748b1e7654b1ca"],
}
ASSETS.update(ROUTE_ASSETS)
LABELS = dict(
    finish="Finish", course="Course", coach="Smooth-Coach", smooth="Flow", active="Active", snap="Smooth-Snap"
)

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
    return verified(
        folder, filename, fetch, assets=ASSETS, base=ROUTE_BASE if filename in ROUTE_ASSETS else BASE
    )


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
    if style not in LABELS:
        raise ValueError("Unknown series")
    doc = json.loads(read(folder, style + ".json", fetch))
    legs = doc["legs"]
    if (
        len(legs) != 12
        or doc["candidate"] != LABELS[style]
        or doc["pack"] != style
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
