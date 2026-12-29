"""Our own forwards in the shape of a full game, 30 pictures a second, from the published recordings.

    python -m research.last_ten_metres.bots --fetch      downloads what is missing into local/last-ten (530 MB)

Two kinds: attacks of one skater against the house goalie (468 starts each), and whole shifts with both teams.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import io
import json

import numpy as np

from phl_brains import FIELDS
from research.approach.run import from_tape

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "progress" / "runs"
DEFAULT = Path("local/last-ten")
BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/"
ATTACKS = {"drive": "Drive", "same": "Finish at Drive's moment", "wait25": "Finish, waits for 25%"}
# One forward against one, both with a goalie: the release, and our player. He is red in the odd shifts and blue in the even ones
DUELS = {"active": ("ctu-flow-v1", "Flow, Active"), "smooth": ("ctu-flow-v1", "Flow, Smooth"),
         "snap": ("ctu-routes-v1", "Flow, Smooth and Snap"), "coach": ("ctu-routes-v1", "Flow, Smooth with the old feet"),
         "course": ("ctu-routes-v1", "Flow's feet with the old wrist"), "finish": ("ctu-routes-v1", "Finish's shot, old feet and wrist"),
         "pocket-two-inside": ("ctu-pocket-v1", "Pocket 2"), "pocket-inside": ("ctu-pocket-v1", "Pocket"),
         "drive-duels": ("ctu-drive-games-v1", "Drive"), "setup-duels": ("ctu-setup-v1", "Drive, sets up early"),
         "inside-touch": ("ctu-entries-v1", "Inside and Touch"), "none-touch": ("ctu-entries-v1", "Cradle's feet and Touch"),
         "short-touch": ("ctu-entries-v1", "Short and Touch"), "short-base": ("ctu-entries-v1", "Short"),
         "cradle-gather": ("ctu-lines-v1", "Cradle"), "gather-1v1": ("ctu-practice-v1", "Gather"),
         "advance-gather": ("ctu-practice-v1", "Advance"), "tempo-gather": ("ctu-practice-v1", "Tempo"),
         "patient-gather": ("ctu-practice-v1", "Patient"), "bend-gather": ("ctu-practice-v1", "Bend"),
         "route-gather": ("ctu-practice-v1", "Route"), "team-1v1-g": ("ctu-practice-v1", "Edge")}
FLOW = "active", "smooth", "snap", "coach", "course"
# Bytes and SHA-256 of every file. The lists of shifts that are not here stand in progress/runs
PINS = {
    "pocket-two-inside.zip": (21240209, "6cd9f4023403a97b6801607377ebc7f2f6d01ba8192a6df86483d2ac088d0c9c"),
    "pocket-two-inside.json": (127464, "f7f92aee61d4dd9e5df1ca1a2e2f0038c824d9bfe6b8a7e1df6de42f574faa2c"),
    "pocket-inside.zip": (14766408, "ad8dcd58dc39647c1fdfa8397291cbe893c2252e7dc1ef9203c2ab46ffca340d"),
    "pocket-inside.json": (84004, "f89110d283d0f0911cca4225736c8476b10c6d883fffaa22e166d6834f66b8fb"),
    "drive-duels.zip": (24590822, "a4f221945623c27ccca022d94b0677a9ae990da087604f40e0ff5bbd6c48240d"),
    "drive-duels.json": (130140, "92787baa6e3c7a4f641fdeb987f382d53c94f3c3e96e49b30cb3099d7b047bf4"),
    "setup-duels.zip": (23872829, "491427c0e66b3e2283248f786e1272f4b02fbb899f77f9ad4297788664553dcb"),
    "setup-duels.json": (128772, "441f3999a3b665070522e3b4121987089bbe141c8659122f9c3c16db7b7d89b6"),
    "finish.zip": (25024294, "5c51dcccdd92b995065e710fcc0134a53c182c225c52cfa025e55407be6d2062"),
    "finish.json": (131026, "d8af4f8883a3e0487c0178eafba520a941f3c9b65d3c0ba0f1d446c2d74e63ce"),
    "course.zip": (25080794, "92024a9f85b576471e47a7c61b188dbe6fe3f19cdada651caffc5a3c41bd12fb"),
    "course.json": (131144, "588cd677e8fa107be3747060710f6fcf63b091002aa51bdaccaa946db7356670"),
    "coach.zip": (25116443, "859835442e94dd09a7f34962abef5a5faab5b9b0260023f637c05cdd69b2a991"),
    "coach.json": (136001, "9d2a9eb91fd7cd716bf94ea789c510629c442dbce289d0d9c300289c11ae8a88"),
    "smooth.zip": (25138585, "21599af0bf9aeca1b68da1cd85e2dd59ea24fc028867393a3241f1b06710d10f"),
    "smooth.json": (136180, "fa26542fd6cd49537d7585da901dd4894349fb770061b5c564390cc9f6b43b02"),
    "active.zip": (24313678, "ed24f719fa1cffb4a866f5a5555000b315d8ed7c0c66b69e1af690ea72347ef4"),
    "active.json": (134483, "1b69aa2d5da770fb84833a977d865e2c22276aad0b5dc872ada83290067b4c4b"),
    "snap.zip": (24760291, "747917f44b689de8d7c4a4281a1973234b953479b15c473673748b1e7654b1ca"),
    "snap.json": (137137, "dce078e38b163fdafe796906c06a5cfc7ce3c5ec3db4860baa2d96edb61b100a"),
    "inside-touch.zip": (16695020, "0e9949230f2d66f3052d656531ccfc352d59fbd8452c1df526caa54224c01110"),
    "inside-touch.json": (88117, "634c44f1e231461aa12ba2187ae600f6f4b696168e05b3fb4520387665d79869"),
    "none-touch.zip": (16350722, "4cdac2dc80c61ffe8f38a46092c6f40f4d0facce431b45b990393efd2a79353a"),
    "none-touch.json": (85417, "0e34a30ad081c66e048681437c1944da5ff2b44b5fe1a281a180c0518e61a9ea"),
    "short-touch.zip": (16684679, "6843795cfad8d59a7230bfe72f436bc2a1b9f2e8a202d72f312dd9942920c126"),
    "short-touch.json": (86848, "7b0fdd0e570465f5ccd8c10b2147bc354cbd258f08628437e624af3ec5fbe138"),
    "short-base.zip": (16751086, "b96ed885fac707934cd4503e144531f06f937fccb417e1cc10858025ea2b8c0d"),
    "short-base.json": (80161, "886c52f7942f03d292ea00d2e3edd8c78eafe1ea1b8851a7e80d4f4070559fed"),
    "cradle-gather.zip": (25003930, "c900134719cae3fdf20fb6e0bf2fec6e230d3e058759cc30a17f5aa2db67e87a"),
    "gather-1v1.zip": (22322615, "3d53dda1b6a0586c960d03688b01f9c6b7c403f81772573deab435adf0ec1c0b"),
    "advance-gather.zip": (23758416, "608fc928884f53ae9749fb9ee81ae4bf684a90c665909e3ace797068d75a40b9"),
    "tempo-gather.zip": (24711308, "11f243cda90f306ca4abfb4053354834746e71633e66445cc7fe478b18e98980"),
    "patient-gather.zip": (23109795, "dda11a3beab6f57b73972bdddb4542bcfa3139355dc3249ff17976643c05caf7"),
    "bend-gather.zip": (23870556, "c9fe3e1d895428809628af53476c4f65061254086ff600e5f4415d890bfee24e"),
    "route-gather.zip": (24299598, "97b76592318c6ea3303faf7f8e7b4eccdc46979c5d490e37e73ecb36538db343"),
    "team-1v1-g.zip": (23761402, "e321a55bc7b8c32b34f63d309f9823801587ec5107747f603a5f4325ae6eb5b3"),
    "attack-drive.npz": (10424554, "ab20d4417555220aa24837445fb2105d9bb1ad4d8d43bbb7f4cd83eb1eac22f1"),
    "attack-same.npz": (10551519, "4108ca58892bc7025acd78168b3dc39be1eb063a87774ddc9dffce0e5ce78a53"),
    "attack-wait25.npz": (14902260, "88f2dac554c00622c6da6ce0adf4f55303d9f2aacd784ef31f01cf2c30031c5b"),
}


def missing(folder=DEFAULT):
    return [name for name, (size, _) in PINS.items() if not (Path(folder) / name).exists() or (Path(folder) / name).stat().st_size != size]


def fetch(folder=DEFAULT):
    """Downloads what is missing and compares every file with its fingerprint."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in PINS.items():
        path = folder / name
        if name in missing(folder):
            release = "ctu-swing-banks-v1" if name.startswith("attack-") else DUELS[name.rsplit(".", 1)[0]][0]
            print(name, flush=True)
            with urlopen(f"{BASE}{release}/{name}", timeout=120) as f:
                path.write_bytes(f.read(size + 1))
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} is not the file that this study used. Delete it and try again")


def exits(contact, ends, still=3):
    """Pictures in which the puck left a stick: contact at 100 Hz, then none for three steps."""
    n = len(contact)
    later = np.zeros_like(contact)
    for k in range(1, still + 1):
        later[:n - k] |= contact[k:]
    out, a = [], 0
    for z in ends:
        out.append((contact[a:z] & ~later[a:z]).any(0))
        a = z
    return np.array(out)


def shifts(name, folder=DEFAULT):
    """Every shift of a series: its number, the slot of our forward, and the clip as keywords for measure.clip_of."""
    legs = json.loads(((RUNS if (RUNS / f"{name}.json").exists() else Path(folder)) / f"{name}.json").read_bytes())["legs"]
    with ZipFile(Path(folder) / f"{name}.zip") as z:
        for j, leg in enumerate(legs, 1):
            with np.load(io.BytesIO(z.read(f"leg-{j:02d}.npz")), allow_pickle=False) as f:
                tape = dict(f)
            roles = np.array(leg["roles"])
            g = from_tape(tape, roles)
            g.body[:, :, 6] = tape["b"][:len(g.body), :, 17]            # stamina
            n, end = len(g.puck), tape["b"][0, 0, 0]
            count = tape["ticks"][:, 19:619].reshape(-1, 10, 60)[:, :, 50:52]
            ends = np.rint(np.arange(1, n + 1) * 10 / 3).astype(int)
            ends[-1] = len(count)
            # The counters start again at every decision
            starts = np.r_[0, ends[:-1]]
            rise = np.diff(count, axis=0, prepend=np.zeros_like(count[:1]))
            rise[starts] = count[starts]
            touch = np.zeros((n, 10, 2), int)
            touch[:, :, 1] = exits((rise[..., 0] > 0) | (rise[..., 1] > .002), ends)
            yield j, 0 if j % 2 else 5, leg["start"], dict(puck=g.puck, body=g.body, touch=touch, hand=g.hand[0], on=roles > 0,
                                                          flag=g.flag, won=int(leg["goal"] * end))


def attacks(name, folder=DEFAULT):
    """The 468 attacks of a player. He is slot 0 and the goalie slot 9. A picture is what the game shows after its decision."""
    with np.load(Path(folder) / f"attack-{name}.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in ("row", "game", "first", "obs", "pos", "ticks", "data")}
    hand = FIELDS.index("hand")
    for i, row in enumerate(d["row"]):
        t = d["data"][d["ticks"][i]:d["ticks"][i + 1]].astype(float)
        n = int(round(len(t) * .3))
        ends = np.minimum(np.rint(np.arange(1, n + 1) * 10 / 3).astype(int), len(t))
        q = t[ends - 1]
        body = np.zeros((n, 10, 13))
        body[:, 0, :6] = q[:, [18, 20, 23, 25, 21, 22]]
        body[:, 0, 7:13] = q[:, 10:16]
        body[:, 9, :4] = q[:, [26, 28, 29, 31]]
        body[:, 9, 7:10] = q[:, 32:35]
        touch = np.zeros((n, 10, 2), int)
        touch[:, [0], 1] = exits((t[:, [6]] > 0) | (t[:, [7]] > .002), ends)
        yield int(row), int(d["game"][i]), int(d["first"][i]), dict(
            puck=q[:, :6], body=body, touch=touch, hand=np.full(10, d["obs"][d["pos"][i], hand]), on=np.isin(np.arange(10), (0, 9)),
            won=int((t[:, 16] > 0).any()))


if __name__ == "__main__":
    p = ArgumentParser(description="The recordings of our own forwards")
    p.add_argument("--fetch", action="store_true", help="download what is missing")
    p.add_argument("--folder", type=Path, default=DEFAULT)
    args = p.parse_args()
    if args.fetch:
        fetch(args.folder)
    print("Missing:", *(missing(args.folder) or ["nothing"]))
