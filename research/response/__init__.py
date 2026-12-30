"""Response. One practice skater with a predictive wrist, skating and shot controllers."""

from hashlib import sha256
from pathlib import Path

CHECKSUMS = {
    "movement1.npz": "42019f19f186661ffba91be54c18a226928cd67b14b196a4a9cf8f2fd5a329df",
    "grip1.npz": "7136036f1d4fbedb9141e0b5babd7304dff13764f3eaea4793b010326ac61f78",
    "desired1.npz": "c4d7903cb4f64b7cca2032eb9e48dc7a6eb4af30591cfc49801f7f8b92b41207",
    "pupil-b-brain.npz": "74ba4275d2f20f182eef5a447e64297e83aabb84bdcfe8ccca6bc20d01d16cb0",
}


RECOVERY = {"grip2.npz": "1c2f171b9138097ff42cc81a5658504c3383f3c5a0fa1895b59e3cc30636b8fe"}


JOINT = {"turn0.npz": "388e7b2c13f53992b485036672e567e5f2c6b5a20087d1bef46534e539dbc4d7"}


RELEASE = {
    "unwind1.npz": "533f48cd312091621296d78c0f13198c47453c68f534f89fce4a7ce9d1a9bff6",
    "point1.npz": "44c2100f2140903e0a866e28f78c1da4c618f8bc8374eace3806ef8cdefd2405",
    "template1.npz": "46cd0829cadb9d60c7ffcb94429dc87fd68e6945acbac16e40143b29e926b190",
}
EDGE = {"reachability1.npz": "392933dc176a5d25040bbef137b0d73deced29ed831f9b842420c0841ae22d8b"}
INCOMING = {"meet1.npz": "6ae4636830bf96743e1f70432a279228e7cfbfdaf107262c51b8a37977749a10"}
VARIANTS = ("full", "carry", "pupil", "recovery", "joint", "wrist", "read", "fixed", "edge", "incoming")


def verify(folder, recovery=False, joint=False, release=False, edge=False, incoming=False):
    folder = Path(folder)
    release = release or edge or incoming
    joint = joint or release
    files = CHECKSUMS | RECOVERY if recovery or joint else CHECKSUMS
    if joint:
        files = files | JOINT
    if release:
        files = files | RELEASE
    if edge:
        files = files | EDGE
    if incoming:
        files = files | INCOMING
    for name, expected in files.items():
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See research/response/README.md")
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Wrong version of {name}")
    return folder


def skater(folder, style="teacher", seed=900, variant="full"):
    """One seat on one side, with the same underlying brain for all variants."""
    from research.brain import apprentice, player

    from .course import Cover
    from .finish import Finish
    from .hands import Guide

    if variant not in VARIANTS:
        raise ValueError(f"Expected one of {', '.join(VARIANTS)}")
    use_release = variant in ("read", "fixed", "edge", "incoming")
    root = verify(
        folder,
        recovery=variant == "recovery",
        joint=variant in ("joint", "wrist"),
        release=use_release,
        edge=variant == "edge",
        incoming=variant == "incoming",
    )
    base = player.Player(
        root / "pupil-b-brain.npz",
        seed=seed,
        style=apprentice.style(style),
        numb=True,
        hide=True,
        heat=[0.3, 0.0, 0.0, 0.5],
    )
    if variant == "pupil":
        return base
    if variant == "incoming":
        from .incoming import InPlay, Receive

        return InPlay(Receive(Cover(base), root), root)
    if use_release:
        from .edge import Edge
        from .release import Aligned
        from .together import Join

        feet = Edge(base, root) if variant == "edge" else Cover(base)
        return Aligned(Join(feet, root, coupled=True), root, feedback=variant != "fixed")
    if variant in ("joint", "wrist"):
        from .together import Join

        return Finish(Join(Cover(base), root, coupled=variant == "joint"), root)
    if variant == "recovery":
        from .recovery import Gather

        return Finish(Gather(Cover(base), root), root)
    control = Guide(Cover(base), root)
    return Finish(control, root) if variant == "full" else control
