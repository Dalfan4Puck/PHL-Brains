"""Held key, no progress: how long does a skater press on while something holds him?

A jam lasts at least one second in which he presses strafe or drive at every decision and never gets faster than 1 m/s.

    python -m unittest discover -s tests -p "test_break_jams.py"
    python tests/test_break_jams.py local/link/link-duel.zip          # count a released series, needs NumPy only
"""

import io
import sys
import unittest
from pathlib import Path
from zipfile import ZipFile

try:
    import numpy as np
except ImportError:
    np = None

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def jams(tape, slot, least=30, slow=1.0):
    """The jams of one skater in a match tape. Contact ticks are 10 ms each."""
    from phl_brains.ctu.geometry import blade
    from phl_brains.ctu.protocol import timing

    b, keys, f, raw = (tape[k] for k in ("b", "commands", "f", "ticks"))
    n = len(keys)
    end = np.cumsum([timing(t) for t in range(n)])
    first = np.r_[0, end[:-1]]
    count = raw[:, 19:619].reshape(-1, 10, 60)[:, slot, 52:54]
    hit = np.diff(count, axis=0, prepend=np.zeros((1, 2), count.dtype))
    hit[first] = count[first]                                  # the counters start again at every decision
    hit = np.add.reduceat((hit > 0).astype(int), first)        # decision x (boards, net)
    me = b[:n, slot]
    held = (keys[:, slot, :2] != 0).any(1) & (np.hypot(me[:, 11], me[:, 13]) < slow)
    gap = np.linalg.norm(blade(me)[0] - f[:n, 4:7], axis=1)
    out, t = [], 0
    while t < n:
        e = t
        while e < n and held[e]:
            e += 1
        if e - t >= least:
            out.append(dict(slot=slot, start=round(t / 30, 2), seconds=round((e - t) / 30, 2), boards=int(hit[t:e, 0].sum()),
                            net=int(hit[t:e, 1].sum()), puck=bool(gap[t] < 1.45), sprint=round(float(keys[t:e, slot, 2].mean()), 2)))
        t = max(e, t + 1)
    return out


@unittest.skipUnless(np, "NumPy is not installed")
class JamTests(unittest.TestCase):
    def tape(self, n=120):
        from phl_brains.ctu.protocol import timing

        ticks = sum(timing(t) for t in range(n))
        t = dict(b=np.zeros((n + 1, 10, 48), "f4"), commands=np.zeros((n, 10, 12), "f4"), f=np.zeros((n + 1, 12), "f4"), ticks=np.zeros((ticks, 623), "f4"))
        t["b"][..., 10] = t["b"][..., 28] = 1
        t["b"][:, 0, 13] = 5
        t["f"][:, 6] = 20
        return t

    def test_counts_a_skater_who_pushes_the_net(self):
        t = self.tape()
        t["b"][30:90, 0, 13], t["commands"][20:100, 0, 1:3] = 0.2, 1
        body = t["ticks"][:, 19:619].reshape(-1, 10, 60)
        k = 0
        for d in range(120):                                   # the contact counter of a decision runs up from zero
            for j in range((3, 4, 3)[d % 3]):
                body[k, 0, 53] = (j + 1) * (30 <= d < 90)
                k += 1
        t["ticks"][:, 19:619] = body.reshape(-1, 600)
        jam, = jams(t, 0)
        self.assertEqual((jam["start"], jam["seconds"], jam["net"], jam["boards"], jam["puck"], jam["sprint"]), (1.0, 2.0, 200, 0, False, 1.0))

    def test_waiting_or_moving_is_no_jam(self):
        t = self.tape()
        t["b"][:, 0, 13] = 0.2
        self.assertEqual(jams(t, 0), [])                       # he stands and presses nothing
        t["commands"][:, 0, 1] = 1
        t["b"][::20, 0, 13] = 3
        self.assertEqual(jams(t, 0), [])                       # he gets away again and again


def main(files):
    print("file                  slot  shifts  minutes  jams  seconds  longest  s of net contact  began without the puck")
    for file in files:
        rows, minutes, shifts = {}, {}, {}
        with ZipFile(file) as z:
            for name in z.namelist():
                with np.load(io.BytesIO(z.read(name)), allow_pickle=False) as d:
                    tape = {k: d[k] for k in ("b", "commands", "f", "ticks")}
                for i in np.flatnonzero((tape["b"][0, :, 0] != 0) & (tape["b"][0, :, 2] == 0)).tolist():
                    rows.setdefault(i, []).extend(jams(tape, i))
                    minutes[i] = minutes.get(i, 0) + len(tape["commands"]) / 1800
                    shifts[i] = shifts.get(i, 0) + 1
        for i, r in rows.items():
            print(f"{Path(file).stem:22s} {i:3d} {shifts[i]:7d} {minutes[i]:8.1f} {len(r):5d} {sum(e['seconds'] for e in r):8.1f} {max((e['seconds'] for e in r), default=0):8.1f}"
                  f" {sum(e['net'] for e in r) / 100:17.1f} {sum(not e['puck'] for e in r):15d}")


if __name__ == "__main__":
    main(sys.argv[1:]) if sys.argv[1:] else unittest.main()
