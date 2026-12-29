"""Loopback packets between the Python controller and a single offline rink."""

import struct
from dataclasses import dataclass

import numpy as np

from .geometry import blade, body_axes, estimate, flat, vector


def read(pipe, n):
    buf = bytearray()
    while len(buf) < n:
        part = pipe.recv(n - len(buf))
        if not part:
            raise EOFError("Offline rink closed the stream.")
        buf.extend(part)
    return buf


def timing(t):
    return (3, 4, 3)[t % 3]


@dataclass
class Frame:
    f: np.ndarray  # 12   (tick, clock, disc position, velocity, gate)
    spin: np.ndarray  # 7    (orientation and angular velocity)
    b: np.ndarray  # 10 x 48 as in data.Match
    extra: np.ndarray  # 10 x 12, first two columns are aim

    @property
    def aim(self):
        return self.extra[:, :2]

    @property
    def live(self):
        return self.b[:, 0] != 0

    def hold(self):
        u = np.zeros((10, 12), "f")
        u[:, :6] = self.b[:, [36, 37, 19, 20, 21, 35]]
        u[:, 6:8] = self.aim
        u[:, 8:10] = self.b[:, 42:44]
        return u


def angles(b):
    tip = blade(b)[0]
    p = vector(flat(tip - b[:, 4:7]), *body_axes(b)) * 0.5
    aim = np.stack([estimate(f) for f in p])
    aim[:, 1] *= b[:, 1]
    return np.where(b[:, 0:1] != 0, aim, 0.0)


def validate(b):
    if b.shape != (10, 48) or not np.isfinite(b).all():
        raise ValueError("Expected ten player slots")
    live = b[:, 0] != 0
    if (
        not live[0]
        or not (b[live, 0] == np.repeat([1, -1], 5)[live]).all()
        or not (b[live, 2] == (np.arange(10) % 5 == 4)[live]).all()
        or not (np.abs(b[live, 1]) == 1).all()
        or not np.isin(b[live, 36:38], [-1, 0, 1]).all()
        or not np.allclose(np.linalg.norm(b[live, 7:11], axis=1), 1.0, atol=0.005)
        or not np.allclose(np.linalg.norm(b[live, 25:29], axis=1), 1.0, atol=0.005)
    ):
        raise ValueError("Invalid active roster, poses or controls")
    if np.any(b[~live]):
        raise ValueError("Inactive slots must be empty")
    return live


class Protocol:
    def _read(self):
        payload = read(self.pipe, 619 * 4)
        data = np.frombuffer(payload, dtype="<f4").copy()
        if not np.isfinite(data).all():
            raise ValueError("Invalid measurement")
        f = data[:12]
        f[0] = self.tick
        f[2] = self.tick
        body = data[19:].reshape(10, 60)
        if not np.array_equal(body[:, :3], self.slots):
            raise ValueError("Player slots changed")

        return Frame(f, data[12:19], body[:, :48], body[:, 48:])

    def begin(self, f, b, spin, aim=None, focus=0):
        live = validate(b)
        if not (0 <= focus < 10 and live[focus]):
            raise ValueError("Inactive viewport")
        self.slots = b[:, :3].copy()
        self.slots[~live] = 0
        if aim is None:
            aim = angles(b)
        puck = np.r_[f, spin].astype("<f4")
        poses = np.column_stack((b, aim)).astype("<f4")
        # Score, puck-holder flags, time, contacts and metadata are not used.
        puck[:4] = 0
        puck[10:12] = 0
        poses[:, 46:48] = 0
        poses[~live] = 0
        if (
            puck.shape != (19,)
            or poses.shape != (10, 50)
            or not np.isfinite(puck).all()
            or not np.isfinite(poses).all()
            or not np.allclose(np.linalg.norm(spin[:4]), 1.0, atol=0.005)
        ):
            raise ValueError("Invalid starting snapshot")
        self.tick = 0
        self.pipe.sendall(
            struct.pack("<i", 1) + puck.tobytes() + struct.pack("<i", focus) + poses.tobytes()
        )
        return self._read()

    def pack(self, ticks, u):
        # In the house goalie profile, pad extensions are only valid in a slide.
        v = np.asarray(u, dtype="<f4")
        if v.shape != (10, 12):
            raise ValueError("Expected ten commands")
        no_slide = (v[:, 3] == 0) & (self.slots[:, 2] == 1)
        if np.any(v[no_slide, 8:10]):
            v = v.copy()
            v[no_slide, 8:10] = 0
        if (
            not 1 <= ticks <= 10
            or v.shape != (10, 12)
            or not np.isfinite(v).all()
            or not np.isin(v[:, [0, 1, 10, 11]], [-1, 0, 1]).all()
            or not np.isin(v[:, [2, 3, 4, 8, 9]], [0, 1]).all()
            or not np.isin(v[:, 5], range(-4, 5)).all()
            or np.any(v[:, 6:8] < [-25.01, -92.51])
            or np.any(v[:, 6:8] > [80.01, 92.51])
        ):
            raise ValueError("Invalid team controls")
        return v.tobytes()

    def interval(self, n, u, wrists=None):
        """Apply exactly one 30 Hz period. Each wrist can override just its
        own 3 or 4 tick mouse/scroll targets during that period.
        All actors still share the same 100 Hz clock and puck.
        """
        base = self.pack(n, u)
        arr = wrists or {}
        ids = sorted(arr)
        mask = 0
        extra = b""
        if ids:
            if not all(0 <= i < 10 and self.slots[i, 0] != 0 for i in ids):
                raise ValueError("Missing player")
            w = np.stack([arr[i] for i in ids], axis=1).astype("<f4")
            if (
                w.shape != (n, len(ids), 3)
                or not np.isfinite(w).all()
                or not np.isin(w[..., 0], range(-4, 5)).all()
                or np.any(w[..., 1:] < [-25.01, -92.51])
                or np.any(w[..., 1:] > [80.01, 92.51])
            ):
                raise ValueError("Bad wrist packet")
            mask = sum(1 << int(i) for i in ids)
            extra = w.tobytes()
        self.pipe.sendall(struct.pack("<iii", 3, n, mask) + base + extra)
        self.tick += 1
        raw = np.frombuffer(read(self.pipe, n * 623 * 4), "<f4").reshape(n, 623)

        body = raw[:, 19:619].reshape(n, 10, 60)
        if not np.isfinite(raw).all() or not np.all(body[:, :, :3] == self.slots[None]):
            raise ValueError("Roster or observation drift")
        # Report a regular Frame to the 30 Hz controllers. Collision
        # counters in the final sample include the whole period, exactly as
        # they would in the uninstrumented build. The detailed tape is only
        # written to diagnostic storage for a later audit.
        f = raw[-1, :12].copy()
        f[0] = f[2] = self.tick
        last = Frame(f, raw[-1, 12:19].copy(), body[-1, :, :48].copy(), body[-1, :, 48:].copy())
        return last, raw
