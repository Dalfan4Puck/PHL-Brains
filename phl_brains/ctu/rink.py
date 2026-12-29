"""A fresh local batch-mode Puck process for one full-line CTU shift."""

import os
import re
import secrets
import socket
import struct
import subprocess
import time
from pathlib import Path

from .protocol import Protocol, read


class Ice(Protocol):
    def __init__(self, runtime, version, out):
        self.runtime = runtime
        self.version = version
        self.log = Path(out).resolve() / "unity.log"
        self.proc = self.pipe = None

    def __enter__(self):
        self.log.parent.mkdir(parents=True, exist_ok=False)
        with socket.socket() as channel:
            channel.bind(("127.0.0.1", 0))
            channel.listen(1)
            channel.settimeout(0.4)
            key = secrets.token_hex(16)
            env = {k: v for k, v in os.environ.items() if not k.startswith(("PHL_", "PUCK_", "ASTRA_"))}
            env.update(
                PHL_RINK="s5",
                PHL_EXPECT_CTU=self.version,
                PUCK_TUNER="s5",
                MONO_PATH=str(self.runtime / "Plugins"),
                PUCK_TEAM_ID=key,
                PUCK_TEAM_OUTPUT=str(self.log.parent),
                PUCK_TEAM_PORT=str(channel.getsockname()[1]),
            )
            cmd = [
                str(self.runtime / "Puck.exe"),
                "-batchmode",
                "-noaudio",
                "-nographics",
                "-job-worker-count",
                "2",
                "-logFile",
                str(self.log),
            ]
            self.proc = subprocess.Popen(
                cmd,
                env=env,
                cwd=self.runtime,
                creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
            )
            try:
                deadline = time.monotonic() + 60
                while self.proc.poll() is None and time.monotonic() < deadline:
                    try:
                        self.pipe, _ = channel.accept()
                    except socket.timeout:
                        continue
                    self.pipe.settimeout(35)
                    self.pipe.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    if read(self.pipe, 32) != key.encode():
                        raise ValueError("Unexpected local connection.")
                    (dt,) = struct.unpack("<f", read(self.pipe, 4))
                    if not abs(dt - 0.01) < 1e-6:
                        raise ValueError("Expected 100 Hz CTU physics.")
                    return self
                raise RuntimeError(f"Offline host failed to start. See {self.log}")
            except BaseException:
                self.close()
                raise

    def close(self):
        if self.pipe is not None:
            try:
                self.pipe.sendall(struct.pack("<i", 0))
            except OSError:
                pass
            self.pipe.close()
            self.pipe = None
        if self.proc:
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                self.proc.wait(timeout=10)

    def __exit__(self, *exc):
        self.close()
        if exc[0] is None:
            self.proof = self.certify()

    def certify(self):
        log = self.log.read_text(encoding="utf-8", errors="replace")
        final = re.search(r"CTU done s5 (\d+) ticks, (\d+)/(\d+) mass pairs, .*? cage ([\d.]+)", log)
        if (
            self.proc.returncode
            or "Exception:" in log
            or not final
            or f"CTU {self.version} s5 hooks 19, server physics True, listening False" not in log
            or "CTU registry meshes 40 puck 2" not in log
            or "CTU tick 25" not in log
        ):
            raise ValueError(f"Missing evidence for CTU S5. See {self.log}")
        ticks, adjusted, pairs = map(int, final.groups()[:3])
        expected = (self.tick * 10 + 1) // 3
        # Each new leg first settles the neutral skaters for 55 ticks.
        if ticks != expected + 55 or adjusted != pairs or final[4] != "1.05000":
            raise ValueError(f"Clock, contact or net scale check failed. See {self.log}")
        return dict(ticks=expected, massPairs=pairs, scale=float(final[4]), hooks=19)
