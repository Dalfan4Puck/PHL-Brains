"""Compare two entries on the same private shift, with independent memory."""
from gzip import BadGzipFile
import zlib

from .runtime import BrainError, parse_json
from .sensors import CONTROLS, LIMIT, MEMORY

WRISTS = frozenset(("roll", "pitch", "yaw"))


def observations(stream):
    """Read one bounded binary JSONL stream in order. Blank lines may only end it."""
    try:
        for n in range(1, 902):
            line = stream.readline(LIMIT + 1)
            if not line.strip():
                rest = line + stream.read(LIMIT)
                if len(rest) <= LIMIT and not rest.strip():
                    if n == 1:
                        raise BrainError("The observation log is empty.")
                    return
            if n > 900:
                raise BrainError("Use one shift of at most 900 observations.")
            try:
                view = parse_json(line)
            except BrainError:
                view = None
            if type(view) is not dict:
                raise BrainError(f"Log line {n} is not a valid observation. Use one JSON object per line.")
            yield view
    except (EOFError, BadGzipFile, zlib.error):
        raise BrainError(f"Log line {n} cannot be read. The file is incomplete, damaged or not gzip. "
                         "Copy it again.") from None


def compare(previous, draft, stream):
    """Return control differences, not an estimate of a different score.

    A free wrist follows the host's finer substeps. Show it as None when it
    differs from a held target, even if the first sampled angle is the same.
    """
    old = new = (0.,) * MEMORY
    events = []
    counts = {k: 0 for k in CONTROLS}
    ticks = 0
    for tick, view in enumerate(observations(stream)):
        try:
            if view.get("time") != tick / 30:
                raise BrainError("Compare needs a full shift starting at zero, at 30 Hz.")
            left = previous.step(view, old)
            right = draft.step(view, new)
        except BrainError as error:
            raise BrainError(f"Log line {tick + 1}. {error}") from None
        old, new = left.memory, right.memory
        ticks += 1
        delta = {}
        for k in CONTROLS:
            a = None if k in WRISTS and k not in left.assigned else left.controls[k]
            b = None if k in WRISTS and k not in right.assigned else right.controls[k]
            if a != b:
                delta[k] = [a, b]
                counts[k] += 1
        if delta:
            events.append(dict(tick=tick, controls=delta, previous=left.fired, draft=right.fired,
                               speed=view["speed"], stamina=view["stamina"],
                               gap=view["stick.gap"], wall=view["wall.distance"],
                               pressure=view["pressure"]))
    return dict(ticks=ticks, changed=len(events), counts=counts, events=events)
