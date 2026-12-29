"""Match receipts bind each observation and the evaluated public decisions."""

import hashlib
import json


def decision_line(result):
    row = (result.controls, result.memory, sorted(result.assigned), result.fired)
    return json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"


class Fingerprints:
    def __init__(self):
        self.inputs = hashlib.sha256()
        self.decisions = hashlib.sha256()

    def append(self, raw, result):
        self.inputs.update(raw)
        self.decisions.update(decision_line(result))

    def seal(self):
        return dict(observations=self.inputs.hexdigest(), decisions=self.decisions.hexdigest())
