"""The local editor and the match host use this same bounded interpreter.

An entry is a JSON document. It cannot select modules, read files, name
objects, invoke methods, run Python or supply a model loader.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import operator
import re

from .sensors import BUTTONS, CONTROLS, FIELDS, FORMAT, LIMIT, MEMORY


class BrainError(ValueError):
    """A short, printable entry error, without the uploaded content."""


def _object(pairs):
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise BrainError("Remove duplicate JSON keys.")
    return obj


def _bad_number(_):
    raise BrainError("Use finite decimal numbers.")


def parse_json(blob: bytes | str, limit: int = LIMIT):
    """Bound and strictly parse JSON, including duplicate object keys."""
    if not isinstance(blob, (bytes, str)) or not blob or len(blob) > limit:
        raise BrainError(f"Supply a non-empty JSON file up to {limit} bytes.")
    try:
        if isinstance(blob, bytes):
            blob = blob.decode("utf-8-sig")
        elif len(blob.encode("utf-8")) > limit:
            raise BrainError("The encoded file is too large.")
        # Limit containers before invoking a recursive parser. Brackets in
        # strings do not count. json.loads checks the exact JSON structure.
        level = 0
        quoted = escaped = False
        for ch in blob:
            if escaped:
                escaped = False
            elif quoted and ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = not quoted
            elif not quoted and ch in "[{":
                level += 1
                if level > 24:
                    raise BrainError("This file nests too deeply.")
            elif not quoted and ch in "]}":
                level -= 1
        return json.loads(blob, object_pairs_hook=_object, parse_constant=_bad_number)
    except BrainError:
        raise
    except json.JSONDecodeError as e:
        raise BrainError(f"Invalid JSON at line {e.lineno}, column {e.colno}.") from None
    except (ValueError, UnicodeError, OverflowError, RecursionError):
        raise BrainError("Supply a UTF-8 JSON file with ordinary decimal numbers.") from None


def _number(x):
    if type(x) not in (float, int) or not -10_000 <= x <= 10_000:
        raise BrainError("Use numbers between -10000 and 10000.")
    return float(x)


def _keys(x, required, optional=()):
    if type(x) is not dict or not set(required) <= x.keys() <= set(required) | set(optional):
        raise BrainError("Check the object fields. Expected " + ", ".join(required) +
                         (". Optional fields include " + ", ".join(optional) if optional else "") + ".")


def _clip(x):
    return max(-10_000., min(10_000., float(x)))


def _div(a, b):
    return a / b if abs(b) > .000001 else 0.


# Operator, arity and implementation are fixed by the host.
OPS = {
    "+": (2, operator.add), "-": (2, operator.sub), "*": (2, operator.mul),
    "/": (2, _div), "min": (2, min), "max": (2, max), "abs": (1, abs),
    "neg": (1, operator.neg), "sin": (1, math.sin), "cos": (1, math.cos),
    "atan2": (2, math.atan2), "hypot": (2, math.hypot), "tanh": (1, math.tanh),
    "sqrt": (1, lambda x: math.sqrt(max(x, 0.))),
    "<": (2, operator.lt), ">": (2, operator.gt), "<=": (2, operator.le),
    ">=": (2, operator.ge), "==": (2, operator.eq),
    "and": (2, lambda x, y: x > 0 and y > 0), "or": (2, lambda x, y: x > 0 or y > 0),
    "not": (1, lambda x: x <= 0), "if": (3, lambda x, y, z: y if x > 0 else z),
    "clip": (3, lambda x, low, high: max(low, min(x, high))),
}


def _read(expr, env):
    if type(expr) is str:
        return env[expr]
    if type(expr) is float:
        return expr
    op, children = expr
    return _clip(op(*(_read(child, env) for child in children)))


class _Compiler:
    def __init__(self):
        self.left = 512
        self.fields = set(FIELDS) | {f"mem.{i}" for i in range(MEMORY)}

    def expression(self, node, depth=0):
        self.left -= 1
        if self.left < 0 or depth > 12:
            raise BrainError("Use at most 512 expression nodes and 12 levels.")
        if type(node) is str:
            if node not in self.fields:
                raise BrainError("Unknown observation, memory cell or network output.")
            return node
        if type(node) is not list:
            return _number(node)
        if not node or type(node[0]) is not str or node[0] not in OPS:
            raise BrainError("Use an operator from the reference.")
        arity, op = OPS[node[0]]
        if len(node) != arity + 1:
            raise BrainError(f"{node[0]} needs {arity} arguments.")
        return op, tuple(self.expression(n, depth + 1) for n in node[1:])

    def network(self, net):
        _keys(net, ("inputs", "layers"))
        src, stack = net["inputs"], net["layers"]
        if (type(src) is not list or not 1 <= len(src) <= 32 or
                type(stack) is not list or not 1 <= len(stack) <= 3):
            raise BrainError("Use 1 to 32 inputs and 1 to 3 dense layers.")
        inputs = tuple(self.expression(n) for n in src)
        width = len(inputs)
        layers = []
        for layer in stack:
            _keys(layer, ("weights", "bias", "activation"))
            weights, bias, act = layer["weights"], layer["bias"], layer["activation"]
            if (act not in ("tanh", "relu", "linear") or type(weights) is not list or
                    type(bias) is not list or not 1 <= len(bias) <= 32 or
                    len(weights) != len(bias) or
                    any(type(row) is not list or len(row) != width for row in weights)):
                raise BrainError("Check the layer dimensions and activation. Maximum width is 32.")
            rows = tuple(tuple(_number(n) for n in row) for row in weights)
            layers.append((rows, tuple(_number(b) for b in bias), act))
            width = len(bias)
        self.fields.update(f"net.{i}" for i in range(width))
        return inputs, tuple(layers)

    def build(self, obj):
        _keys(obj, ("format", "name", "rules"), ("network", "memory"))
        if obj["format"] != FORMAT:
            raise BrainError("Expected format " + FORMAT + ".")
        name = obj["name"]
        if (type(name) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}", name)
                or name != name.strip()):
            raise BrainError("Use a short brain name with 1 to 40 letters, numbers, spaces, . _ or -.")
        network = self.network(obj["network"]) if "network" in obj else None
        self.fields.update("out." + k for k in CONTROLS)
        if type(obj["rules"]) is not list or len(obj["rules"]) > 32:
            raise BrainError("Supply a list with at most 32 rules.")
        rules = []
        for index, rule in enumerate(obj["rules"], 1):
            try:
                _keys(rule, ("set",), ("when",))
                changes = rule["set"]
                if type(changes) is not dict or not changes or not changes.keys() <= set(CONTROLS):
                    raise BrainError("Choose one or more skater controls.")
                rules.append((self.expression(rule.get("when", 1)),
                              tuple((k, self.expression(v)) for k, v in sorted(changes.items()))))
            except BrainError as error:
                raise BrainError(f"Rule {index}. {error}") from None
        cells = obj.get("memory", {})
        if type(cells) is not dict or not cells.keys() <= {str(i) for i in range(MEMORY)}:
            raise BrainError("Memory keys must be digits from 0 to 7.")
        memory = tuple((int(k), self.expression(v)) for k, v in sorted(cells.items()))
        encoded = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if len(encoded) > LIMIT:
            raise BrainError("The canonical file is too large.")
        return Brain(name, encoded, hashlib.sha256(encoded).hexdigest(), tuple(rules), memory, network)


def _control(key, v):
    if key in BUTTONS:
        return float(v >= .5)
    if key == "pitch":
        return max(-25., min(v, 80.))
    if key == "yaw":
        return max(-92.5, min(v, 92.5))
    high = 4 if key == "roll" else 1
    return math.copysign(min(high, math.floor(abs(v) + .5)), v)


@dataclass(frozen=True)
class Result:
    controls: dict[str, float]
    memory: tuple[float, ...]
    assigned: frozenset[str]
    fired: tuple[int, ...]


@dataclass(frozen=True)
class Brain:
    name: str
    canonical: bytes
    digest: str
    rules: tuple
    memory: tuple
    network: tuple | None

    def step(self, observation: dict, memory=(0.,) * MEMORY) -> Result:
        """One 30 Hz decision. Keep the returned memory only for this skater and leg."""
        if observation.keys() != set(FIELDS) or len(memory) != MEMORY:
            raise BrainError("Expected a complete skater observation and eight memory cells.")
        env = {k: _number(observation[k]) for k in FIELDS}
        env.update((f"mem.{i}", _number(value)) for i, value in enumerate(memory))
        if self.network:
            src, layers = self.network
            x = [_read(k, env) for k in src]
            for weights, bias, activation in layers:
                x = [_clip(b + sum(i * j for i, j in zip(row, x)))
                     for row, b in zip(weights, bias)]
                if activation == "tanh":
                    x = [math.tanh(v) for v in x]
                elif activation == "relu":
                    x = [max(v, 0.) for v in x]
            env.update((f"net.{i}", v) for i, v in enumerate(x))
        assigned, fired = set(), []
        out = {k: _control(k, env["base." + k]) for k in CONTROLS}
        env.update(("out." + k, v) for k, v in out.items())
        for index, (when, changes) in enumerate(self.rules, 1):
            if _read(when, env) <= 0:
                continue
            fired.append(index)
            # Each rule reads one snapshot, even if JSON keys are reordered.
            patch = {key: _control(key, _read(expr, env)) for key, expr in changes}
            assigned.update(patch)
            out.update(patch)
            env.update(("out." + k, v) for k, v in patch.items())
        new = list(memory)
        for index, expr in self.memory:
            new[index] = _read(expr, env)
        return Result(out, tuple(new), frozenset(assigned), tuple(fired))


def compile_brain(source: bytes | str) -> Brain:
    """Validate before accepting an entry and again before playing a match."""
    return _Compiler().build(parse_json(source))
