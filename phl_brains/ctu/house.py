"""Rebuild the frozen inference graph using numeric parameters only.

Layout is a fixed, hash-checked part of this package. It specifies the exact
module and layer wiring. The release contains arrays only, with identical
tensors stored once. Each bench owns independent recurrent and planning state.
No participant can choose a class, import, artifact or model path.
"""

import json
import random
from collections import deque
from functools import lru_cache
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from . import assets


def setup():
    torch.set_num_threads(1)
    random.seed(43)
    np.random.seed(43)
    torch.manual_seed(43)


@lru_cache(None)
def _class(name):
    if name == "types.SimpleNamespace":
        return SimpleNamespace
    module, symbol = name.rsplit(".", 1)
    if module.startswith("torch.nn.modules."):
        cls = getattr(import_module(module), symbol)
        if not issubclass(cls, nn.Module):
            raise ValueError("Expected a neural layer")
        return cls
    return getattr(import_module(".roster." + module, __package__), symbol)


def _load(layout, arrays):
    ready = {}

    def unpack(entry):
        if not isinstance(entry, list):
            return entry
        tag, value, *extra = entry
        if tag == "ref":
            return build(value)
        if tag == "array":
            return arrays[value]
        if tag == "tensor":
            return torch.from_numpy(arrays[value])
        if tag == "seed":
            return torch.Generator().manual_seed(value)
        if tag == "function" and value == "torch._C._nn.gelu":
            return nn.functional.gelu
        if tag == "method" and extra == ["plan"]:
            return unpack(value).plan
        raise ValueError("Unexpected model field")

    def build(i):
        if i in ready:
            return ready[i]
        kind, value, *rest = layout[i]
        if kind == "dict":
            result = {unpack(k): unpack(v) for k, v in value}
        elif kind == "list":
            result = [unpack(v) for v in value]
        elif kind == "tuple":
            result = tuple(unpack(v) for v in value)
        elif kind == "deque":
            result = deque((unpack(v) for v in value), maxlen=rest[0])
        elif kind in ("nn", "object"):
            cls = _class(value)
            result = cls.__new__(cls)
            ready[i] = result
            if kind == "nn":
                nn.Module.__init__(result)
            for key, field in rest[0].items():
                object.__setattr__(result, key, unpack(field))
            if kind == "nn":
                for key, layer in rest[1].items():
                    result.add_module(key, unpack(layer))
                for key, tensor in rest[2].items():
                    param = unpack(tensor)
                    if param is not None:
                        param = nn.Parameter(param, requires_grad=False)
                    result.register_parameter(key, param)
                for key, tensor in rest[3].items():
                    result.register_buffer(key, unpack(tensor))
                if isinstance(result, nn.GRU):
                    result._all_weights = [list(rest[2])]
                    result._flat_weights_names = list(rest[2])
                    result._init_flat_weights()
                if result.training:
                    raise ValueError("Unexpected training layer")
        else:
            raise ValueError("Unknown layout record")
        ready[i] = result
        return result

    return build(0)


def load(path=None):
    setup()
    file = assets.weights(path)
    layout = json.loads(assets.LAYOUT_FILE.read_bytes())
    with np.load(file, allow_pickle=False) as blob:
        arrays = {key: blob[key] for key in blob.files}
    if len(arrays) != 2178 or any(
        x.dtype.kind not in "fi" or not np.isfinite(x).all() for x in arrays.values()
    ):
        raise ValueError("Invalid inference weights")
    team = _load(layout, arrays)
    red, blue = team.skating.benches
    if any(
        getattr(red, key) is getattr(blue, key) for key in ("look", "skill", "reader", "passing", "hands")
    ):
        raise ValueError("Shared player state")
    if set(team.keeper_trial.players) != {4, 9}:
        raise ValueError("Both house goalies are required")
    return team
