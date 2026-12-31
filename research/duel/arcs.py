"""Short counterfactuals only. Use the repository's fitted rink, never the match scoreboard."""

import torch
from research.brain.rink import Rink, TIMING


class Branches(Rink):
    def _in(self, a):
        if isinstance(a, list) and a == [0.0, 0, 1] and "z_axis" in self.__dict__:
            return self.z_axis
        return super()._in(a)


class Steps:
    """Replay one 30 Hz decision with 3 or 4 fixed substeps. Own the static storage."""

    def __init__(self, count, device="cuda", graph=True):
        self.ice = ice = Branches(count, device=device, noise=False)
        ice.z_axis = torch.tensor([0.0, 0.0, 1.0], device=device)
        self.keys = torch.zeros(count, 2, 4, 8, device=device)
        self.goalies = torch.zeros(count, 2, 12, device=device)
        self.static = dict(ice.s)
        self.graph = {}
        if graph and ice.device.type == "cuda":
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.advance()
                for n in (3, 4):
                    ice.t = TIMING.index(n)
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        self.advance()
                    self.graph[n] = g
            torch.cuda.current_stream().wait_stream(stream)

    def advance(self):
        ice = self.ice
        ice.step(self.keys, self.goalies)
        for k, buffer in self.static.items():
            if ice.s[k] is not buffer:
                buffer.copy_(ice.s[k])
        ice.s.update(self.static)

    def reset(self, b, f, aim):
        state = self.ice.tape(b, f, aim)
        for k, v in state.items():
            self.static[k].copy_(v)

    def run(self, inputs, k):
        self.keys[:, :, 0] = inputs
        n = TIMING[k % 3]
        if n in self.graph:
            self.graph[n].replay()
        else:
            self.ice.t = k
            self.advance()
        return self.ice
