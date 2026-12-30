"""The pretended graphics card stops where a real one stops, and goes on where a real one goes on. Everything runs in one child process."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
import subprocess
import sys

BEGIN = """
import copy, io, threading, torch
import numpy as np
from torch import nn
c, h = torch.ones(3, 4, device="cuda"), torch.ones(3, 4)
index, long = torch.arange(2), torch.zeros(3, dtype=torch.long)
net = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8), nn.Tanh(), nn.Linear(8, 2))
"""
# Mistakes that nobody sees on a processor. Each must stop with one of these words
STOPS = {
    "c + h": "same device", "h * c": "same device", "torch.cat([c, h])": "same device", "torch.stack([c[0, 0], torch.tensor(1.)])": "same device",
    "t = torch.zeros(()); t += c.sum()": "same device", "h[index.to('cuda')]": "indices", "c[index] = h[:2]": "same device",
    "torch.gather(c, 1, torch.zeros(3, 1, dtype=torch.long))": "same device", "torch.where(c > 0, c, torch.zeros(3, 4))": "same device",
    "net.to('cuda')(h)": "same device", "net(c)": "same device", "nn.functional.cross_entropy(net.to('cuda')(c), long)": "same device",
    "nn.GRU(4, 5).to('cuda')(c[None], torch.zeros(1, 3, 5))": "same device",
    "c.numpy()": "Tensor.cpu()", "np.asarray(c)": "Tensor.cpu()", "np.ones(3)[None] @ c.numpy()": "Tensor.cpu()",
    "torch.rand(3, device='cuda', generator=torch.Generator())": "generator", "torch.multinomial(c, 1, generator=torch.Generator())": "generator",
    "torch.rand(3, generator=torch.Generator('cuda'))": "generator", "torch.zeros(3, device='cuda:1')": "ordinal",
    "b = io.BytesIO(); torch.save(torch.get_rng_state(), b); b.seek(0); torch.set_rng_state(torch.load(b, map_location='cuda'))": "RNG state",
    "torch.cuda.set_per_process_memory_fraction(1)": "float", "f = lambda: c + h; t = threading.Thread(target=f); t.start(); t.join(); f()": "same device",
    # In half precision some results have 32 bits on a card and 16 on a processor
    "with torch.autocast('cuda', torch.bfloat16): x = net.to('cuda')(c); x[index] = x.softmax(1)[index]": "dtype",
    "with torch.autocast('cuda', torch.bfloat16): nn.GRU(2, 5).to('cuda')(net.to('cuda')(c)[None])": "same dtype",
    "nn.GRU(4, 5).to('cuda').eval()(c[None])[0].sum().backward()": "training mode",
    "net.to('cuda').bfloat16()(c)": "same dtype",
}
WORKS = """
assert torch.cuda.is_available() and str(c.device) == "cuda:0" and c.is_cuda and not h.is_cuda
assert all(str(x.device) == "cuda:0" for x in (c * 2, 2 * c, c * torch.tensor(2.), c[index], c.T, c.max(1).values, c.unbind(0)[1], *c, torch.zeros_like(c),
           c.new_zeros(2), torch.as_tensor(np.ones(2), device="cuda"), torch.tensor([1.], device=c.device), h.to(c), h.cuda(), torch.einsum("ij,kj->ik", c, c)))
assert all(str(x.device) == "cpu" and type(x) is torch.Tensor for x in (c.cpu(), c.to("cpu"), torch.zeros_like(c, device="cpu"), torch.from_numpy(np.ones(2))))
c[0] = h[0]; h[0] = c[0]; h.copy_(c)                                       # whole pieces may cross
x = h.to("cuda"); x[:] = 5; assert h.max() == 1; y = x.cpu(); y[:] = 7; assert x.max() == 5     # and they are copies
assert float(c.sum()) == 12 and c.sum().item() == 12 and c.tolist()[0] == [1.] * 4 and bool((c > 0).all())
first = next(net.parameters()); net.to("cuda"); assert first is next(net.parameters()) and first.is_cuda and isinstance(first, nn.Parameter)
opt, was = torch.optim.AdamW(net.parameters(), lr=.01, fused=True), first.detach().clone()
gru = nn.GRU(4, 5, batch_first=True).to("cuda"); gru.flatten_parameters(); assert gru(c[None])[1].is_cuda
for _ in range(3):
    with torch.autocast("cuda", torch.bfloat16):
        loss = nn.functional.cross_entropy(net(c), long.to("cuda", non_blocking=True))
    opt.zero_grad(); loss.backward(); assert first.grad.is_cuda; nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
assert (first != was).any()
slow = copy.deepcopy(net).eval().requires_grad_(False); assert next(slow.parameters()).is_cuda and slow(c).is_cuda
torch._foreach_lerp_(list(slow.parameters()), list(net.parameters()), .1)
b = io.BytesIO(); torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state(), n=3), b); raw = b.getvalue()
for place in None, "cuda", "cpu":
    s = torch.load(io.BytesIO(raw), map_location=place, weights_only=True)
    assert s["net"]["0.weight"].is_cuda == (place != "cpu") and s["rng"].is_cuda == (place == "cuda") and s["n"] == 3
    net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); net(c).sum().backward(); opt.step()
dice = torch.Generator("cuda").manual_seed(1); assert torch.rand(3, device="cuda", generator=dice).is_cuda and torch.multinomial(c, 1, generator=dice).is_cuda
seen = []; t = threading.Thread(target=lambda: seen.append(torch.ones(2, device="cuda").is_cuda)); t.start(); t.join(); assert seen == [True]
from torch.utils._python_dispatch import TorchDispatchMode
class Spy(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket.__name__ in ("mm", "addmm", "bmm"):
            seen.append(args[-1].dtype)
        return func(*args, **(kwargs or {}))
seen = []
with Spy():                                             # products in half precision are done with 32 bits, forwards and backwards. See Round
    with torch.autocast("cuda", torch.bfloat16):
        x = net(c); y, z = x @ x.T, torch.einsum("ij,kj->ik", x, x)
    assert y.dtype == z.dtype == torch.bfloat16 and y.is_cuda; (y + z).float().sum().backward()
assert len(seen) > 9 and set(seen) == {torch.float32}, seen
import subprocess, sys
assert subprocess.run([sys.executable, "-c", "import torch; torch.ones(2, device='cuda') + torch.ones(2)"], stderr=subprocess.DEVNULL).returncode == 1
assert subprocess.run([sys.executable, "-c", "import torch; torch.ones(2, device='cuda') + 1"], stderr=subprocess.DEVNULL).returncode == 0
"""


@skipUnless(find_spec("torch") and find_spec("numpy"), "PyTorch is not installed")
class PretendCard(TestCase):
    def test_it_stops_and_goes_on_like_a_real_card(self):
        lines = [BEGIN, "from copy import deepcopy", "for code, word in stops.items():", "    try:",
                 "        exec(code, dict(globals(), net=deepcopy(net)))", "    except (RuntimeError, TypeError) as e:",
                 "        assert word in str(e), (code, str(e))", "    else:", "        raise SystemExit('Nobody noticed: ' + code)", WORKS]
        with TemporaryDirectory() as folder:
            script = Path(folder, "script.py")
            script.write_text(f"stops = {STOPS!r}\n" + "\n".join(lines), encoding="utf-8")
            run = subprocess.run([sys.executable, "-m", "tools.pretend_card", str(script)], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr[-3000:])


if __name__ == "__main__":
    from unittest import main
    main()
