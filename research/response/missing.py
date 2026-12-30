"""Learn the missing-lineup correction in the visual encoder from LEVEL-1.
No player position is synthesized at inference. Never active on a populated rink.
"""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from research.brain import net, see

ARCHIVE = "c1281f13942ef961c4d50f45bc18c6eba5ee29a76ae7e8a4ef0543b11a1b7c4f"
BLANK = np.array(see.BLANK, "f")
FEATURES = 152


def snapshot(archive, d, rng):
    with np.load(io.BytesIO(archive.read(d)), allow_pickle=False) as q:
        p, b, f, h, r = [q[k] for k in ("puck", "body", "flag", "hand", "roles")]
    at = np.asarray(see.SEATS)
    if not (r[4] == r[9] == 3):
        return
    # Sample current interactions, keeping no future labels or future frames.
    gap = np.linalg.norm(p[:, None, [0, 2]] - b[:, at, :2], axis=2)
    ok = (r[at] > 0) & (f[:, at, 3] == 0) & (np.arange(len(p))[:, None] >= 3)
    close = np.argwhere(ok & (gap < 5.0))
    far = np.argwhere(ok & (gap >= 5.0))
    pairs = np.concatenate([a[rng.permutation(len(a))[:n]] for a,n in ((close, 160), (far, 32))])
    if not len(pairs):
        return
    ids, slots = pairs.T
    n = len(ids)
    # Remove the other skaters before computing pressure. The two goalies
    # in the teacher's observation are the measured ones from this shift.
    roles = np.zeros((n, 10), "i8")
    roles[:, [4, 9]] = 3
    roles[np.arange(n), at[slots]] = 1
    args = [p[ids], b[ids], f[ids], np.repeat(h[None], n, 0), roles, b[ids-3], f[ids-3],
            ids/30, (len(p)-ids)/30]
    x = see.look(*(torch.as_tensor(v, dtype=torch.float32) for v in args))
    views = x.reshape(n, 8, FEATURES)[np.arange(n), slots]
    return views


def encode(brain, x):
    """Compare what the last attention block tells the skater with and without goalie tokens."""
    m = len(x)
    views = torch.cat([x, x])
    views[m:, 128:] = torch.from_numpy(np.tile(BLANK, 2))
    z = torch.zeros(1, 2*m, 4, FEATURES)
    z[0, :, 0] = views
    roles = torch.zeros(1, 2*m, 4, dtype=torch.long)
    roles[0, :, 0] = 1
    out = []
    h = brain.eyes[-1].register_forward_hook(lambda _, args, value: out.append(value[:, 0].detach()))
    try:
        mem = brain.start(2*m)
        shut = roles > 0
        dull = shut & (z[..., 40] == 0)
        brain(z, roles, mem, brain.before(mem), hide=shut, numb=dull)
    finally:
        h.remove()
    teacher, student = out[0].chunk(2)
    return torch.stack((student, teacher-student), 1)


@torch.no_grad()
def examples(path, brain):
    if sha256(Path(path).read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("Expected the public level-1.zip from PHL-Brains")
    train, valid = [], []
    rng = np.random.default_rng(42681)
    with ZipFile(path) as archive:
        for d in sorted(archive.namelist()):
            if not re.fullmatch("shifts/[0-9]+[.]npz", d):
                continue
            meta = json.loads(archive.read(d[:-4]+".json"))
            game = int(meta["start"].split("-")[1][1:])
            if not 59 <= game <= 104 or 85 <= game <= 89:
                continue
            x = snapshot(archive, d, rng)
            if x is None:
                continue
            if (x[:, [130,142]] >= 100).any():
                raise ValueError("Missing a goalie observation in the target")
            target = valid if game >= 99 else train
            target.append(encode(brain, x))
    return torch.cat(train), torch.cat(valid)


def network(n):
    return nn.Sequential(nn.Linear(n, 160), nn.SiLU(), nn.Linear(160, 128), nn.SiLU(), nn.Linear(128, n))


def fit(data, check, epochs=24):
    x, y = data.unbind(1)
    a, b = check.unbind(1)
    mean, sd = x.mean(0), x.std(0).clamp(min=.01)
    offset, scale = y.mean(0), y.std(0).clamp(min=.01)
    x, a = (x-mean)/sd, (a-mean)/sd
    model = network(x.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    best = float("inf")
    best_state = None
    print("train", len(y), "unseen",len(b), "empty mse", float(b.square().mean()),
          "offset", float((b-offset).square().mean()), flush=True)
    for epoch in range(epochs):
        for pos in torch.randperm(len(x)).split(256):
            pred = model(x[pos])
            loss = ((pred-(y[pos]-offset)/scale)**2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            err = float((model(a)*scale+offset-b).square().mean())
            if err < best:
                best = err
                best_state = {k:v.detach().numpy().copy() for k,v in model.state_dict().items()}
            if (epoch+1)%6 == 0:
                print("epoch",epoch+1,"mse",err,flush=True)
    print("selected",best,flush=True)
    return dict(mean=mean.numpy(),sd=sd.numpy(),offset=offset.numpy(),scale=scale.numpy(),**best_state)


def attach(brain, source, path):
    """Attach to one CPU brain. No changes when there is another player."""
    with np.load(path, allow_pickle=False) as f:
        if f['base'].tobytes()!=sha256(Path(source).read_bytes()).digest():
            raise ValueError("Correction belongs to another brain")
        mean,sd,offset,scale=[torch.from_numpy(f[k])for k in ("mean","sd","offset","scale")]
        if mean.numel() != brain.me.weight.shape[0] or any(
                not torch.isfinite(x).all() or x.shape != mean.shape for x in (mean,sd,offset,scale)
        ) or torch.any(sd <= 0):
            raise ValueError("Unexpected correction dimensions or scales")
        with torch.random.fork_rng(devices=[]):
            reg = network(len(mean))
        reg.load_state_dict({k:torch.from_numpy(f[k])for k in reg.state_dict()})
        if any(not torch.isfinite(x).all() for x in reg.state_dict().values()):
            raise ValueError("Non-finite correction")
        reg.eval()

    @torch.no_grad()
    def adjust(_, args, out):
        vacant = ~args[1][:,1:].any(dim=1)
        if not vacant.any():
            return out
        x=out[vacant,0]
        value=out.clone()
        value[vacant,0] = x + offset + scale*reg((x-mean)/sd)
        return value
    return brain.eyes[-1].register_forward_hook(adjust)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("brain", type=Path)
    p.add_argument("out", type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(65537)
    if a.out.exists():
        raise FileExistsError(a.out)
    learner=net.load(a.brain).eval()
    arrays=fit(*examples(a.archive,learner))
    base=np.frombuffer(sha256(a.brain.read_bytes()).digest(),np.uint8)
    with a.out.open('xb') as w:
        np.savez_compressed(w,base=base,**arrays)


if __name__=="__main__":
    main()
