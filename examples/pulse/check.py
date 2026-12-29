"""Frozen G85–89 checks for the decisions to carry and to shoot."""

import numpy as np
from examples.release import moving
from . import power, timing, handles, swings, transfer, release


def handling(nets, style):
    d = handles()
    keep = d["game"] >= 85
    y = d["outcomes"][keep]
    idx = transfer.pick(transfer.predict(nets, transfer.inputs(d["obs"][keep])), style)
    return y[:, 1], y[np.arange(len(y)), idx]


def timing_report(nets):
    print("Timing · 428 carries · 7 motions from each")
    print("mean control, close, late control, joint side change, both faces")
    for style in (1, 2):
        prior, chosen = handling(nets, style)
        if style == 1:
            print("fixed", np.round(prior.mean(0)[[0, 1, 2, 4, 6]], 4))
        print("active" if style == 1 else "speed", np.round(chosen.mean(0)[[0, 1, 2, 4, 6]], 4))


def calibration(nets):
    d = swings()
    keep = d["game"] >= 85
    x = release.inputs(d["obs"][keep], d["arms"][keep, None], d["spin"][keep])
    r = d["outcomes"][keep]
    truth = np.stack((r[:, 2], r[:, 3], r[:, 2] * (r[:, 5] >= 32)), axis=1)
    old = moving.predict(x[:, :, :108], moving.weights("film")).mean(0)[:, 0, 2:5]
    new = moving.predict(x, nets).mean(0)[:, 0, 2:5]
    return truth, old, new


def choices(nets, style=2):
    d = moving.data()
    keep = d["game"] >= 85
    obs, arms = d["obs"][keep], d["arms"][keep]
    x = release.inputs(obs, arms, d["spin"][keep])
    pred = moving.predict(x, nets)
    best = release.rank(pred, obs, arms, style).argmax(1)
    return d["source"][keep], d["outcomes"][keep][np.arange(len(best)), best]


def power_report(nets):
    truth, old, new = calibration(nets)
    print("After a transfer · same 1417 swings · on target, placed, hard on target")
    print("Actual", truth.mean(0).round(4))
    for name, p in (("Film", old), ("Pulse", new)):
        print(name, p.mean(0).round(4), "Brier", np.mean((truth - p) ** 2, 0).round(4))
    print("Original moving bank · 22 measured choices per pose")
    print("name, starts, on, placed, hard on target, hard placed, hard on target within 180 ms")
    for name in ("film", "mixed", "pulse"):
        if name == "pulse":
            src, y = choices(nets)
        else:
            src, _, y = moving.replay(name)
        for k, source in ((1, "shot"), (2, "carry")):
            r = y[src == k]
            hard = (r[:, 2] > 0) & (r[:, 5] >= 32)
            print(
                name,
                source,
                len(r),
                int(sum(r[:, 2])),
                int(sum(r[:, 3])),
                int(sum(hard)),
                int(sum(hard * r[:, 3])),
                int(sum(hard & (r[:, 7] <= 18))),
            )


def main():
    timing_report(timing())
    power_report(power())


if __name__ == "__main__":
    main()
