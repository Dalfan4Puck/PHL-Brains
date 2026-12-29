from __future__ import annotations

SLOTS = (4, 9)


def apply(screens, frame, u):
    t = int(frame.f[0])
    if t != frame.f[0] or t < 0 or u.shape != (10, 12):
        raise ValueError("Wrong clock")
    result = u.copy()
    for k in screens:
        result[k] = screens[k].decide(frame, k, u[k], (10 * t + 1) // 3)
    return result
