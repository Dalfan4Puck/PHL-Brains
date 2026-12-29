"""Play human steering through the approximate rink and compare pure coasting."""
from math import hypot
from statistics import mean, median, quantiles
from phl_brains.challenge.data import HZ, LAST, START, clips
from phl_brains.challenge.motion import Skates


def measure(clip):
    k = clip.focus
    players = [clip.frame(t).players[k] for t in range(START-1, LAST+1)]
    old, first, *rest = players
    me = Skates.start(old, first, clip.hands[k])
    for b in players[1:-1]:
        me.step(dict(strafe=b.strafe, drive=b.drive, brake=b.brake, sprint=b.sprint,
                     pivot=b.pivot, roll=b.roll, pitch=40, yaw=0))
    dt = (LAST - START) / HZ
    end = rest[-1]
    return (hypot(me.body.x - end.x, me.body.z - end.z),
            hypot(first.x + dt*first.vx - end.x, first.z + dt*first.vz - end.z))


def main():
    scores = list(map(measure, clips("dev")))
    print(f"Body position error at 600 ms | {len(scores)} development races")
    for label, distances in zip(("Replay inputs", "Coasting"), zip(*scores)):
        p90 = quantiles(distances, n=10, method="inclusive")[8]
        print(f"{label:14} mean {mean(distances):.3f} m  median {median(distances):.3f} m  p90 {p90:.3f} m")


if __name__ == "__main__":
    main()
