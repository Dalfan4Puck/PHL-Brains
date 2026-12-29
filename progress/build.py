"""Build or check the public scoreboard from reviewed numeric records."""

import csv
import gzip
import html
import json
import re
from argparse import ArgumentParser
from datetime import date
from io import StringIO
from pathlib import Path

from phl_brains.ctu import compare, drills, hockey, reference, viewer

from . import movement, practice, study, windows
from .collect import SLUG, verify
from .roster import ROSTER, digest_of

ROOT = Path(__file__).resolve().parent
SITE = ROOT.parent / "docs"
DATA = ROOT / "runs"
BRAIN = re.compile(r"(?:examples|research/[A-Za-z0-9._-]+)/[A-Za-z0-9._-]+\.brain\.json")
THIRTY = (
    "unresolved",
    "control",
    "keptPerMinute",
    "consistency",
    "passesPerMinute",
    "onFrame",
    "placement",
)


def csv_file(rows):
    out = StringIO()
    table = csv.DictWriter(out, fieldnames=tuple(rows[0]), lineterminator="\n")
    table.writeheader()
    table.writerows(rows)
    return out.getvalue().encode("utf8")


def public_humans():
    data = reference.saved()
    rows = []
    for g in data["games"]:
        for number, t in enumerate(g["teams"]):
            rows.append(
                dict(
                    game=g["id"],
                    build=g["build"],
                    side=number + 1,
                    **{"sample_" + k: v for k, v in t.items()},
                    **hockey.rates(t),
                )
            )
    return data["builds"], csv_file(rows)


def ledger():
    with (ROOT / "experiments.csv").open(encoding="utf8", newline="") as table:
        rows = list(csv.DictReader(table, strict=True))
    seen = set()
    for row in rows:
        if (
            row["id"] in seen
            or not SLUG.fullmatch(row["id"])
            or not re.fullmatch(r"[0-9a-f]{40}|ctu-s5-v1\.1", row["commit"])
            or row["stage"]
            not in {
                "development",
                "public test",
                "ladder",
                "skills",
                "practice",
                "control",
                "replication",
                "research",
            }
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}", row["contributor"])
            or not all(
                re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}", row[key])
                for key in ("candidate", "opponent")
            )
        ):
            raise ValueError("Check run, stage, attribution or commit in experiments.csv.")
        date.fromisoformat(row["date"])
        seen.add(row["id"])
    if not seen or seen != {p.stem for p in DATA.glob("*.json")}:
        raise ValueError("Match every run to exactly one catalog entry.")
    if {p.name[:-8] for p in DATA.glob("*.json.gz")} != seen:
        raise ValueError("Match every run to exactly one coordinate film.")
    return rows


def source(digest, who):
    """The named entry from the roster, or any other committed brain, with this digest."""
    for player in ROSTER.values():
        if digest_of(player) == digest:
            return player
    home = ROOT.parent
    files = [*home.glob("examples/*.brain.json"), *home.glob("research/*/*.brain.json")]
    for name in sorted(filter(BRAIN.fullmatch, (p.relative_to(home).as_posix() for p in files))):
        try:
            if digest_of(str(home / name)) == digest:
                return name
        except ValueError:
            continue
    raise ValueError(
        f"Add the brain for {who} as research/<folder>/<name>.brain.json. No public brain has digest "
        f"{digest[:12]}. Use letters, digits, - and _ in both names."
    )


def record(meta, doc, movies=None):
    s = doc["spec"]
    summary = doc["summary"]
    starts = [v[0] for v in s["starts"]]
    if meta["commit"] == "ctu-s5-v1.1" and (
        meta["contributor"] != "Dalfan4Puck"
        or s["runner"] != "1d405773ad8c14bf721a5b1eb36bd7d3487a9f5d95b5cfdb622bea96f390f7a7"
        or s["human"] != "862cc39eba21009b4d505b5e10b7153f11b5a58452c31641e062c270808ea188"
    ):
        raise ValueError("Wrong release, contributor or reference for the tagged baseline.")
    for i, key in enumerate(("candidate", "opponent")):
        player = ROSTER.get(meta[key])
        if player and s["brains"][i] != digest_of(player):
            raise ValueError("The named starter does not match the brain digest.")
    required = {"development": ("D", 6), "public test": ("T", 18)}.get(meta["stage"])
    if required:
        prefix, n = required
        if (
            starts != [f"{prefix}{i:02d}" for i in range(1, n + 1)]
            or s["frames"] != 900
            or s["mode"] != "5v5"
        ):
            raise ValueError("Wrong schedule for full-line results.")
    if meta["stage"] == "practice":
        if (
            s["mode"] not in {m for m, _, _ in drills.LADDER if m not in ("1v0", "1v0-g", "5v5")}
            or starts != [f"D{i:02d}" for i in range(1, 7)]
            or s["frames"] != 900
        ):
            raise ValueError("Wrong schedule for the six practice starts.")
    if meta["stage"] == "skills":
        if not s["solo"] or starts != [f"S{i:02d}" for i in range(1, 7)] or s["frames"] != 360:
            raise ValueError("Wrong schedule for the six solo starts.")
    if meta["stage"] == "ladder":
        schedule = {mode: ids for mode, ids, _ in drills.LADDER}
        if tuple(starts) != schedule.get(s["mode"]) or s["frames"] != 360:
            raise ValueError("Wrong schedule for the standard 12 s drill ladder.")
    highlights = []
    for index, leg in enumerate(doc["legs"]):
        for e in leg["events"]:
            if e["event"] != "shot":
                continue
            highlights.append(
                dict(
                    shift=index,
                    start=leg["start"],
                    actor=(e["actor"] // 5) ^ (index % 2),
                    time=e["tick"] / 100,
                    depth=e["depth"],
                    speed=e["speed"],
                    result=e["result"],
                    xy=[round(e["xy"][0] * (1 if e["actor"] < 5 else -1), 3), e["xy"][1]]
                    if e["xy"]
                    else None,
                    target=e["onTarget"],
                    placed=e["placed"],
                    corner=e["corner"],
                )
            )
    for i, team in enumerate(summary["teams"]):
        on_frame = [h for h in highlights if h["actor"] == i and h["target"]]
        if (
            len(on_frame) != team["targets"]
            or any(h["placed"] and h["xy"] is None for h in on_frame)
            or sum(h["placed"] for h in on_frame) != team["placed"]
            or sum(h["corner"] for h in on_frame) != team["corners"]
        ):
            raise ValueError("Shot map and team counts disagree.")
    direct = [sum(h["result"] == "goal" and h["actor"] == j for h in highlights) for j in (0, 1)]
    if any(n > g for n, g in zip(direct, summary["goals"], strict=True)):
        raise ValueError("More goals credited to a shot than goals on the board.")
    row = dict(
        meta,
        direct=direct,
        entries=[
            source(s["brains"][i], f"{meta[key]} in {meta['id']}")
            for i, key in enumerate(("candidate", "opponent"))
        ],
        mode=s["mode"],
        game=s["game"],
        ctu=s["ctu"],
        runner=s["runner"],
        brains=s["brains"],
        weight=s["weights"],
        environment=s["environment"],
        pairs=summary["pairs"],
        goals=summary["goals"],
        seconds=summary["seconds"],
        cap=s["frames"] // 30,
        shifts=len(doc["legs"]),
        solo=s["solo"],
        wdl=[summary[k] for k in ("pairWins", "pairDraws", "pairLosses")],
        teams=summary["teams"],
        players=summary["forwards"],
        common=summary["common"],
        shots=highlights,
        stops=movement.summarize(movies, s["solo"]) if movies is not None else None,
        actions=sum(p["decisions"] for p in summary["forwards"]),
    )
    return row


def summary_csv(rows):
    results = []
    for r in rows:
        for i, key in enumerate(("candidate", "opponent")):
            common = r["common"][i]
            team = r["teams"][i]
            player = r["players"][i]
            results.append(
                dict(
                    id=r["id"],
                    date=r["date"],
                    stage=r["stage"],
                    contributor=r["contributor"],
                    commit=r["commit"],
                    build=r["game"],
                    ctu=r["ctu"],
                    format=r["mode"],
                    player=r[key],
                    against=r["candidate" if i else "opponent"],
                    brain=r["brains"][i],
                    starts=len(r["pairs"]),
                    cap=r["cap"],
                    goals=r["goals"][i],
                    directGoals=r["direct"][i],
                    otherGoals=r["goals"][i] - r["direct"][i],
                    conceded=None if r["solo"] else r["goals"][1 - i],
                    controlSeconds=round(team["controlTicks"] / 100, 2),
                    transfers=team["transfers"],
                    shotAttempts=team["shots"],
                    onTarget=team["targets"],
                    edgeHigh=team["placed"],
                    outside8m=team["longTargets"],
                    highCorners=team["corners"],
                    decisions=player["decisions"],
                    changed=player["changed"],
                    forwardControlSeconds=round(player["controlTicks"] / 100, 2),
                    forwardMovingSeconds=round(player["movingTicks"] / 100, 2),
                    forwardPressureSeconds=round(player["pressureTicks"] / 100, 2),
                    forwardLongestSequence=player["longestSequence"],
                    forwardBackhandSeconds=round(player["backhandTicks"] / 100, 2),
                    forwardForehandSeconds=round(player["forehandTicks"] / 100, 2),
                    forwardWallSeconds=round(player["wallTicks"] / 100, 2),
                    forwardNetSeconds=round(player["netTicks"] / 100, 2),
                    forwardStopSeconds=movement.clock(r["stops"][i]) if r["stops"] else None,
                    forwardSprintSeconds=round(player["sprintTicks"] / 100, 2),
                    **{"sample_" + k: v for k, v in common["counts"].items()},
                    **common["rates"],
                )
            )
    return csv_file(results)


def film(doc, movies, meta):
    # Keep the same renderer and data as the offline replay. Public links may
    # point straight to a recorded shift or one second before a shot.
    raw = viewer.render(doc, movies)
    marker = b"flow();maps();choose(0);requestAnimationFrame(advance);"
    if raw.count(marker) != 1:
        raise ValueError("Review the new viewer entry point.")
    start = b"""flow();maps();
const requested=new URLSearchParams(location.search);
const startAt=Number(requested.get('shift')),timeAt=Number(requested.get('time'));
choose(Number.isInteger(startAt)&&startAt>0&&startAt<=legs.length?startAt-1:0);
if(Number.isFinite(timeAt)&&timeAt>0)seek(Math.floor(timeAt*30));
requestAnimationFrame(advance);"""
    # Name the actual entries in the public replay while keeping the measured
    # JSON block untouched and the local viewer independent of the site.
    a, b = meta["candidate"], meta["opponent"]
    if not SLUG.fullmatch(meta["id"]) or not all(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,39}", v) for v in (a, b)
    ):
        raise ValueError("Invalid public entry name or link.")
    back = (
        f'<div class="eyebrow"><a style="color:var(--mint)" href="../index.html?run={meta["id"]}">'
        f"← All benchmarks</a> &nbsp; / &nbsp; A · {a} &nbsp; B · {b} &nbsp; / &nbsp; "
    )
    updated = raw.replace(marker, start).decode()
    updated = updated.replace('<div class="eyebrow">PHL Brains &nbsp; / &nbsp; ', back)
    head, data = updated.split('<script type="application/json" id="data">', 1)
    payload, code = data.split("</script>", 1)

    def labels(chunk):
        names = {"Candidate": a, "Baseline": b, "Opponent": b}
        return re.sub(r"\b(Candidate|Opponent|Baseline)\b", lambda m: names[m[0]], chunk)

    code = code.replace(
        'by("shift").textContent=!leg.goal?',
        'by("shift").textContent=solo?(leg.goal?"Goal":"No goal"):!leg.goal?',
    )
    return (
        labels(head) + '<script type="application/json" id="data">' + payload + "</script>" + labels(code)
    ).encode()


def width(text):
    """Rough length of bold sans text, measured in font sizes."""
    return sum(
        0.3 if c in "fijlrt .-" else 0.9 if c in "mwMW" else 0.72 if c.isupper() else 0.6 for c in text
    )


def shorten(text, room):
    if width(text) <= room:
        return text
    while width(text) > room - 1:
        text = text[:-1]
    return text.rstrip(" ._-") + "…"


def chart(r, ranges):
    esc = html.escape
    a, b = (x["rates"] for x in r["common"])
    title = f"{r['candidate']}  {r['goals'][0]} – {r['goals'][1]}  {r['opponent']}"
    size = min(26, int(540 / width(title)))
    title = esc(title)
    desc = esc(f"{r['mode']} · {r['game']} · {r['shifts']} shifts · {r['stage']}")
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="984" height="474" viewBox="0 0 984 474" role="img" aria-labelledby="heading desc">',
        f'<title id="heading">{title}</title><desc id="desc">{desc}. Hockey results with human reference bands.</desc>',
        '<rect width="984" height="474" rx="17" fill="#101d30"/>',
        '<g fill="#edf5fa" font-family="Segoe UI,Arial,sans-serif" font-size="17">',
        f'<text x="34" y="48" font-size="{size}" font-weight="700">{title}</text>',
        f'<text x="951" y="46" text-anchor="end" fill="#aec2dc">{desc}</text>',
    ]
    for x, title, color in (
        (34, "Team measure at 30 Hz", "#b7cae1"),
        (620, shorten(r["candidate"], 17), "#68e2ce"),
        (739, shorten(r["opponent"], 6), "#ffbf6a"),
        (951, "PHL middle half", "#b7cae1"),
    ):
        align = "start" if x == 34 else "end"
        lines.append(
            f'<text x="{x}" y="93" fill="{color}" text-anchor="{align}" font-weight="600">{esc(title)}</text>'
        )
    for i, key in enumerate(THIRTY):
        band = ranges[key]
        y = 130 + i * 42
        end = 1 if key in hockey.PERCENT else 1.15 * max(band["p75"], a[key] or 0, b[key] or 0, 0.01)

        def px(v):
            return 311 + round(183 * v / end, 1)

        low, high = px(band["p25"]), px(band["p75"])
        lines += [
            f'<path d="M34 {y - 24}H950" stroke="#30425c"/>',
            f'<text x="34" y="{y}">{esc(hockey.NAMES[key])}</text>',
            f'<path d="M311 {y - 5}h183" stroke="#4b6079" stroke-width="2"/>',
            f'<rect x="{low}" y="{y - 15}" width="{max(high - low, 1):.1f}" height="20" rx="3" fill="#516884"/>',
        ]
        for values, color, x, dy in ((a, "#68e2ce", 620, -10), (b, "#ffbf6a", 739, 0)):
            v = values[key]
            lines.append(
                f'<text x="{x}" y="{y}" text-anchor="end" fill="{color}" font-weight="700">{hockey.show(key, v)}</text>'
            )
            if v is not None:
                lines.append(
                    f'<circle cx="{px(v)}" cy="{y + dy}" r="5.5" fill="{color}" stroke="#101d30"/>'
                )
        interval = " – ".join(hockey.show(key, band[k]) for k in ("p25", "p75"))
        lines.append(f'<text x="951" y="{y}" text-anchor="end" fill="#c4d5e9">{interval}</text>')
    lines += [
        '<text x="34" y="444" fill="#a8c0da" font-size="15">Shaded bands show full-strength PHL games. Each row has its own scale. Selected shifts can favor a team.</text>',
        "</g></svg>",
    ]
    return ("\n".join(lines) + "\n").encode()


def comparisons(runs, emit):
    """Generate comparisons only after the same-opponent and setup checks pass."""
    from . import change, pairs

    available = {item["id"]: item for item in runs}
    indexes, results = [], []
    with (ROOT / "comparisons.csv").open(encoding="utf8", newline="") as stream:
        plans = list(csv.DictReader(stream, strict=True))
    seen = set()
    for plan in plans:
        first, second, repeat = (plan[k] for k in ("first", "second", "repeat"))
        if (
            not first
            or first == second
            or second in seen
            or any(name not in available for name in [first, second] + ([repeat] if repeat else []))
        ):
            raise ValueError("Check the two run IDs and optional repeat in comparisons.csv.")
        seen.add(second)

        def record_file(name):
            return DATA / (name + ".json")

        a, b = available[first], available[second]
        if a["opponent"] != b["opponent"] or a["mode"] != b["mode"]:
            raise ValueError("The opponent label and format must match.")
        if b["stage"] == "control" and a["brains"] != b["brains"]:
            raise ValueError("Both entries must be identical in a control.")
        original, trial = record_file(first), record_file(second)
        extra = record_file(repeat) if repeat else None
        text = pairs.run(original, trial, extra)
        focus = second == "s5-control"
        name = "repeat.html" if focus else "compare/" + second + ".html"
        report = "control.md" if focus else "compare/" + second + ".md"
        context = "?start=D04&side=1&jump=1" if focus else "?jump=1"
        path = "../" if focus else "../../"
        label = (
            "Development repeat"
            if focus
            else f"{a['mode']} · {a['candidate']} to {b['candidate']} against {b['opponent']}"
        )
        watch = f"[Watch both runs](https://dalfan4puck.github.io/PHL-Brains/{name}{context}) · [How to compare]({path}BENCHMARK.md#repeat-the-baseline)"
        links = [
            f"[{key}](https://dalfan4puck.github.io/PHL-Brains/?run={key})"
            for key in (first, second, repeat)
            if key
        ]
        notes = ["# " + label, watch, " · ".join(links), text]
        emit(ROOT / report, ("\n\n".join(notes) + "\n").encode("utf8"))
        emit(SITE / name, change.render(original, trial))
        indexes.append(dict(plan, page=name, report=report))
        for row in pairs.table(
            compare.read(original), compare.read(trial), compare.read(extra) if extra else None
        ):
            metric = row.pop("metric")
            results.append(
                dict(
                    plan,
                    measure=metric.key,
                    unit="fraction" if metric.percent else metric.title,
                    baseline=row["original"],
                    candidate=row["trial"],
                    change=row["delta"],
                    controlChange=row["repeat"],
                    omitLow=row["low"],
                    omitHigh=row["high"],
                    usable=row["valid"],
                    starts=row["total"],
                )
            )
    if results:
        emit(ROOT / "changes.csv", csv_file(results))
    return indexes


def featured(runs):
    """The most recent 5v5 public test, or development run. The first catalog row wins a tie."""
    for stage in ("public test", "development"):
        rows = [r for r in runs if r["stage"] == stage and r["mode"] == "5v5"]
        if rows:
            return max(rows, key=lambda r: date.fromisoformat(r["date"]))


def build(check):
    human, human_csv = public_humans()
    contexts, clips = windows.read()
    pending, made = [], set()

    def emit(path, content):
        made.add(path)
        if path.exists() and path.read_bytes() == content:
            return
        if check:
            pending.append(path.name)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    runs = []
    for row in ledger():
        name = row["id"]
        doc = compare.read(DATA / (name + ".json"))
        packed = DATA / (name + ".json.gz")
        with gzip.open(packed, "rb") as stream:
            raw = stream.read(20_000_001)
        if len(raw) > 20_000_000:
            raise ValueError("Oversized coordinate file.")
        movies = json.loads(raw)
        verify(doc, movies)
        runs.append(record(row, doc, movies))
        emit(SITE / "film" / (name + ".html"), film(doc, movies, row))
        for file, page in study.examples(runs[-1], doc, movies, clips):
            emit(SITE / "study" / file, page)
    emit(ROOT / "practice.md", practice.report(practice.MODES).encode("utf8"))
    checks = comparisons(runs, emit)
    emit(ROOT / "human.csv", human_csv)
    emit(ROOT / "results.csv", summary_csv(runs))
    front = featured(runs)
    if front:
        emit(ROOT / "hockey.svg", chart(front, human[front["game"]]["ranges"]))
    payload = dict(
        human=human,
        windows=contexts,
        runs=runs,
        comparisons=checks,
        featured=(front or runs[0])["id"],
    )
    data = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    emit(SITE / "results.js", ("window.PHL_RESULTS=" + data.replace("<", "\\u003c") + ";\n").encode("utf8"))
    from examples.release import duels    # it reads this module too

    for name, content in duels.pages():
        emit(SITE / name, content)
    pages = {p for name in ("film", "study", "compare") for p in (SITE / name).glob("*.html")}
    extra = sorted(p.relative_to(SITE).as_posix() for p in pages - made)
    problems = []
    if pending:
        problems.append("Regenerate the changed files first: " + ", ".join(pending) + ".")
    if extra:
        problems.append("Delete the pages with no run: " + ", ".join(extra) + ".")
    if problems:
        raise ValueError(" ".join(problems))
    print(
        f"Verified {len(runs)} series, {sum(r['shifts'] for r in runs)} shifts and {sum(r['actions'] for r in runs):,} player decisions."
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--check", action="store_true", help="Check the committed artifacts without writing files"
    )
    args = p.parse_args()
    try:
        build(args.check)
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
