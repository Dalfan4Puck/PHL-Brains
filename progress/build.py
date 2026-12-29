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
from phl_brains.ctu.cli import entry

from . import study, windows
from .collect import SLUG, verify

ROOT = Path(__file__).resolve().parent
SITE = ROOT.parent / "docs"
DATA = ROOT / "runs"
ROSTER = {"Edge": "edge", "Rush": "rush", "House": "house"}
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
            or not re.fullmatch(r"[0-9a-f]{40}", row["commit"])
            or row["stage"]
            not in {"development", "public test", "ladder", "skills", "control", "replication", "research"}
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


def record(meta, doc):
    s = doc["spec"]
    summary = doc["summary"]
    starts = [v[0] for v in s["starts"]]
    for i, key in enumerate(("candidate", "opponent")):
        if meta[key] in ROSTER and s["brains"][i] != entry(ROSTER[meta[key]]).digest:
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
        entries=[ROSTER.get(meta[key], key + ".brain.json") for key in ("candidate", "opponent")],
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


def chart(r, ranges):
    esc = html.escape
    a, b = (x["rates"] for x in r["common"])
    title = esc(f"{r['candidate']}  {r['goals'][0]} – {r['goals'][1]}  {r['opponent']}")
    desc = esc(f"{r['mode']} · {r['game']} · {r['shifts']} shifts · {r['stage']}")
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="984" height="474" viewBox="0 0 984 474" role="img" aria-labelledby="heading desc">',
        f'<title id="heading">{title}</title><desc id="desc">{desc}. Hockey results with human reference bands.</desc>',
        '<rect width="984" height="474" rx="17" fill="#101d30"/>',
        '<g fill="#edf5fa" font-family="Segoe UI,Arial,sans-serif" font-size="17">',
        f'<text x="34" y="48" font-size="26" font-weight="700">{title}</text>',
        f'<text x="951" y="46" text-anchor="end" fill="#aec2dc">{desc}</text>',
    ]
    for x, title, color in (
        (34, "Team measure at 30 Hz", "#b7cae1"),
        (620, r["candidate"], "#68e2ce"),
        (739, r["opponent"], "#ffbf6a"),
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


def build(check):
    human, human_csv = public_humans()
    contexts, clips = windows.read()
    pending = []

    def emit(path, content):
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
        runs.append(record(row, doc))
        emit(SITE / "film" / (name + ".html"), film(doc, movies, row))
        for file, page in study.examples(runs[-1], doc, movies, clips):
            emit(SITE / "study" / file, page)
    emit(ROOT / "human.csv", human_csv)
    emit(ROOT / "results.csv", summary_csv(runs))
    alternate = next((r for r in runs if r["stage"] == "development"), None)
    featured = next((r for r in runs if r["stage"] == "public test"), alternate)
    if featured:
        emit(ROOT / "hockey.svg", chart(featured, human[featured["game"]]["ranges"]))
    payload = dict(
        human=human, windows=contexts, runs=runs, featured=featured["id"] if featured else runs[0]["id"]
    )
    data = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    emit(SITE / "results.js", ("window.PHL_RESULTS=" + data.replace("<", "\\u003c") + ";\n").encode("utf8"))
    if pending:
        raise ValueError("Regenerate the changed files first: " + ", ".join(pending))
    print(
        f"Verified {len(runs)} series, {sum(r['shifts'] for r in runs)} shifts and {sum(r['actions'] for r in runs):,} player decisions."
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--check", action="store_true", help="Check the committed artifacts without writing files"
    )
    build(p.parse_args().check)
