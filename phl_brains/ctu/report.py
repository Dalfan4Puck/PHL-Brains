"""Side-neutral game results, opportunity counts and hockey skill diagnostics."""

from collections import Counter

from . import hockey, reference

SIDES = ("red", "blue")
HIGHS = ("longestTicks", "longestSequence")
COUNTS = (
    "shots",
    "targets",
    "placed",
    "corners",
    "longTargets",
    "keeperTargets",
    "contacts",
    "controlTicks",
    "backhandTicks",
    "forehandTicks",
    "wallTicks",
    "netTicks",
    "sprintTicks",
    "releases",
    "toward",
    "distant",
    "transfers",
    "carries",
    "retentionChances",
    "retained",
    "turnovers",
    "exits",
    "pressureChances",
    "pressureRetained",
    "pressureTicks",
    "movingTicks",
    "moves",
    "keptMoves",
    "pressuredMoves",
    "keptPressuredMoves",
    *HIGHS,
)


def fraction(top, bottom):
    return round(top / bottom, 6) if bottom else None


def add(target, player):
    for name in COUNTS:
        if name in HIGHS:
            target[name] = max(target[name], player[name])
        else:
            target[name] += player[name]


def rates(values):
    return dict(
        values,
        retention=fraction(values["retained"], values["retentionChances"]),
        pressureRetention=fraction(values["pressureRetained"], values["pressureChances"]),
        handling=fraction(values["keptMoves"], values["moves"]),
        pressureHandling=fraction(values["keptPressuredMoves"], values["pressuredMoves"]),
    )


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate_leg(item, spec, j):
    code, pose = spec["starts"][j // 2]
    require(item["start"] == code and item["pose"] == pose, "Wrong opening")
    n = item["frames"]
    require(type(n) is int and 1 <= n <= spec["frames"], "Invalid leg length")
    require(item["goal"] in (-1, 0, 1) and (n == spec["frames"] or item["goal"]), "Incomplete leg")
    proof = item["physics"]
    require(
        proof["ticks"] == (n * 10 + 1) // 3
        and proof["hooks"] == 19
        and proof["scale"] == 1.05
        and proof["massPairs"] >= 0,
        "Missing CTU evidence",
    )
    require(spec["solo"] == (spec["mode"] in ("1v0", "1v0-g")), "Inconsistent game format")
    roles = item["roles"]
    require(
        roles == spec["roles"][j // 2]
        and len(roles) == 10
        and roles[0] == 1
        and all(v in (0, 1, 2, 3) for v in roles),
        "Wrong roster",
    )
    if spec["mode"] == "5v5":
        require(roles == [1, 1, 2, 2, 3] * 2, "Incomplete full strength roster")
    else:
        a, b = map(int, spec["mode"].removesuffix("-g").split("v"))
        keeper = spec["mode"].endswith("-g")
        require(1 <= a <= 4 and 0 <= b <= 4 and (b or a == 1), "Invalid lineup")
        for start, count in ((0, a), (5, b)):
            require(
                all(role in (1, 2) for role in roles[start : start + count])
                and not any(roles[start + count : start + 4])
                and roles[start + 4] == (3 if keeper and (b or start == 5) else 0),
                "Wrong lineup",
            )
    hockey.check(item["tracking"], n, roles)
    require(
        len(item["players"]) == (1 if spec["solo"] else 2) and len(item["metrics"]) == 10, "Missing players"
    )
    for side, player in enumerate(item["players"]):
        require(
            player["brain"] == spec["brains"][side ^ (j % 2)]
            and 0 <= player["changed"] <= n
            and 0 <= player["fired"] <= n,
            "Wrong player or side",
        )
    for row in item["metrics"]:
        require(
            set(row) == set(COUNTS) and all(type(v) is int and v >= 0 for v in row.values()),
            "Invalid counters",
        )
        require(
            row["corners"] <= row["placed"] <= row["targets"] <= row["shots"]
            and row["keeperTargets"] <= row["targets"]
            and row["longTargets"] <= row["targets"]
            and row["movingTicks"] <= row["controlTicks"] <= proof["ticks"]
            and row["pressureTicks"] <= row["controlTicks"]
            and row["pressureRetained"] <= row["retained"] <= row["retentionChances"] <= row["carries"]
            and row["pressureRetained"] <= row["pressureChances"] <= row["retentionChances"]
            and row["keptPressuredMoves"] <= row["keptMoves"] <= row["moves"]
            and row["keptPressuredMoves"] <= row["pressuredMoves"] <= row["moves"],
            "Impossible puck metrics",
        )
    require(sum(row["controlTicks"] for row in item["metrics"]) <= proof["ticks"], "Double-counted control")


def summarize(spec, legs):
    require(len(legs) == len(spec["starts"]) * 2 and legs, "Only complete, paired series can be scored")
    goals = [0, 0]
    time = 0
    pairs = []
    teams = [Counter(), Counter()]
    players = [Counter(), Counter()]
    observed = [Counter(), Counter()]
    tracked = [Counter(), Counter()]
    solo = spec["solo"]
    for j, leg in enumerate(legs):
        validate_leg(leg, spec, j)
        time += leg["physics"]["ticks"]
        if j % 2 == 0:
            pairs.append(
                dict(
                    start=leg["start"],
                    kind=leg["kind"],
                    goals=[0, 0],
                    controlTicks=[0, 0],
                    teamTicks=[0, 0],
                    changed=[0, 0],
                    retention=[[0, 0], [0, 0]],
                    handling=[[0, 0], [0, 0]],
                )
            )
        else:
            require(leg["initial"] == legs[j - 1]["initial"], "Mismatched measured starts")
        pair = pairs[-1]
        for side in range(len(leg["players"])):
            actor = side ^ (j % 2)
            point = int(leg["goal"] == (1 if side == 0 else -1))
            common = hockey.totals(leg["tracking"], side)
            tracked[actor].update(common)
            observed[actor].update(leg["tracking"]["skaters"][side * 5])
            teams[actor]["timeTicks"] += leg["physics"]["ticks"]
            goals[actor] += point
            pair["goals"][actor] += point
            forward = leg["metrics"][5 * side]
            add(players[actor], forward)
            changed = leg["players"][side]["changed"]
            players[actor]["changed"] += changed
            players[actor]["decisions"] += leg["frames"]
            pair["controlTicks"][actor] += forward["controlTicks"]
            pair["changed"][actor] += changed
            for field, first, total in (
                ("retention", "retained", "retentionChances"),
                ("handling", "keptMoves", "moves"),
            ):
                pair[field][actor][0] += forward[first]
                pair[field][actor][1] += forward[total]
            for person in leg["metrics"][side * 5 : side * 5 + 4]:
                add(teams[actor], person)
                pair["teamTicks"][actor] += person["controlTicks"]
    margin = [p["goals"][0] - p["goals"][1] for p in pairs]
    total = sum(side["controlTicks"] for side in teams)
    reference_game = None
    if spec["mode"] == "5v5":
        reference_game = reference.saved()["builds"][spec["game"]]
    return dict(
        mode=spec["mode"],
        solo=solo,
        goals=goals,
        goalDifference=goals[0] - goals[1],
        common=[
            dict(counts=dict(t), rates=hockey.rates(t), forward=dict(o)) for t, o in zip(tracked, observed)
        ],
        human=reference_game,
        pairWins=sum(x > 0 for x in margin),
        pairDraws=margin.count(0),
        pairLosses=sum(x < 0 for x in margin),
        seconds=time / 100,
        teams=[
            dict(
                rates(side),
                controlShare=fraction(side["controlTicks"], side["timeTicks"] if solo else total),
            )
            for side in teams
        ],
        forwards=[rates(side) for side in players],
        pairs=pairs,
    )


def share(top, bottom):
    return f"{top}/{bottom} ({top / bottom:.0%})" if bottom else "— (0 chances)"


def table(result):
    """The first column is always the candidate, including blue legs."""

    def row(level, field, denominator=None, factor=None):
        def show(a):
            if denominator:
                return share(a[field], a[denominator])
            if factor:
                return f"{a[field] / factor:.2f} s"
            return str(a[field])

        return [show(a) for a in result[level]]

    yield "Goals", result["goals"]
    yield (
        ("Time in contact control" if result["solo"] else "Share of contact control"),
        [f"{a['controlShare']:.1%}" if a["controlShare"] is not None else "—" for a in result["teams"]],
    )
    yield "Shots on target / attempts", row("teams", "targets", "shots")
    yield "Edge or high / on target", row("teams", "placed", "targets")
    yield "High corners", row("teams", "corners")
    yield "On target from 8+ m", row("teams", "longTargets")
    yield "On target at keeper contact", row("teams", "keeperTargets")
    yield "Hard releases aimed toward net", row("teams", "toward")
    if not result["solo"]:
        yield "Clean teammate transfers", row("teams", "transfers")
    yield "Forward on target", row("forwards", "targets", "shots")
    yield "Forward edge or high", row("forwards", "placed", "targets")
    if not result["solo"]:
        yield "Forward clean transfers", row("forwards", "transfers")
    for text, key, denominator in (
        ("Forward control", "controlTicks", None),
        ("Control while moving", "movingTicks", None),
        ("Control under pressure", "pressureTicks", None),
        ("Longest carry", "longestTicks", None),
        ("Held for one second", "retained", "retentionChances"),
        ("Held under pressure", "pressureRetained", "pressureChances"),
        ("Kept after blade move", "keptMoves", "moves"),
        ("Kept after pressured move", "keptPressuredMoves", "pressuredMoves"),
        ("Best handling sequence", "longestSequence", None),
        ("Turnovers", "turnovers", None),
        ("Commands changed", "changed", "decisions"),
    ):
        yield text, row("forwards", key, denominator, 100 if key.endswith("Ticks") else None)


def text(result, spec):
    solo = spec["solo"]
    rival = "Baseline" if solo else "Opponent"
    description = "Independent attempts from identical starts" if solo else "Same starts with sides swapped"
    lines = [
        f"# {spec['mode']} · {description}",
        "",
        f"| CTU physics · 100 Hz | Candidate | {rival} |",
        "|:--|--:|--:|",
    ]
    for name, (a, b) in table(result):
        lines.append(f"| {name} | {a} | {b} |")
    lines.extend(
        [
            "",
            "On target includes a goal, an in-box crossing or an estimated on-frame path "
            "intercepted by a keeper. See HOCKEY.md for the shot and contact rules.",
            "",
            f"| Replay measures · 30 Hz | Candidate | {rival} |"
            + (" PHL median [middle 50%] |" if result["human"] else ""),
            "|:--|--:|--:|" + ("--:|" if result["human"] else ""),
        ]
    )
    for key, label in hockey.NAMES.items():
        if solo and key == "passesPerMinute":
            continue
        cells = [label, *[hockey.show(key, row["rates"][key]) for row in result["common"]]]
        if result["human"]:
            r = result["human"]["ranges"][key]
            cells.append(
                f"{hockey.show(key, r['median'])} [{hockey.show(key, r['p25'])}–{hockey.show(key, r['p75'])}]"
            )
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "No clear control includes time in flight. Loose excludes completed pass and on-frame shot flights. "
            "Rates are per team. The replay estimates use a higher shot-speed cutoff.",
        ]
    )
    if result["human"]:
        lines.extend(
            [
                "",
                f"PHL reference from {result['human']['games']} full-strength training games on "
                f"{spec['game']}. Short starts have a different situation mix.",
            ]
        )
    else:
        lines.extend(["", "Full-strength human ranges do not apply to this format."])
    lines.extend(
        [
            "",
            f"Paired starts **{result['pairWins']} W · {result['pairDraws']} D · "
            f"{result['pairLosses']} L** over {result['seconds']:.2f} seconds of play.",
            "",
            "| Start | Goals | Forward control (s) | Retained | Handling |",
            "|:--|--:|--:|--:|--:|",
        ]
    )
    for p in result["pairs"]:
        g, c = p["goals"], p["controlTicks"]

        def rates_for(name):
            return " · ".join(f"{a}/{b}" if b else "—" for a, b in p[name])

        lines.append(
            f"| {p['start']} {p['kind']} | {g[0]} – {g[1]} | {c[0] / 100:.2f} · {c[1] / 100:.2f} | "
            f"{rates_for('retention')} | {rates_for('handling')} |"
        )
    lines += [
        "",
        f"{spec['game']} · CTU {spec['ctu']} S5 · {spec['frames'] / 30:g} s maximum per leg",
        "",
        f"Candidate `{spec['brains'][0]}`",
        "",
        f"{rival} `{spec['brains'][1]}`",
        "",
        f"Runner `{spec['runner']}`",
    ]
    if not result["forwards"][0]["changed"]:
        lines += ["", "The candidate never changed a house action on these starts."]
    if len(result["pairs"]) < 6 or spec["frames"] < 900:
        lines += ["", "Short diagnostic run. Use full paired sets for performance comparisons."]
    return "\n".join(lines) + "\n"
