"""Check Outlet's 120 native development shifts. NumPy, no game or PyTorch."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import io
import json
import numpy as np

from examples.drive.duels import verified
from phl_brains.ctu import geometry, openings, report, series, viewer
from .play import totals

BASE = "https://github.com/Dalfan4Puck/PHL-Brains/releases/download/ctu-stock-v1/"
DEFAULT = Path("local/stock")
FORMATS = ("1v1", "2v1", "2v2", "3v1", "3v2", "3v3", "4v1", "4v2", "4v3", "5v5")
BRAINS = {
    "Outlet": "025eaec2bffda43bb884aa8757daca8d979798099bb5b99f6bd5d7dc2db442b7",
    "Gather": "f65ce082830cca1cf683f1d1ec66204abe43081cc889b92673a100b1eedb3143",
    "Cradle Lines": "0952ff0b4310a2ad450d4cccd9938073ca9dc835f1c0096c5d6fffd724ca8c90",
}
ASSETS = {
    "stock-1v1.json": [118183, "2990b0c38468cf7e095a6964b44129848a610d0105a9354cbfc153f2ef83cb0e"],
    "stock-1v1.zip": [24787478, "ba9f14b9fd8648a965b3672cac368fbdfd683497df508562652276a058eea68e"],
    "stock-2v1.json": [115200, "8672c1e1f23e727378174029e10fffa82544ae579e1c7e7189fb15af4240a7fd"],
    "stock-2v1.zip": [30394620, "2c2fa0908da8b751ba01167e47b24fc5dbf74d44c82d6783d271f7e956cb680c"],
    "stock-2v2.json": [116255, "218458664539878d6ea7168f2e9a240984bd3c7340a7da8227b17c8c344e19b1"],
    "stock-2v2.zip": [33963418, "23a2966952e33b8013ba23118cca8915613ccb4e13b2a65613f44d42671fc5f3"],
    "stock-3v1.json": [117381, "0be7f2097197ed7b40bc057536d0526ddf971a5f2e5bcdbb1b24bc1e97d2a580"],
    "stock-3v1.zip": [35688025, "d6c59639ae423c7b49e29be7e1b9a2430651388f201e57ab98ccdbacf68887aa"],
    "stock-3v2.json": [114854, "86cc7e62108a9cd37a295749c19742427f288c4913390d840145780843a49c88"],
    "stock-3v2.zip": [36534846, "5b0a7dd01dca8f227ee49ef4e64cb9d7e4b8a120e5c54a66002845993fdb95df"],
    "stock-3v3.json": [121770, "0bdbc53ac3774f685cdb15b50480cac3337a8fb2aa756a2a6b30884d095ec6b9"],
    "stock-3v3.zip": [42822728, "6385dfabb4b08687c6da32d0ad8e41f5714d8cbeed418722039acbc924a71886"],
    "stock-4v1.json": [114887, "fbe58e1616d8d669bac43cc0334cf7fcd76d24475668e9f3d78c14c6709e3f53"],
    "stock-4v1.zip": [40963789, "e2ef93335dbd691f4dc92581d51efba2e27e16363dc678a7439bca51af23cf1a"],
    "stock-4v2.json": [123176, "a9a2046ce6b0696cd7d8832d00ba1d951af457ff059f36ab2820c0364a8fc72d"],
    "stock-4v2.zip": [46292598, "012ea3966e6b1710fdba20bf07772e36639ee4d5add32a8828d961360b371d77"],
    "stock-4v3.json": [125103, "1a6dd749386e6999a0817fd7538f8354349dbbbcb4f3b0b06dd7a61440d01660"],
    "stock-4v3.zip": [51177164, "58f955e381fcb88255375a186325c6d28b1d3ab9e1b4e0b78472d458b9f33d49"],
    "stock-5v5.json": [128123, "e481fad47f37f013e3b5b2acb9ab15591d60e50f5b5e1b352ce1e27843b168e2"],
    "stock-5v5.zip": [54037052, "4e21cb970934c81f3f4e096b9dd24a327ffb90dffe9e3e40782643ef53a5bb95"],
}


def metadata(name, folder=DEFAULT, *, fetch=False):
    """Validate the paired starts and roster. Reads the small JSON only."""
    if name not in FORMATS:
        raise ValueError("Choose one of the published lineups")
    info = json.loads(verified(folder, "stock-" + name + ".json", fetch, assets=ASSETS, base=BASE))
    opponent = "Gather" if name == "1v1" else "Cradle Lines"
    mode = name if name == "5v5" else name + "-g"
    if (info["pack"], info["candidate"], info["opponent"], info["mode"]) != (
        "stock-" + name,
        "Outlet",
        opponent,
        mode,
    ):
        raise ValueError("Different skaters or mode")
    schedule = openings.schedule(list(openings.DEV), mode)
    spec = dict(
        mode=mode,
        game="B1692",
        ctu="0.6a-b1127",
        solo=False,
        frames=900,
        starts=[[p.id, p.digest()] for p in schedule],
        roles=[p.roles.tolist() for p in schedule],
        brains=[BRAINS["Outlet"], BRAINS[opponent]],
    )
    legs = info["legs"]
    if len(legs) != 12 or any(
        leg["players"][k % 2]["changed"] or leg["players"][k % 2]["fired"] for k, leg in enumerate(legs)
    ):
        raise ValueError("Missing a leg or unexpected intervention on the stock side")
    summary = report.summarize(spec, legs)
    return dict(spec=spec, summary=summary, legs=legs)


def shifts(name, folder=DEFAULT, *, fetch=False, audit=False, leg=None):
    """Yield leg number, metadata and numeric tape. Stock wears red on odd legs."""
    doc = metadata(name, folder, fetch=fetch)
    if leg is not None and (type(leg) is not int or not 1 <= leg <= 12):
        raise ValueError("Leg must be 1 through 12")
    raw = verified(folder, "stock-" + name + ".zip", fetch, assets=ASSETS, base=BASE)
    with ZipFile(io.BytesIO(raw)) as z:
        if z.namelist() != [f"leg-{j:02d}.npz" for j in range(1, 13)]:
            raise ValueError("Unexpected tape list")
        for j, item in enumerate(doc["legs"], 1):
            if leg is not None and leg != j:
                continue
            tape = io.BytesIO(z.read(f"leg-{j:02d}.npz"))
            if audit:
                series.audit_tape(tape, item)
                tape.seek(0)
            with np.load(tape, allow_pickle=False) as data:
                yield j, item, dict(data)


def rows(doc, *, by_side=False, forward=False):
    """Summarize stock and opposing lines in player order. Goals always belong to a team."""
    for color in (0, 1) if by_side else (None,):
        for actor in range(2):
            result = Counter()
            for j, item in enumerate(doc["legs"]):
                if color is not None and j % 2 != color:
                    continue
                side = j % 2 ^ actor
                team = totals(item, side)
                if forward:
                    result.update(item["metrics"][5 * side])
                    result.update(gf=team["gf"], ga=team["ga"])
                else:
                    result.update(team)
                result.update(
                    legs=1,
                    decisions=item["frames"],
                    ticks=item["physics"]["ticks"],
                    tracked=item["tracking"]["skaters"][5 * side]["possession"]
                    if forward
                    else sum(p["possession"] for p in item["tracking"]["skaters"][5 * side : 5 * side + 4]),
                )
            yield dict(
                stockSide="both" if color is None else ("red", "blue")[color],
                who=next(k for k, v in BRAINS.items() if v == doc["spec"]["brains"][actor]),
                scope="forward" if forward else "team",
                **result,
            )


def coach(name, number, folder=DEFAULT, *, fetch=False, weights=None):
    """Rerun the frozen planners on one tape. Optional CPU PyTorch. No new physics."""
    import torch
    from examples import bench
    from phl_brains.ctu import cli, house, assets

    cli.numerics()
    mode = metadata(name, folder, fetch=fetch)["spec"]["mode"]
    j, item, tape = next(shifts(name, folder, fetch=fetch, audit=True, leg=number))
    with torch.inference_mode():
        team = house.load(assets.weights(weights, download=fetch and not weights))
        data = bench.commands_for_house(team, mode, item, tape)
    bench.validate(data, item)
    side = (j - 1) % 2
    if any(np.any(change[:, side]) for change in bench.differences(data, tape)):
        raise ValueError("Recomputed Outlet commands or wrist paths differ")
    return list(bench.fields("stock-" + name, j, item, data, tape))


def film(tape):
    """Reproduce runner.film from the measured 30 Hz states without importing torch."""
    body = tape["b"]
    tip = geometry.blade(body)[0]
    players = np.concatenate([body[:, :, [4, 6]], tip[:, :, [0, 2]]], axis=2)
    xy = np.column_stack([tape["f"][:, 4:7], players.reshape(len(body), -1)])
    if not np.isfinite(xy).all() or np.abs(xy).max() > 150:
        raise ValueError("Implausible rink coordinates")
    return np.rint(xy * 100).astype(int).tolist()


def render(doc, movies, candidate, opponent):
    """Format a labelled, standalone film with optional ?leg=1&second=0 deep links."""
    # The labels come from reviewed constants. Never pass untrusted strings into the template.
    import re

    if any(not re.fullmatch("[A-Za-z0-9 ]{1,24}", label) for label in (candidate, opponent)):
        raise ValueError("Use simple player names")
    page = viewer.render(doc, movies).decode("utf8")
    page = page.replace("Candidate", candidate).replace("Opponent", opponent)
    page = page.replace(
        "The first number is the candidate.", "The first number belongs to " + candidate + "."
    )
    page = page.replace("Match review", candidate + " vs " + opponent)
    page = page.replace("candidate team", candidate + " team").replace(
        "two custom forwards", "two featured forwards"
    )
    page = page.replace("Shots on target", "Team shots on target").replace(
        "Kept after blade move", "Forward kept after move"
    )
    page = page.replace('id="series">', 'id="series"><span>Team goals</span>')
    page = page.replace(
        '<button id="play">',
        '<select id="view" aria-label="Camera"><option value="rink">Full rink</option><option value="puck">Follow puck</option><option value="forward">Follow A</option></select><button id="play">',
    )
    page = page.replace(
        " ctx.setTransform(20,0,0,20,990,510);rink();",
        """
 const look=by("view").value, k=look==="forward"?3+actor*4:0;
 const scale=look==="rink"?20:60;
 const clamp=(u,n)=>Math.max(-n,Math.min(n,u));
 const centreX=clamp(f[k+(k===0?2:1)]/100,49.5-990/scale);
 const centreY=clamp(f[k]/100,25.5-510/scale);
 ctx.setTransform(scale,0,0,scale,990-centreX*scale,510-centreY*scale);rink();""",
    )
    page = page.replace("dot(x,y,1.7,", "dot(x,y,scale===20?1.7:.83,").replace(
        '"#5cdbb3",.32', '"#5cdbb3",scale===20 ? .32:.12'
    )
    page = page.replace("kind===0?1.21:.99", "scale===20?(kind===0?1.21:.99):.60")
    page = page.replace('"#fff",.2);', '"#fff",scale===20 ? .2:.09);')
    page = page.replace(
        'ctx.font="bold 1.35px Arial"', 'ctx.font=scale===20?"bold 1.35px Arial":"bold .74px Arial"'
    )
    page = page.replace("dot(u,v,.25,", "dot(u,v,scale===20 ? .25:.15,")
    page = page.replace('"#293e56",.19', '"#293e56",scale===20 ? .19:.11')
    page = page.replace(
        '.62,"#08121d","#ffbd39",.22', 'scale===20 ? .62:.26,"#08121d","#ffbd39",scale===20 ? .22:.08'
    )
    page = page.replace("for(const k of (solo?[1,2,8,11]:[1,4,2,3])){", "for(const k of [1,4,2,3,11,15]){")
    page = page.replace(
        'r.append(el("span",title),el("strong",fmt(leg.metrics[actor])))',
        'r.append(el("span",title.replace("Team ","Forward ")),el("strong",fmt(leg.metrics[actor])))',
    )
    return page.replace(
        "flow();maps();choose(0);requestAnimationFrame(advance);",
        """
by("view").onchange=draw;
const query=new URLSearchParams(location.search);
const startLeg=Number(query.get("leg")), second=Number(query.get("second"));
if(["puck","forward"].includes(query.get("view")))by("view").value=query.get("view");
flow();maps();choose(Number.isInteger(startLeg)&&startLeg>=1&&startLeg<=legs.length?startLeg-1:0);
if(Number.isFinite(second)&&second>0)seek(Math.round(second*30));
requestAnimationFrame(advance);
""",
    ).encode("utf8")


def run(name, folder=DEFAULT, *, fetch=False, audit=False, dest=None):
    doc = metadata(name, folder, fetch=fetch)
    if audit or dest is not None:
        movies = []
        for _, _, tape in shifts(name, folder, fetch=fetch, audit=audit):
            if dest is not None:
                movies.append(film(tape))
        if dest is not None:
            other = "Gather" if name == "1v1" else "Cradle Lines"
            payload = render(doc, movies, "Outlet", other)
            path = Path(dest)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as f:
                f.write(payload)
    return doc


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("format", choices=FORMATS + ("all",))
    parser.add_argument("--folder", type=Path, default=DEFAULT)
    parser.add_argument("--fetch", action="store_true", help="Download the missing verified files")
    parser.add_argument("--audit", action="store_true", help="Recompute both clocks from every tape")
    parser.add_argument("--film", type=Path, help="Write all 12 shifts to one new HTML file")
    parser.add_argument(
        "--forward", action="store_true", help="Show just the featured forwards, plus team goals"
    )
    parser.add_argument("--by-side", action="store_true", help="Separate the six starts by Outlet's colour")
    parser.add_argument("--json", action="store_true", help="Print one JSON object per side and lineup")
    parser.add_argument(
        "--coach",
        type=int,
        choices=range(1, 13),
        metavar="LEG",
        help="Recompute both benches on a single tape. Requires CPU PyTorch.",
    )
    args = parser.parse_args()
    if args.coach is not None:
        if args.format == "all" or args.film or args.forward or args.by_side:
            parser.error("Choose a single lineup with --coach and no filters or film")
        calls = coach(args.format, args.coach, args.folder, fetch=args.fetch)
        if args.json:
            from examples import bench

            for c in calls:
                print(json.dumps(bench.format_row(c), sort_keys=True))
        else:
            print("Verified stock inputs to physics on leg", args.coach, "including 100 Hz wrist targets")
            print(len(calls), "planner choices across both teams", dict(Counter(c["action"] for c in calls)))
        return
    if args.film and args.format == "all":
        parser.error("Choose a single lineup for a film")
    if not args.json:
        print(
            "Lineup  Outlet    Skaters        Legs Team GF-GA   100Hz   30Hz   Pass  Kept  Shots  On  Placed"
        )
    for mode in FORMATS if args.format == "all" else (args.format,):
        doc = run(mode, args.folder, fetch=args.fetch, audit=args.audit, dest=args.film)
        for r in rows(doc, by_side=args.by_side, forward=args.forward):
            if args.json:
                print(json.dumps(dict(mode=doc["spec"]["mode"], **r), sort_keys=True))
            else:
                print(
                    f"{mode:7} {r['stockSide']:9} {r['who']:14} {r['legs']:3} {r['gf']:5}-{r['ga']:<3}"
                    f"{r['controlTicks'] / 100:9.2f}{r['tracked'] / 30:7.2f}{r['transfers']:6}{r['keptMoves']:6}"
                    f"{r['shots']:7}{r['targets']:4}{r['placed']:6}"
                )
    if not args.json:
        print("Control in seconds. Pass, kept handles and shot counts use the 100 Hz definition.")
        if args.audit:
            print("Both clocks checked against every selected tape.")


if __name__ == "__main__":
    main()
