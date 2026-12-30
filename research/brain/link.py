"""Link as a player inside the compiled rink, so that a try can be played on with him (imagine.py). One decision of one man takes about a microsecond.

    engine(rink, [text(), Path("mine.cpp")], names)     mine.cpp may call sit(), link() and told() of link.cpp for any seat of its rink
    men = Links(rink)                                    the same from Python, for tests and for whole teams:
    orders, own = men.step(base, seats, fresh)           R,10,13 as rink.step() wants them, and R,10,8 true where the order is his own word

WHAT IS HERE. Link is research/teamplay/exit.py on top of Flow, Drive and Pulse. Until the puck is in reach his feet and his stick come from one small brain file
of the league. Writer turns such a file into C++, rule by rule as phl_brains/runtime.py reads it, and link.cpp adds his memory and the rules for who speaks.

WHAT IS NOT HERE. With the puck in reach eight networks of about 200 cells choose his stick and his way. That takes milliseconds for one decision. And where his
brain has no word of its own he takes the house player's order. link() tells for each of the eight controls whether it is his own word. Everything else needs a
copy that somebody has learned.

WHAT HE REMEMBERS. sit() is for a man who takes the seat now. For a Link who already plays in Python (Guest.memory in level.py) mind() gives the numbers of Mind.

WHAT HE SEES. The numbers of the league for this seat (phl_brains/ctu/skater.py): himself and the puck now, everybody else three decisions ago. So a rink needs a
past. remember() gives it one.
"""
from functools import cache
import json
from pathlib import Path

import numpy as np
import torch

from phl_brains import compile_brain
from phl_brains.sensors import CONTROLS, FIELDS

from . import fast

BRAIN = Path(__file__).resolve().parents[2] / "examples/drive/inside.brain.json"         # the coach of Drive, Flow and Exit
FEW = {*FIELDS[:44], "mate1.distance", "rival1.distance", "goalie.distance", "our_goalie.distance"}
MIND = 15                                       # numbers in Mind

OPS = {"+": "{} + {}", "-": "{} - {}", "*": "{} * {}", "/": "divided({}, {})", "hypot": "sqrt({0} * {0} + {1} * {1})",                           # these can grow, so the league cuts them at 10,000
       "min": "({1} < {0} ? {1} : {0})", "max": "({1} > {0} ? {1} : {0})", "abs": "({0} < 0 ? -{0} : {0})", "neg": "-{}", "sin": "sin({})", "cos": "cos({})",
       "atan2": "atan2({}, {})", "tanh": "tanh({})", "sqrt": "sqrt({0} > 0 ? {0} : num(0))", "<": "num({} < {})", ">": "num({} > {})", "<=": "num({} <= {})",
       ">=": "num({} >= {})", "==": "num({} == {})", "and": "num({} > 0 && {} > 0)", "or": "num({} > 0 || {} > 0)", "not": "num({} <= 0)", "if": "({} > 0 ? {} : {})",
       "clip": "cut({}, {}, {})"}
GROW = "+", "-", "*", "/", "hypot"

START = """
// ------------------------------------------------------------ the small brain of Link, written by link.py from its file
#ifdef __CUDACC__
typedef real num;
#define TABLE static __constant__ const
#else
typedef double num;                                                     // the rules are counted as in Python, the network as fine as the rink
#define TABLE static const
#endif

FN num divided(num a, num b) { return b > num(1e-6) || b < num(-1e-6) ? a / b : num(0); }
FN num cut(num x, num low, num high) { const num a = high < x ? high : x; return a > low ? a : low; }
FN num key(num v) { return v >= num(.5) ? num(1) : v <= num(-.5) ? num(-1) : num(0); }
FN num wrist(num v) { const num a = floor((v < 0 ? -v : v) + num(.5)), b = a < 4 ? a : num(4); return v < 0 ? -b : b; }

// tanh of many numbers. With 32 bits by its own row, good to 3e-7, because then a processor does eight or sixteen at once
FN void squash(real *a, int n) {
#if defined(DOUBLE) || defined(__CUDACC__)
    for (int i = 0; i < n; i++) a[i] = tanh(a[i]);
#else
    for (int i = 0; i < n; i++) {
        const float x = 2 * clamp(a[i], -9, 9), k = floorf(x * 1.44269504f + .5f), r = (x - k * .693145752f) - k * 1.42860677e-6f;
        const float e = 1 + r * (1 + r * (1.f / 2 + r * (1.f / 6 + r * (1.f / 24 + r * (1.f / 120 + r * (1.f / 720 + r * (1.f / 5040)))))));
        union { int i; float f; } two;
        two.i = ((int)k + 127) << 23;
        a[i] = 1 - 2 / (e * two.f + 1);
    }
#endif
}
"""


class Writer:
    """A brain file of the league as the C++ function coach(). It takes the 152 numbers x, the house player's eight orders b, the eight cells mem, and gives the
    eight orders c, as Brain.step() of phl_brains/runtime.py. The answer tells which of them do not depend on b."""

    def __init__(self, brain):
        self.brain, self.lines, self.count, self.scopes, self.version, self.used = json.loads(brain.canonical), [], 0, [{}], 0, set()

    def put(self, line):
        self.lines.append("    " * len(self.scopes) + line)

    def read(self, e):
        """The C++ name of a value. What was counted before is not counted again."""
        if not isinstance(e, (str, list)):
            return f"num({float(e)!r})"
        if isinstance(e, str):
            kind, _, name = e.partition(".")
            if kind == "mem":
                return f"mem[{name}]"
            if kind == "net":
                return f"num(net[{name}])"
            if kind in ("base", "out"):
                return f"{'b' if kind == 'base' else 'c'}[{CONTROLS.index(name)}]"
            self.used.add(e)
            return f"x[{FIELDS.index(e)}]"
        k = json.dumps(e) + (f"@{self.version}" if '"out.' in json.dumps(e) else "")
        for known in self.scopes:
            if k in known:
                return known[k]
        value = OPS[e[0]].format(*(self.read(a) for a in e[1:]))
        self.count += 1
        self.put(f"const num t{self.count} = {f'cut({value}, -10000, 10000)' if e[0] in GROW else value};")
        self.scopes[-1][k] = f"t{self.count}"
        return f"t{self.count}"

    def own(self, e):
        """When does this value not depend on the house player? As a C++ condition."""
        if not isinstance(e, list):
            return "false" if isinstance(e, str) and e.startswith("base.") else f"(own >> {CONTROLS.index(e[4:])} & 1)" if isinstance(e, str) and e.startswith("out.") else "true"
        parts = [self.own(a) for a in e[1:]]
        if set(parts) == {"true"}:
            return "true"
        both = " && ".join(p for p in parts if p != "true")
        if e[0] == "*":                         # nothing times anything is nothing
            zero = " || ".join(f"({p} && {self.read(a)} == 0)" for p, a in zip(parts, e[1:]) if p != "false")
            return f"(({both}) || {zero})" if zero else f"({both})"
        return f"({both})"

    def control(self, k, v):
        """The rule of the league for what a control can be."""
        return f"num({v} >= num(.5))" if k in ("sprint", "pivot", "brake") else f"cut({v}, -25, 80)" if k == "pitch" else f"cut({v}, num(-92.5), num(92.5))" if k == "yaw" else f"{'wrist' if k == 'roll' else 'key'}({v})"

    def text(self):
        d, tables = self.brain, []
        if "base." in json.dumps([d.get("network", {}).get("inputs", []), d.get("memory", {})]):
            raise ValueError("The network or the memory of this brain reads the house player's orders")
        for i, k in enumerate(CONTROLS):
            self.put(f"c[{i}] = {self.control(k, f'b[{i}]')};")
        if "network" in d:
            net = d["network"]
            self.put(f"const real in0[{len(net['inputs'])}] = {{{', '.join(f'(real){v}' for v in [self.read(e) for e in net['inputs']])}}};")
            for i, layer in enumerate(net["layers"]):
                w, many = np.array(layer["weights"]).T, len(layer["bias"])
                tables += [f"TABLE real COACH_W{i}[{len(w)}][{many}] = {fast.text(w.tolist())};", f"TABLE real COACH_B{i}[{many}] = {fast.text(layer['bias'])};"]
                self.put(f"real in{i + 1}[{many}];")
                self.put(f"for (int j = 0; j < {many}; j++) in{i + 1}[j] = COACH_B{i}[j];")
                self.put(f"for (int i = 0; i < {len(w)}; i++) for (int j = 0; j < {many}; j++) in{i + 1}[j] += COACH_W{i}[i][j] * in{i}[i];")
                if layer["activation"] != "linear":
                    self.put(f"squash(in{i + 1}, {many});" if layer["activation"] == "tanh" else f"for (int j = 0; j < {many}; j++) in{i + 1}[j] = hi(in{i + 1}[j], 0);")
            self.put(f"const real *net = in{len(net['layers'])};")
        for n, rule in enumerate(d["rules"], 1):
            when, mine = self.read(rule.get("when", 1)), self.own(rule.get("when", 1))
            self.put(f"if ({when} > 0) {{                                                // rule {n}")
            self.scopes.append({})
            seats = {k: CONTROLS.index(k) for k in rule["set"]}
            new = {k: (self.control(k, self.read(e)), self.own(e)) for k, e in sorted(rule["set"].items())}
            for k, (v, _) in new.items():
                self.put(f"const num new{seats[k]} = {v};")
            bits = sum(1 << i for i in seats.values())
            self.put(f"own = (own & {~bits & 255})" + "".join(f" | {1 << seats[k]}" if o == "true" else "" if o == "false" else f" | ({o} ? {1 << seats[k]} : 0)" for k, (_, o) in new.items()) + ";")
            for k in new:
                self.put(f"c[{seats[k]}] = new{seats[k]};")
            self.scopes.pop()
            self.put("}")
            if mine != "true":
                self.put(f"if (!{mine}) own &= {~bits & 255};")
            self.version += 1
        for k, e in sorted(d.get("memory", {}).items()):
            self.put(f"const num mem{k} = {self.read(e)};")
        for k in sorted(d.get("memory", {})):
            self.put(f"mem[{k}] = mem{k};")
        few = self.used <= FEW and not {f for f in self.used if FIELDS.index(f) >= 44}
        return "\n".join([START, f"#define COACH_FEW {'true' if few else 'false'}", f"#define COACH_MIND {MIND}", *tables, "FN int coach(const num *x, const num *b, num *mem, num *c) {", "    int own = 0;",
                          *self.lines, "    return own;", "}", ""])


@cache
def text(file=BRAIN):
    """The C++ text of Link: his small brain, then link.cpp. It belongs behind rink.cpp."""
    return Writer(compile_brain(Path(file).read_bytes())).text() + Path(__file__).with_name("link.cpp").read_text(encoding="utf-8")


def mind(memory):
    """What a Link in Python remembers (the memory of research/teamplay/exit.py with lanes=True) as the 15 numbers of Mind. So a try goes on where he is now."""
    m = memory
    return [*m[:8], m[29], m[30], m[33], float(m[17] > 0), m[-19], m[-18], max(0., m[31])]


def remember(rink, late, rows=slice(None)):
    """Gives the moment in these rinks a past: late is the ten players three decisions ago, 10 x 48 as in a recording, one for all rinks or one for each. What lies
    between then and now is a straight line. Without it everybody would see the others as they are now."""
    from .see import compact
    body, flag, _ = compact(np.asarray(late, "f4"))
    past = torch.as_tensor(np.concatenate((body, flag[..., 3:4]), -1), device=rink.device, dtype=rink.dtype)
    now = rink.s["now"][rows]
    past = torch.where(rink.s["here"][rows][..., None] > 0, past, 0)
    for k in range(3):
        then = torch.lerp(past, now, k / 3)
        then[..., 13] = then[..., 13].round()                           # he lies or he stands
        rink.s["film"][rows, k] = then


class Links:
    """Link in the seats of a rink, from Python. It builds the rink's engine again, with Link in it."""

    def __init__(self, rink, file=BRAIN):
        self.rink = rink
        rink.engine = fast.engine(rink, [text(file)], ("links",))
        if rink.device.type == "cpu" and rink.engine.lib.size_of_mind() != MIND:
            raise fast.Unavailable("link.cpp and MIND in link.py differ")
        wide = torch.float64 if rink.device.type == "cpu" else rink.dtype
        new = lambda *shape, dtype=rink.dtype: torch.zeros(rink.n, *shape, dtype=dtype, device=rink.device)
        self.minds, self.orders, self.said = new(10, MIND, dtype=wide), new(10, 13), new(10, dtype=torch.int32)
        self.bits = 1 << torch.arange(10, device=rink.device)

    def step(self, base, seats, fresh):
        """base: R,10,8, the house player's orders. seats, fresh: R,10 true or false, where Link plays, and where he sits down now. Gives his orders R,10,13, and
        R,10,8 true where they are his own word. The rest is what his small brain makes of base."""
        many = lambda a: (torch.as_tensor(a, device=self.rink.device).expand(self.rink.n, 10).long() * self.bits).sum(1).int()
        base = torch.as_tensor(base, device=self.rink.device).to(self.rink.dtype).expand(self.rink.n, 10, 8).contiguous()
        self.said[:] = 0
        self.rink.engine.run("links", self.rink.row, base, self.minds, self.orders, self.said, many(seats), many(fresh))
        return self.orders, (self.said[..., None] >> torch.arange(8, device=self.rink.device) & 1).bool()

    def told(self, orders):
        """What the sticks were really told, R,10,8 or wider: strafe drive sprint slide stop roll pitch yaw."""
        self.minds[..., [10, 8, 9]] = orders[..., 5:8].to(self.minds)
