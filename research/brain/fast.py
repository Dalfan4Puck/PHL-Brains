"""Builds rink.cpp, the laws of the rink, and runs it on the rows of a rink. Rink does this by itself.

On a processor it needs a C++ compiler (g++, clang++ or c++). The library is built once and kept in ~/.cache/phl-brains.
On a graphics card it uses the compiler that comes with PyTorch (NVRTC) and the driver, through ctypes. Nothing has to be installed.
Where neither works Rink raises Unavailable: there is no slower copy of the laws.
"""
import ctypes
import hashlib
import math
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

SOURCE = Path(__file__).with_name("rink.cpp")
CACHE = Path.home() / ".cache/phl-brains"


class Unavailable(RuntimeError):
    """No compiler, or it does not work here."""


def text(v):
    return "{" + ", ".join(map(text, v)) + "}" if isinstance(v, (list, tuple)) else f"R({float(v)!r})"


def header(rink):
    """All numbers of the laws as #define lines. They come from rink.py, so there is only one place to change them."""
    from . import rink as laws
    k, names = vars(rink.k), {"DT": laws.DT}
    names |= {f"C_{a}": v for a, v in k.items()}
    names |= {"C_NOISE0": rink.shake[0], "C_NOISE1": rink.shake[1]}
    edge, way = rink.edge.tolist(), rink.way.tolist()
    for a, rows in (("EDGE", edge), ("WAY", way)):
        names |= {f"C_{a}_L": [r[0] for r in rows], f"C_{a}_U": [r[1] for r in rows]}
    names["C_LONG"] = rink.long.tolist()
    names |= {f"P_W{i}": v for i, v in enumerate(rink.spring)} | {f"P_LEAN{i}": v for i, v in enumerate(laws.LEAN)}
    names |= dict(P_WIDE=laws.BOARDS[0], P_LONG=laws.BOARDS[1], P_CORNER=laws.BOARDS[2], P_TURN=laws.TURN, P_BACK=laws.BACK, P_FAST0=laws.FAST[0], P_FAST1=laws.FAST[1],
                  P_NET=laws.NET, P_DEEP=laws.DEEP, P_POST=laws.POST, P_BAR=laws.BAR, P_PIPE=laws.PIPE, P_NARROW0=laws.NARROW[0], P_NARROW1=laws.NARROW[1],
                  P_SLOPE0=math.sin(math.radians(laws.SLOPE)), P_SLOPE1=math.cos(math.radians(laws.SLOPE)), C_ARM=laws.ARM, P_PAST=laws.PAST, P_HELD=laws.HELD, P_ROUND=laws.ROUND, P_FLAT=laws.FLAT, P_CHEST=laws.CHEST, P_NEARER=laws.NEARER, P_SHARE=laws.SHARE,
                  P_CAGE0=laws.CAGE[0], P_CAGE1=laws.CAGE[1], P_CAGE2=laws.CAGE[2], P_OFF=laws.OFF, P_AHEAD=laws.AHEAD, P_TOP=laws.TOP, P_LENGTH=laws.LENGTH,
                  P_LOW0=laws.LOW[0], P_LOW1=laws.LOW[1], P_HIGH0=laws.HIGH[0], P_HIGH1=laws.HIGH[1], P_FLOOR=laws.FLOOR, P_HEART=laws.HEART, P_MASS=laws.MASS,
                  P_FOLLOW=laws.FOLLOW[0], P_MOST=laws.FOLLOW[1], P_RAD=math.pi / 180, P_COS=rink.tilt[0], P_SIN=rink.tilt[1], P_AT=rink.knots.tolist(), P_BY=rink.bends.tolist(),
                  P_MESH_X=rink.mesh[:, 0].tolist(), P_MESH_Z=rink.mesh[:, 1].tolist(), P_BOX=laws.BOXES, P_NEAR=laws.NEAR,
                  P_CALM=laws.CALM, P_FIRST=laws.FIRST, P_OVER=laws.OVER, P_AFTER=laws.AFTER, P_KNEEL=1 - .5 ** .3, P_FROM=rink.steps.tolist(), P_MORE=rink.outs.tolist(), P_STILL=1e-26 if rink.dtype == torch.float64 else 1e-14)
    for a, row in dict(STAND=laws.STAND, GAIN=laws.GAIN, AGAINST=laws.AGAINST, TOPS=laws.TOPS, GLIDE=laws.GLIDE, CURL=laws.CURL, SINK=laws.SINK).items():
        names |= {f"P_{a}{i}": v for i, v in enumerate(row)}
    lines = [f"#define {a} {text(v)}" for a, v in names.items() if isinstance(v, (int, float, list, tuple))]
    lines += [f"#define K_{a}(keep) ((keep) ? {text(v[4].item())} : {text(v[0].item())})" for a, v in vars(rink.K).items()]
    lines += [f"#define P_KNOTS {len(rink.knots)}", f"#define P_STEPS {len(rink.steps)}", f"#define P_PIECES {len(rink.mesh) - 1}", f"#define P_BOXES {len(laws.BOXES[0])}", f"#define P_ROUNDS {laws.ROUNDS}"]
    return "\n".join(["#define DOUBLE"] * (rink.dtype == torch.float64) + ["#define R(a) ((real)(a))"] + lines) + "\n"


def library(source):
    """The finished library for this processor. Two programs that build it at the same time do not disturb each other."""
    compiler = next(filter(None, map(shutil.which, ("g++", "clang++", "c++"))), None)
    if compiler is None:
        raise Unavailable("no C++ compiler")
    flags = ["-O3", "-march=native", "-ffast-math", "-std=c++14", "-shared", "-fPIC"]
    machine = subprocess.run([compiler, "-march=native", "-E", "-dM", "-x", "c++", os.devnull], capture_output=True, text=True).stdout
    path = CACHE / f"rink-{hashlib.sha256(repr((source, flags, machine)).encode()).hexdigest()[:20]}.so"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as folder:
            code, new = Path(folder) / "rink.cpp", Path(folder) / "rink.so"
            code.write_text(source, encoding="utf-8")
            r = subprocess.run([compiler, *flags, "-o", str(new), str(code), "-lm"], capture_output=True, text=True)
            if r.returncode:
                raise Unavailable(f"{compiler} fails: {r.stderr[:600]}")
            os.replace(new, path)
    return ctypes.CDLL(str(path))


def source(rink, more):
    """The whole text for the compiler. more: files, or texts, that stand behind rink.cpp and use its laws, for instance link.text() and imagine.cpp."""
    more = more if isinstance(more, (list, tuple)) else [more] if more else []
    return header(rink) + "\n".join(p if isinstance(p, str) else p.read_text(encoding="utf-8") for p in (SOURCE, *more))


def plain(a):
    """What a compiled function gets: the place of a tensor, or a whole number."""
    return ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else ctypes.c_int(a)


class Processor:
    """step() and look() for the rows of a rink on a processor. With more than one thread of PyTorch the rinks are shared out.
    run() calls any function of the compiled text: its rows, one more array, from, to, and then whatever it wants."""

    def __init__(self, rink, more=None):
        self.lib = library(source(rink, more))
        if self.lib.size_of_rink() != rink.row.shape[1]:
            raise Unavailable("rink.cpp and STATE in rink.py differ")
        self.pool = None

    def run(self, name, row, other, *more):
        R, k, f = len(row), min(torch.get_num_threads(), max(1, len(row) // 64)), getattr(self.lib, name)
        f.restype, values = None, [plain(a) for a in more]              # more stays alive until the end: a tensor that nobody else holds would be gone before f reads it
        part = lambda i: f(plain(row), plain(other), R * i // k, R * (i + 1) // k, *values)
        if k == 1:
            return part(0)
        self.pool = self.pool or ThreadPoolExecutor(torch.get_num_threads())
        list(self.pool.map(part, range(k)))

    def step(self, row, u, *more):
        self.run("play", row, u, *more)

    def look(self, row):
        out = torch.empty(len(row), 2, 4, 152, dtype=row.dtype)
        self.run("look", row, out)
        return out


# ------------------------------------------------------------ the graphics card

def nvrtc():
    """The compiler for the card, as PyTorch brings it."""
    major = str(torch.version.cuda or "").split(".")[0]
    if not major:
        raise Unavailable("this PyTorch has no CUDA")
    lib = Path(torch.__file__).parent / "lib"
    if sys.platform == "win32":
        names = [f"nvrtc64_{major}0_0.dll", *map(str, sorted(lib.glob("nvrtc64_*.dll")))]
    else:
        names = [f"libnvrtc.so.{major}", *map(str, sorted(lib.glob("libnvrtc.so*"))), *map(str, sorted(lib.parents[1].glob("nvidia/**/libnvrtc.so*"))), "libnvrtc.so"]
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    raise Unavailable("no NVRTC library next to PyTorch")


def program(source, chip):
    """rink.cpp for this chip (86 is compute capability 8.6), as the text that the driver loads."""
    lib, ptr, size = nvrtc(), ctypes.c_void_p(), ctypes.c_size_t()
    options = [f"--gpu-architecture=compute_{chip}", "--std=c++14", "--use_fast_math"]
    lib.nvrtcCreateProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    for f in ("nvrtcGetProgramLogSize", "nvrtcGetPTXSize"):
        getattr(lib, f).argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    for f in ("nvrtcGetProgramLog", "nvrtcGetPTX"):
        getattr(lib, f).argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    if lib.nvrtcCreateProgram(ctypes.byref(ptr), source.encode(), b"rink.cu", 0, None, None):
        raise Unavailable("NVRTC does not start")
    try:
        failed = lib.nvrtcCompileProgram(ptr, len(options), (ctypes.c_char_p * len(options))(*(o.encode() for o in options)))
        if failed:
            lib.nvrtcGetProgramLogSize(ptr, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value + 1)
            lib.nvrtcGetProgramLog(ptr, log)
            raise Unavailable(f"NVRTC error {failed}: {log.value.decode(errors='replace')[:800]}")
        lib.nvrtcGetPTXSize(ptr, ctypes.byref(size))
        out = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetPTX(ptr, out)
        return out.raw
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(ptr))


class Card:
    """step() and look() for the rows of a rink on a graphics card: one call for all rinks. names: the functions of a second file, see source()."""
    BLOCK = 64

    def __init__(self, rink, more=None, names=()):
        self.device = torch.device(rink.device)
        with torch.cuda.device(self.device):
            torch.zeros(1, device=self.device)                          # PyTorch opens the card, and what follows uses the same context
            about = torch.cuda.get_device_properties(torch.cuda.current_device())
            code = program(source(rink, more), f"{about.major}{about.minor}")
            self.driver = lib = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
            p, i = ctypes.c_void_p, ctypes.c_uint
            lib.cuModuleLoadData.argtypes = [ctypes.POINTER(p), ctypes.c_char_p]
            lib.cuModuleGetFunction.argtypes = [ctypes.POINTER(p), p, ctypes.c_char_p]
            lib.cuLaunchKernel.argtypes = [p, i, i, i, i, i, i, i, p, ctypes.POINTER(p), ctypes.POINTER(p)]
            self.module, self.kernels = p(), {k: p() for k in ("play", "look", *names)}
            self.check(lib.cuModuleLoadData(ctypes.byref(self.module), code))
            for name, kernel in self.kernels.items():
                self.check(lib.cuModuleGetFunction(ctypes.byref(kernel), self.module, name.encode()))

    @staticmethod
    def check(code):
        if code:
            raise Unavailable(f"the driver of the card says error {code}")

    def step(self, row, u, *more):
        self.run("play", row, u, *more)

    def look(self, row):
        out = torch.empty(len(row), 2, 4, 152, dtype=row.dtype, device=row.device)
        self.run("look", row, out)
        return out

    def run(self, name, row, other, *more):
        values = [plain(a) for a in (row, other, 0, len(row), *more)]
        args = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            self.check(self.driver.cuLaunchKernel(self.kernels[name], -(-len(row) // self.BLOCK), 1, 1, self.BLOCK, 1, 1, 0, stream, args, None))


def engine(rink, more=None, names=()):
    """The compiled step for this rink. Raises Unavailable where there is none."""
    try:
        return Card(rink, more, names) if rink.device.type == "cuda" else Processor(rink, more) if rink.device.type == "cpu" else None
    except (OSError, AttributeError, RuntimeError) as e:
        raise Unavailable(str(e)) from e
