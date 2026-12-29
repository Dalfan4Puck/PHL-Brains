"""Build an offline host with the user's local game and versioned Workshop mod."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Release:
    build: str
    ctu: str
    assembly: str
    plugin: str
    scene: str
    player: str
    engine: str
    managers: tuple[int, ...]


# The only scene edits in the disposable cache are m_IsActive flags on the
# 17 startup managers (menu, chat, network, audio, etc.). Offsets are valid
# only for these exact files. The original rink and all prefabs stay intact.
SUPPORTED = (
    Release(
        "B1692",
        "0.6a-b1127",
        "201fff51ded224d431bd3098453e5d4d978b0505c033bfafa5eed440a90ffba0",
        "fcc7ff87ecff31c4ee467e963b85b9d3630c8ab8859d7355ed670f1ae8076dc1",
        "650c06d5d75ab2dc3b80dfcc96c0d12be7f9ae7ca69bef23c6698c7e876cd775",
        "fbb9c467420c770634df512f2a2d396176003beac2f76da09c07abd4a296b6c2",
        "d07b8e0da62d945877fc1553f479d1d0bedbd77e02111314503d9b83e2e10630",
        (
            7278,
            7346,
            7450,
            7514,
            7582,
            7634,
            7698,
            7766,
            8390,
            8470,
            8618,
            8678,
            8766,
            8846,
            8910,
            8986,
            9070,
        ),
    ),
    Release(
        "B1572",
        "0.6a-b1124",
        "b453d481f4cc3d414bfc70d9bef320a3c534eeb1800212c9297cad59ee86d4c7",
        "3e977029055bf3bdf809d11ab83851314d621b06382a68596bad491f5bd59c9a",
        "fcb2823d6a7d67eb677c523f62cb690603bec9a2b5ee7461190bd73cf302a5f6",
        "a85436dfaa5542dbb92549f699f9bbcace5bdc74817ee453e389e34baa410d3d",
        "8698332fa0d299291b58e71a505db6f20a8f291a2b7349421f93a4f9838ed895",
        (
            7118,
            7186,
            7290,
            7354,
            7422,
            7474,
            7538,
            7606,
            8206,
            8278,
            8426,
            8486,
            8574,
            8654,
            8718,
            8794,
            8878,
        ),
    ),
)
HARMONY = "6c898933b52149e8bcf6722305c7e4d94add47c9e53b364096f91721624c0877"
HOST = Path(__file__).resolve().parent / "host"
PLUGIN = "CompTweaksUnlimited.dll"
DATA = Path("Puck_Data")
MANAGED = DATA / "Managed"
PROJECT = "LeagueIce.csproj"
FILES = ("Lineup.cs", "Rink.cs", "Edgework.cs", "GoalFrame.cs", "Timing.cs", "Tuning.cs", PROJECT)
CACHE = Path(
    os.environ.get("PHL_CTU_HOME")
    or Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "PHL-Brains" / "ctu"
).resolve()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def encoded(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf8")


def fingerprint(data):
    return hashlib.sha256(encoded(data)).hexdigest()


def require(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f"Expected {path.name} with SHA-256 {expected}. Check your Puck and CTU builds.")


def detect(game=None, ctu=None):
    root = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Steam/steamapps"
    game = Path(game or os.environ.get("PUCK_GAME") or root / "common/Puck").resolve()
    binary = game / MANAGED / "Puck.dll"
    if not binary.is_file():
        raise ValueError("Point --game at the installed folder containing Puck.exe.")
    game_hash = sha(binary)
    version = next((v for v in SUPPORTED if v.assembly == game_hash), None)
    if version is None:
        raise ValueError(
            f"Unrecognized Puck.dll {game_hash}. Supported builds are "
            + ", ".join(v.build for v in SUPPORTED)
            + ". No files changed."
        )
    mod = Path(
        ctu or os.environ.get("PUCK_CTU") or game.parent.parent / "workshop/content/2994020/3775277370"
    ).resolve()
    if mod.is_dir():
        specific = mod / version.build / PLUGIN
        mod = specific if specific.is_file() else mod / PLUGIN
    if not mod.is_file() or sha(mod) != version.plugin:
        raise ValueError(
            f"{version.build} needs CTU {version.ctu}. Point --ctu at Workshop item "
            f"3775277370 or its {version.build}/{PLUGIN}. The top-level DLL may be older."
        )
    require(game / DATA / "level0", version.scene)
    require(game / "Puck.exe", version.player)
    require(game / "UnityPlayer.dll", version.engine)
    require(game / MANAGED / "0Harmony.dll", HARMONY)
    return game, mod, version


def host_hash():
    return fingerprint({name: sha(HOST / name) for name in FILES})


def private_scene(data, version):
    if hashlib.sha256(data).hexdigest() != version.scene:
        raise ValueError("Unknown startup scene. Refusing to change any bytes.")
    raw = bytearray(data)
    for i in version.managers:
        if raw[i] != 1:
            raise ValueError("Unexpected startup manager")
        raw[i] = 0
    return bytes(raw)


def registration(assembly_data, init_data):
    asm = json.loads(assembly_data)
    init = json.loads(init_data)
    if "LeagueIce.dll" in asm["names"] or len(asm["names"]) != len(asm["types"]):
        raise ValueError("Use the original installation as the source.")
    asm["names"].append("LeagueIce.dll")
    asm["types"].append(16)
    # Use the local practice entry point in this process. Keep the stock
    # serialization initializers required by the physical components.
    regular = [item for item in init["root"] if item["className"] != "LifecycleManager"]
    if len(init["root"]) - len(regular) != 3:
        raise ValueError("Unknown startup registration.")
    regular.append(
        dict(
            assemblyName="LeagueIce",
            nameSpace="PhlSandbox",
            className="Gym",
            methodName="Boot",
            loadTypes=1,
            isUnityClass=False,
        )
    )
    init["root"] = regular
    return encoded(asm), encoded(init)


def copy_runtime(game, mod, dest, version):
    if dest.exists() or game in dest.resolve().parents or dest.resolve() == game:
        raise ValueError("A new private folder outside Puck is required.")
    dest.mkdir()
    (dest / DATA).mkdir()
    for name in ("Puck.exe", "UnityPlayer.dll", "dstorage.dll", "dstoragecore.dll"):
        shutil.copyfile(game / name, dest / name)
    for rel in (Path("MonoBleedingEdge"), DATA / "Resources", MANAGED):
        shutil.copytree(game / rel, dest / rel)
    plugins = DATA / "Plugins" / "x86_64"
    (dest / plugins).mkdir(parents=True)
    for name in ("lib_burst_generated.dll", "libonigwrap.dll"):
        if (game / plugins / name).is_file():
            shutil.copyfile(game / plugins / name, dest / plugins / name)
    # Skip workshop loaders, additional plugins, configs and all streaming media.
    for p in (game / DATA).iterdir():
        if p.is_file() and (
            p.suffix in (".assets", ".resS", ".resource")
            or p.name in ("level1", "level2", "app.info", "boot.config", "globalgamemanagers")
        ):
            shutil.copyfile(p, dest / DATA / p.name)
    (dest / DATA / "level0").write_bytes(private_scene((game / DATA / "level0").read_bytes(), version))
    names = ("ScriptingAssemblies.json", "RuntimeInitializeOnLoads.json")
    for name, doc in zip(names, registration(*[(game / DATA / n).read_bytes() for n in names])):
        (dest / DATA / name).write_bytes(doc)
    (dest / "Plugins").mkdir()
    shutil.copyfile(mod, dest / "Plugins" / PLUGIN)


def compile_host(dest, build):
    build.mkdir()
    for name in FILES:
        shutil.copyfile(HOST / name, build / name)
    subprocess.run(
        [
            "dotnet",
            "build",
            PROJECT,
            "-c",
            "Release",
            "--nologo",
            "-v:q",
            "-p:GameDir=" + str(dest),
            "-p:ModPath=" + str(dest / "Plugins" / PLUGIN),
        ],
        cwd=build,
        check=True,
        env=dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT="1"),
    )
    target = dest / MANAGED / "LeagueIce.dll"
    if target.exists():
        raise ValueError("Unexpected existing host assembly")
    shutil.copyfile(build / "bin/Release/netstandard2.1/LeagueIce.dll", target)


def manifest(path, version):
    require(path / MANAGED / "Puck.dll", version.assembly)
    require(path / MANAGED / "0Harmony.dll", HARMONY)
    require(path / "Plugins" / PLUGIN, version.plugin)
    require(path / "Puck.exe", version.player)
    require(path / "UnityPlayer.dll", version.engine)
    files = [
        DATA / "level0",
        DATA / "ScriptingAssemblies.json",
        DATA / "RuntimeInitializeOnLoads.json",
        MANAGED / "LeagueIce.dll",
        MANAGED / "Puck.Core.dll",
        MANAGED / "Puck.Bootstrap.dll",
    ]
    return dict(
        game=version.build,
        puck=version.assembly,
        ctu=version.ctu,
        plugin=version.plugin,
        harmony=HARMONY,
        player=version.player,
        engine=version.engine,
        host=host_hash(),
        files={p.name: sha(path / p) for p in files},
    )


def runtime(version):
    return CACHE / f"{version.build}-{host_hash()[:16]}"


def installed(version):
    dest = runtime(version)
    if not (dest / "ready.json").is_file():
        raise ValueError("Run match setup for this build first.")
    proof = manifest(dest, version)
    if json.loads((dest / "ready.json").read_bytes()) != proof:
        raise ValueError("The isolated runtime changed. Use a new PHL_CTU_HOME and run setup again.")
    return dest, proof


def check_home(game, mod):
    if any(CACHE.is_relative_to(d) for d in (game, mod.parent)) or any(
        part.lower() in ("steamapps", "workshop") for part in CACHE.parts
    ):
        raise ValueError("PHL_CTU_HOME must be outside the game and Workshop folders.")


def prepare(game=None, ctu=None):
    game, mod, version = detect(game, ctu)
    if os.name != "nt" or not shutil.which("dotnet"):
        raise ValueError("The headless engine needs Windows x64 and the .NET SDK.")
    check_home(game, mod)
    dest = runtime(version)
    if not dest.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="setup-", dir=CACHE) as folder:
            stage = Path(folder) / "ice"
            copy_runtime(game, mod, stage, version)
            compile_host(stage, Path(folder) / "build")
            (stage / "ready.json").write_bytes(encoded(manifest(stage, version)))
            if stage.resolve().parent.parent != CACHE or dest.resolve().parent != CACHE:
                raise ValueError("Unexpected runtime location")
            stage.rename(dest)
    return installed(version)
