"""The Java part of Pyserini: Anserini, which indexes and searches with Lucene. ``anserini()`` is its library and ``classes()`` gives its
classes to this process; Pyserini's own Python modules are not imported. Since 2.5 they fetch lists of ready-made indexes from
the internet when they are imported, which fails on a node without it, and they need PyTorch: so Pyserini is installed without what it depends on
(scripts/build_venv.sh).

It needs Java 21 or newer. The ``java`` of a Mac is often an older one, and Homebrew's openjdk@21 is not on the PATH: ``home`` looks for
one (from DRA_Uncertainty's retriever.py, which knew the library of Linux only).
"""

import importlib.util
import os
import re
import shutil
import subprocess
from pathlib import Path

NEEDED = 21
HEAP = "4g"   # of one Java machine
HOW = f"Anserini needs Java {NEEDED}. Mac: brew install openjdk@{NEEDED}. Snellius: module load Java/21.0.7. Or set JAVA_HOME"


def version_of(home: Path) -> int:
    """The major version of the Java in ``home``; 0 when there is none."""
    release = home / "release"
    found = re.search(r'JAVA_VERSION="(?:1\.)?(\d+)', release.read_text()) if release.is_file() else None
    return int(found[1]) if found else 0


def library(home: Path) -> Path | None:
    """The Java machine itself (Linux: .so, Mac: .dylib)."""
    return next((p for n in ("libjvm.so", "libjvm.dylib") if (p := home / "lib" / "server" / n).is_file()), None)


def _candidates():
    if os.environ.get("JAVA_HOME"):
        yield Path(os.environ["JAVA_HOME"])
    if java := shutil.which("java"):
        yield Path(java).resolve().parents[1]
    mac = Path("/usr/libexec/java_home")
    if mac.is_file():
        found = subprocess.run([mac, "-v", f"{NEEDED}+"], capture_output=True, text=True)
        if found.returncode == 0:
            yield Path(found.stdout.strip())
    for prefix in ("/opt/homebrew", "/usr/local"):
        yield Path(prefix) / f"opt/openjdk@{NEEDED}/libexec/openjdk.jdk/Contents/Home"


def home() -> Path:
    """The first Java that is new enough; raises when there is none."""
    for path in _candidates():
        if version_of(path) >= NEEDED and library(path):
            return path
    raise RuntimeError(f"no Java {NEEDED} found. {HOW}")


def anserini() -> Path:
    """The library (a .jar) that comes with Pyserini."""
    spec = importlib.util.find_spec("pyserini")
    found = sorted((Path(spec.origin).parent / "resources" / "jars").glob("anserini-*-fatjar.jar")) if spec and spec.origin else []
    if not found:
        raise RuntimeError("Pyserini is not installed: pip install pyjnius, then pip install --no-deps pyserini==2.5.0")
    return found[-1]


def classes():
    """``autoclass`` of pyjnius: a Java class by its name. The first call starts Java in this process."""
    anserini()
    path = home()
    os.environ.update(JAVA_HOME=str(path), JVM_PATH=str(library(path)))   # read when jnius is imported
    try:
        import jnius_config
    except ImportError as e:
        raise RuntimeError("pyjnius is not installed: pip install -r requirements.txt") from e
    if not jnius_config.vm_running:
        # -Xrs: Java leaves SIGTERM and SIGINT to Python, which then stops its vLLM server
        jnius_config.add_options(f"-Xmx{HEAP}", "-Xrs")
    from pyserini.pyclass import autoclass
    autoclass("org.apache.logging.log4j.core.config.Configurator").setRootLevel(autoclass("org.apache.logging.log4j.Level").ERROR)
    return autoclass
