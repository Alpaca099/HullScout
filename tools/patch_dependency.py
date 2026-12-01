"""Apply HullScout's extension to a private upstream source copy."""

import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

source, destination, patch = map(Path, sys.argv[1:])
patch = patch.resolve(strict=True)
source = source.resolve(strict=True)
if not (source / "include/rabitqlib/index/ivf/ivf.hpp").is_file():
    raise SystemExit("RABITQ_SOURCE must point to the pinned upstream checkout")
files = ("src/index/ivf.cpp", "include/rabitqlib/index/ivf/ivf.hpp")
fingerprint = hashlib.sha256(patch.read_bytes())
for name in files:
    fingerprint.update((source / name).read_bytes())
stamp = fingerprint.hexdigest()
if destination.exists():
    if (destination / ".hullscout-patch").read_text().strip() != stamp:
        raise SystemExit(
            "Dependency inputs changed. Configure in a new build directory."
        )
else:
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "_build"),
    )
    subprocess.run(
        ["patch", "--batch", "--forward", "-p1", "-i", str(patch)],
        cwd=destination,
        check=True,
    )
    (destination / ".hullscout-patch").write_text(stamp + "\n")
