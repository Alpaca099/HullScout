"""Build the HullScout primary index, Prox-Hull assignments, and the 48-byte bank."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

DATA = Path(__file__).resolve().parents[1] / "data"


def sha256(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(args, environment):
    subprocess.run(args, env=environment, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--bin-dir", type=Path, required=True)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--parameters",
        type=Path,
        help="Path to the optional frozen-parameter ZIP after extraction",
    )
    p.add_argument("--learn", type=Path, help="Training matrix for a new partition")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    ds = config["dataset"]
    if bool(a.parameters) == bool(a.learn):
        p.error(
            "Supply --parameters for a frozen rebuild or --learn for a fresh partition"
        )
    if a.threads < 1:
        p.error("--threads must be positive")
    if a.parameters:
        reference = json.loads((DATA / "sources.json").read_text())
        if ds not in reference:
            p.error("--parameters requires one of the four published benchmark configs")
        expected = reference[ds]
        meta = json.loads((a.parameters / "MANIFEST.json").read_text())
        frozen = a.parameters / ds
        for name in (
            "centroids.fbin",
            "primary.ibin",
            "codec/project.fbin",
            "codec/book.fbin",
            "codec/centers.fbin",
            "test-truth.ibin",
        ):
            path = frozen / name
            if sha256(path) != meta[f"{ds}/{name}"]["sha256"]:
                raise ValueError(f"Frozen parameter checksum differs: {name}")
        for name in ("centroids.fbin", "primary.ibin"):
            if (
                meta[f"{ds}/{name}"]["sha256"]
                != expected["input_sha256"][name]["sha256"]
            ):
                raise ValueError(f"Parameter cohort differs: {name}")
    slots = a.output
    slots.mkdir()
    base = a.prepared / "base.fbin"
    (slots / "base.fbin").symlink_to(base.resolve(strict=True))
    args = dict(
        OMP_NUM_THREADS=str(a.threads),
        OPENBLAS_NUM_THREADS=str(a.threads),
        MKL_NUM_THREADS="1",
    )
    env = os.environ | args
    exe = (a.bin_dir / "hullscout-index").resolve(strict=True)
    if a.parameters:
        for name in ("centroids.fbin", "primary.ibin"):
            shutil.copyfile(frozen / name, slots / name)
        rotation = DATA / ds / "rotation.bin"
        if sha256(rotation) != expected["input_sha256"]["rotation.bin"]["sha256"]:
            raise ValueError("Unexpected frozen rotation")
        tail = [rotation]
    else:
        run(
            [
                exe,
                "partition",
                slots,
                a.learn,
                str(config["lists"]),
                "20261124",
                str(a.threads),
            ],
            env,
        )
        tail = []
    run([exe, "build", slots, slots / "index-32.rabitq", str(a.threads), *tail], env)
    configurations = [config, *config.get("top_k", {}).values()]
    use_side = any(
        point["side_probes"] > 0
        for settings in configurations
        for point in settings["points"].values()
    )
    if not use_side:
        print(json.dumps({"side_enabled": False}, indent=2))
        return
    profile = slots / "assignments"
    run(
        [
            (a.bin_dir / "hullscout-assign").resolve(strict=True),
            slots,
            profile,
            str(a.threads),
        ],
        env,
    )
    extra = ["--codec", frozen / "codec"] if a.parameters else []
    run(
        [
            sys.executable,
            Path(__file__).with_name("encode.py"),
            slots,
            profile,
            "--config",
            a.config,
            "--threads",
            str(a.threads),
            *extra,
        ],
        env,
    )
    storage = json.loads((slots / "bank48/storage.json").read_text())
    if a.parameters and storage["edge_digest"] != expected["edge_digest"]:
        raise ValueError(
            "Rebuilt Prox-Hull destinations differ from the frozen edge digest"
        )
    print(json.dumps(storage, indent=2))


if __name__ == "__main__":
    main()
