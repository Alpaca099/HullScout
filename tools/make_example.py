"""Create small, independent reference matrices and a HullScout configuration."""

import argparse
import json
from pathlib import Path

import numpy as np


def write_matrix(path, matrix):
    with path.open("xb") as output:
        np.asarray(matrix.shape, dtype="<i4").tofile(output)
        matrix.tofile(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dimension", type=int, default=77)
    parser.add_argument("--lists", type=int, default=64)
    parser.add_argument("--primary-only", action="store_true")
    args = parser.parse_args()
    if not 0 < args.dimension <= 65_536 or args.lists < 32 or args.lists % 32:
        parser.error("Use an input width of 1–65536 and a multiple of 32 lists")

    rng = np.random.default_rng(7)
    training_count = max(4096, 2 * args.lists)
    base_count = max(6144, training_count)
    query_count = 24
    learn = rng.standard_normal((training_count, args.dimension)).astype("<f4")
    base = rng.standard_normal((base_count, args.dimension)).astype("<f4")
    queries = rng.standard_normal((query_count, args.dimension)).astype("<f4")
    truth = np.empty((query_count, 10), dtype="<i4")
    base64 = base.astype("f8")
    for row, query in zip(truth, queries, strict=True):
        residuals = base64 - query
        distance = np.einsum("ij,ij->i", residuals, residuals)
        row[:] = np.argsort(distance, kind="stable")[:10]

    args.output.mkdir()
    for name, matrix in (
        ("base.fbin", base),
        ("learn.fbin", learn),
        ("queries.fbin", queries),
        ("truth.ibin", truth),
    ):
        write_matrix(args.output / name, matrix)

    points = {"primary": dict(main_probes=12, side_probes=0, side_refine=0, rc_base=64)}
    if not args.primary_only:
        points["hullscout"] = dict(
            main_probes=12, side_probes=4, side_refine=20, rc_base=64
        )
    config = {
        "dataset": "example",
        "lists": args.lists,
        "vector_count": base_count,
        "queries": query_count,
        "result_count": 10,
        "side_byte_cap": 0 if args.primary_only else 16 * 1024**2,
        "points": points,
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
