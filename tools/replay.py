"""Replay independently configured HullScout result points."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import struct
import subprocess


def truth_rows(path):
    with path.open("rb") as f:
        n, d = struct.unpack("<ii", f.read(8))
        if n <= 0 or d <= 0:
            raise ValueError("Invalid truth shape")
        rows = [list(row) for row in struct.iter_unpack(f"<{d}i", f.read())]
    if len(rows) != n:
        raise ValueError("Truth length does not match header")
    return rows


def quantile(samples, p):
    values = sorted(samples)
    x = (len(values) - 1) * p
    n = int(x)
    return (
        values[n]
        if n == len(values) - 1
        else values[n] + (x - n) * (values[n + 1] - values[n])
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--bin", type=Path, required=True)
    cli.add_argument("--index", type=Path, required=True)
    cli.add_argument("--queries", type=Path, required=True)
    cli.add_argument("--truth", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument(
        "--point", action="append", help="Select one or more named working points"
    )
    cli.add_argument(
        "--top-k",
        type=int,
        choices=(1, 10, 50, 100),
        help="Use the paper's separate Top-k settings",
    )
    cli.add_argument(
        "--verify", action="store_true", help="Require the frozen Recall@10 counts"
    )
    a = cli.parse_args()
    c = json.loads(a.config.read_text())
    if a.top_k is not None:
        top = c.get("top_k", {}).get(str(a.top_k))
        if top is None:
            cli.error("This dataset has no separate Top-k configuration")
        c.update(top)
        c["result_count"] = a.top_k
    a.out.mkdir(parents=True, exist_ok=True)
    picks = {name: c["points"][name] for name in (a.point or c["points"])}
    truth = truth_rows(a.truth) if a.truth else None
    if a.verify and (
        truth is None or len(truth) != c["queries"] or a.top_k is not None
    ):
        cli.error("--verify requires the release Recall@10 cohort")
    if a.verify:
        path = Path(__file__).resolve().parents[1] / "data/sources.json"
        fixed = json.loads(path.read_text())[c["dataset"]]["input_sha256"]
        for name, file in (
            ("test-query.fbin", a.queries),
            ("test-truth.ibin", a.truth),
        ):
            if hashlib.sha256(file.read_bytes()).hexdigest() != fixed[name]["sha256"]:
                raise ValueError(f"Frozen input checksum differs: {name}")
    base = a.out / "menu.tsv"
    with base.open("w") as f:
        for name, p in picks.items():
            nums = (p["main_probes"], p["side_probes"], p["side_refine"], p["rc_base"])
            f.write(name + "\t" + "\t".join(map(str, nums)) + "\n")
    trace = a.out / "requests.tsv"
    cmd = [
        a.bin.resolve(),
        a.index,
        a.queries,
        str(c["vector_count"]),
        str(c["lists"]),
        str(c["side_byte_cap"]),
        base,
        trace,
        str(a.threads),
    ]
    subprocess.run(cmd, check=True)
    rows = {p: [] for p in picks}
    with trace.open(newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            group = rows[r["point"]]
            q = int(r["query"])
            if q != len(group):
                raise ValueError("Missing or duplicated query")
            h = list(map(int, r["ids"].split(","))) if r["ids"] else []
            if len(h) != len(set(h)) or (
                h and (min(h) < 0 or max(h) >= c["vector_count"])
            ):
                raise ValueError("Invalid returned ID")
            if a.verify and len(h) != c["result_count"]:
                raise ValueError("Incomplete returned result")
            point = picks[r["point"]]
            width = max(point["main_probes"], point["side_probes"])
            budget = min(c["lists"], max(point["rc_base"], width + 64))
            if int(r["rc"]) != point.get("actual_rc", budget):
                raise ValueError(
                    "Actual centroid budget differs from the expected budget"
                )
            matches = (
                len(set(h).intersection(truth[q][: c["result_count"]]))
                if truth is not None
                else None
            )
            group.append((int(r["wall_ns"]), matches))
    profile = {}
    for name, group in rows.items():
        if not group or truth is not None and len(group) != len(truth):
            raise ValueError("Incomplete query cohort")
        times = [r[0] for r in group]
        values = {
            "queries": len(group),
            "mean_us": statistics.fmean(times) / 1000,
            "p95_us": quantile(times, 0.95) / 1000,
        }
        if truth is not None:
            hits = sum(r[1] for r in group)
            expected = picks[name].get("expected_hits")
            values.update(
                hits=hits,
                recall=hits / (len(group) * c["result_count"]),
                expected_hits=expected,
            )
            if a.verify and hits != expected:
                raise ValueError(f"{name}: expected {expected} hits, observed {hits}")
        profile[name] = values
    targets = {}
    for target, t in c.get("targets", {}).items():
        if t["lower"] in profile and t["upper"] in profile:
            lo, hi = profile[t["lower"]], profile[t["upper"]]
            w = t["weight_upper"]
            fields = ["mean_us", "p95_us"] + ["recall"] * (truth is not None)
            targets[target] = {f: (1 - w) * lo[f] + w * hi[f] for f in fields}
    payload = {"points": profile, "targets": targets}
    (a.out / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"Evaluated {len(profile)} working points and {len(targets)} matched-recall targets"
    )


if __name__ == "__main__":
    main()
