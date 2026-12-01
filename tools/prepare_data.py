"""Fetch the recorded public objects and materialize the four matrix layouts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def digest(path):
    check = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            check.update(block)
    return check.hexdigest()


def fetch(objects, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name, v in objects.items():
        file = folder / name
        tmp = file.with_suffix(file.suffix + ".part")
        if file.exists():
            obj = file
        else:
            print(
                f"Downloading {name} ({v['size']:,} bytes)", file=sys.stderr, flush=True
            )
            with (
                urllib.request.urlopen(v["url"], timeout=120) as response,
                tmp.open("wb") as out,
            ):
                received = 0
                next_percent = 10
                for block in iter(lambda: response.read(1 << 20), b""):
                    out.write(block)
                    received += len(block)
                    percent = 100 * received // v["size"]
                    if percent >= next_percent:
                        print(
                            f"{name}: {min(percent,100)}% ({received:,} bytes)",
                            file=sys.stderr,
                            flush=True,
                        )
                        next_percent = (percent // 10 + 1) * 10
            obj = tmp
        if (
            obj.stat().st_size != v["size"]
            or v.get("sha256")
            and digest(obj) != v["sha256"]
        ):
            raise ValueError(f"Public object fingerprint differs: {name}")
        if obj == tmp:
            tmp.rename(file)


def normalize(values):
    original = np.asarray(values, dtype="<f4").astype("f8")
    norm = np.linalg.norm(original, axis=1)
    if np.any(norm <= 0) or not np.isfinite(norm).all():
        raise ValueError("Invalid vector norm")
    out = np.ascontiguousarray(original / norm[:, None], dtype="<f4")
    out[out == 0] = 0
    return out


def write(path, values):
    with path.open("xb") as f:
        np.asarray(values.shape, dtype="<i4").tofile(f)
        values.tofile(f)


def fvecs(path, output, d, kind="<f4"):
    records = np.memmap(path, dtype="<i4", mode="r").reshape(-1, d + 1)
    if not np.all(records[:, 0] == d):
        raise ValueError(f"Bad vector record width in {path}")
    with output.open("xb") as f:
        np.asarray((len(records), d), dtype="<i4").tofile(f)
        for start in range(0, len(records), 8192):
            block = records[start : start + 8192, 1:].view(kind)
            block.tofile(f)


def array(values, d):
    if values.null_count:
        raise ValueError("Null embedding")
    out = values.flatten().to_numpy(zero_copy_only=False).reshape(-1, d)
    if len(out) != len(values):
        raise ValueError("Wrong embedding dimension")
    return normalize(out)


def gist(source, out):
    name = source / "gist-960-euclidean.hdf5"
    if not name.is_file():
        for raw, target in (
            ("base", "base"),
            ("learn", "learn"),
            ("query", "test-query"),
        ):
            fvecs(source / f"gist_{raw}.fvecs", out / f"{target}.fbin", 960)
        return
    import h5py

    with h5py.File(name, "r") as f:
        for key, target, n in (
            ("train", "base", 1_000_000),
            ("test", "test-query", 1_000),
        ):
            values = f[key]
            if values.shape != (n, 960):
                raise ValueError(f"Unexpected GIST {key} shape")
            with (out / f"{target}.fbin").open("xb") as output:
                np.asarray(values.shape, dtype="<i4").tofile(output)
                for start in range(0, n, 8192):
                    np.asarray(values[start : start + 8192], dtype="<f4").tofile(output)


def published(ds, source, out, shape):
    from pyarrow import parquet as pq

    n, d = shape["count"], shape["dimension"]
    files = (
        [source / "train.parquet"]
        if ds == "qwen4096"
        else [source / f"train-{j:02}-of-10.parquet" for j in range(10)]
    )
    ids = np.empty(n, dtype="<i8")
    at = 0
    with (out / "base.fbin").open("xb") as f:
        np.asarray((n, d), dtype="<i4").tofile(f)
        for path in files:
            for b in pq.ParquetFile(path).iter_batches(
                batch_size=8192, columns=["id", "emb"]
            ):
                values = array(b.column("emb"), d)
                ids[at : at + len(b)] = b.column("id").to_numpy()
                values.tofile(f)
                at += len(b)
    if at != n:
        raise ValueError("Not all published base rows were read")
    order = np.argsort(ids)
    if np.any(ids[order][1:] == ids[order][:-1]):
        raise ValueError("Duplicate base IDs")
    test = pq.read_table(source / "test.parquet", columns=["id", "emb"])
    query_ids = test["id"].to_numpy()
    query_vectors = array(test["emb"].combine_chunks(), d)
    if ds == "qwen4096":
        with (DATA / ds / "query-ids.tsv").open() as f:
            selected = list(csv.DictReader(f, delimiter="\t"))
        position = [int(r["release_row"]) for r in selected]
        if any(
            int(r["published_query_id"]) != query_ids[i]
            or hashlib.blake2b(query_vectors[i].tobytes(), digest_size=16).hexdigest()
            != r["FP32_normalized_blake2b128"]
            for i, r in zip(position, selected, strict=True)
        ):
            raise ValueError("Qwen published rows or normalized vectors differ")
        query_ids = query_ids[position]
        query_vectors = query_vectors[position]
    neighbors = "neighbors" if ds == "qwen4096" else "neighbors_id"
    gt = pq.read_table(source / "neighbors.parquet", columns=["id", neighbors])
    by_query = {int(i): j for j, i in enumerate(gt["id"].to_numpy())}
    public_ids = np.asarray(
        [gt[neighbors][by_query[int(i)]].as_py() for i in query_ids], dtype="<i8"
    )
    pos = np.searchsorted(ids[order], public_ids)
    if pos.max() >= n or not np.array_equal(ids[order[pos]], public_ids):
        raise ValueError("Published neighbor does not name a base row")
    width = 100 if ds == "qwen4096" else 10
    write(out / "test-query.fbin", query_vectors)
    write(out / "test-truth.ibin", order[pos[:, :width]].astype("<i4"))
    np.save(out / "base-public-ids.npy", ids, allow_pickle=False)
    np.save(out / "test-public-ids.npy", query_ids, allow_pickle=False)


def dbpedia(source, out, spec):
    from pyarrow import parquet as pq

    d = spec["geometry"]["dimension"]
    n = spec["geometry"]["count"]
    related = DATA / "db"
    roles = ("train", "cal", "dev", "test")
    requested = {}
    positions = {}
    for role in roles:
        ids = (related / f"{role}-source-ids.txt").read_text().splitlines()
        requested[role] = np.empty((len(ids), d), dtype="<f4")
        for j, pub in enumerate(ids):
            if pub in positions:
                raise ValueError("DBpedia splits overlap")
            positions[pub] = (role, j)
    excluded = set((related / "excluded-source-ids.txt").read_text().splitlines())
    at = 0
    found = set()
    with (
        (out / "base.fbin").open("xb") as f,
        (out / "base-public-ids.txt").open("x", encoding="utf-8") as external,
    ):
        np.asarray((n, d), dtype="<i4").tofile(f)
        for name in spec["source_objects"]:
            data = pq.ParquetFile(source / name)
            col = "text-embedding-3-large-3072-embedding"
            for b in data.iter_batches(batch_size=4096, columns=["_id", col]):
                batch = array(b.column(col), d)
                keep = []
                for j, pub in enumerate(b.column("_id").to_pylist()):
                    if pub in positions:
                        role, slot = positions[pub]
                        if pub in found:
                            raise ValueError("DBpedia public IDs repeat")
                        requested[role][slot] = batch[j]
                        found.add(pub)
                    elif pub not in excluded:
                        keep.append(j)
                        external.write(pub + "\n")
                at += len(keep)
                batch[keep].tofile(f)
    if at != n or found != set(positions):
        raise ValueError("Incomplete DBpedia splits")
    for role, queries in requested.items():
        write(out / f"{role}-query.fbin", queries)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("gist", "openai", "db", "qwen4096"))
    p.add_argument("source", type=Path, help="Directory of original data files")
    p.add_argument("--output", type=Path)
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    spec = json.loads((DATA / "sources.json").read_text())[a.dataset]
    if a.fetch:
        fetch(spec["source_objects"], a.source)
    if not a.output:
        return
    a.output.mkdir()
    if a.dataset == "gist":
        gist(a.source, a.output)
    elif a.dataset == "db":
        dbpedia(a.source, a.output, spec)
    else:
        published(a.dataset, a.source, a.output, spec["geometry"])
    original = spec["input_sha256"].get("test-query.fbin")
    if digest(a.output / "test-query.fbin") != original["sha256"]:
        raise ValueError(
            "Processed official test queries differ from the archived cohort"
        )


if __name__ == "__main__":
    main()
