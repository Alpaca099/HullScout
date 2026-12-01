"""Select Prox-Hull prefixes and encode destination residuals into a 48-byte bank."""

import argparse
import hashlib
import json
from pathlib import Path

import faiss
import numpy as np

WIDTH = 48
PROJECTED = 4 * WIDTH
ALLOCATION_SLACK = 64 * 1024
CONSTRUCTION_HEADROOM = 28 * 1024


def matrix(path, dtype):
    with path.open("rb") as f:
        n, d = np.fromfile(f, dtype="<i4", count=2)
    if (
        n <= 0
        or d <= 0
        or path.stat().st_size != 8 + int(n) * int(d) * np.dtype(dtype).itemsize
    ):
        raise ValueError(f"Incorrect binary matrix: {path}")
    return np.memmap(path, dtype=dtype, mode="r", offset=8, shape=(n, d))


def write(path, rows):
    with path.open("xb") as out:
        np.asarray(rows.shape, dtype="<i4").tofile(out)
        rows.tofile(out)


def cap_bytes(count, slots, dim, lists):
    # Per padded slot: the PQ code and one FP32 norm. IDs are unpadded.
    # Each list needs a size and two offsets (20 bytes). The FP32 matrices
    # and both codebook layouts are included. Reserve the 64 KiB used by
    # the online ledger plus 28 KiB for the bank object and build headroom.
    postings = slots * (WIDTH + 4) + 8 * count
    matrices = 4 * (PROJECTED * dim + PROJECTED * lists + 2 * WIDTH * 64)
    list_metadata = 20 * lists
    return int(
        postings + matrices + list_metadata + ALLOCATION_SLACK + CONSTRUCTION_HEADROOM
    )


def padded_lengths(owners, lists):
    return int((((np.bincount(owners, minlength=lists) + 31) // 32) * 32).sum())


def select(dest, gains, norm, lists, dim, cap):
    if (
        dest.shape != gains.shape
        or dest.shape[1] != 5
        or np.any((dest < 0) != (gains <= 0))
    ):
        raise ValueError("Expected five-slot positive Prox-Hull profiles")
    if np.any((dest[:, 1:] >= 0) & (dest[:, :-1] < 0)) or dest.max() >= lists:
        raise ValueError("A Prox-Hull path contains a gap or invalid destination")
    flat = dest.ravel()
    priority = gains.copy()
    priority /= np.maximum(norm[:, None], 1e-8)
    valid = np.flatnonzero(flat >= 0)
    corrected = np.minimum.accumulate(priority, axis=1)
    order = valid[np.argsort(-corrected.ravel()[valid], kind="stable")]
    lo, hi = 0, len(order)
    while lo < hi:
        j = (lo + hi + 1) // 2
        if cap_bytes(j, padded_lengths(flat[order[:j]], lists), dim, lists) <= cap:
            lo = j
        else:
            hi = j - 1
    if lo == 0:
        raise ValueError("No posting fits the side-memory cap")
    chosen = order[:lo]
    keep = np.zeros(flat.shape, dtype=bool)
    keep[chosen] = True
    keep = keep.reshape(dest.shape)
    if np.any(keep[:, 1:] & ~keep[:, :-1]):
        raise RuntimeError("Global cutoff broke an ID's prefix")
    return chosen, len(valid)


def build(data, profile, cap, threads, codec=None):
    base = matrix(data / "base.fbin", "<f4")
    centers = matrix(data / "centroids.fbin", "<f4")
    owners = matrix(data / "primary.ibin", "<i4")[:, 0]
    dest = matrix(profile / "hull-dest.ibin", "<i4")
    gains = matrix(profile / "hull-score.fbin", "<f4")
    norm = matrix(profile / "initial.fbin", "<f4")[:, 0]
    dim = base.shape[1]
    lists = len(centers)
    if len(owners) != len(dest) or len(dest) != len(base) or centers.shape[1] != dim:
        raise ValueError("Base, partition and profile dimensions do not match")
    if np.any(dest == owners[:, None]):
        raise ValueError("A side posting repeats its primary bucket")
    sorted_dest = np.sort(dest, axis=1)
    if np.any((sorted_dest[:, 1:] >= 0) & (sorted_dest[:, 1:] == sorted_dest[:, :-1])):
        raise ValueError("A row repeats a side destination")
    chosen, legal = select(dest, gains, norm, lists, dim, cap)
    ids = (chosen // 5).astype("<i4")
    buckets = dest.ravel()[chosen]
    xyz = np.column_stack((ids, owners[ids], buckets))
    xyz = xyz[np.argsort(buckets, kind="stable")]
    slots = padded_lengths(xyz[:, 2], lists)
    bound = cap_bytes(len(xyz), slots, dim, lists)
    faiss.omp_set_num_threads(threads)
    pq = faiss.ProductQuantizer(PROJECTED, 2 * WIDTH, 4)
    pq.cp.seed = 20261123
    pq.cp.niter = 20
    if codec:
        project = np.ascontiguousarray(matrix(codec / "project.fbin", "<f4"))
        projected = np.ascontiguousarray(matrix(codec / "centers.fbin", "<f4"))
        faiss.copy_array_to_vector(
            np.ravel(matrix(codec / "book.fbin", "<f4")), pq.centroids
        )
        if project.shape != (PROJECTED, dim) or projected.shape != (lists, PROJECTED):
            raise ValueError("Incorrect frozen codec geometry")
    else:
        pool = len(xyz)
        if pool < 16:
            raise ValueError(
                "PQ4 needs at least 16 selected side postings for training"
            )
        sample = xyz[
            np.random.default_rng(2026112309).choice(
                pool, min(30000, pool), replace=False
            )
        ]
        residual = np.ascontiguousarray(base[sample[:, 0]] - centers[sample[:, 2]])
        active = min(dim, PROJECTED, len(sample))
        pca = faiss.PCAMatrix(dim, active)
        pca.train(residual)
        # The 48-byte bank has 96 two-dimensional subquantizers. Low-
        # dimensional inputs retain the fixed layout with zero trailing rows.
        project = np.zeros((PROJECTED, dim), dtype="<f4")
        project[:active] = faiss.vector_to_array(pca.A).reshape(active, dim)
        pq.train(np.ascontiguousarray(residual @ project.T))
        projected = centers @ project.T
    stage = data / "bank48.building"
    target = data / "bank48"
    if target.exists():
        raise ValueError("bank48 already exists")
    stage.mkdir()
    write(stage / "edges.ibin", xyz)
    write(stage / "project.fbin", project)
    write(stage / "centers.fbin", projected)
    write(
        stage / "book.fbin", faiss.vector_to_array(pq.centroids).reshape(2 * WIDTH, 32)
    )
    with (
        (stage / "codes.bbin").open("xb") as codes,
        (stage / "norm.fbin").open("xb") as norms,
    ):
        np.asarray((len(xyz), WIDTH), dtype="<i4").tofile(codes)
        np.asarray((len(xyz), 1), dtype="<i4").tofile(norms)
        for i in range(0, len(xyz), 8192):
            entries = xyz[i : i + 8192]
            res = base[entries[:, 0]] - centers[entries[:, 2]]
            code = pq.compute_codes(np.ascontiguousarray(res @ project.T))
            code.tofile(codes)
            decoded = pq.decode(code)
            (
                np.einsum("ij,ij->i", res, res)
                - np.einsum("ij,ij->i", decoded, decoded)
            ).tofile(norms)
    payload = dict(
        edges=len(xyz),
        positive_edges=legal,
        physical_slots=slots,
        construction_bytes=bound,
        byte_cap=cap,
        edge_digest=hashlib.sha256(memoryview(xyz)).hexdigest(),
    )
    (stage / "storage.json").write_text(json.dumps(payload, indent=2) + "\n")
    stage.rename(target)
    return payload


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("profile", type=Path, help="Output directory from hullscout-assign")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--codec", type=Path)
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    print(
        json.dumps(
            build(a.data, a.profile, config["side_byte_cap"], a.threads, a.codec),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
