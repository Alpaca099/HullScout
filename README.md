<div align="center">

# HullScout

**Fast High-Dimensional Vector Search via Asymmetric Redundant IVF**

[![License](https://img.shields.io/badge/License-Apache_2.0-0F4D92.svg)](LICENSE)
[![C++17](https://img.shields.io/badge/C%2B%2B-17%20%7C%20AVX--512-2B8A8E.svg)](#build)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](#build)
[![Release](https://img.shields.io/badge/GitHub-Releases-B64342.svg)](https://github.com/Alpaca099/HullScout/releases)

[Overview](#overview) •
[Highlights](#performance-highlights) •
[Quickstart](#quickstart-on-synthetic-vectors) •
[Build](#build) •
[Reproduce Paper](#reproduce-the-paper-curves) •
[Layout](#repository-layout) •
[Citation](#citation)

</div>

---

## Overview

Inverted file (IVF) indexes support high-dimensional approximate nearest neighbor search (ANNS) through partitioned storage, compact quantized lists, and hardware-friendly sequential scans. However, disjoint Voronoi assignment misses boundary neighbors outside probed partitions, forcing high-recall search to scan large probing budgets. Existing redundant assignment schemes mitigate boundary misses by replicating vectors across multiple partitions, yet remain constrained by directional clustering among replicas, heavy memory-bandwidth pressure from full-width codes, and high exact-verification overhead during cold start.

**HullScout** is a training-free, router-free **asymmetric redundant IVF** framework built on three coordinated designs:

1. **Prox-Hull Assignment (`src/hull_simplex.h`, `src/assign.cpp`)** — Sequential proximity-regularized convex-hull assignment solved exactly in a dimension-independent local residual Gram space ($K=16$, $k_{\max}=5$, $\gamma=0.15$), selecting complementary surrounding partitions to curb directional clustering and bucket skew.
2. **Scout Asymmetric Side Layer (`tools/encode.py`, `src/bank.hpp`, `src/side_kernels.hpp`)** — Decouples unmodified full-width primary postings from dimension-independent **48-byte** inline side codes equipped with damped residual norm compensation, turning high-dimensional primary-to-side byte ratios into streaming scan speedups.
3. **Cross-Layer Warm-Start Execution (`src/coarse.hpp`, `src/search.cpp`, `patches/rabitq-warm.patch`)** — Reuses a single query rotation for 1-bit centroid ranking, scans compact side lists first to lock a tight top-$k$ bound $\tau_{\text{warm}}$, and warm-starts primary lower-bound pruning to eliminate cold-start exact evaluations.

<div align="center">
  <img src="assets/overview.png" alt="HullScout Architecture Overview" width="100%" />
  <br />
  <sub><b>Figure 1.</b> Architecture of HullScout: offline Prox-Hull Gram-space assignment and 48-byte Scout encoding paired with online shared-rotation coarse ranking and side-first warm-start execution.</sub>
</div>

---

## Performance Highlights

Evaluated across four million-scale high-dimensional benchmarks spanning **960-D to 4,096-D** (`GIST1M`, `OpenAI-5M`, `DBpedia-3072`, and `Qwen3-VL-1M`):

| Dimension / Metric | HullScout Headline Gain |
| :--- | :--- |
| **vs. Single-Layer IVF (`IVF-RaBitQ`)** | Up to **4.6×** lower single-threaded latency at matched Recall@10 |
| **vs. Redundant IVF (`RAIRS` / `ScaNN+SOAR`)** | Up to **7.4×** / **7.2×** lower latency with up to **53.4%** less replica storage than RAIRS |
| **vs. Full-Memory Graph (`HNSWFlat M32`)** | **1.21×–3.00×** lower single-threaded mean latency (**1.39×–3.21×** lower p95), **1.34×–3.32×** higher 16-core throughput, and **1.27×–4.70×** faster index build |
| **Warm-Start Exact-Eval Reduction** | Up to **50.5×** fewer primary full-precision distance evaluations |

<div align="center">
  <img src="assets/main-latency.png" alt="Single-Threaded Mean and p95 Latency Across Four Benchmarks" width="100%" />
  <br />
  <sub><b>Figure 2.</b> Single-threaded (a) mean query latency and (b) p95 tail latency (ms, log scale) versus Recall@10 (90%–98%) across GIST1M, OpenAI-5M, DBpedia-3072, and Qwen3-VL-1M.</sub>
</div>

<br />

<div align="center">
  <img src="assets/multithread-qps.png" alt="Multi-Core Concurrent Throughput Scaling" width="100%" />
  <br />
  <sub><b>Figure 3.</b> Aggregate concurrent throughput (QPS) matched at Recall@10 = 0.9500 across 1–16 physical cores (71.7%–85.0% parallel scaling efficiency).</sub>
</div>

> This release contains the exact C++/Python implementation used for the four main recall curves (`0.90`–`0.98`) and the GIST/OpenAI top-$k$ configurations (`k ∈ {1, 10, 50, 100}`).

---

## Build

### System Requirements

- **Platform**: x86-64 Linux with **AVX-512 F/BW/DQ/VL**
- **Toolchain**: C++17 compiler, CMake ≥ 3.23.1, Git, `patch`, OpenMP, OpenBLAS
- **Python**: Python ≥ 3.10

### Compile & Install Python Dependencies

```sh
git clone https://github.com/Alpaca099/HullScout.git
cd HullScout
bash tools/bootstrap.sh build
python -m pip install -r requirements.txt
```

- **Other result counts ($k$)**: Pass `1`, `50`, or `100` as the second argument to `bootstrap.sh` and choose a separate build directory (e.g., `bash tools/bootstrap.sh build-k100 100`).
- **Threading**: C++ query workers share a read-only index. `--threads 1` runs the single-request protocol.
- **Offline builds**: By default, `bootstrap.sh` fetches and checks both pinned Git revisions. For an offline build, set `FAISS_SOURCE` and `RABITQ_SOURCE` to local checkouts at the revisions pinned in [THIRD_PARTY.md](THIRD_PARTY.md).
- **Faiss versions**: C++ uses Faiss `1.8.0` for centroid assignment and PQ4 FastScan; Python uses `faiss-cpu==1.9.0` for offline side PQ training and encoding. Both versions are pinned independently.

---

## Quickstart on Synthetic Vectors

Run an end-to-end build and search in seconds without downloading public corpora. The command below generates independent base, training, and query matrices in 77 dimensions, computes FP64 L2 ground truth, learns a fresh partition and side codec, and evaluates both a primary-only operating point and a HullScout operating point:

```sh
python tools/make_example.py data-example
python tools/build_index.py --config data-example/config.json --bin-dir build \
  --prepared data-example --learn data-example/learn.fbin --output index-example
python tools/replay.py --config data-example/config.json --bin build/hullscout-k10 \
  --index index-example --queries data-example/queries.fbin \
  --truth data-example/truth.ibin --out replay-example
```

Inspect `replay-example/summary.json` for recall and latency summaries and `replay-example/requests.tsv` for per-query traces.

### Using Custom L2 Vectors & Configuration Constraints

To run on your own L2 vectors, replace the matrices and update `vector_count`, `lists`, and `points` in `config.json`:

- **Binary matrix format**: Two little-endian `int32` fields (`rows`, `columns`) followed by contiguous little-endian `float32` vectors (`.fbin`), `int32` IDs (`.ibin`), or `uint8` codes (`.bbin`).
- **Partitioning**: Supply a separate training matrix (`--learn`) with at least one training row per centroid. `lists` must be a positive multiple of `32`.
- **Dimensionality & rotation**: FHT/Kac rotation supports up to `65,536` dimensions. Non-aligned dimensions use internally 32-padded rotation storage while exact L2 verification uses original coordinates; dimensions below `64` use a padded matrix rotation. Side PQ keeps its 192-coordinate layout, zero-padding trailing projection rows for lower-dimensional inputs.
- **Primary-only mode ($M = 0$)**: Set `side_probes: 0`, `side_refine: 0`, and `side_byte_cap: 0` in the configuration to run without building or loading a side layer.
- **Prox-Hull & side training bounds**: Prox-Hull operates on the 16 nearest centroids (including the primary centroid). Side PQ training requires at least 16 selected postings under `side_byte_cap` to fit 16 codewords per subspace; PCA training width is capped by `min(dimension, 192, sampled_residuals)`.

---

## Reproduce the Paper Curves

Download the companion parameter archive `hullscout-frozen-parameters-20261201.zip` (~105 MiB) from the [GitHub Releases](https://github.com/Alpaca099/HullScout/releases) page (or companion release artifacts). It provides the frozen partitions, side codec matrices, and benchmark neighbor IDs needed for exact paper replication. Verify its SHA-256 against [`data/frozen-parameters.json`](data/frozen-parameters.json), then follow the cohort instructions in [docs/reproduction.md](docs/reproduction.md).

### Benchmark Configurations

| Dataset | Config | Vectors ($N$) | Dim ($D$) | Lists ($N_{\text{list}}$) | Metric |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **GIST1M** | [`configs/gist.json`](configs/gist.json) | 1,000,000 | 960 | 1,024 | Squared L2 |
| **OpenAI-5M** | [`configs/openai.json`](configs/openai.json) | 5,000,000 | 1,536 | 4,096 | Unit-norm L2 (Cosine) |
| **DBpedia-3072** | [`configs/db.json`](configs/db.json) | 992,004 | 3,072 | 2,048 | Unit-norm L2 (Cosine) |
| **Qwen3-VL-1M** | [`configs/qwen4096.json`](configs/qwen4096.json) | 1,000,000 | 4,096 | 2,048 | Unit-norm L2 (Cosine) |

### Example: Exact DBpedia-3072 Replay

```sh
unzip hullscout-frozen-parameters-20261201.zip -d parameters
python tools/prepare_data.py db raw/db --fetch --output data-db
python tools/build_index.py --config configs/db.json --bin-dir build \
  --prepared data-db --parameters parameters --output index-db --threads 8
python tools/replay.py --config configs/db.json --bin build/hullscout-k10 \
  --index index-db --queries data-db/test-query.fbin \
  --truth parameters/db/test-truth.ibin --verify --out replay-db
```

- Replace `db` / `configs/db.json` with `gist`, `openai`, or `qwen4096` to reproduce the other three benchmarks.
- `replay.py` emits one row per query and working point (`requests.tsv`) plus an interpolated matched-recall summary (`summary.json`) using the two bracketing points and saved recall weight.
- `--verify` enforces exact hit-count parity against the paper's Recall@10 operating points (see [docs/validation.md](docs/validation.md) for the full 55-point / 220,000-query verification log).
- For GIST/OpenAI top-$k$ experiments (`k ∈ {1, 10, 50, 100}`), run `replay.py --top-k K` with the matching `hullscout-kK` binary.

---

## Repository Layout

```text
HullScout/
├── assets/         Architecture and benchmark overview figures for README
├── src/            C++ partitioning, Prox-Hull Gram solver, Scout bank, and search engine
├── patches/        Minimal warm-start and cross-layer dedup patch for pinned RaBitQ-Library
├── tools/          Build bootstrap, data preparation, side encoding, synthetic example, and replay
├── configs/        Frozen operating points and caps for all four paper benchmarks
├── data/           Public dataset manifests, split IDs, and serialized rotations
├── docs/           Detailed reproduction protocol and validation records
├── licenses/       Third-party license texts (Faiss MIT, RaBitQ-Library Apache-2.0)
├── CMakeLists.txt  CMake build entry point
├── MANIFEST.sha256 SHA-256 integrity manifest of release source files
└── THIRD_PARTY.md  Pinned upstream revisions and licensing notices
```

---

## Citation

If you use HullScout in your research, please cite:

```bibtex
@misc{yan2026hullscout,
  title        = {HullScout: Fast High-Dimensional Vector Search via Asymmetric Redundant IVF},
  author       = {Yan, Yu and Xing, Haopu and Li, Yingze and Zhao, Chunyu and Qiu, Shi and Wang, Hongzhi},
  year         = {2026},
  howpublished = {\url{https://github.com/Alpaca099/HullScout}}
}
```

---

## License

The HullScout source code is released under the **Apache-2.0** license. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md) for full details and upstream notices.
