# HullScout

HullScout places auxiliary vector copies with Prox-Hull, searches a 48-byte side index, and uses the side candidates to warm-start its one-bit primary scan. This release contains the method used for the four main recall curves and the GIST/OpenAI top-k configurations.

## Build

Use x86-64 Linux with AVX-512 F/BW/DQ/VL, a C++17 compiler, CMake ≥3.23.1, Git, `patch`, OpenMP, OpenBLAS, and Python ≥3.10.

```sh
bash tools/bootstrap.sh build
python -m pip install -r requirements.txt
```

For other result counts, pass `1`, `50`, or `100` as the second argument to `bootstrap.sh` and choose a separate build directory. C++ query workers share a read-only index. `--threads 1` runs the single-request protocol.

By default the bootstrap script fetches and checks both pinned Git revisions. For an offline build, set `FAISS_SOURCE` and `RABITQ_SOURCE` to source trees at the revisions in [THIRD_PARTY.md](THIRD_PARTY.md).

C++ uses Faiss 1.8.0 for centroid assignment and PQ4 FastScan. The Python `faiss-cpu` 1.9.0 dependency trains and encodes the side PQ. The versions are pinned independently.

## Quickstart on synthetic vectors

This example generates independent base, training, and query matrices in 77 dimensions and computes FP64 L2 ground truth. It learns a new partition and side codec, then evaluates a primary-only point and a HullScout point.

```sh
python tools/make_example.py data-example
python tools/build_index.py --config data-example/config.json --bin-dir build \
  --prepared data-example --learn data-example/learn.fbin --output index-example
python tools/replay.py --config data-example/config.json --bin build/hullscout-k10 \
  --index index-example --queries data-example/queries.fbin \
  --truth data-example/truth.ibin --out replay-example
```

Read `replay-example/summary.json` for recall and latency and `requests.tsv` for per-query results. To use your own L2 vectors, replace the matrices and set `vector_count`, `lists`, and `points` in the configuration. Use a separate training matrix and at least one training row per centroid. The matrix format is two little-endian int32 fields (row count, column count) followed by contiguous little-endian FP32 vectors or int32 neighbor IDs. List counts must be positive multiples of 32. FHT/Kac rotation supports up to 65,536 dimensions. Non-aligned dimensions use internally padded rotation storage while exact L2 uses the original coordinates. Dimensions below 64 use a padded matrix rotation. Side PQ keeps its 192-coordinate layout, filling trailing projection rows with zeros for lower-dimensional input. For a primary-only index, use `side_probes: 0`, `side_refine: 0`, and `side_byte_cap: 0` in the configuration.

Prox-Hull uses the 16 nearest centroids, including the vector's primary centroid. Side training requires at least 16 selected postings under the byte cap to fit the 16 codewords per PQ subspace. The PCA training width is capped by the input width, 192, and the number of sampled residuals.

## Reproduce the paper curves

Get `hullscout-frozen-parameters-20261201.zip` from this source distribution's companion files, or from the matching GitHub Release assets when published. The archive contains partition and codec parameters and benchmark neighbor IDs. Check its SHA-256 against `data/frozen-parameters.json`, then use the public data object and cohort instructions in [docs/reproduction.md](docs/reproduction.md).

```sh
unzip hullscout-frozen-parameters-20261201.zip -d parameters
python tools/prepare_data.py db raw/db --fetch --output data-db
python tools/build_index.py --config configs/db.json --bin-dir build \
  --prepared data-db --parameters parameters --output index-db --threads 8
python tools/replay.py --config configs/db.json --bin build/hullscout-k10 \
  --index index-db --queries data-db/test-query.fbin \
  --truth parameters/db/test-truth.ibin --verify --out replay-db
```

The replay writes one row per query and working point, plus an interpolated summary. Each target uses the two measured operating points and the saved recall weight. The parameter archive fixes the inputs that affect the paper results.

## Repository layout

```text
src/       C++ partitioning, assignment and search
patches/   Warm-start extension for the pinned RaBitQ dependency
tools/     Build, data preparation, coding and replay commands
configs/   One frozen configuration per paper dataset
data/      Public data manifests and small cohort and rotation files
docs/      Reproduction protocol and validation scope
licenses/  Third-party license texts
```

The HullScout sources use Apache-2.0. See [LICENSE](LICENSE) and [third-party licenses](THIRD_PARTY.md).
