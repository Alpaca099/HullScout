# Reproduce the paper's main recall curves

Each file in `configs/` holds one dataset's construction cap and the integer search settings that support the nine published Recall@10 targets. The graph-free coarse search uses `Rc = min(nlist, max(Rc_base, max(p, M) + 64))`. JSON entries store both the base and actual budget. Points shared by several targets run once.

| Dataset ID | Rows | Dimension | Primary lists | Metric |
|---|---:|---:|---:|---|
| gist | 1,000,000 | 960 | 1,024 | Squared L2 on original descriptors |
| openai | 5,000,000 | 1,536 | 4,096 | Squared L2 after unit normalization |
| db | 992,004 | 3,072 | 2,048 | Squared L2 after unit normalization |
| qwen4096 | 1,000,000 | 4,096 | 2,048 | Squared L2 after unit normalization |

## Original vectors and ID mapping

- **GIST1M.** Use `python tools/prepare_data.py gist raw/gist --fetch --output data-gist`. The [ANN-Benchmarks HDF5 release](https://ann-benchmarks.com/gist-960-euclidean.hdf5) supplies the original INRIA GIST descriptors in frozen base and query order. Base and query IDs are zero-based file rows. The companion archive contains the frozen FP64 ground-truth labels in that query order. For the original [INRIA TexMex corpus](http://corpus-texmex.irisa.fr/) transport, extract the three `gist_*.fvecs` files to `raw/gist` and omit `--fetch`.
- **OpenAI-5M.** Use `python tools/prepare_data.py openai raw/openai --fetch --output data-openai`. The manifest pins ten ordered train shards and the official `test.parquet` and `neighbors.parquet`; it records the original file sizes and SHA-256 values. Concatenate train shards in numeric order and use original row order within each shard. Test vectors retain release order. Neighbor and test rows join on their respective published IDs, then neighbor IDs map to zero-based rows in the materialized base. These are the ordered C4 Ada-002 vectors in [VectorDBBench](https://github.com/zilliztech/VectorDBBench).
- **DBpedia-3072.** Use `python tools/prepare_data.py db raw/db --fetch --output data-db`. The manifest fixes all 63 shards to the [Qdrant release](https://huggingface.co/datasets/Qdrant/dbpedia-entities-openai3-text-embedding-3-large-3072-1M) at revision `b2f301648eda4c5dbe659235589c86ffec702581`, taking only the 3,072-dimensional text-embedding-3-large column. The four frozen ID lists supply 4,096 training, 700 calibration, 1,000 development, and 1,000 test vectors in cohort order. Together with the 1,200 rows in `excluded-source-ids.txt`, they leave 992,004 base rows in public shard order. The companion archive includes the FP64-derived truth for the custom test split. Earlier corpus rows and the four disjoint query cohorts are excluded before base IDs are assigned.
- **Qwen3-VL-1M.** Use `python tools/prepare_data.py qwen4096 raw/qwen4096 --fetch --output data-qwen4096`. The base is the ordered train split of the [VDBBench multimodal release](https://huggingface.co/datasets/VDBBench/multimodal-embedding-1M). The 1,000 evaluation rows and their order are fixed by `data/qwen4096/query-ids.tsv`. Its seed and fingerprints identify the independent final cohort. Match ground-truth rows by query ID and map published neighbor IDs through the base ID table. Integer keys are split-local, so coincident query/base integers do not indicate self-matches.

The preparation tool verifies frozen query SHA-256. The companion manifest records checksums for the exact partitions, side codec files, and truth. The archive checksum is in [frozen-parameters.json](../data/frozen-parameters.json). The source package contains only public source lists, split/fit IDs, and the small serialized rotations. The companion archive contains derived parameters and labels. Both must be provided as release artifacts to enable exact replication.

## Build and search

The [README](../README.md) shows the DBpedia command sequence. Replace the dataset name, config and output paths to run the other corpora. Reserve storage for the original corpus, a materialized FP32 base, a primary index with embedded FP32 vectors, and the side index. The largest dataset may require several tens of GiB for both its base and primary index.

`build_index.py --parameters parameters` uses the original ordered centroids and owner IDs. The primary build restores the included one-bit kernel's persisted rotation. Prox-Hull recomputes the K16 local Gram problems with `gamma=.15` and at most five side edges. The 48-byte codec is then applied to the selected residuals. The build checks the edge digest against the archive.

For fresh partitions, use `--learn` with a separate training matrix. The code trains a partition with Faiss L2 k-means and trains the reduced-dimensional PCA/PQ side codec on selected destination residuals. The archived training row IDs are available for the embedding corpora. Newly trained partitions and codecs may produce different results from the frozen parameter path.

All matrix files use two little-endian signed 32-bit integers `n,d` followed by `n*d` row-major values. The values are float32 in `.fbin`, signed int32 in `.ibin`, and bytes in `.bbin`. An input directory for the native query executable has `centroids.fbin`, `index-32.rabitq`, and `bank48/`. The query executable supports a TSV of named operating points with four integer columns after the name, in the order `p M R_side Rc_base`.

Use `--verify` on the main Recall@10 cohorts to enforce the recorded hit count of every working point. Timing is always observed anew. The native query engine supports the top-k study's `k ∈ {1,10,50,100}`. GIST/OpenAI configurations contain a separate `top_k` section. Use `replay.py --top-k K` with the corresponding binary. The standard replay reports ordinary ID overlap when truth is supplied. Tied-distance scoring on the larger-k paper experiment also needs its corresponding FP64 cutoff truth.
