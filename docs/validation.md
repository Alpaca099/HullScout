# Validation of the release

The GitHub release was compiled on Linux from pinned Faiss and RaBitQ-Library sources in an empty build directory. The original reproduction audit rebuilt all four main and side indexes from their fixed parameters and matched the archived index bytes. The release cleanup also rebuilt GIST through the public `--parameters` entry point. The main index and all six side-index files again matched byte for byte.

| Corpus | Unique working points | Recall@10 targets | Queries compared with each historical round |
|---|---:|---:|---:|
| GIST1M | 17 | 9 | 17,000 |
| OpenAI-5M | 15 | 9 | 15,000 |
| DBpedia-3072 | 13 | 9 | 13,000 |
| Qwen3-VL-1M | 10 | 9 | 10,000 |

For all 55,000 query/point pairs and all four archived rounds, ordered Top 10 IDs, per-query hits, actual coarse budgets, primary and secondary physical scan slots, exact evaluation counts, and cross-layer duplicate skips matched. The configurations include the final DBpedia .97 and .98 operating points.

The checks for k=1, k=50 and k=100 used eight actual queries per configured working point on GIST and OpenAI, requiring k unique results. Synthetic `--learn` checks covered 77- and 37-dimensional inputs with a side bank, mixed search menus with and without the side stage, and a primary-only 4,160-list index searched with 4,160 probes. The main-curve timing replay was single-round and serves as a correctness check. The paper's latency and P95 remain the four-round statistics of the original continuous-query experiment.

Published input preparation was checked with cached copies of the original public data. The prepared base and queries matched the archived values. OpenAI and Qwen published labels were checked after their ID remapping. DBpedia and GIST use the frozen truth in the companion archive. Exact replay relies on the released parameter archive. A newly trained partition, rotation or codec is expected to define a new index.
