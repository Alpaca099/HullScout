# Third-party software

- **RaBitQ-Library**, commit `2122ab212d10416aa2601d47f9456316f74d8041`, Apache-2.0. HullScout applies the changes in `patches/rabitq-warm.patch` to the IVF implementation to expose its warm-start and partition-build access. [Upstream](https://github.com/VectorDB-NTU/RaBitQ-Library). The upstream license is in [licenses/RaBitQ-Library-Apache-2.0.txt](licenses/RaBitQ-Library-Apache-2.0.txt).
- **Faiss v1.8.0**, commit `943d08bdad7946b22f56d040756669ee444dd681`, MIT. HullScout uses stock Faiss for PQ4 LUT packing and scanning and optional partition construction. [Upstream](https://github.com/facebookresearch/faiss/tree/v1.8.0). The original copyright and license are in [licenses/Faiss-MIT.txt](licenses/Faiss-MIT.txt).
- The offline codec uses the Faiss 1.9.0 Python distribution. Its installed package retains the Faiss MIT notice. OpenMP, OpenBLAS, NumPy, PyArrow and h5py are external runtime or build dependencies whose installed distributions carry their respective notices. The upstream RaBitQ-Library checkout retains any bundled notices.

Dataset objects remain on their publisher's hosting under the publisher's terms. Source URLs and verification metadata are listed in [data/sources.json](data/sources.json).
