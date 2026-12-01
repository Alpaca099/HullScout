#pragma once
#include "side_kernels.hpp"
#include "matrix_file.h"
#include <cmath>
#include <iostream>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
namespace hullscout {
namespace fs = std::filesystem;
inline void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
class Bank {
  public:
    Bank(const fs::path& root, const std::vector<int>& owner, int lists, size_t cap)
        : project(root / "project.fbin"), centers(root / "centers.fbin"), book(root / "book.fbin"),
          sizes(lists), id_offset(lists + 1), slot_offset(lists + 1) {
        const MatrixFile<int32_t> edges(root / "edges.ibin");
        const MatrixFile<uint8_t> input(root / "codes.bbin");
        const MatrixFile<float> scalar(root / "norm.fbin");
        check(project.rows == 4 * b && centers.rows == lists && centers.columns == 4 * b &&
                  book.rows == 2 * b && book.columns == 32,
              "short PQ geometry");
        check(edges.columns == 3 && input.rows == edges.rows && input.columns == b &&
                  scalar.rows == edges.rows && scalar.columns == 1,
              "bad short files");
        size_t off = 0;
        for (int j = 0; j < lists; ++j) {
            while (off < size_t(edges.rows) && edges[off][2] == j)
                ++off;
            id_offset[j + 1] = off;
            sizes[j] = padded(rows(j));
            slot_offset[j + 1] = slot_offset[j] + sizes[j];
        }
        check(off == size_t(edges.rows), "unsorted edges");
        codes.resize(slot_offset.back() * b);
        ids.resize(edges.rows);
        norms.resize(slot_offset.back());
        std::vector<int> copies(owner.size());
        for (int j = 0; j < lists; ++j) {
            const int n = rows(j);
            if (!n)
                continue;
            for (int i = 0; i < n; ++i) {
                const auto row = id_offset[j] + i;
                const int id = edges[row][0];
                check(id >= 0 && id < int(owner.size()) && owner[id] == edges[row][1] &&
                          owner[id] != j && ++copies[id] <= 5,
                      "invalid side posting");
                const float half = .5f * scalar[row][0];
                check(std::isfinite(half) && half + half == scalar[row][0],
                      "side norm must be finite and representable at half scale");
                ids[row] = id;
                norms[slot_offset[j] + i] = half;
            }
            std::vector<idx_t> local(id(j), id(j) + n);
            std::sort(local.begin(), local.end());
            check(std::adjacent_find(local.begin(), local.end()) == local.end(),
                  "duplicate in table");
            faiss::pq4_pack_codes(input[id_offset[j]], n, 2 * b, sizes[j], 32, 2 * b,
                                  codes.get() + slot_offset[j] * b);
        }
        max_copies = *std::max_element(copies.begin(), copies.end());
        const size_t allocated = sizeof(*this) + codes.nbytes() + ids.capacity() * sizeof(idx_t) +
                                 norms.capacity() * sizeof(float) + sizes.capacity() * sizeof(int) +
                                 (id_offset.capacity() + slot_offset.capacity()) * sizeof(size_t);
        // Include both codebook layouts, the matrices, and conservative model and allocation slack.
        const size_t ancillary = 4 * (size_t(project.rows) * project.columns +
                                      size_t(lists) * centers.columns + size_t(book.rows) * 64) +
                                 65536;
        check(allocated + ancillary <= cap, "side memory hard cap exceeded");
        bytes = allocated + ancillary;
        std::cerr << "bank " << b << " postings " << ids.size() << " physical_slots "
                  << slot_offset.back() << " actual_upper_bound " << bytes << " cap " << cap
                  << " copies " << max_copies << '\n';
    }
    int rows(int j) const { return id_offset[j + 1] - id_offset[j]; }
    const idx_t* id(int j) const { return ids.data() + id_offset[j]; }
    const uint8_t* code(int j) const { return codes.get() + slot_offset[j] * b; }
    const float* norm(int j) const { return norms.data() + slot_offset[j]; }

    MatrixFile<float> project, centers, book;
    std::vector<int> sizes;
    int max_copies = 0;
    size_t bytes = 0;

  private:
    static constexpr int b = 48;
    std::vector<size_t> id_offset, slot_offset;
    faiss::AlignedTableTightAlloc<uint8_t> codes;
    std::vector<idx_t> ids;
    std::vector<float> norms;
};

} // namespace hullscout
