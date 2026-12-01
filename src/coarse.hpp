#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "warm_ntu.hpp"

#include "rabitqlib/core/rotator.hpp"
#include "rabitqlib/fastscan/data_layout.hpp"
#include "rabitqlib/fastscan/encoder.hpp"
#include "rabitqlib/fastscan/estimator.hpp"
#include "rabitqlib/fastscan/query.hpp"
#include "rabitqlib/utils/memory.hpp"
#include "rabitqlib/utils/space.hpp"

namespace hullscout {
constexpr int batch = 32;
struct Time {
    int64_t rotation = 0, setup = 0, scan = 0, select = 0, exact = 0;
};
inline int64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// The version-two index header stores the rotation before the vector payload.
inline std::unique_ptr<rabitqlib::Rotator<float>> read_rotation(const char* path, size_t count,
                                                                size_t dim, size_t lists) {
    using namespace rabitqlib;
    std::ifstream in(path, std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    const auto read = [&](auto& v) { in.read(reinterpret_cast<char*>(&v), sizeof(v)); };
    uint64_t magic = 0, padded = 0;
    uint32_t version = 0, flags = 0, initializer = 0;
    size_t saved_count = 0, saved_dim = 0, saved_lists = 0, extra = 0;
    RotatorType type{};
    MetricType metric{};
    read(magic);
    read(version);
    read(flags);
    read(padded);
    read(initializer);
    read(saved_count);
    read(saved_dim);
    read(saved_lists);
    read(extra);
    read(type);
    read(metric);
    if (magic != 0x3158444951424152ULL || version != 2 || flags != 1 || initializer == 0 ||
        saved_count != count || saved_dim != dim || saved_lists != lists || extra != 0 ||
        padded != (dim + 31) / 32 * 32 || metric != METRIC_L2)
        throw std::runtime_error("incompatible primary-index rotation header");
    size_t total = 0;
    for (size_t i = 0; i < lists; ++i) {
        size_t n = 0;
        read(n);
        if (n > count - total)
            throw std::runtime_error("bad native list counts");
        total += n;
    }
    if (total != count)
        throw std::runtime_error("native rotation prefix misses postings");
    auto r = rotator_impl::make_rotator_for_loading(dim, type, padded);
    r->load(in);
    return r;
}

class Coarse {
    const float* centers_;
    int dim_, lists_;
    std::unique_ptr<rabitqlib::Rotator<float>> rotate_;
    int padded_dim_;
    std::vector<float> mean_;
    std::vector<std::byte, rabitqlib::memory::AlignedAllocator<std::byte, 64, true>> banks_;
    size_t stride() const { return rabitqlib::BatchDataMap<float>::data_bytes(padded_dim_); }

  public:
    Coarse(const char* file, const float* centers, int dim, int list, size_t count,
           const Native* main, const float* sample)
        : centers_(centers), dim_(dim), lists_(list),
          rotate_(read_rotation(file, count, dim, list)), padded_dim_(rotate_->size()),
          mean_(padded_dim_), banks_((list / batch) * stride()) {
        using namespace rabitqlib;
        if (list % batch)
            throw std::runtime_error("unaligned HullScout list count");
        const auto t = now();
        std::vector<float> all(size_t(list) * padded_dim_);
        std::vector<double> sums(padded_dim_);
        for (int j = 0; j < list; ++j) {
            auto* d = all.data() + size_t(j) * padded_dim_;
            rotate_->rotate(centers + size_t(j) * dim, d);
            for (int i = 0; i < padded_dim_; ++i)
                sums[i] += d[i];
        }
        for (int i = 0; i < padded_dim_; ++i)
            mean_[i] = static_cast<float>(sums[i] / list);
        for (int j = 0; j < list; j += batch) {
            quant::quantize_split_batch(
                all.data() + size_t(j) * padded_dim_, mean_.data(), batch, padded_dim_, 0,
                reinterpret_cast<char*>(banks_.data()) + (j / batch) * stride(), nullptr,
                METRIC_L2);
        }
        std::cerr << "routing_bank build_ns " << now() - t << " lists " << lists_ << " dim " << dim_
                  << " padded_dim " << padded_dim_ << " code_bytes "
                  << size_t(list) * padded_dim_ / 8 << " compact_bytes "
                  << banks_.size() + mean_.size() * sizeof(float) << " rotation_payload_bytes "
                  << rotate_->dump_bytes() << " borrowed_exact_bytes "
                  << size_t(list) * dim * sizeof(float) << '\n';
        if (main) {
            std::vector<float> a(padded_dim_), b(padded_dim_);
            rotate_->rotate(sample, a.data());
            rotate_query(*main, sample, b.data());
            if (a != b)
                throw std::runtime_error("rotation prefix is not identical to main");
            for (int j : {0, 1, list / 3, list - 1}) {
                float delta = 0;
                const float* expected = rotated_centroid(*main, j);
                for (int i = 0; i < padded_dim_; ++i)
                    delta =
                        std::max(delta, std::abs(all[size_t(j) * padded_dim_ + i] - expected[i]));
                if (delta > 2.e-6f)
                    throw std::runtime_error("centroid IDs disagree with native rotated table");
            }
        }
    }
    int budget(int need, int base) const { return std::min(lists_, std::max(base, need + 64)); }
    int rotated_dimension() const { return padded_dim_; }
    void rotate(const float* v, float* r) const { rotate_->rotate(v, r); }
    void rank(const float* original, const float* rotated, int width, int base, std::int64_t* ids,
              float* distances, Time& dt) const {
        using namespace rabitqlib;
        const int rc = budget(width, base);
        if (width > rc)
            throw std::runtime_error("invalid HullScout route width");
        std::array<std::pair<float, int>, 4096> local;
        std::vector<std::pair<float, int>> extended;
        auto* approx = local.data();
        if (size_t(lists_) > local.size()) {
            extended.resize(lists_);
            approx = extended.data();
        }
        const auto first = now();
        SplitBatchQuery<float> query(rotated, padded_dim_, 0, METRIC_L2, false);
        query.set_g_add(std::sqrt(euclidean_sqr(rotated, mean_.data(), padded_dim_)));
        const auto setup = now();
        alignas(64) std::array<float, batch> score, lower, products;
        for (int j = 0; j < lists_; j += batch) {
            split_batch_estdist(
                reinterpret_cast<const char*>(banks_.data()) + (j / batch) * stride(), query,
                padded_dim_, score.data(), lower.data(), products.data(), false);
            for (int i = 0; i < batch; ++i)
                approx[j + i] = {score[i], j + i};
        }
        const auto scanned = now();
        if (rc < lists_)
            std::nth_element(approx, approx + rc, approx + lists_);
        const auto selected = now();
        for (int j = 0; j < rc; ++j) {
            auto& [d, id] = approx[j];
            d = euclidean_sqr(original, centers_ + size_t(id) * dim_, dim_);
        }
        std::partial_sort(approx, approx + width, approx + rc);
        for (int j = 0; j < width; ++j) {
            distances[j] = approx[j].first;
            ids[j] = approx[j].second;
        }
        dt.setup = setup - first;
        dt.scan = scanned - setup;
        dt.select = selected - scanned;
        dt.exact = now() - selected;
    }
};
} // namespace hullscout
