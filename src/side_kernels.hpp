#pragma once

#include <faiss/impl/pq4_fast_scan.h>
#include <faiss/impl/simd_result_handlers.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/quantize_lut.h>
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace hullscout {
using faiss::idx_t;
inline constexpr uint64_t id_mask = UINT32_MAX;
inline int padded(int n) { return (n + 31) & ~31; }

inline uint32_t score_order(float value) {
    uint32_t raw;
    std::memcpy(&raw, &value, sizeof(raw));
    return raw ^ (raw >> 31 ? UINT32_C(0xffffffff) : UINT32_C(0x80000000));
}

inline float unpack_score(uint64_t key) {
    const uint32_t ordered = key >> 32;
    const uint32_t bits = ordered ^ (ordered >> 31 ? UINT32_C(0x80000000) : UINT32_C(0xffffffff));
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline uint64_t pack_key(float score, idx_t id) {
    return (uint64_t(score_order(score)) << 32) | uint32_t(id);
}
inline uint32_t low_bits(int n) {
    return n >= 32 ? UINT32_MAX : (n > 0 ? (UINT32_C(1) << n) - 1 : 0);
}

template <int M> struct Lookup {
    alignas(64) std::array<float, M * 16> raw;
    alignas(64) std::array<uint8_t, M * 16> quantized, packed;
    float scale, base;

    void pack_reference(int layout) {
        faiss::quantize_lut::quantize_LUT_and_bias(1, M, 16, false, raw.data(), nullptr,
                                                   quantized.data(), M, nullptr, &scale, &base);
        pack(layout);
    }

    // Match Faiss's no-bias, one-probe quantizer. Keep its scalar accumulation
    // order for the minima and spans, and use the same half-up rounding.
    void pack_simd(int layout) {
        std::array<float, M> minima;
        float widest = 0.f, span_sum = 0.f;
        base = 0.f;
        for (int m = 0; m < M; ++m) {
            const __m512 values = _mm512_load_ps(raw.data() + 16 * m);
            const float smallest = _mm512_reduce_min_ps(values);
            const float span = _mm512_reduce_max_ps(values) - smallest;
            minima[m] = smallest;
            widest = std::max(widest, span);
            span_sum += span;
            base += smallest;
        }
        scale = std::min(255.f / widest, 65535.f / span_sum);
        if (!std::isfinite(scale)) {
            pack_reference(layout);
            return;
        }
        const auto factor = _mm512_set1_ps(scale);
        for (int m = 0; m < M; ++m) {
            const auto diff =
                _mm512_sub_ps(_mm512_load_ps(raw.data() + 16 * m), _mm512_set1_ps(minima[m]));
            const auto scaled = _mm512_mul_ps(diff, factor);
            const auto biased = _mm512_add_ps(scaled, _mm512_set1_ps(.5f));
            const auto integers = _mm512_cvttps_epi32(biased);
            _mm_store_si128(reinterpret_cast<__m128i*>(quantized.data() + 16 * m),
                            _mm512_cvtepi32_epi8(integers));
        }
        pack(layout);
    }

  private:
    void pack(int layout) {
        const int query_zero = 0;
        faiss::pq4_pack_LUT_qbs_q_map(layout, M, quantized.data(), &query_zero, packed.data());
    }
};

// This bank transposes only the 16 two-dimensional codewords per subspace.
template <int M> class ShortLut {
    alignas(64) std::array<float, M * 16> code_x{}, code_y{};

  public:
    static constexpr int subquantizers = M;
    explicit ShortLut(const float* book) {
        for (int i = 0; i < M * 16; ++i) {
            code_x[i] = book[2 * i];
            code_y[i] = book[2 * i + 1];
        }
    }
    void table_exact(const float* residual, float* out) const {
        for (int m = 0; m < subquantizers; ++m) {
            const int i = 16 * m;
            const auto a =
                _mm512_sub_ps(_mm512_set1_ps(residual[2 * m]), _mm512_load_ps(code_x.data() + i));
            const auto b = _mm512_sub_ps(_mm512_set1_ps(residual[2 * m + 1]),
                                         _mm512_load_ps(code_y.data() + i));
            _mm512_store_ps(out + i, _mm512_add_ps(_mm512_mul_ps(a, a), _mm512_mul_ps(b, b)));
        }
    }
};
inline uint64_t candidate_key(float value, idx_t id) { return pack_key(value, id); }

inline idx_t candidate_id(uint64_t key) { return key & id_mask; }

// The prefix and its complement are both available for exact refill. Only the
// partition boundaries matter, since the final L2 reranker breaks ties by ID.
template <int R, bool Unique> class CandidateReservoir {
    std::array<uint64_t, 2 * R> keys_;
    uint64_t bound_ = UINT64_MAX;
    float ceiling_ = std::numeric_limits<float>::infinity();
    int capacity_, size_ = 0;

    void compact() {
        if constexpr (Unique) {
            constexpr int maximum_buckets = [] {
                int n = 1;
                while (n < 4 * R)
                    n *= 2;
                return n;
            }();
            std::array<uint16_t, maximum_buckets> slots;
            int buckets = 1;
            while (buckets < 2 * size_)
                buckets *= 2;
            std::fill_n(slots.data(), buckets, 0);
            int used = 0;
            for (int i = 0; i < size_; ++i) {
                const auto key = keys_[i];
                const auto id = candidate_id(key);
                int slot = (uint32_t(id) * UINT32_C(2654435761)) & (buckets - 1);
                while (slots[slot] && candidate_id(keys_[slots[slot] - 1]) != id) {
                    slot = (slot + 1) & (buckets - 1);
                }
                if (slots[slot]) {
                    auto& old = keys_[slots[slot] - 1];
                    old = std::min(old, key);
                } else {
                    keys_[used++] = key;
                    slots[slot] = used;
                }
            }
            size_ = used;
        }
        if (size_ >= capacity_) {
            std::nth_element(keys_.begin(), keys_.begin() + capacity_ - 1, keys_.begin() + size_);
            bound_ = keys_[capacity_ - 1];
            ceiling_ = unpack_score(bound_);
            size_ = capacity_;
        }
    }

  public:
    explicit CandidateReservoir(int capacity) : capacity_(capacity) {}
    float ceiling() const { return ceiling_; }
    void add(float score, idx_t id) {
        const auto key = candidate_key(score, id);
        if (key > bound_)
            return;
        keys_[size_++] = key;
        if (size_ == 2 * capacity_)
            compact();
    }
    int finish() {
        compact();
        return size_;
    }
    uint64_t* data() { return keys_.data(); }
};

template <int D>
void project(const float* q, const float* matrix, int dim, int outputs, float* result) {
    const int width = D ? D : dim;
    const int vector_end = width & ~15;
    for (int row = 0; row < outputs; row += 4) {
        const auto* p = matrix + size_t(row) * width;
        __m512 a = _mm512_setzero_ps(), b = a, c = a, d = a;
        for (int i = 0; i < vector_end; i += 16) {
            const auto x = _mm512_loadu_ps(q + i);
            a = _mm512_fmadd_ps(x, _mm512_loadu_ps(p + i), a);
            b = _mm512_fmadd_ps(x, _mm512_loadu_ps(p + width + i), b);
            c = _mm512_fmadd_ps(x, _mm512_loadu_ps(p + 2 * width + i), c);
            d = _mm512_fmadd_ps(x, _mm512_loadu_ps(p + 3 * width + i), d);
        }
        if (width % 16) {
            const uint16_t mask = (1U << (width % 16)) - 1;
            const auto x = _mm512_maskz_loadu_ps(mask, q + vector_end);
            a = _mm512_fmadd_ps(x, _mm512_maskz_loadu_ps(mask, p + vector_end), a);
            b = _mm512_fmadd_ps(x, _mm512_maskz_loadu_ps(mask, p + width + vector_end), b);
            c = _mm512_fmadd_ps(x, _mm512_maskz_loadu_ps(mask, p + 2 * width + vector_end), c);
            d = _mm512_fmadd_ps(x, _mm512_maskz_loadu_ps(mask, p + 3 * width + vector_end), d);
        }
        result[row] = _mm512_reduce_add_ps(a);
        result[row + 1] = _mm512_reduce_add_ps(b);
        result[row + 2] = _mm512_reduce_add_ps(c);
        result[row + 3] = _mm512_reduce_add_ps(d);
    }
}

} // namespace hullscout
